#!/usr/bin/env python3
"""
Tessera Dual-T4 (2x 16GB) DDP Training, Distillation & QAT Orchestrator for Kaggle.

Maximizes 2x NVIDIA Tesla T4 GPUs within Kaggle's 6-hour GPU quota:
  - DistributedDataParallel (NCCL) across both T4 GPUs with FP16 + GradScaler
    and gradient checkpointing on a ~235M TesseraTitan spatial Teacher.
  - Distributed 4-fold D4 TTA Teacher soft-labeling across all GPUs.
  - Async C 2-ply Belief Lattice self-play pipelined on CPU in background.
  - Exact C-parity QAT distillation into Tier2QATNet (18.9 MB INT8 NNQ2) and
    Tier1QATNet (NNUE v4), gated by match_benchmark and synced to out_dir.
"""

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import Mi300xDataset
from models import TesseraTitan, Tier1QATNet, Tier2QATNet


def log(msg: str, rank: int = 0):
    if rank == 0:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts}] {msg}", flush=True)


def init_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(
            backend=backend,
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(minutes=45),
        )
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, local_rank, world_size, device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def cleanup_distributed(world_size: int):
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def _reset_cpu_affinity():
    if hasattr(os, "sched_setaffinity"):
        try:
            n_cpu = os.cpu_count() or 1
            os.sched_setaffinity(0, set(range(n_cpu)))
        except Exception:
            pass


def _reset_bg_affinity_and_nice():
    _reset_cpu_affinity()
    try:
        os.nice(5)
    except Exception:
        pass


def _clean_child_env(threads: int | None = None) -> dict:
    env = os.environ.copy()
    env.pop("OMP_PROC_BIND", None)
    env.pop("OMP_PLACES", None)
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
    return env


def pairwise_ranking_loss(pred: torch.Tensor, target: torch.Tensor, group_id: torch.Tensor) -> torch.Tensor:
    if pred.numel() < 2:
        return pred.new_zeros(())
    loss = pred.new_zeros(())
    count = 0
    for shift in (1, 2, 3):
        if pred.shape[0] <= shift:
            break
        same = group_id[shift:] == group_id[:-shift]
        if same.any():
            dp = pred[shift:][same] - pred[:-shift][same]
            dt = target[shift:][same] - target[:-shift][same]
            diff_loss = F.smooth_l1_loss(dp, dt, beta=2.0)
            margin_mask = dt.abs() > 1.0
            if margin_mask.any():
                sign_target = (dt[margin_mask] > 0).float()
                sign_loss = F.binary_cross_entropy_with_logits(dp[margin_mask] * 0.25, sign_target)
                loss = loss + diff_loss + 0.5 * sign_loss
            else:
                loss = loss + diff_loss
            count += 1
    return loss / max(1, count)


def make_group_preserving_batches(
    n: int, batch_size: int, group_block: int = 64, rank: int = 0, world_size: int = 1, seed: int = 0
):
    n_blocks = (n + group_block - 1) // group_block
    g = torch.Generator()
    g.manual_seed(seed)
    block_order = torch.randperm(n_blocks, generator=g)
    indices = []
    for b in block_order.tolist()[rank::world_size]:
        start = b * group_block
        end = min(n, start + group_block)
        indices.append(torch.arange(start, end, dtype=torch.long))
    if not indices:
        return
    perm = torch.cat(indices, dim=0)
    for start in range(0, perm.numel(), batch_size):
        yield perm[start : start + batch_size]


def probe_teacher_batch_size(teacher: nn.Module, device: torch.device, amp_dtype: torch.dtype, rank: int) -> int:
    if device.type != "cuda":
        return 32
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    log(
        f"GPU {device.index} ({torch.cuda.get_device_name(device)}): "
        f"{total_bytes / (1024**3):.1f} GB total, {free_bytes / (1024**3):.1f} GB free",
        rank,
    )
    teacher.train()
    for bs in (320, 256, 192, 160, 128, 96, 64, 32):
        try:
            torch.cuda.reset_peak_memory_stats(device)
            bb = torch.zeros((bs, 225), dtype=torch.long, device=device)
            pm = torch.full((bs, 225), 53, dtype=torch.long, device=device)
            lc = torch.zeros((bs, 27), dtype=torch.float32, device=device)
            uc = torch.zeros((bs, 27), dtype=torch.float32, device=device)
            sc = torch.zeros((bs, 12), dtype=torch.float32, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = teacher(bb, pm, lc, uc, sc)
                loss = out["future_pts"].sum()
            loss.backward()
            teacher.zero_grad(set_to_none=True)
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            torch.cuda.empty_cache()
            # Leave >= 4.2 GB headroom for AdamW states + DDP buckets + dataset slices
            if peak_gb < (free_bytes / (1024**3)) - 4.2:
                log(f"Auto-tuned per-GPU Teacher batch size: {bs} (peak VRAM {peak_gb:.1f} GB in {amp_dtype})", rank)
                return bs
        except RuntimeError as e:
            teacher.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if "out of memory" in str(e).lower():
                continue
            raise
    return 32


def make_adamw(params, lr: float, weight_decay: float, device: torch.device, betas=(0.9, 0.999), use_fused: bool = True):
    if device.type == "cuda" and use_fused:
        try:
            return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)


def check_deadline_distributed(deadline_ts: float | None, world_size: int, device: torch.device) -> bool:
    stop = 1 if (deadline_ts is not None and time.time() >= deadline_ts) else 0
    if world_size > 1:
        t = torch.tensor([stop], dtype=torch.int32, device=device)
        dist.broadcast(t, src=0)
        stop = int(t.item())
    return stop != 0


def train_teacher_epoch(
    teacher_ddp: nn.Module,
    raw_teacher: nn.Module,
    dataset: Mi300xDataset,
    optimizer: torch.optim.Optimizer,
    scaler,
    scheduler,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    rank: int,
    world_size: int,
    epoch_seed: int,
    deadline_ts: float | None = None,
):
    teacher_ddp.train()
    total_loss = 0.0
    steps = 0
    t0 = time.time()
    samples_done = 0
    n_params = sum(p.numel() for p in raw_teacher.parameters())
    flops_mult = 8.0 if getattr(raw_teacher, "use_checkpoint", False) else 6.0

    batches = list(
        make_group_preserving_batches(
            dataset.n, batch_size, group_block=64, rank=rank, world_size=world_size, seed=epoch_seed
        )
    )
    if world_size > 1:
        st = torch.tensor([len(batches)], dtype=torch.int32, device=device)
        dist.all_reduce(st, op=dist.ReduceOp.MIN)
        batches = batches[: int(st.item())]

    for idx in batches:
        if check_deadline_distributed(deadline_ts, world_size, device):
            break
        batch = dataset.get_teacher_batch(idx, device=device, augment_d4=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = teacher_ddp(
                batch["board_before"],
                batch["placed_mask"],
                batch["leave_counts"],
                batch["unseen_counts"],
                batch["scalars"],
            )
            w = batch["weight"]
            l_fut = (F.smooth_l1_loss(out["future_pts"], batch["target_future"], beta=3.0, reduction="none") * w).mean()
            l_mgn = (F.smooth_l1_loss(out["margin_pts"], batch["target_margin"], beta=8.0, reduction="none") * w).mean()
            l_opp = (F.smooth_l1_loss(out["opp_next"], batch["target_opp"], beta=4.0, reduction="none") * w).mean()
            l_win = (F.binary_cross_entropy_with_logits(out["win_logit"], batch["target_win"], reduction="none") * w).mean()
            l_rnk = pairwise_ranking_loss(out["future_pts"], batch["target_future"], batch["group_id"])
            loss = l_fut + 0.15 * l_mgn + 0.10 * l_opp + 4.0 * l_win + 0.50 * l_rnk

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(teacher_ddp.parameters(), 1.5)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher_ddp.parameters(), 1.5)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        total_loss += float(loss.item())
        samples_done += int(idx.numel()) * world_size
        steps += 1
        if rank == 0 and steps % 40 == 0:
            dt = max(1e-3, time.time() - t0)
            sps = samples_done / dt
            tflops = (flops_mult * n_params * 241 * sps) / 1e12
            vram_gb = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
            log(
                f"  Teacher step {steps} | {sps:.1f} global samples/s | ~{tflops:.1f} TFLOPS ({world_size}x GPU) | "
                f"VRAM/GPU {vram_gb:.1f} GB | loss={total_loss / steps:.4f} (fut={l_fut.item():.3f}, win={l_win.item():.3f})",
                rank,
            )
    return total_loss / max(1, steps)


@torch.no_grad()
def teacher_soft_label_distributed(
    teacher: nn.Module,
    dataset: Mi300xDataset,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    rank: int,
    world_size: int,
    tta_folds: int = 4,
):
    teacher.eval()
    n = dataset.n
    soft_future = torch.zeros(n, dtype=torch.float32, device=device)
    soft_win = torch.zeros(n, dtype=torch.float32, device=device)

    chunk = (n + world_size - 1) // world_size
    r_start = rank * chunk
    r_end = min(n, r_start + chunk)
    infer_bs = max(64, batch_size)
    cur_bs = infer_bs

    start = r_start
    while start < r_end:
        end = min(r_end, start + cur_bs)
        idx = torch.arange(start, end, dtype=torch.long)
        try:
            acc_fut = torch.zeros(end - start, dtype=torch.float32, device=device)
            acc_win = torch.zeros(end - start, dtype=torch.float32, device=device)

            for fold in range(tta_folds):
                batch = dataset.get_teacher_batch(idx, device=device, augment_d4=(fold > 0))
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = teacher(
                        batch["board_before"],
                        batch["placed_mask"],
                        batch["leave_counts"],
                        batch["unseen_counts"],
                        batch["scalars"],
                    )
                acc_fut += out["future_pts"].float()
                acc_win += torch.sigmoid(out["win_logit"].float())

            soft_future[start:end] = acc_fut / tta_folds
            soft_win[start:end] = acc_win / tta_folds
            start = end
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and cur_bs > 16:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                cur_bs = max(16, cur_bs // 2)
                log(f"  [TTA] Reducing infer batch size to {cur_bs} after OOM", rank)
                continue
            raise

    if world_size > 1:
        dist.all_reduce(soft_future, op=dist.ReduceOp.SUM)
        dist.all_reduce(soft_win, op=dist.ReduceOp.SUM)

    return soft_future.cpu(), soft_win.cpu()


def make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    eta_min_ratio: float = 0.05,
    start_ratio: float = 1.0,
):
    import math

    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), max(0, total_steps - 1)))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return 0.2 + (start_ratio - 0.2) * ((step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return eta_min_ratio + (start_ratio - eta_min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _distill_student_loop(
    name: str,
    model: nn.Module,
    dataset: Mi300xDataset,
    soft_future: torch.Tensor,
    soft_win: torch.Tensor,
    epochs: int,
    batch_size: int,
    device: torch.device,
    lr: float,
    rank_weight: float,
    seed_base: int,
    is_tier2: bool,
    deadline_ts: float | None = None,
):
    model.train()
    opt = make_adamw(model.parameters(), lr=lr, weight_decay=1e-5, device=device)
    steps_per_ep = max(1, (dataset.n + batch_size - 1) // batch_size)
    est_epochs = epochs
    # If tight deadline, still calibrate cosine schedule so weights anneal cleanly
    sched = make_warmup_cosine_scheduler(
        opt, total_steps=est_epochs * steps_per_ep, warmup_steps=min(25, max(2, steps_per_ep // 2)), eta_min_ratio=0.05
    )

    for ep in range(epochs):
        if ep > 0 and deadline_ts is not None and time.time() >= deadline_ts:
            log(f"  [{name}] Reached time budget after {ep} epochs.", 0)
            break
        ep_t0 = time.time()
        ep_loss = 0.0
        steps = 0
        for idx in make_group_preserving_batches(dataset.n, batch_size, group_block=64, seed=seed_base + ep):
            batch = dataset.get_tier2_batch(idx, device=device) if is_tier2 else dataset.get_tier1_batch(idx, device=device)
            t_fut = (0.65 * soft_future[idx].to(device)) + (0.35 * batch["target_future"])
            t_win = (0.65 * soft_win[idx].to(device)) + (0.35 * batch["target_win"])
            w = batch["weight"]

            opt.zero_grad(set_to_none=True)
            if is_tier2:
                pred_spread, win_logit = model(batch["sparse_idx"], batch["bag_count"], qat=True)
            else:
                pred_spread, win_logit = model(batch["x"], qat=True)
            l_fut = (F.smooth_l1_loss(pred_spread, t_fut, beta=2.5, reduction="none") * w).mean()
            l_win = (F.binary_cross_entropy_with_logits(win_logit, t_win, reduction="none") * w).mean()
            l_rnk = pairwise_ranking_loss(pred_spread, t_fut, batch["group_id"])
            loss = l_fut + 3.0 * l_win + rank_weight * l_rnk

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                if is_tier2:
                    model.w1_emb.weight[: model.INPUT_DIM].clamp_(-1.0, 1.0)
                    model.w1_emb.weight[model.INPUT_DIM].zero_()
                    model.w2.clamp_(-127.0 / 64.0, 127.0 / 64.0)
                    model.w3.clamp_(-127.0 / 64.0, 127.0 / 64.0)
                else:
                    model.l1.weight.clamp_(-1.0, 1.0)
                    model.l2.weight.clamp_(-127.0 / 64.0, 127.0 / 64.0)
                    model.l3.weight.clamp_(-127.0 / 64.0, 127.0 / 64.0)

            ep_loss += float(loss.item())
            steps += 1

        ep_dt = max(0.05, time.time() - ep_t0)
        log(f"  {name} QAT Epoch {ep+1}/{epochs} | loss={ep_loss / max(1, steps):.4f} ({ep_dt:.1f}s)", 0)
        # On epoch 0, if time budget cannot fit all remaining epochs, smoothly recalibrate LR schedule to eta_min
        if ep == 0 and deadline_ts is not None and epochs > 1:
            rem = max(0.0, deadline_ts - time.time())
            aff_rem = max(0, min(epochs - 1, int(rem // ep_dt)))
            if aff_rem > 0 and (1 + aff_rem) < epochs:
                cur_ratio = max(0.05, opt.param_groups[0]["lr"] / max(1e-12, lr))
                sched = make_warmup_cosine_scheduler(
                    opt, total_steps=aff_rem * steps_per_ep, warmup_steps=0, eta_min_ratio=0.05, start_ratio=cur_ratio
                )


def distill_tier2_qat(
    model: Tier2QATNet,
    dataset: Mi300xDataset,
    soft_future: torch.Tensor,
    soft_win: torch.Tensor,
    epochs: int,
    batch_size: int,
    device: torch.device,
    lr: float = 1.5e-3,
    deadline_ts: float | None = None,
):
    _distill_student_loop(
        "Tier2", model, dataset, soft_future, soft_win, epochs, batch_size, device, lr, 0.60, 100, True, deadline_ts
    )


def distill_tier1_qat(
    model: Tier1QATNet,
    dataset: Mi300xDataset,
    soft_future: torch.Tensor,
    soft_win: torch.Tensor,
    epochs: int,
    batch_size: int,
    device: torch.device,
    lr: float = 2.0e-3,
    deadline_ts: float | None = None,
):
    _distill_student_loop(
        "Tier1", model, dataset, soft_future, soft_win, epochs, batch_size, device, lr, 0.50, 500, False, deadline_ts
    )


def run_benchmark(games_per_bot: int = 6) -> dict:
    cmd = ["./tools/match_benchmark", str(games_per_bot)]
    log(f"Running Elo gate benchmark: {' '.join(cmd)}", 0)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
        env=_clean_child_env(),
        preexec_fn=_reset_cpu_affinity,
    )
    out = proc.stdout
    elo, spread, win_rate = 0, 0.0, 0.0
    m_elo = re.search(r"Estimated Tessera Elo:\s*~(\d+)", out)
    if m_elo:
        elo = int(m_elo.group(1))
    m_sp = re.search(r"Net Tournament Spread:\s*([+-]?\d+\.\d+)", out)
    if m_sp:
        spread = float(m_sp.group(1))
    m_tot = re.search(r"OVERALL TESSERA TOURNAMENT TOTAL\s*\|\s*[\d-]+\s*\|\s*([\d.]+)%", out)
    if m_tot:
        win_rate = float(m_tot.group(1))
    log(f"Benchmark result: WinRate={win_rate:.1f}% | Spread={spread:+.1f} | EstElo=~{elo}", 0)
    return {"elo": elo, "spread": spread, "win_rate": win_rate, "raw": out}


def run_selfplay_sync(games: int, out_bin: str, steps: int, threads: int, max_seconds: int):
    env = _clean_child_env(threads=threads)
    log(
        f"[SELF-PLAY] Generating on-policy shard with best promoted weights: "
        f"up to {games} games, {steps} lattice steps, {threads} threads, max {max_seconds}s -> {out_bin}",
        0,
    )
    cmd = ["./tools/generate_mi300x_data", str(games), out_bin, str(steps)]
    if max_seconds > 0:
        cmd.append(str(max_seconds))
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        preexec_fn=_reset_cpu_affinity,
    )
    Path(f"{out_bin}.log").write_text(proc.stdout + ("\n" + proc.stderr if proc.stderr else ""))
    if proc.returncode != 0:
        log(f"WARNING: self-play generator exited with code {proc.returncode}; see {out_bin}.log", 0)
    else:
        tail = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if tail:
            log(f"  {tail[-1]}", 0)


def save_best_snapshot(path: str, raw_teacher: nn.Module, tier2: Tier2QATNet, tier1: Tier1QATNet):
    snapshot = {
        "teacher": {k: v.detach().cpu().clone() for k, v in raw_teacher.state_dict().items()},
        "tier2": {k: v.detach().cpu().clone() for k, v in tier2.state_dict().items()},
        "tier1": {k: v.detach().cpu().clone() for k, v in tier1.state_dict().items()},
    }
    torch.save(snapshot, path)


def restore_best_snapshot(path: str, raw_teacher: nn.Module, tier2: Tier2QATNet, tier1: Tier1QATNet, device: torch.device) -> bool:
    if not Path(path).exists():
        return False
    snapshot = torch.load(path, map_location=device, weights_only=True)
    raw_teacher.load_state_dict(snapshot["teacher"])
    tier2.load_state_dict(snapshot["tier2"])
    tier1.load_state_dict(snapshot["tier1"])
    return True


def sync_outputs(out_dir: str | None):
    if not out_dir:
        return
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    for src in ["data/nnue_tier2.bin", "data/nnue.bin", "checkpoints/orchestrator_state.json"]:
        p = Path(src)
        if p.exists():
            shutil.copy2(p, out_p / p.name)


def main():
    parser = argparse.ArgumentParser(description="Tessera Dual-T4 (2x 16GB) DDP Training Orchestrator")
    parser.add_argument("--hours", type=float, default=5.4, help="Total training wall-clock hours")
    parser.add_argument("--generations", type=int, default=4, help="Number of self-play + distill generations")
    parser.add_argument("--seed-games", type=int, default=600, help="Initial seed games if gen_00.bin missing")
    parser.add_argument("--games-per-gen", type=int, default=2000, help="On-policy self-play games per generation")
    parser.add_argument("--lattice-steps", type=int, default=14, help="Belief lattice steps per self-play turn")
    parser.add_argument("--d-model", type=int, default=1024, help="Teacher Transformer d_model (~235M params)")
    parser.add_argument("--n-layers", type=int, default=16, help="Teacher Transformer layers")
    parser.add_argument("--n-heads", type=int, default=16, help="Teacher Transformer attention heads")
    parser.add_argument("--ffn-dim", type=int, default=2816, help="Teacher SwiGLU FFN hidden dim")
    parser.add_argument("--replay-window", type=int, default=4, help="Keep last K generation files in replay buffer")
    parser.add_argument("--max-replay-records", type=int, default=70000, help="Cap replay records via recency-weighted group sampling (0=unlimited)")
    parser.add_argument("--selfplay-frac", type=float, default=0.16, help="Fraction of gen budget for post-promotion on-policy self-play")
    parser.add_argument("--tta-folds", type=int, default=2, help="D4 TTA folds for Teacher soft-labeling")
    parser.add_argument("--student-epochs", type=int, default=35, help="Distillation/QAT epochs for Tier2 and Tier1 students")
    parser.add_argument("--no-checkpoint", action="store_true", help="Disable activation checkpointing when VRAM suffices (~33%% speedup)")
    parser.add_argument("--bench-games", type=int, default=10, help="Games per bot for consistent Elo gate")
    parser.add_argument("--out-dir", type=str, default="", help="Optional output directory to sync weights (e.g. /kaggle/working)")
    parser.add_argument("--smoke-test", action="store_true", help="Fast verification run")
    args = parser.parse_args()

    rank, local_rank, world_size, device = init_distributed()
    _reset_cpu_affinity()

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("data/replay", exist_ok=True)

    if args.smoke_test:
        args.hours = 0.05
        args.generations = 1
        args.seed_games = 4
        args.games_per_gen = 4
        args.lattice_steps = 10
        args.d_model = 192
        args.n_layers = 2
        args.n_heads = 4
        args.ffn_dim = 384
        args.bench_games = 2
        args.tta_folds = 1
        args.student_epochs = 1
        args.max_replay_records = 512

    use_amp = device.type == "cuda"
    # T4 (sm_75) uses float16 + GradScaler; Ampere+ can use bfloat16 without scaler
    use_bf16 = use_amp and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler_cls = getattr(torch.amp, "GradScaler", None)
    scaler_enabled = use_amp and amp_dtype == torch.float16
    if scaler_cls is not None:
        scaler = scaler_cls("cuda", enabled=scaler_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    log(f"DDP world_size={world_size} | Device={device} | amp_dtype={amp_dtype} | GradScaler={scaler.is_enabled()}", rank)

    use_ckpt = not args.no_checkpoint
    raw_teacher = TesseraTitan(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_dim=args.ffn_dim,
        use_checkpoint=use_ckpt,
    ).to(device)
    n_params = sum(p.numel() for p in raw_teacher.parameters())
    log(f"TesseraTitan Teacher parameters: {n_params / 1e6:.2f}M (checkpoint={use_ckpt})", rank)

    t_batch_size = probe_teacher_batch_size(raw_teacher, device, amp_dtype, rank)
    if (not use_ckpt) and device.type == "cuda" and t_batch_size < 96:
        log(f"Per-GPU bs={t_batch_size} < 96 without checkpointing; enabling activation checkpointing for safe headroom.", rank)
        raw_teacher.use_checkpoint = True
        t_batch_size = probe_teacher_batch_size(raw_teacher, device, amp_dtype, rank)
    if world_size > 1:
        b_t = torch.tensor([t_batch_size], dtype=torch.int32, device=device)
        dist.all_reduce(b_t, op=dist.ReduceOp.MIN)
        t_batch_size = int(b_t.item())

    teacher_ddp = DDP(raw_teacher, device_ids=[local_rank], output_device=local_rank) if (world_size > 1 and device.type == "cuda") else raw_teacher
    tier2 = Tier2QATNet().to(device) if rank == 0 else None
    tier1 = Tier1QATNet().to(device) if rank == 0 else None
    student_batch_size = 4096 if device.type == "cuda" else 64

    cpu_total = os.cpu_count() or 4
    best_snapshot_path = "checkpoints/best_models.pt"
    base_students_path = "checkpoints/base_students.pt"
    warm_started = False

    if rank == 0 and not args.smoke_test:
        loaded_t2 = Path("data/nnue_tier2.bin").exists() and tier2.load_nnq2("data/nnue_tier2.bin")
        loaded_t1 = Path("data/nnue.bin").exists() and tier1.load_nnue_v4("data/nnue.bin")
        warm_started = bool(loaded_t2 and loaded_t1)
        if warm_started:
            torch.save(
                {
                    "tier2": {k: v.detach().cpu().clone() for k, v in tier2.state_dict().items()},
                    "tier1": {k: v.detach().cpu().clone() for k, v in tier1.state_dict().items()},
                },
                base_students_path,
            )
            log("Warm-started Tier2 & Tier1 QAT students from pretrained data/nnue_tier2.bin + data/nnue.bin", 0)

    t_start = time.time()
    global_deadline = t_start + args.hours * 3600.0

    best_score = -1e9
    if rank == 0 and not args.smoke_test and Path("tools/match_benchmark").exists():
        base_res = run_benchmark(args.bench_games)
        best_score = base_res["elo"] + base_res["spread"] * 2.0

    gen0_bin = "data/replay/gen_00.bin"
    if rank == 0 and not Path(gen0_bin).exists():
        log(f"[BOOTSTRAP] Generating {args.seed_games} seed games across {cpu_total} threads -> {gen0_bin}", rank)
        subprocess.run(
            ["./tools/generate_mi300x_data", str(args.seed_games), gen0_bin, str(args.lattice_steps)],
            check=True,
            env=_clean_child_env(threads=cpu_total),
            preexec_fn=_reset_cpu_affinity,
        )
    if world_size > 1:
        dist.barrier()

    teacher_sec_per_record: float | None = None
    history: list[dict] = []

    for gen in range(args.generations):
        if check_deadline_distributed(global_deadline, world_size, device):
            log("Global wall-clock budget reached. Exiting cleanly.", rank)
            break

        rem_gens = args.generations - gen
        rem_sec = max(60.0, global_deadline - time.time())
        gen_budget_sec = rem_sec / rem_gens
        gen_deadline = time.time() + gen_budget_sec
        if world_size > 1:
            gd_t = torch.tensor([gen_deadline], dtype=torch.float64, device=device)
            dist.broadcast(gd_t, src=0)
            gen_deadline = float(gd_t.item())

        has_more_selfplay = (not args.smoke_test) and ((gen + 1) < args.generations)
        teacher_share = 0.56 if has_more_selfplay else 0.70

        log(f"=== GENERATION {gen+1}/{args.generations} (Budget: {gen_budget_sec / 3600:.2f}h) ===", rank)
        replay_files = sorted(str(p) for p in Path("data/replay").glob("gen_*.bin"))[-args.replay_window :]
        cap = args.max_replay_records if args.max_replay_records > 0 else None
        log(f"[1/4] Loading replay window ({len(replay_files)} shards, cap={cap}): {replay_files}", rank)
        # Keep dataset on CPU RAM so 16GB T4 VRAM is dedicated to Teacher activations + AdamW
        dataset = Mi300xDataset(replay_files, preload_device=None, max_total_records=cap)
        if args.smoke_test:
            dataset.n = min(dataset.n, 512)
        log(f"Loaded {dataset.n:,} training records.", rank)

        teacher_budget_sec = max(20.0, (gen_deadline - time.time()) * teacher_share)
        teacher_budget_end = min(gen_deadline, time.time() + teacher_budget_sec)
        lr_t = 2.2e-4 * (0.85 ** gen)
        t_opt = make_adamw(
            teacher_ddp.parameters(),
            lr=lr_t,
            betas=(0.9, 0.95),
            weight_decay=0.05,
            device=device,
            use_fused=(not scaler.is_enabled()),
        )
        steps_per_ep = max(1, (dataset.n + (t_batch_size * world_size) - 1) // (t_batch_size * world_size))
        if args.smoke_test:
            target_teacher_epochs = 1
        elif teacher_sec_per_record is not None:
            est_ep_sec = max(5.0, teacher_sec_per_record * dataset.n)
            target_teacher_epochs = max(2, min(16, int(round(teacher_budget_sec / est_ep_sec))))
        else:
            # First generation: run Epoch 1 cleanly with warmup, then calibrate remaining epochs from actual timing
            target_teacher_epochs = 6

        if world_size > 1:
            te_t = torch.tensor([target_teacher_epochs], dtype=torch.int32, device=device)
            dist.broadcast(te_t, src=0)
            target_teacher_epochs = int(te_t.item())

        warmup_steps = min(80, max(1, steps_per_ep // 3)) if (gen == 0 and not args.smoke_test) else min(40, max(1, steps_per_ep // 4))
        t_sched = make_warmup_cosine_scheduler(
            t_opt,
            total_steps=target_teacher_epochs * steps_per_ep,
            warmup_steps=warmup_steps,
            eta_min_ratio=0.05,
        )

        log(
            f"[2/4] Training TesseraTitan Teacher ({n_params/1e6:.0f}M params, bs/GPU={t_batch_size}, "
            f"GPUs={world_size}, target_epochs={target_teacher_epochs}, lr={lr_t:.2e})...",
            rank,
        )
        ep = 0
        while ep < target_teacher_epochs:
            if ep >= 2 and check_deadline_distributed(teacher_budget_end, world_size, device):
                log(f"  Teacher budget reached cleanly after {ep} epochs.", rank)
                break
            ep_t0 = time.time()
            # Inside last planned epoch, avoid mid-epoch truncation unless global deadline is imminent
            ep_deadline = global_deadline - 120.0 if (not args.smoke_test and ep < 2) else teacher_budget_end
            loss_t = train_teacher_epoch(
                teacher_ddp,
                raw_teacher,
                dataset,
                t_opt,
                scaler,
                t_sched,
                t_batch_size,
                device,
                use_amp,
                amp_dtype,
                rank,
                world_size,
                epoch_seed=gen * 1000 + ep,
                deadline_ts=ep_deadline,
            )
            ep_dt = max(0.05, time.time() - ep_t0)
            ep += 1
            log(f"  Teacher Gen {gen+1} Epoch {ep}/{target_teacher_epochs} complete | avg_loss={loss_t:.4f} ({ep_dt:.1f}s)", rank)

            if ep == 1 and not args.smoke_test:
                old_target_ep = target_teacher_epochs
                teacher_sec_per_record = ep_dt / max(1, dataset.n)
                rem_t_sec = max(0.0, teacher_budget_end - time.time())
                rem_ep = max(1 if rem_t_sec >= 0.40 * ep_dt else 0, min(14, int(round(rem_t_sec / ep_dt))))
                target_teacher_epochs = 1 + rem_ep
                if world_size > 1:
                    nt_t = torch.tensor([target_teacher_epochs], dtype=torch.int32, device=device)
                    dist.broadcast(nt_t, src=0)
                    target_teacher_epochs = int(nt_t.item())
                rem_ep_synced = max(0, target_teacher_epochs - 1)
                if target_teacher_epochs != old_target_ep and rem_ep_synced > 0:
                    cur_ratio = max(0.05, t_opt.param_groups[0]["lr"] / max(1e-12, lr_t))
                    t_sched = make_warmup_cosine_scheduler(
                        t_opt,
                        total_steps=rem_ep_synced * steps_per_ep,
                        warmup_steps=0,
                        eta_min_ratio=0.05,
                        start_ratio=cur_ratio,
                    )
                log(f"  Calibrated Teacher schedule: {ep_dt:.1f}s/epoch -> {target_teacher_epochs} total epochs", rank)

        t_opt.zero_grad(set_to_none=True)
        del t_opt, t_sched
        if device.type == "cuda":
            torch.cuda.empty_cache()

        tta_folds = 1 if args.smoke_test else max(1, args.tta_folds)
        log(f"[3/4] Running {tta_folds}-fold D4 TTA soft-labeling across {world_size} GPUs...", rank)
        soft_future, soft_win = teacher_soft_label_distributed(
            raw_teacher, dataset, t_batch_size, device, use_amp, amp_dtype, rank, world_size, tta_folds=tta_folds
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

        did_rollback = 0
        if rank == 0:
            distill_rem = max(180.0, (gen_deadline - time.time()) * (0.68 if has_more_selfplay else 0.85))
            t2_epochs = 1 if args.smoke_test else max(1, args.student_epochs)
            t1_epochs = 1 if args.smoke_test else max(1, args.student_epochs)
            base_t2_lr = 5.0e-4 if warm_started else 1.5e-3
            base_t1_lr = 7.0e-4 if warm_started else 2.0e-3
            t2_lr = base_t2_lr * (0.75 ** gen)
            t1_lr = base_t1_lr * (0.75 ** gen)
            log(f"[4/4] Distilling & QAT into Tier2 ({t2_epochs} ep, lr={t2_lr:.2e}) and Tier1 ({t1_epochs} ep, lr={t1_lr:.2e})...", 0)
            t2_end = min(global_deadline - 180.0, time.time() + max(120.0, distill_rem * 0.65))
            distill_tier2_qat(tier2, dataset, soft_future, soft_win, t2_epochs, student_batch_size, device, lr=t2_lr, deadline_ts=t2_end)
            t1_end = min(global_deadline - 120.0, time.time() + max(60.0, distill_rem * 0.35))
            distill_tier1_qat(tier1, dataset, soft_future, soft_win, t1_epochs, student_batch_size, device, lr=t1_lr, deadline_ts=t1_end)

            cand_t2 = f"checkpoints/gen_{gen:02d}_tier2.bin"
            cand_t1 = f"checkpoints/gen_{gen:02d}_nnue.bin"
            tier2.export_nnq2(cand_t2)
            tier1.export_nnue_v4(cand_t1)

            if args.smoke_test:
                log(f"Smoke test PASSED! Exported {cand_t2} and {cand_t1}", 0)
            else:
                if Path("data/nnue.bin").exists():
                    shutil.copy2("data/nnue.bin", "checkpoints/prev_nnue.bin")
                if Path("data/nnue_tier2.bin").exists():
                    shutil.copy2("data/nnue_tier2.bin", "checkpoints/prev_tier2.bin")
                shutil.copy2(cand_t2, "data/nnue_tier2.bin")
                shutil.copy2(cand_t1, "data/nnue.bin")

                res = run_benchmark(args.bench_games)
                score = res["elo"] + res["spread"] * 2.0
                no_prior = (not Path(best_snapshot_path).exists()) and (not Path("checkpoints/prev_tier2.bin").exists())
                promoted = (score >= best_score) or no_prior
                if promoted:
                    best_score = score
                    save_best_snapshot(best_snapshot_path, raw_teacher, tier2, tier1)
                    log(f"PROMOTED Generation {gen+1} weights! New best_score={best_score:.2f} (Elo ~{res['elo']})", 0)
                else:
                    log(f"Candidate score {score:.2f} < best {best_score:.2f}; restoring previous best disk + model weights.", 0)
                    if Path("checkpoints/prev_nnue.bin").exists():
                        shutil.copy2("checkpoints/prev_nnue.bin", "data/nnue.bin")
                    if Path("checkpoints/prev_tier2.bin").exists():
                        shutil.copy2("checkpoints/prev_tier2.bin", "data/nnue_tier2.bin")
                    if restore_best_snapshot(best_snapshot_path, raw_teacher, tier2, tier1, device):
                        did_rollback = 1
                    elif warm_started and Path(base_students_path).exists():
                        b_snap = torch.load(base_students_path, map_location=device, weights_only=True)
                        tier2.load_state_dict(b_snap["tier2"])
                        tier1.load_state_dict(b_snap["tier1"])

                history.append({"gen": gen + 1, "records": dataset.n, "teacher_epochs": ep, "score": score, "res": res, "promoted": promoted})
                Path("checkpoints/orchestrator_state.json").write_text(
                    json.dumps({"next_gen": gen + 1, "best_score": best_score, "last_res": res, "history": history}, indent=2)
                )
                sync_outputs(args.out_dir)

        del dataset, soft_future, soft_win
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if world_size > 1:
            rb_t = torch.tensor([did_rollback], dtype=torch.int32, device=device)
            dist.broadcast(rb_t, src=0)
            if int(rb_t.item()) != 0:
                for p in raw_teacher.parameters():
                    dist.broadcast(p.data, src=0)
                for b in raw_teacher.buffers():
                    dist.broadcast(b.data, src=0)
            dist.barrier()

        # Generate next generation's shard synchronously between gens using the newly promoted best weights
        # so there is zero weight staleness and zero CPU starvation during GPU DDP training.
        if rank == 0 and has_more_selfplay:
            rem_sp_budget = min(900, int((global_deadline - time.time() - 300.0) * 0.5))
            sp_target_sec = max(120, min(900, int(gen_budget_sec * args.selfplay_frac)))
            sp_sec = min(sp_target_sec, rem_sp_budget)
            if sp_sec >= 120:
                next_bin = f"data/replay/gen_{gen+1:02d}.bin"
                run_selfplay_sync(args.games_per_gen, next_bin, args.lattice_steps, cpu_total, sp_sec)
            else:
                log("Skipping extra self-play shard due to tight remaining global budget.", 0)
        if world_size > 1:
            dist.barrier()

    sync_outputs(args.out_dir)
    cleanup_distributed(world_size)
    log("Dual-T4 Kaggle training orchestrator finished!", rank)


if __name__ == "__main__":
    main()
