#!/usr/bin/env python3
"""
Tessera 50-Hour AMD MI300X Training, Knowledge Distillation & QAT Orchestrator.

Maximizes MI300X (192 GB HBM3, gfx942 BF16) compute across the full 50 hours:
  - Pipelines CPU 2-ply Belief Lattice self-play generation asynchronously in the
    background while the MI300X GPU continuously trains/distills with zero idle gap.
  - Scales TesseraTitan Teacher to ~800M parameters (BF16 + SDPA + D4 8-fold symmetry).
  - Runs 4-fold D4 TTA Teacher soft-labeling + Listwise/Pairwise Ranking Distillation
    with Exact C-Parity QAT into Tier2QATNet (18.9 MB INT8) and Tier1QATNet (1.2 MB).
  - Enforces automated C tournament Elo gating before promoting weights.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import Mi300xDataset
from models import TesseraTitan, Tier1QATNet, Tier2QATNet


def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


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


def make_group_preserving_batches(n: int, batch_size: int, group_block: int = 64, device=None):
    n_blocks = (n + group_block - 1) // group_block
    block_order = torch.randperm(n_blocks)
    indices = []
    for b in block_order.tolist():
        start = b * group_block
        end = min(n, start + group_block)
        indices.append(torch.arange(start, end, dtype=torch.long))
    perm = torch.cat(indices, dim=0)
    if device is not None:
        perm = perm.to(device)
    for start in range(0, n, batch_size):
        yield perm[start : start + batch_size]


def probe_teacher_batch_size(teacher: nn.Module, device: torch.device, dtype: torch.dtype) -> int:
    if device.type != "cuda":
        return 32
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    log(f"GPU VRAM detected: {total_bytes / (1024**3):.1f} GB total, {free_bytes / (1024**3):.1f} GB free")
    teacher.train()
    for bs in (1280, 1024, 768, 512, 384, 256):
        try:
            bb = torch.zeros((bs, 225), dtype=torch.long, device=device)
            pm = torch.full((bs, 225), 53, dtype=torch.long, device=device)
            lc = torch.zeros((bs, 27), dtype=torch.float32, device=device)
            uc = torch.zeros((bs, 27), dtype=torch.float32, device=device)
            sc = torch.zeros((bs, 12), dtype=torch.float32, device=device)
            with torch.amp.autocast("cuda", dtype=dtype):
                out = teacher(bb, pm, lc, uc, sc)
                loss = out["future_pts"].sum()
            loss.backward()
            teacher.zero_grad(set_to_none=True)
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.empty_cache()
            if peak_gb < (free_bytes / (1024**3)) * 0.78:
                log(f"Auto-tuned Teacher batch size: {bs} (peak VRAM {peak_gb:.1f} GB in {dtype})")
                return bs
        except RuntimeError as e:
            teacher.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if "out of memory" in str(e).lower():
                continue
            raise
    return 128


def train_teacher_epoch(
    teacher: nn.Module,
    dataset: Mi300xDataset,
    optimizer: torch.optim.Optimizer,
    scheduler,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    deadline_ts: float | None = None,
):
    teacher.train()
    total_loss = 0.0
    steps = 0
    t0 = time.time()
    samples_done = 0
    n_params = sum(p.numel() for p in teacher.parameters())
    flops_mult = 8.0 if getattr(teacher, "use_checkpoint", False) else 6.0

    for idx in make_group_preserving_batches(dataset.n, batch_size, group_block=64):
        if deadline_ts is not None and time.time() >= deadline_ts:
            break
        batch = dataset.get_teacher_batch(idx, device=device, augment_d4=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = teacher(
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

        loss.backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.5)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += float(loss.item())
        samples_done += int(idx.numel())
        steps += 1
        if steps % 20 == 0:
            dt = max(1e-3, time.time() - t0)
            sps = samples_done / dt
            tflops = (flops_mult * n_params * 241 * sps) / 1e12
            vram_gb = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
            log(
                f"  Teacher step {steps} | {sps:.1f} samples/s | ~{tflops:.1f} TFLOPS | VRAM {vram_gb:.1f} GB | "
                f"loss={total_loss / steps:.4f} (fut={l_fut.item():.3f}, rnk={l_rnk.item():.3f}, win={l_win.item():.3f})"
            )
    return total_loss / max(1, steps)


@torch.no_grad()
def teacher_soft_label(
    teacher: nn.Module,
    dataset: Mi300xDataset,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    tta_folds: int = 4,
):
    teacher.eval()
    n = dataset.n
    soft_future = torch.empty(n, dtype=torch.float32)
    soft_win = torch.empty(n, dtype=torch.float32)

    infer_bs = min(4096, max(1024, batch_size * 3))
    for start in range(0, n, infer_bs):
        end = min(n, start + infer_bs)
        idx = torch.arange(start, end, dtype=torch.long)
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

        soft_future[start:end] = (acc_fut / tta_folds).cpu()
        soft_win[start:end] = (acc_win / tta_folds).cpu()

    return soft_future, soft_win


def make_adamw(params, lr: float, weight_decay: float, device: torch.device, betas=(0.9, 0.999)):
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)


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
    model.train()
    opt = make_adamw(model.parameters(), lr=lr, weight_decay=1e-5, device=device)
    total_steps = max(1, epochs * ((dataset.n + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    sf = soft_future.to(dataset.target_future.device)
    sw = soft_win.to(dataset.target_win.device)

    for ep in range(epochs):
        if deadline_ts is not None and time.time() >= deadline_ts:
            break
        ep_loss = 0.0
        steps = 0
        for idx in make_group_preserving_batches(dataset.n, batch_size, group_block=64):
            if deadline_ts is not None and time.time() >= deadline_ts:
                break
            batch = dataset.get_tier2_batch(idx, device=device)
            t_fut = (0.65 * sf[idx].to(device)) + (0.35 * batch["target_future"])
            t_win = (0.65 * sw[idx].to(device)) + (0.35 * batch["target_win"])
            w = batch["weight"]

            opt.zero_grad(set_to_none=True)
            pred_spread, win_logit = model(batch["sparse_idx"], batch["bag_count"], qat=True)
            l_fut = (F.smooth_l1_loss(pred_spread, t_fut, beta=2.5, reduction="none") * w).mean()
            l_win = (F.binary_cross_entropy_with_logits(win_logit, t_win, reduction="none") * w).mean()
            l_rnk = pairwise_ranking_loss(pred_spread, t_fut, batch["group_id"])
            loss = l_fut + 3.0 * l_win + 0.60 * l_rnk

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                model.w1_emb.weight[: model.INPUT_DIM].clamp_(-1.0, 1.0)
                model.w1_emb.weight[model.INPUT_DIM].zero_()
                model.w2.clamp_(-127.0 / 64.0, 127.0 / 64.0)
                model.w3.clamp_(-127.0 / 64.0, 127.0 / 64.0)

            ep_loss += float(loss.item())
            steps += 1
        log(f"  Tier2 QAT Epoch {ep+1}/{epochs} | loss={ep_loss / max(1, steps):.4f}")


def distill_tier1_qat(
    model: Tier1QATNet,
    dataset: Mi300xDataset,
    soft_future: torch.Tensor,
    soft_win: torch.Tensor,
    epochs: int,
    batch_size: int,
    device: torch.device,
    lr: float = 2e-3,
    deadline_ts: float | None = None,
):
    model.train()
    opt = make_adamw(model.parameters(), lr=lr, weight_decay=1e-5, device=device)
    total_steps = max(1, epochs * ((dataset.n + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    sf = soft_future.to(dataset.target_future.device)
    sw = soft_win.to(dataset.target_win.device)

    for ep in range(epochs):
        if deadline_ts is not None and time.time() >= deadline_ts:
            break
        ep_loss = 0.0
        steps = 0
        for idx in make_group_preserving_batches(dataset.n, batch_size, group_block=64):
            if deadline_ts is not None and time.time() >= deadline_ts:
                break
            batch = dataset.get_tier1_batch(idx, device=device)
            t_fut = (0.65 * sf[idx].to(device)) + (0.35 * batch["target_future"])
            t_win = (0.65 * sw[idx].to(device)) + (0.35 * batch["target_win"])
            w = batch["weight"]

            opt.zero_grad(set_to_none=True)
            pred_spread, win_logit = model(batch["x"], qat=True)
            l_fut = (F.smooth_l1_loss(pred_spread, t_fut, beta=2.5, reduction="none") * w).mean()
            l_win = (F.binary_cross_entropy_with_logits(win_logit, t_win, reduction="none") * w).mean()
            l_rnk = pairwise_ranking_loss(pred_spread, t_fut, batch["group_id"])
            loss = l_fut + 3.0 * l_win + 0.50 * l_rnk

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                model.l1.weight.clamp_(-1.0, 1.0)
                model.l2.weight.clamp_(-1.0, 1.0)
                model.l3.weight.clamp_(-1.0, 1.0)

            ep_loss += float(loss.item())
            steps += 1
        log(f"  Tier1 QAT Epoch {ep+1}/{epochs} | loss={ep_loss / max(1, steps):.4f}")


def _reset_cpu_affinity():
    if hasattr(os, "sched_setaffinity"):
        try:
            n_cpu = os.cpu_count() or 1
            os.sched_setaffinity(0, set(range(n_cpu)))
        except Exception:
            pass


def _clean_child_env(threads: int | None = None) -> dict:
    env = os.environ.copy()
    env.pop("OMP_PROC_BIND", None)
    env.pop("OMP_PLACES", None)
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
    return env


def run_benchmark(games_per_bot: int = 10) -> dict:
    cmd = ["./tools/match_benchmark", str(games_per_bot)]
    log(f"Running Elo gate benchmark: {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
        env=_clean_child_env(),
        preexec_fn=_reset_cpu_affinity,
    )
    out = proc.stdout
    elo = 0
    spread = 0.0
    win_rate = 0.0
    m_elo = re.search(r"Estimated Tessera Elo:\s*~(\d+)", out)
    if m_elo:
        elo = int(m_elo.group(1))
    m_sp = re.search(r"Net Tournament Spread:\s*([+-]?\d+\.\d+)", out)
    if m_sp:
        spread = float(m_sp.group(1))
    m_tot = re.search(r"OVERALL TESSERA TOURNAMENT TOTAL\s*\|\s*[\d-]+\s*\|\s*([\d.]+)%", out)
    if m_tot:
        win_rate = float(m_tot.group(1))
    log(f"Benchmark result: WinRate={win_rate:.1f}% | Spread={spread:+.1f} | EstElo=~{elo}")
    return {"elo": elo, "spread": spread, "win_rate": win_rate, "raw": out}


def _reset_bg_affinity_and_nice():
    _reset_cpu_affinity()
    try:
        os.nice(5)
    except Exception:
        pass


def spawn_selfplay_async(games: int, out_bin: str, steps: int, threads: int, max_seconds: int = 0) -> subprocess.Popen:
    env = _clean_child_env(threads=threads)
    log(
        f"[ASYNC SELF-PLAY] Spawning background C generator: up to {games} games, "
        f"{steps} lattice steps, {threads} threads, max {max_seconds}s -> {out_bin}"
    )
    log_f = open(f"{out_bin}.log", "w")
    cmd = ["./tools/generate_mi300x_data", str(games), out_bin, str(steps)]
    if max_seconds > 0:
        cmd.append(str(max_seconds))
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        preexec_fn=_reset_bg_affinity_and_nice,
    )
    proc._log_file = log_f
    return proc


def main():
    parser = argparse.ArgumentParser(description="Tessera 50h MI300X Training Orchestrator")
    parser.add_argument("--hours", type=float, default=50.0, help="Total training wall-clock hours")
    parser.add_argument("--generations", type=int, default=6, help="Number of self-play + distill generations")
    parser.add_argument("--seed-games", type=int, default=3000, help="Initial synchronous seed games before GPU starts")
    parser.add_argument("--games-per-gen", type=int, default=80000, help="Async background self-play games per generation")
    parser.add_argument("--lattice-steps", type=int, default=18, help="Belief lattice steps per self-play turn")
    parser.add_argument("--d-model", type=int, default=2048, help="Teacher Transformer d_model (~1.74B params)")
    parser.add_argument("--n-layers", type=int, default=32, help="Teacher Transformer layers")
    parser.add_argument("--n-heads", type=int, default=32, help="Teacher Transformer attention heads")
    parser.add_argument("--ffn-dim", type=int, default=5632, help="Teacher SwiGLU FFN hidden dim")
    parser.add_argument("--replay-window", type=int, default=3, help="Keep last K generation files in replay buffer")
    parser.add_argument("--bench-games", type=int, default=10, help="Games per bot for Elo gate")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--smoke-test", action="store_true", help="Fast local/GPU end-to-end verification")
    args = parser.parse_args()

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("data/replay", exist_ok=True)

    if args.smoke_test:
        args.hours = 0.05
        args.generations = 1
        args.seed_games = 6
        args.games_per_gen = 6
        args.lattice_steps = 10
        args.d_model = 256
        args.n_layers = 4
        args.n_heads = 4
        args.ffn_dim = 512
        args.bench_games = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        log(f"ROCm/CUDA Device: {torch.cuda.get_device_name(device)} | dtype={amp_dtype}")
    else:
        log("WARNING: Running on CPU (no ROCm/CUDA GPU detected).")

    teacher = TesseraTitan(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_dim=args.ffn_dim,
    ).to(device)
    tier2 = Tier2QATNet().to(device)
    tier1 = Tier1QATNet().to(device)

    n_params = sum(p.numel() for p in teacher.parameters())
    log(f"TesseraTitan Teacher parameters: {n_params / 1e6:.2f}M")
    log(f"Tier2QATNet parameters: {sum(p.numel() for p in tier2.parameters()) / 1e6:.2f}M")
    log(f"Tier1QATNet parameters: {sum(p.numel() for p in tier1.parameters()) / 1e6:.2f}M")

    start_gen = 0
    best_score = -1e9
    state_file = Path("checkpoints/orchestrator_state.json")
    if args.resume and state_file.exists():
        st = json.loads(state_file.read_text())
        start_gen = int(st.get("next_gen", 0))
        best_score = float(st.get("best_score", -1e9))
        ckpt_path = Path("checkpoints/latest.pt")
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            teacher.load_state_dict(ckpt["teacher"])
            tier2.load_state_dict(ckpt["tier2"])
            tier1.load_state_dict(ckpt["tier1"])
            log(f"Resumed from generation {start_gen}, best_score={best_score:.2f}")

    _reset_cpu_affinity()
    t_batch_size = probe_teacher_batch_size(teacher, device, amp_dtype)
    student_batch_size = 16384 if device.type == "cuda" else 64
    cpu_total = os.cpu_count() or 8
    gen_threads = max(2, cpu_total - 1)

    t_start = time.time()
    global_deadline = t_start + args.hours * 3600.0

    if not args.smoke_test and start_gen == 0 and Path("tools/match_benchmark").exists():
        base_res = run_benchmark(args.bench_games)
        best_score = base_res["elo"] + base_res["spread"] * 2.0

    # Generate initial seed shard synchronously if none exist yet
    gen0_bin = f"data/replay/gen_{start_gen:02d}.bin"
    if not Path(gen0_bin).exists():
        log(f"[BOOTSTRAP] Generating {args.seed_games} seed self-play games across {cpu_total} threads -> {gen0_bin}")
        subprocess.run(
            ["./tools/generate_mi300x_data", str(args.seed_games), gen0_bin, str(args.lattice_steps)],
            check=True,
            env=_clean_child_env(threads=cpu_total),
            preexec_fn=_reset_cpu_affinity,
        )

    bg_proc = None
    active_bg_bin = None
    for gen in range(start_gen, args.generations):
        now = time.time()
        if now >= global_deadline:
            log("Global 50-hour wall-clock budget reached. Exiting cleanly.")
            break

        # Wait if previous generation's background generator is still finishing its shard
        if bg_proc is not None:
            log(f"Waiting for async self-play shard {active_bg_bin} to finalize...")
            rc = bg_proc.wait()
            bg_proc._log_file.close()
            if rc != 0:
                raise RuntimeError(f"Async self-play generator failed with exit code {rc}")
            bg_proc = None
            active_bg_bin = None

        rem_gens = args.generations - gen
        rem_sec = max(60.0, global_deadline - time.time())
        gen_budget_sec = rem_sec / rem_gens
        gen_deadline = time.time() + gen_budget_sec

        # Immediately launch NEXT missing generation's CPU self-play while GPU trains this generation!
        if not args.smoke_test and (gen + 1) < args.generations and time.time() < global_deadline - 1800:
            selfplay_max_sec = int(max(300.0, gen_budget_sec * 0.85))
            for g_next in range(gen + 1, args.generations):
                cand_bin = f"data/replay/gen_{g_next:02d}.bin"
                if Path(cand_bin).exists() and Path(cand_bin).stat().st_size > 1024 * 1024:
                    continue
                active_bg_bin = cand_bin
                bg_proc = spawn_selfplay_async(
                    args.games_per_gen,
                    cand_bin,
                    args.lattice_steps,
                    gen_threads,
                    max_seconds=selfplay_max_sec,
                )
                break

        log(f"=== GENERATION {gen+1}/{args.generations} (GPU budget: {gen_budget_sec / 3600:.2f}h) ===")

        replay_files = sorted(
            str(p) for p in Path("data/replay").glob("gen_*.bin") if str(p) != active_bg_bin
        )[-args.replay_window :]
        log(f"[1/4] Loading replay window ({len(replay_files)} shards): {replay_files}")
        dataset = Mi300xDataset(replay_files, preload_device=device if not args.smoke_test else None)
        log(f"Loaded {dataset.n:,} training records.")

        # Train TesseraTitan Teacher (~72% of generation time budget)
        teacher_budget_end = min(gen_deadline, time.time() + (gen_deadline - time.time()) * 0.72)
        lr_t = 2.5e-4 * (0.88 ** gen)
        t_opt = make_adamw(teacher.parameters(), lr=lr_t, betas=(0.9, 0.95), weight_decay=0.05, device=device)
        est_epochs = 2 if args.smoke_test else 60
        steps_per_ep = max(1, (dataset.n + t_batch_size - 1) // t_batch_size)
        t_sched = torch.optim.lr_scheduler.CosineAnnealingLR(t_opt, T_max=est_epochs * steps_per_ep, eta_min=lr_t * 0.05)

        log(f"[2/4] Training TesseraTitan Teacher ({n_params/1e6:.0f}M params, bs={t_batch_size}, lr={lr_t:.2e})...")
        ep = 0
        while time.time() < teacher_budget_end and ep < (1 if args.smoke_test else 200):
            loss_t = train_teacher_epoch(
                teacher, dataset, t_opt, t_sched, t_batch_size, device, use_amp, amp_dtype, deadline_ts=teacher_budget_end
            )
            ep += 1
            log(f"  Teacher Gen {gen+1} Epoch {ep} complete | avg_loss={loss_t:.4f}")

        tta_folds = 1 if args.smoke_test else 4
        log(f"[3/4] Running {tta_folds}-fold D4 TTA Teacher soft-labeling...")
        soft_future, soft_win = teacher_soft_label(
            teacher, dataset, t_batch_size, device, use_amp, amp_dtype, tta_folds=tta_folds
        )

        distill_end = min(gen_deadline, time.time() + (gen_deadline - time.time()) * 0.88)
        t2_epochs = 1 if args.smoke_test else 24
        t1_epochs = 1 if args.smoke_test else 24
        log(f"[4/4] Distilling & QAT into Tier2 ({t2_epochs} ep) and Tier1 ({t1_epochs} ep)...")
        distill_tier2_qat(tier2, dataset, soft_future, soft_win, t2_epochs, student_batch_size, device, deadline_ts=distill_end)
        distill_tier1_qat(tier1, dataset, soft_future, soft_win, t1_epochs, student_batch_size, device, deadline_ts=distill_end)

        cand_t2 = f"checkpoints/gen_{gen:02d}_tier2.bin"
        cand_t1 = f"checkpoints/gen_{gen:02d}_nnue.bin"
        tier2.export_nnq2(cand_t2)
        tier1.export_nnue_v4(cand_t1)

        if args.smoke_test:
            log(f"Smoke test PASSED! Exported {cand_t2} ({os.path.getsize(cand_t2)} B) and {cand_t1} ({os.path.getsize(cand_t1)} B)")
            break

        if Path("data/nnue.bin").exists():
            shutil.copy2("data/nnue.bin", "checkpoints/prev_nnue.bin")
        if Path("data/nnue_tier2.bin").exists():
            shutil.copy2("data/nnue_tier2.bin", "checkpoints/prev_tier2.bin")
        shutil.copy2(cand_t2, "data/nnue_tier2.bin")
        shutil.copy2(cand_t1, "data/nnue.bin")

        res = run_benchmark(args.bench_games)
        score = res["elo"] + res["spread"] * 2.0
        if score >= best_score or not Path("checkpoints/prev_nnue.bin").exists():
            best_score = score
            log(f"PROMOTED Generation {gen+1} weights! New best_score={best_score:.2f} (Elo ~{res['elo']})")
        else:
            log(f"Candidate score {score:.2f} < best {best_score:.2f}; restoring previous weights.")
            if Path("checkpoints/prev_nnue.bin").exists():
                shutil.copy2("checkpoints/prev_nnue.bin", "data/nnue.bin")
            if Path("checkpoints/prev_tier2.bin").exists():
                shutil.copy2("checkpoints/prev_tier2.bin", "data/nnue_tier2.bin")

        torch.save(
            {
                "gen": gen,
                "teacher": teacher.state_dict(),
                "tier2": tier2.state_dict(),
                "tier1": tier1.state_dict(),
                "best_score": best_score,
            },
            "checkpoints/latest.pt",
        )
        state_file.write_text(json.dumps({"next_gen": gen + 1, "best_score": best_score}, indent=2))

        # Free dataset VRAM cleanly before loading expanded replay window next gen
        del dataset
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if bg_proc is not None:
        bg_proc.terminate()
        bg_proc._log_file.close()

    log("50-hour MI300X training orchestrator finished!")


if __name__ == "__main__":
    main()
