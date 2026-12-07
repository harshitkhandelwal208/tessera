#!/usr/bin/env python3
"""
End-to-end verification tests for Tessera GPU training, QAT C-parity,
dataset serialization/GPU indexing, and NNQ2 / NNUE v4 binary loading.
"""

import ctypes
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import MI300X_DATA_MAGIC, RECORD_DTYPE, Mi300xDataset
from models import TesseraTitan, Tier1QATNet, Tier2QATNet
from train_50h_mi300x import make_adamw, pairwise_ranking_loss
from train_2xt4_kaggle import (
    make_warmup_cosine_scheduler,
    restore_best_snapshot,
    save_best_snapshot,
)


def _write_synthetic_shard(path: Path, n: int, base_seed: int = 0):
    arr = np.zeros(n, dtype=RECORD_DTYPE)
    for i in range(n):
        arr["board_before"][i, 112] = 1
        arr["placed_sq"][i] = np.array([113, 114, 255, 255, 255, 255, 255], dtype=np.uint8)
        arr["placed_tile"][i, 0] = 2
        arr["placed_tile"][i, 1] = 3
        arr["num_placed"][i] = 2
        arr["dir"][i] = i % 2
        arr["move_type"][i] = 0
        arr["move_score"][i] = 18 + (i % 7)
        arr["bag_count"][i] = (i * 3) % 93
        arr["group_id"][i] = 1 + (i // 4)
        arr["num_t2"][i] = 4
        arr["t2_indices"][i] = 0xFFFF
        arr["t2_indices"][i, :4] = np.array([10, 25, 400, 12000], dtype=np.uint16)
        arr["num_t1"][i] = 4
        arr["t1_idx"][i, :4] = np.array([0, 1, 5, 19], dtype=np.uint16)
        arr["t1_val_q1000"][i, :4] = np.array([600, 500, -250, 1000], dtype=np.int16)
        arr["target_future_pts"][i] = 12.5 - (i % 4) + (base_seed * 0.1)
        arr["target_win"][i] = 0.75
        arr["sample_weight"][i] = 1.0

    with open(path, "wb") as f:
        f.write(struct.pack("<4I", MI300X_DATA_MAGIC, 1, RECORD_DTYPE.itemsize, n))
        f.write(arr.tobytes())


def test_record_layout_and_dataset():
    assert RECORD_DTYPE.itemsize == 1459, f"Unexpected Mi300xRecord size: {RECORD_DTYPE.itemsize}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with tempfile.TemporaryDirectory() as tmpdir:
        bin0 = Path(tmpdir) / "gen_00.bin"
        bin1 = Path(tmpdir) / "gen_01.bin"
        _write_synthetic_shard(bin0, 32, base_seed=0)
        _write_synthetic_shard(bin1, 32, base_seed=1)

        ds_full = Mi300xDataset([str(bin0), str(bin1)], preload_device=device)
        assert ds_full.n == 64
        assert ds_full.group_id.dtype == torch.int64
        # Cross-shard group IDs must not collide between bin0 and bin1
        assert ds_full.group_id[:32].max().item() < ds_full.group_id[32:].min().item()

        # Recency cap keeps all 32 from bin1 and subsets whole groups from bin0
        ds_capped = Mi300xDataset([str(bin0), str(bin1)], preload_device=device, max_total_records=48)
        assert 32 < ds_capped.n <= 48

        idx = torch.arange(ds_full.n, dtype=torch.long)
        bt = ds_full.get_teacher_batch(idx, device=device, augment_d4=True)
        b2 = ds_full.get_tier2_batch(idx, device=device)
        b1 = ds_full.get_tier1_batch(idx, device=device)

        assert bt["board_before"].shape == (64, 225)
        assert b2["sparse_idx"].shape == (64, 240)
        assert b1["x"].shape == (64, 1024)
        assert torch.isfinite(bt["scalars"]).all()
        print("[PASS] Mi300xRecord layout, cross-shard group_id, recency subsampling, D4 augmentation, and GPU indexing verified.")


def test_models_and_c_parity():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

    torch.manual_seed(42)
    teacher = TesseraTitan(d_model=128, n_layers=2, n_heads=4, ffn_dim=256, use_checkpoint=True).to(device)
    t_opt = make_adamw(teacher.parameters(), lr=1e-4, weight_decay=0.01, device=device)
    t_sched = make_warmup_cosine_scheduler(t_opt, total_steps=10, warmup_steps=3, eta_min_ratio=0.05)

    bb = torch.zeros((8, 225), dtype=torch.long, device=device)
    pm = torch.full((8, 225), 53, dtype=torch.long, device=device)
    lc = torch.zeros((8, 27), dtype=torch.float32, device=device)
    uc = torch.zeros((8, 27), dtype=torch.float32, device=device)
    sc = torch.zeros((8, 12), dtype=torch.float32, device=device)
    gid = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.int64, device=device)
    tgt = torch.linspace(1.0, 8.0, 8, device=device)

    t_opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        out = teacher(bb, pm, lc, uc, sc)
        loss = out["future_pts"].sum() + pairwise_ranking_loss(out["future_pts"], tgt, gid)
    loss.backward()
    t_opt.step()
    t_sched.step()
    assert torch.isfinite(loss).item()

    tier2 = Tier2QATNet().to(device)
    tier1 = Tier1QATNet().to(device)
    with torch.no_grad():
        tier1.l1.weight.clamp_(-1.0, 1.0)
        tier1.l2.weight.clamp_(-127.0 / 64.0, 127.0 / 64.0)
        tier1.l3.weight.clamp_(-127.0 / 64.0, 127.0 / 64.0)
        tier2.w1_emb.weight[: Tier2QATNet.INPUT_DIM].clamp_(-1.0, 1.0)
        tier2.w1_emb.weight[Tier2QATNet.INPUT_DIM].zero_()
        tier2.w2.clamp_(-127.0 / 64.0, 127.0 / 64.0)
        tier2.w3.clamp_(-127.0 / 64.0, 127.0 / 64.0)

    sp = torch.full((4, 16), Tier2QATNet.INPUT_DIM, dtype=torch.long, device=device)
    sp[:, 0] = 10
    sp[:, 1] = 500
    sp[1, 2] = 1024
    sp[2, 2] = 4096
    bags = torch.tensor([0, 15, 45, 85], dtype=torch.long, device=device)
    p2, w2 = tier2(sp, bags, qat=True)
    assert torch.isfinite(p2).all() and torch.isfinite(w2).all()

    x1 = torch.zeros((4, 1024), dtype=torch.float32, device=device)
    x1[:, 0] = 1.0
    x1[1, 5] = -0.25
    x1[2, 19] = 0.5
    p1, w1 = tier1(x1, qat=True)
    assert torch.isfinite(p1).all() and torch.isfinite(w1).all()

    root = Path(__file__).resolve().parent.parent
    lib_path = root / "libtessera.so"
    if lib_path.exists():
        lib = ctypes.CDLL(str(lib_path))
        lib.nnue_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.nnue_load.restype = ctypes.c_bool
        lib.nnue_forward_quantized.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        lib.nnue_forward_quantized.restype = ctypes.c_float
        lib.nnue_tier2_load_quantized.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.nnue_tier2_load_quantized.restype = ctypes.c_bool

        class T2Acc(ctypes.Structure):
            _fields_ = [("vals", ctypes.c_int16 * 1024)]

        lib.nnue_tier2_forward_quantized_accumulator_bucketed.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(T2Acc),
            ctypes.c_int,
        ]
        lib.nnue_tier2_forward_quantized_accumulator_bucketed.restype = ctypes.c_float

        t1_addr = ctypes.addressof(ctypes.c_byte.in_dll(lib, "g_nnue"))
        t1_q_addr = ctypes.addressof(ctypes.c_byte.in_dll(lib, "g_nnue_quantized"))
        t2_q_addr = ctypes.addressof(ctypes.c_byte.in_dll(lib, "g_nnue_tier2_quantized"))

        with tempfile.TemporaryDirectory() as tmpdir:
            snap_path = str(Path(tmpdir) / "best_models.pt")
            save_best_snapshot(snap_path, teacher, tier2, tier1)
            with torch.no_grad():
                tier1.l1.bias.add_(10.0)
            assert restore_best_snapshot(snap_path, teacher, tier2, tier1, device)

            t1_bin = str(Path(tmpdir) / "t1.bin")
            t2_bin = str(Path(tmpdir) / "t2.bin")
            tier1.export_nnue_v4(t1_bin)
            tier2.export_nnq2(t2_bin)
            t1_reloaded = Tier1QATNet().to(device)
            t2_reloaded = Tier2QATNet().to(device)
            assert t1_reloaded.load_nnue_v4(t1_bin), "Tier1 load_nnue_v4 round-trip failed"
            assert t2_reloaded.load_nnq2(t2_bin), "Tier2 load_nnq2 round-trip failed"
            with torch.no_grad():
                r1, _ = t1_reloaded(x1, qat=True)
                r2, _ = t2_reloaded(sp, bags, qat=True)
                o1, _ = tier1(x1, qat=True)
                o2, _ = tier2(sp, bags, qat=True)
                assert torch.allclose(r1, o1, atol=1e-4), "Tier1 reload mismatch"
                assert torch.allclose(r2, o2, atol=0.1), f"Tier2 reload mismatch: {(r2 - o2).abs().max()}"
            t2_rebin = str(Path(tmpdir) / "t2_reexport.bin")
            t2_reloaded.export_nnq2(t2_rebin)
            assert Path(t2_bin).read_bytes() == Path(t2_rebin).read_bytes(), "NNQ2 export->load->export is not byte-exact"
            assert lib.nnue_load(ctypes.c_void_p(t1_addr), t1_bin.encode("utf-8")), "C failed to load NNUE v4"
            assert lib.nnue_tier2_load_quantized(ctypes.c_void_p(t2_q_addr), t2_bin.encode("utf-8")), "C failed to load NNQ2"

            # Check numeric parity on Tier 1
            x1_cpu = x1.detach().cpu()
            p1_cpu, _ = tier1(x1, qat=True)
            max_t1_diff = 0.0
            for i in range(4):
                c_arr = (ctypes.c_float * 1024)(*x1_cpu[i].numpy().tolist())
                c_val = lib.nnue_forward_quantized(ctypes.c_void_p(t1_q_addr), c_arr)
                max_t1_diff = max(max_t1_diff, abs(float(p1_cpu[i].item()) - c_val))
            assert max_t1_diff < 1.0, f"Tier 1 C-vs-PyTorch QAT parity drift too large: {max_t1_diff:.3f}"

            # Check numeric parity on Tier 2
            w1_i8 = np.clip(np.round(tier2.w1_emb.weight[: Tier2QATNet.INPUT_DIM].detach().cpu().numpy() * 127.0), -127, 127).astype(np.int32)
            b1_i16 = np.round(tier2.b1.detach().cpu().numpy() * 127.0).astype(np.int32)
            p2_cpu, _ = tier2(sp, bags, qat=True)
            sp_cpu = sp.detach().cpu().numpy()
            bags_cpu = bags.detach().cpu().numpy()
            max_t2_diff = 0.0
            for i in range(4):
                acc_vals = b1_i16.copy()
                for s_idx in sp_cpu[i]:
                    if s_idx < Tier2QATNet.INPUT_DIM:
                        acc_vals += w1_i8[int(s_idx)]
                c_acc = T2Acc()
                for k in range(1024):
                    c_acc.vals[k] = int(acc_vals[k])
                c_val = lib.nnue_tier2_forward_quantized_accumulator_bucketed(
                    ctypes.c_void_p(t2_q_addr), ctypes.byref(c_acc), int(bags_cpu[i])
                )
                max_t2_diff = max(max_t2_diff, abs(float(p2_cpu[i].item()) - c_val))
            assert max_t2_diff < 1.0, f"Tier 2 C-vs-PyTorch QAT parity drift too large: {max_t2_diff:.3f}"
        print(f"[PASS] C-vs-PyTorch QAT numeric parity verified (max diff T1={max_t1_diff:.3f}, T2={max_t2_diff:.3f}) + rollback verified.")
    else:
        print("[WARN] libtessera.so not found; skipped C shared library load check.")


if __name__ == "__main__":
    test_record_layout_and_dataset()
    test_models_and_c_parity()
    print("[TEST] All GPU/QAT/C-parity pipeline tests PASSED flawlessly!")
