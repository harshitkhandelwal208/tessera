"""
High-speed binary dataset reader & GPU symmetry augmenter for Tessera MI300X training.
Reads Mi300xRecord binary files emitted by tools/generate_mi300x_data.
"""

import struct
import numpy as np
import torch


MAX_T2_INDICES = 240
MAX_T1_NZ = 160
MI300X_DATA_MAGIC = 0x544D4933

RECORD_DTYPE = np.dtype(
    [
        ("board_before", np.uint8, (225,)),
        ("placed_sq", np.uint8, (7,)),
        ("placed_tile", np.uint8, (7,)),
        ("num_placed", np.uint8),
        ("dir", np.uint8),
        ("move_type", np.uint8),
        ("is_played", np.uint8),
        ("move_score", "<i2"),
        ("bag_count", "<i2"),
        ("score_diff", "<i2"),
        ("num_t2", "<u2"),
        ("num_t1", "<u2"),
        ("group_id", "<u4"),
        ("leave_counts", np.uint8, (27,)),
        ("unseen_counts", np.uint8, (27,)),
        ("t2_indices", "<u2", (MAX_T2_INDICES,)),
        ("t1_idx", "<u2", (MAX_T1_NZ,)),
        ("t1_val_q1000", "<i2", (MAX_T1_NZ,)),
        ("target_future_pts", "<f4"),
        ("target_lattice_q", "<f4"),
        ("target_imm_res", "<f4"),
        ("target_margin", "<f4"),
        ("target_opp_next", "<f4"),
        ("target_win", "<f4"),
        ("sample_weight", "<f4"),
    ],
    align=False,
)


def build_d4_permutations() -> torch.Tensor:
    """Returns (8, 225) index permutations for all 8 symmetries of the 15x15 Scrabble board."""
    grid = torch.arange(225, dtype=torch.long).view(15, 15)
    perms = []
    for k in range(4):
        rot = torch.rot90(grid, k, dims=(0, 1))
        perms.append(rot.reshape(-1))
        perms.append(torch.flip(rot, dims=(1,)).reshape(-1))
    return torch.stack(perms, dim=0)  # (8, 225)


def _sample_shard_groups(arr: np.ndarray, gid_arr: np.ndarray, max_records: int) -> tuple[np.ndarray, np.ndarray]:
    """Subsample an older shard by whole contiguous group_id runs so ranking groups stay intact."""
    n = len(arr)
    if n <= max_records:
        return arr, gid_arr
    if max_records <= 0:
        return arr[:0], gid_arr[:0]

    # Locate boundaries of consecutive identical group_id turns
    change = np.flatnonzero(gid_arr[1:] != gid_arr[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    n_groups = len(starts)

    approx_group_size = max(1.0, n / n_groups)
    target_groups = max(1, min(n_groups, int(round(max_records / approx_group_size))))
    pick_g = np.linspace(0, n_groups - 1, target_groups, dtype=np.int64)
    pick_g = np.unique(pick_g)

    slices = [np.arange(starts[g], ends[g], dtype=np.int64) for g in pick_g]
    keep_idx = np.concatenate(slices)
    if len(keep_idx) > max_records:
        # Trim whole trailing groups without splitting the last group
        cum = 0
        kept_slices = []
        for s in slices:
            if kept_slices and cum + len(s) > max_records:
                break
            kept_slices.append(s)
            cum += len(s)
        keep_idx = np.concatenate(kept_slices)
    return arr[keep_idx], gid_arr[keep_idx]


class Mi300xDataset:
    """Memory-mapped or HBM3-cached dataset of Mi300xRecord samples."""

    def __init__(
        self,
        filepaths: list[str],
        preload_device: torch.device | None = None,
        max_total_records: int | None = None,
    ):
        raw_shards: list[tuple[np.ndarray, np.ndarray]] = []
        for path in filepaths:
            with open(path, "rb") as f:
                magic, ver, rec_size, _ = struct.unpack("<4I", f.read(16))
                if magic != MI300X_DATA_MAGIC or rec_size != RECORD_DTYPE.itemsize:
                    raise ValueError(
                        f"Invalid dataset {path}: magic=0x{magic:x}, rec_size={rec_size} != {RECORD_DTYPE.itemsize}"
                    )
            arr = np.memmap(path, dtype=RECORD_DTYPE, mode="r", offset=16)
            if len(arr) > 0:
                gids = np.array(arr["group_id"], copy=True, dtype=np.int64)
                raw_shards.append((arr, gids))
        if not raw_shards:
            raise ValueError("No valid records found in provided dataset files.")

        total_raw = sum(len(a) for a, _ in raw_shards)
        if max_total_records is not None and max_total_records > 0 and total_raw > max_total_records:
            # Always keep up to 100% of the newest shard (tail if oversized), then fill remainder from older shards (newest-first bias)
            kept: list[tuple[np.ndarray, np.ndarray]] = [None] * len(raw_shards)  # type: ignore
            arr_last, g_last = _sample_shard_groups(raw_shards[-1][0], raw_shards[-1][1], max_total_records)
            kept[-1] = (arr_last, g_last)
            rem_budget = max(0, max_total_records - len(arr_last))
            older_indices = list(range(len(raw_shards) - 2, -1, -1))
            if older_indices and rem_budget > 0:
                # Weight newer older shards higher (2^idx decay)
                weights = [2.0 ** (-(len(raw_shards) - 2 - i)) for i in older_indices]
                w_sum = sum(weights)
                for idx_s, w_s in zip(older_indices, weights):
                    q = int(round(rem_budget * (w_s / w_sum)))
                    kept[idx_s] = _sample_shard_groups(raw_shards[idx_s][0], raw_shards[idx_s][1], q)
            else:
                for idx_s in older_indices:
                    kept[idx_s] = (raw_shards[idx_s][0][:0], raw_shards[idx_s][1][:0])
            raw_shards = [pair for pair in kept if len(pair[0]) > 0]

        arrays = []
        gid_parts = []
        gid_offset = 0
        for arr, gids in raw_shards:
            arrays.append(arr)
            gid_parts.append(gids + gid_offset)
            gid_offset += int(gids.max()) + 1

        self.data = np.concatenate(arrays, axis=0) if len(arrays) > 1 else arrays[0]
        all_gids = np.concatenate(gid_parts, axis=0) if len(gid_parts) > 1 else gid_parts[0]
        self.n = len(self.data)
        self.d4_perms = build_d4_permutations()
        self.preload_device = preload_device

        # Cache compact CPU tensors (or GPU HBM3 tensors on 192GB MI300X!)
        self.board_before = torch.from_numpy(np.array(self.data["board_before"], copy=True))
        self.placed_sq = torch.from_numpy(np.array(self.data["placed_sq"], copy=True))
        self.placed_tile = torch.from_numpy(np.array(self.data["placed_tile"], copy=True))
        self.leave_counts = torch.from_numpy(np.array(self.data["leave_counts"], copy=True))
        self.unseen_counts = torch.from_numpy(np.array(self.data["unseen_counts"], copy=True))

        self.move_score = torch.from_numpy(np.array(self.data["move_score"], copy=True))
        self.bag_count = torch.from_numpy(np.array(self.data["bag_count"], copy=True))
        self.score_diff = torch.from_numpy(np.array(self.data["score_diff"], copy=True))
        self.num_placed = torch.from_numpy(np.array(self.data["num_placed"], copy=True))
        self.move_dir = torch.from_numpy(np.array(self.data["dir"], copy=True))
        self.move_type = torch.from_numpy(np.array(self.data["move_type"], copy=True))
        self.group_id = torch.from_numpy(all_gids)

        t2 = np.array(self.data["t2_indices"], copy=True)
        # Replace 0xFFFF padding with 16384 (Embedding padding_idx)
        t2 = np.where(t2 >= 16384, 16384, t2).astype(np.int32)
        self.t2_indices = torch.from_numpy(t2)

        self.num_t1 = torch.from_numpy(np.array(self.data["num_t1"], copy=True).astype(np.int32))
        self.t1_idx = torch.from_numpy(np.array(self.data["t1_idx"], copy=True).astype(np.int32))
        self.t1_val = torch.from_numpy(np.array(self.data["t1_val_q1000"], copy=True))

        self.target_future = torch.from_numpy(np.array(self.data["target_future_pts"], copy=True))
        self.target_margin = torch.from_numpy(np.array(self.data["target_margin"], copy=True))
        self.target_opp = torch.from_numpy(np.array(self.data["target_opp_next"], copy=True))
        self.target_win = torch.from_numpy(np.array(self.data["target_win"], copy=True))
        self.sample_weight = torch.from_numpy(np.array(self.data["sample_weight"], copy=True))

        if preload_device is not None and preload_device.type == "cuda":
            free_bytes, total_bytes = torch.cuda.mem_get_info(preload_device)
            est_bytes = self.n * 2400
            if est_bytes < min(free_bytes * 0.30, 32 * (1024**3)):
                self.to(preload_device)

    def to(self, device: torch.device):
        for attr in [
            "board_before", "placed_sq", "placed_tile", "leave_counts", "unseen_counts",
            "move_score", "bag_count", "score_diff", "num_placed", "move_dir", "move_type",
            "group_id", "t2_indices", "num_t1", "t1_idx", "t1_val",
            "target_future", "target_margin", "target_opp", "target_win", "sample_weight",
            "d4_perms",
        ]:
            setattr(self, attr, getattr(self, attr).to(device, non_blocking=True))
        self.preload_device = device
        return self

    def get_teacher_batch(self, idx: torch.Tensor, device: torch.device, augment_d4: bool = True):
        if idx.device != self.board_before.device:
            idx = idx.to(self.board_before.device)

        bb = self.board_before[idx].to(device, dtype=torch.long, non_blocking=True)
        psq = self.placed_sq[idx].to(device, dtype=torch.long, non_blocking=True)
        ptile = self.placed_tile[idx].to(device, dtype=torch.long, non_blocking=True)
        bsize = bb.shape[0]

        # Build 225-cell placed mask (53 = no tile placed)
        placed_mask = torch.full((bsize, 225), 53, dtype=torch.long, device=device)
        valid_p = psq < 225
        batch_arange = torch.arange(bsize, device=device).unsqueeze(1).expand_as(psq)
        placed_mask[batch_arange[valid_p], psq[valid_p]] = ptile[valid_p]

        swap_hv = None
        if augment_d4:
            perms = self.d4_perms.to(device)
            sym = torch.randint(0, 8, (bsize,), device=device)
            p_idx = perms[sym]  # (B, 225)
            bb = torch.gather(bb, 1, p_idx)
            placed_mask = torch.gather(placed_mask, 1, p_idx)
            swap_hv = ((sym // 2) % 2) == 1

        leave = self.leave_counts[idx].to(device, dtype=torch.float32, non_blocking=True)
        unseen = self.unseen_counts[idx].to(device, dtype=torch.float32, non_blocking=True)

        ms = self.move_score[idx].to(device, dtype=torch.float32)
        bc = self.bag_count[idx].to(device, dtype=torch.float32)
        sd = self.score_diff[idx].to(device, dtype=torch.float32)
        np_t = self.num_placed[idx].to(device, dtype=torch.float32)
        md = self.move_dir[idx].to(device, dtype=torch.float32)
        mt = self.move_type[idx].to(device, dtype=torch.float32)
        if swap_hv is not None:
            md = torch.where(swap_hv & (mt == 0), 1.0 - md, md)

        scalars = torch.stack(
            [
                ms / 50.0,
                bc / 100.0,
                torch.tanh(sd / 50.0),
                sd / 100.0,
                np_t / 7.0,
                (np_t == 7).float(),
                md,
                (mt == 1).float(),
                (bc == 0).float(),
                (bc <= 14).float(),
                leave.sum(dim=-1) / 7.0,
                unseen.sum(dim=-1) / 93.0,
            ],
            dim=-1,
        )

        return {
            "board_before": bb,
            "placed_mask": placed_mask,
            "leave_counts": leave / 4.0,
            "unseen_counts": unseen / 12.0,
            "scalars": scalars,
            "group_id": self.group_id[idx].to(device, non_blocking=True),
            "target_future": self.target_future[idx].to(device, non_blocking=True),
            "target_margin": self.target_margin[idx].to(device, non_blocking=True),
            "target_opp": self.target_opp[idx].to(device, non_blocking=True),
            "target_win": self.target_win[idx].to(device, non_blocking=True),
            "weight": self.sample_weight[idx].to(device, non_blocking=True),
        }

    def get_tier2_batch(self, idx: torch.Tensor, device: torch.device):
        if idx.device != self.t2_indices.device:
            idx = idx.to(self.t2_indices.device)
        return {
            "sparse_idx": self.t2_indices[idx].to(device, dtype=torch.long, non_blocking=True),
            "bag_count": self.bag_count[idx].to(device, dtype=torch.long, non_blocking=True),
            "group_id": self.group_id[idx].to(device, non_blocking=True),
            "target_future": self.target_future[idx].to(device, non_blocking=True),
            "target_win": self.target_win[idx].to(device, non_blocking=True),
            "weight": self.sample_weight[idx].to(device, non_blocking=True),
        }

    def get_tier1_batch(self, idx: torch.Tensor, device: torch.device):
        if idx.device != self.t1_idx.device:
            idx = idx.to(self.t1_idx.device)
        bsize = idx.shape[0]
        nt1 = self.num_t1[idx].to(device, dtype=torch.long, non_blocking=True)
        t1_i = self.t1_idx[idx].to(device, dtype=torch.long, non_blocking=True)
        t1_v = self.t1_val[idx].to(device, dtype=torch.float32, non_blocking=True) / 1000.0

        x = torch.zeros((bsize, 1024), dtype=torch.float32, device=device)
        col_arange = torch.arange(MAX_T1_NZ, device=device).unsqueeze(0)
        mask = col_arange < nt1.unsqueeze(1)
        rows = torch.arange(bsize, device=device).unsqueeze(1).expand_as(t1_i)
        x[rows[mask], t1_i[mask]] = t1_v[mask]

        return {
            "x": x,
            "group_id": self.group_id[idx].to(device, non_blocking=True),
            "target_future": self.target_future[idx].to(device, non_blocking=True),
            "target_win": self.target_win[idx].to(device, non_blocking=True),
            "weight": self.sample_weight[idx].to(device, non_blocking=True),
        }
