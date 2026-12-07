"""
Tessera MI300X Neural Architectures:
1. TesseraTitan (~300M param 2D Spatial Scrabble Transformer Teacher, BF16 / ROCm SDPA)
2. Tier2QATNet (16384 -> 1024 -> Dual CReLU+SCReLU(2048) -> 8x[128 -> 64 -> Dual])
3. Tier1QATNet (1024 -> 256 -> Dual CReLU+SCReLU(512) -> 64 -> 32 -> Dual)

Exact C-parity QAT arithmetic and binary exporters (NNQ2 v2 & NNUE v4).
"""

import math
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Standard 15x15 Scrabble multiplier map:
# 0=NONE, 1=DL, 2=TL, 3=DW, 4=TW
def build_scrabble_mult_map() -> torch.Tensor:
    m = torch.zeros((15, 15), dtype=torch.long)
    tw = [(0, 0), (0, 7), (0, 14), (7, 0), (7, 14), (14, 0), (14, 7), (14, 14)]
    dw = [
        (1, 1), (2, 2), (3, 3), (4, 4),
        (1, 13), (2, 12), (3, 11), (4, 10),
        (13, 1), (12, 2), (11, 3), (10, 4),
        (13, 13), (12, 12), (11, 11), (10, 10),
        (7, 7),
    ]
    tl = [
        (1, 5), (1, 9), (5, 1), (5, 5), (5, 9), (5, 13),
        (9, 1), (9, 5), (9, 9), (9, 13), (13, 5), (13, 9),
    ]
    dl = [
        (0, 3), (0, 11), (2, 6), (2, 8), (3, 0), (3, 7), (3, 14),
        (6, 2), (6, 6), (6, 8), (6, 12), (7, 3), (7, 11),
        (8, 2), (8, 6), (8, 8), (8, 12), (11, 0), (11, 7), (11, 14),
        (12, 6), (12, 8), (14, 3), (14, 11),
    ]
    for r, c in dl:
        m[r, c] = 1
    for r, c in tl:
        m[r, c] = 2
    for r, c in dw:
        m[r, c] = 3
    for r, c in tw:
        m[r, c] = 4
    return m


# ---------------------------------------------------------------------------
# Straight-Through Estimator (STE) QAT Helpers matching src/nnue.c exactly
# ---------------------------------------------------------------------------

def ste_clamp_round(x: torch.Tensor, scale: float, qmin: int, qmax: int) -> torch.Tensor:
    q = torch.clamp(torch.round(x * scale), qmin, qmax) / scale
    return x + (q - x).detach()


def ste_quantize_act_127(x: torch.Tensor) -> torch.Tensor:
    # Matches C: clamp(round(x * 127), 0, 127) / 127
    c = torch.clamp(x, 0.0, 1.0)
    q = torch.clamp(torch.round(c * 127.0), 0.0, 127.0) / 127.0
    return c + (q - c).detach()


def ste_dual_screlu(acc: torch.Tensor) -> torch.Tensor:
    # CReLU: clamp(acc, 0, 1) quantized at 127
    # SCReLU: (relu_q * relu_q >> 7) / 127
    relu = ste_quantize_act_127(acc)
    if not torch.jit.is_scripting():
        relu_int = torch.clamp(torch.round(acc * 127.0), 0.0, 127.0)
        sq_int = torch.clamp(torch.floor((relu_int * relu_int) / 128.0), 0.0, 127.0) / 127.0
        sq_float = relu * relu
        sq = sq_float + (sq_int - sq_float).detach()
    else:
        sq = relu * relu
    return torch.cat([relu, sq], dim=-1)


# ---------------------------------------------------------------------------
# 1. TesseraTitan: Giant MI300X Teacher (~300M params in BF16)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


class SwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.w3 = nn.Linear(ffn_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.drop(self.proj(attn))

        h2 = self.norm2(x)
        u, g = self.w12(h2).chunk(2, dim=-1)
        x = x + self.drop(self.w3(F.silu(u) * g))
        return x


class TesseraTitan(nn.Module):
    """
    2D Spatial Scrabble Vision/Transformer Teacher (up to ~1.74B params at d=2048, L=32).
    Input tokens: 225 board cells + 16 global/leave/unseen/move tokens = 241 tokens.
    """

    def __init__(
        self,
        d_model: int = 2048,
        n_layers: int = 32,
        n_heads: int = 32,
        ffn_dim: int = 5632,
        dropout: float = 0.05,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_checkpoint = use_checkpoint
        self.register_buffer("mult_map", build_scrabble_mult_map().view(-1), persistent=False)

        # Board cell embeddings: existing tile (0..52) + placed tile (0..53, 53=none) + mult (0..4) + pos (225)
        self.board_tile_emb = nn.Embedding(54, d_model)
        self.placed_tile_emb = nn.Embedding(54, d_model)
        self.mult_emb = nn.Embedding(5, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 225, d_model) * 0.02)

        # Global context tokens (16 tokens): leave(27), unseen(27), move_meta, game_state
        self.leave_proj = nn.Linear(27, 4 * d_model)
        self.unseen_proj = nn.Linear(27, 4 * d_model)
        self.scalar_proj = nn.Sequential(
            nn.Linear(12, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, 8 * d_model),
        )
        self.ctx_pos_emb = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            SwiGLUBlock(d_model, n_heads, ffn_dim, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)

        # Multi-task evaluation heads pooling board + global tokens
        self.pool_attn = nn.Linear(d_model, 4)
        pool_dim = 4 * d_model + 2 * d_model
        self.head_trunk = nn.Sequential(
            nn.Linear(pool_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
        )
        hdim = d_model // 2
        self.out_future = nn.Linear(hdim, 1)    # Points future equity
        self.out_margin = nn.Linear(hdim, 1)    # Final game margin (points)
        self.out_opp_next = nn.Linear(hdim, 1)  # Opponent counterplay score (points)
        self.out_win = nn.Linear(hdim, 1)       # Win probability logit

    def forward(
        self,
        board_before: torch.Tensor,  # (B, 225) int64
        placed_mask: torch.Tensor,   # (B, 225) int64 (0..52 or 53 if none)
        leave_counts: torch.Tensor,  # (B, 27) float
        unseen_counts: torch.Tensor, # (B, 27) float
        scalars: torch.Tensor,       # (B, 12) float
    ):
        b = board_before.shape[0]
        mult_ids = self.mult_map.unsqueeze(0).expand(b, -1)
        board_tok = (
            self.board_tile_emb(board_before)
            + self.placed_tile_emb(placed_mask)
            + self.mult_emb(mult_ids)
            + self.pos_emb
        )

        leave_tok = self.leave_proj(leave_counts).view(b, 4, self.d_model)
        unseen_tok = self.unseen_proj(unseen_counts).view(b, 4, self.d_model)
        scalar_tok = self.scalar_proj(scalars).view(b, 8, self.d_model)
        ctx_tok = torch.cat([leave_tok, unseen_tok, scalar_tok], dim=1) + self.ctx_pos_emb

        x = torch.cat([board_tok, ctx_tok], dim=1)
        for blk in self.blocks:
            if self.training and self.use_checkpoint:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        x = self.final_norm(x)

        # Attention pooling + global summary tokens
        w = torch.softmax(self.pool_attn(x), dim=1)  # (B, N, 4)
        pooled = torch.einsum("bnh,bnd->bhd", w, x).reshape(b, 4 * self.d_model)
        feat = torch.cat([pooled, x[:, 225, :], x[:, 226, :]], dim=-1)
        h = self.head_trunk(feat)

        return {
            "future_pts": self.out_future(h).squeeze(-1),
            "margin_pts": self.out_margin(h).squeeze(-1),
            "opp_next": self.out_opp_next(h).squeeze(-1),
            "win_logit": self.out_win(h).squeeze(-1),
        }


# ---------------------------------------------------------------------------
# 2. Tier2QATNet: Exact C-Parity L3-Resident Student (16384 -> 1024 -> 8 buckets)
# ---------------------------------------------------------------------------

def bag_to_phase_bucket_tensor(bag_count: torch.Tensor) -> torch.Tensor:
    # Matches eval_classify_phase in src/eval.c:
    # >=80:7, >=60:6, >=40:5, >=20:4, >=10:3, >=1:2, 0:1
    pb = torch.full_like(bag_count, 1, dtype=torch.long)
    pb = torch.where(bag_count >= 1, torch.full_like(pb, 2), pb)
    pb = torch.where(bag_count >= 10, torch.full_like(pb, 3), pb)
    pb = torch.where(bag_count >= 20, torch.full_like(pb, 4), pb)
    pb = torch.where(bag_count >= 40, torch.full_like(pb, 5), pb)
    pb = torch.where(bag_count >= 60, torch.full_like(pb, 6), pb)
    pb = torch.where(bag_count >= 80, torch.full_like(pb, 7), pb)
    return pb


class Tier2QATNet(nn.Module):
    INPUT_DIM = 16384
    L1_DIM = 1024
    L1_ACT_DIM = 2048
    NUM_BUCKETS = 8
    L2_DIM = 128
    L3_DIM = 64

    def __init__(self):
        super().__init__()
        # Index 16384 is padding_idx (always zero)
        self.w1_emb = nn.Embedding(self.INPUT_DIM + 1, self.L1_DIM, padding_idx=self.INPUT_DIM)
        nn.init.uniform_(self.w1_emb.weight, -0.05, 0.05)
        with torch.no_grad():
            self.w1_emb.weight[self.INPUT_DIM].zero_()
        self.b1 = nn.Parameter(torch.full((self.L1_DIM,), 0.05))

        # 8 Phase Output Buckets
        self.w2 = nn.Parameter(torch.empty(self.NUM_BUCKETS, self.L2_DIM, self.L1_ACT_DIM))
        self.b2 = nn.Parameter(torch.full((self.NUM_BUCKETS, self.L2_DIM), 0.05))
        self.w3 = nn.Parameter(torch.empty(self.NUM_BUCKETS, self.L3_DIM, self.L2_DIM))
        self.b3 = nn.Parameter(torch.full((self.NUM_BUCKETS, self.L3_DIM), 0.05))
        self.w_spread = nn.Parameter(torch.empty(self.NUM_BUCKETS, self.L3_DIM))
        self.b_spread = nn.Parameter(torch.zeros(self.NUM_BUCKETS))
        self.w_win = nn.Parameter(torch.empty(self.NUM_BUCKETS, self.L3_DIM))
        self.b_win = nn.Parameter(torch.zeros(self.NUM_BUCKETS))

        nn.init.kaiming_uniform_(self.w2, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w3, a=math.sqrt(5))
        nn.init.uniform_(self.w_spread, -0.1, 0.1)
        nn.init.uniform_(self.w_win, -0.1, 0.1)

    def forward(self, sparse_idx: torch.Tensor, bag_count: torch.Tensor, qat: bool = True):
        """
        sparse_idx: (B, K) int64 padded with 16384
        bag_count:  (B,) int64
        """
        if qat:
            w1_q = ste_clamp_round(self.w1_emb.weight[:self.INPUT_DIM], 127.0, -127, 127)
            w1_pad = torch.cat([w1_q, self.w1_emb.weight[self.INPUT_DIM:]], dim=0)
            b1_q = ste_clamp_round(self.b1, 127.0, -32767, 32767)
            acc = F.embedding(sparse_idx, w1_pad, padding_idx=self.INPUT_DIM).sum(dim=1) + b1_q
            l1_act = ste_dual_screlu(acc)
        else:
            acc = self.w1_emb(sparse_idx).sum(dim=1) + self.b1
            c = torch.clamp(acc, 0.0, 1.0)
            l1_act = torch.cat([c, c * c], dim=-1)

        buckets = bag_to_phase_bucket_tensor(bag_count)
        if qat:
            w2_all = ste_clamp_round(self.w2, 64.0, -127, 127)
            w3_all = ste_clamp_round(self.w3, 64.0, -127, 127)
            ws_all = ste_clamp_round(self.w_spread, 512.0, -32767, 32767)
            ww_all = ste_clamp_round(self.w_win, 512.0, -32767, 32767)
        else:
            w2_all, w3_all = self.w2, self.w3
            ws_all, ww_all = self.w_spread, self.w_win

        bsize = l1_act.shape[0]
        raw_spread = l1_act.new_empty(bsize)
        raw_win = l1_act.new_empty(bsize)
        for b_id in range(self.NUM_BUCKETS):
            mask = buckets == b_id
            if not mask.any():
                continue
            l2_pre = F.linear(l1_act[mask], w2_all[b_id], self.b2[b_id])
            l2_act = ste_quantize_act_127(l2_pre) if qat else torch.clamp(l2_pre, 0.0, 1.0)
            l3_pre = F.linear(l2_act, w3_all[b_id], self.b3[b_id])
            l3_act = ste_quantize_act_127(l3_pre) if qat else torch.clamp(l3_pre, 0.0, 1.0)
            raw_spread[mask] = torch.matmul(l3_act, ws_all[b_id]) + self.b_spread[b_id]
            raw_win[mask] = torch.matmul(l3_act, ww_all[b_id]) + self.b_win[b_id]

        return raw_spread * 50.0, raw_win * 3.0

    @torch.no_grad()
    def export_nnq2(self, filepath: str):
        w1 = np.clip(np.round(self.w1_emb.weight[:self.INPUT_DIM].cpu().float().numpy() * 127.0), -127, 127).astype(np.int8)
        b1 = np.clip(np.round(self.b1.cpu().float().numpy() * 127.0), -32767, 32767).astype(np.int16)
        w2 = np.clip(np.round(self.w2.cpu().float().numpy() * 64.0), -127, 127).astype(np.int8)
        b2 = np.round(self.b2.cpu().float().numpy() * (127.0 * 64.0)).astype(np.int32)
        w3 = np.clip(np.round(self.w3.cpu().float().numpy() * 64.0), -127, 127).astype(np.int8)
        b3 = np.round(self.b3.cpu().float().numpy() * (127.0 * 64.0)).astype(np.int32)
        ws = np.clip(np.round(self.w_spread.cpu().float().numpy() * 512.0), -32767, 32767).astype(np.int16)
        bs = np.round(self.b_spread.cpu().float().numpy() * (127.0 * 512.0)).astype(np.int32)
        ww = np.clip(np.round(self.w_win.cpu().float().numpy() * 512.0), -32767, 32767).astype(np.int16)
        bw = np.round(self.b_win.cpu().float().numpy() * (127.0 * 512.0)).astype(np.int32)

        header = struct.pack(
            "<7I",
            0x4E4E5132,  # 'NNQ2'
            2,           # NNUE_TIER2_VERSION
            self.INPUT_DIM,
            self.L1_DIM,
            self.NUM_BUCKETS,
            self.L2_DIM,
            self.L3_DIM,
        )
        with open(filepath, "wb") as f:
            f.write(header)
            f.write(w1.tobytes(order="C"))
            f.write(b1.tobytes(order="C"))
            f.write(w2.tobytes(order="C"))
            f.write(b2.tobytes(order="C"))
            f.write(w3.tobytes(order="C"))
            f.write(b3.tobytes(order="C"))
            f.write(ws.tobytes(order="C"))
            f.write(bs.tobytes(order="C"))
            f.write(ww.tobytes(order="C"))
            f.write(bw.tobytes(order="C"))

    @torch.no_grad()
    def load_nnq2(self, filepath: str) -> bool:
        try:
            with open(filepath, "rb") as f:
                hdr = struct.unpack("<7I", f.read(28))
                magic, ver, inp, l1, nb, l2, l3 = hdr
                if magic != 0x4E4E5132 or ver != 2 or inp != self.INPUT_DIM or l1 != self.L1_DIM or nb != self.NUM_BUCKETS or l2 != self.L2_DIM or l3 != self.L3_DIM:
                    return False
                w1 = np.frombuffer(f.read(inp * l1), dtype=np.int8).reshape(inp, l1).astype(np.float32) / 127.0
                b1 = np.frombuffer(f.read(l1 * 2), dtype=np.int16).astype(np.float32) / 127.0
                w2 = np.frombuffer(f.read(nb * l2 * self.L1_ACT_DIM), dtype=np.int8).reshape(nb, l2, self.L1_ACT_DIM).astype(np.float32) / 64.0
                b2 = np.frombuffer(f.read(nb * l2 * 4), dtype=np.int32).reshape(nb, l2).astype(np.float32) / (127.0 * 64.0)
                w3 = np.frombuffer(f.read(nb * l3 * l2), dtype=np.int8).reshape(nb, l3, l2).astype(np.float32) / 64.0
                b3 = np.frombuffer(f.read(nb * l3 * 4), dtype=np.int32).reshape(nb, l3).astype(np.float32) / (127.0 * 64.0)
                ws = np.frombuffer(f.read(nb * l3 * 2), dtype=np.int16).reshape(nb, l3).astype(np.float32) / 512.0
                bs = np.frombuffer(f.read(nb * 4), dtype=np.int32).reshape(nb).astype(np.float32) / (127.0 * 512.0)
                ww = np.frombuffer(f.read(nb * l3 * 2), dtype=np.int16).reshape(nb, l3).astype(np.float32) / 512.0
                bw = np.frombuffer(f.read(nb * 4), dtype=np.int32).reshape(nb).astype(np.float32) / (127.0 * 512.0)
        except Exception:
            return False

        dev = self.b1.device
        self.w1_emb.weight[: self.INPUT_DIM].copy_(torch.from_numpy(w1.copy()).to(dev))
        self.w1_emb.weight[self.INPUT_DIM].zero_()
        self.b1.copy_(torch.from_numpy(b1.copy()).to(dev))
        self.w2.copy_(torch.from_numpy(w2.copy()).to(dev))
        self.b2.copy_(torch.from_numpy(b2.copy()).to(dev))
        self.w3.copy_(torch.from_numpy(w3.copy()).to(dev))
        self.b3.copy_(torch.from_numpy(b3.copy()).to(dev))
        self.w_spread.copy_(torch.from_numpy(ws.copy()).to(dev))
        self.b_spread.copy_(torch.from_numpy(bs.copy()).to(dev))
        self.w_win.copy_(torch.from_numpy(ww.copy()).to(dev))
        self.b_win.copy_(torch.from_numpy(bw.copy()).to(dev))
        return True


# ---------------------------------------------------------------------------
# 3. Tier1QATNet: Exact C-Parity L2-Resident Fast Rollout Net (NNUE v4)
# ---------------------------------------------------------------------------

class Tier1QATNet(nn.Module):
    INPUT_DIM = 1024
    L1_DIM = 256
    L1_ACT_DIM = 512
    L2_DIM = 64
    L3_DIM = 32

    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(self.INPUT_DIM, self.L1_DIM)
        self.l2 = nn.Linear(self.L1_ACT_DIM, self.L2_DIM)
        self.l3 = nn.Linear(self.L2_DIM, self.L3_DIM)
        self.head_spread = nn.Linear(self.L3_DIM, 1)
        self.head_win = nn.Linear(self.L3_DIM, 1)

    def forward(self, x: torch.Tensor, qat: bool = True):
        if qat:
            # Match C nnue_quantize / AVX2 pipeline: QA=127 (L1), QW=64 (L2/L3), QH=512 (Heads)
            w1 = ste_clamp_round(self.l1.weight, 127.0, -127, 127)
            b1 = ste_clamp_round(self.l1.bias, 127.0, -32767, 32767)
            acc = F.linear(x, w1, b1)
            l1_act = ste_dual_screlu(acc)
            w2 = ste_clamp_round(self.l2.weight, 64.0, -127, 127)
            l2_act = ste_quantize_act_127(F.linear(l1_act, w2, self.l2.bias))
            w3 = ste_clamp_round(self.l3.weight, 64.0, -127, 127)
            l3_act = ste_quantize_act_127(F.linear(l2_act, w3, self.l3.bias))
            ws = ste_clamp_round(self.head_spread.weight, 512.0, -32767, 32767)
            ww = ste_clamp_round(self.head_win.weight, 512.0, -32767, 32767)
            spread = F.linear(l3_act, ws, self.head_spread.bias).squeeze(-1) * 50.0
            win_logit = F.linear(l3_act, ww, self.head_win.bias).squeeze(-1) * 3.0
        else:
            acc = self.l1(x)
            c = torch.clamp(acc, 0.0, 1.0)
            l1_act = torch.cat([c, c * c], dim=-1)
            l2_act = torch.clamp(self.l2(l1_act), 0.0, 1.0)
            l3_act = torch.clamp(self.l3(l2_act), 0.0, 1.0)
            spread = self.head_spread(l3_act).squeeze(-1) * 50.0
            win_logit = self.head_win(l3_act).squeeze(-1) * 3.0

        return spread, win_logit

    @torch.no_grad()
    def export_nnue_v4(self, filepath: str):
        header = struct.pack(
            "<6I",
            0x4E4E5545,  # 'NNUE'
            4,           # NNUE_VERSION
            self.INPUT_DIM,
            self.L1_DIM,
            self.L2_DIM,
            self.L3_DIM,
        )
        with open(filepath, "wb") as f:
            f.write(header)
            f.write(self.l1.weight.cpu().float().numpy().astype(np.float32).tobytes(order="C"))
            f.write(self.l1.bias.cpu().float().numpy().astype(np.float32).tobytes(order="C"))
            f.write(self.l2.weight.cpu().float().numpy().astype(np.float32).tobytes(order="C"))
            f.write(self.l2.bias.cpu().float().numpy().astype(np.float32).tobytes(order="C"))
            f.write(self.l3.weight.cpu().float().numpy().astype(np.float32).tobytes(order="C"))
            f.write(self.l3.bias.cpu().float().numpy().astype(np.float32).tobytes(order="C"))
            f.write(self.head_spread.weight.squeeze(0).cpu().float().numpy().astype(np.float32).tobytes(order="C"))
            f.write(struct.pack("<f", float(self.head_spread.bias.item())))
            f.write(self.head_win.weight.squeeze(0).cpu().float().numpy().astype(np.float32).tobytes(order="C"))
            f.write(struct.pack("<f", float(self.head_win.bias.item())))

    @torch.no_grad()
    def load_nnue_v4(self, filepath: str) -> bool:
        try:
            with open(filepath, "rb") as f:
                hdr = struct.unpack("<6I", f.read(24))
                magic, ver, inp, l1, l2, l3 = hdr
                if magic != 0x4E4E5545 or ver != 4 or inp != self.INPUT_DIM or l1 != self.L1_DIM or l2 != self.L2_DIM or l3 != self.L3_DIM:
                    return False
                w1 = np.frombuffer(f.read(l1 * inp * 4), dtype="<f4").reshape(l1, inp)
                b1 = np.frombuffer(f.read(l1 * 4), dtype="<f4")
                w2 = np.frombuffer(f.read(l2 * self.L1_ACT_DIM * 4), dtype="<f4").reshape(l2, self.L1_ACT_DIM)
                b2 = np.frombuffer(f.read(l2 * 4), dtype="<f4")
                w3 = np.frombuffer(f.read(l3 * l2 * 4), dtype="<f4").reshape(l3, l2)
                b3 = np.frombuffer(f.read(l3 * 4), dtype="<f4")
                ws = np.frombuffer(f.read(l3 * 4), dtype="<f4").reshape(1, l3)
                bs = np.frombuffer(f.read(4), dtype="<f4")
                ww = np.frombuffer(f.read(l3 * 4), dtype="<f4").reshape(1, l3)
                bw = np.frombuffer(f.read(4), dtype="<f4")
        except Exception:
            return False

        dev = self.l1.weight.device
        self.l1.weight.copy_(torch.from_numpy(w1.copy()).to(dev))
        self.l1.bias.copy_(torch.from_numpy(b1.copy()).to(dev))
        self.l2.weight.copy_(torch.from_numpy(w2.copy()).to(dev))
        self.l2.bias.copy_(torch.from_numpy(b2.copy()).to(dev))
        self.l3.weight.copy_(torch.from_numpy(w3.copy()).to(dev))
        self.l3.bias.copy_(torch.from_numpy(b3.copy()).to(dev))
        self.head_spread.weight.copy_(torch.from_numpy(ws.copy()).to(dev))
        self.head_spread.bias.copy_(torch.from_numpy(bs.copy()).to(dev))
        self.head_win.weight.copy_(torch.from_numpy(ww.copy()).to(dev))
        self.head_win.bias.copy_(torch.from_numpy(bw.copy()).to(dev))
        return True

