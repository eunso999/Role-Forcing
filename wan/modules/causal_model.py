# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
from wan.modules.attention import attention
from wan.modules.model import (
    WanRMSNorm,
    rope_apply,
    WanLayerNorm,
    WAN_CROSSATTENTION_CLASSES,
    rope_params,
    MLPProj,
    sinusoidal_embedding_1d
)
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from diffusers.configuration_utils import ConfigMixin, register_to_config
from torch.nn.attention.flex_attention import BlockMask
from diffusers.models.modeling_utils import ModelMixin
import torch.nn.functional as F
import torch.nn as nn
import torch
import math
import os
import torch.distributed as dist

from utils.attn_logger import ATTN_LOGGER

_CLUSTER_DEBUG = bool(int(os.environ.get('CLUSTER_DEBUG', '0')))
_CLUSTER_DEBUG_LOG = []
_SIMDIAG = bool(int(os.environ.get('SIM_DIAG', '0')))
_SIMDIAG_LOG = []
_ROLEDIAG = bool(int(os.environ.get('ROLE_DIAG', '0')))
_ROLEDIAG_LOG = []
_PHDIAG = bool(int(os.environ.get('PERHEAD_DIAG', '0')))
_PHDIAG_LOG = []


def _diagnose_similarity(ev_k, proto_k, ev_sp, frame_seqlen, head_mask=None):
    """Is the cosine match driven by CONTENT or by a per-position bias?

    Records, for each evicted token: the rank its OWN spatial slot gets, the top-1
    margin, and the same after CENTERING (subtracting each slot's mean key, which
    removes whatever component is common to that position across time).
    """
    B, E, n, d = ev_k.shape
    M = proto_k.shape[1]
    sel = slice(None) if head_mask is None else head_mask
    e = ev_k[:, :, sel].reshape(B, E, -1).float()[0]        # [E, F]
    p = proto_k[:, :, sel].reshape(B, M, -1).float()[0]     # [M, F]
    own = ev_sp[0].long()                                   # [E] 자기 위치 슬롯

    def stats(ee, pp):
        sim = F.normalize(ee, dim=-1) @ F.normalize(pp, dim=-1).T   # [E, M]
        order = sim.argsort(dim=-1, descending=True)
        rank = (order == own[:, None]).float().argmax(dim=-1) + 1   # 자기 슬롯 순위
        top2 = sim.topk(2, dim=-1).values
        return (float((rank == 1).float().mean()), float(rank.median()),
                float((top2[:, 0] - top2[:, 1]).mean()),
                float(sim.gather(1, own[:, None]).mean()))

    # 배정이 소수 prototype 에 쏠리는가
    sim0 = F.normalize(e, dim=-1) @ F.normalize(p, dim=-1).T
    asg = sim0.argmax(dim=-1)
    cnt = torch.bincount(asg, minlength=M).float()
    _SIMDIAG_LOG.append(("ASSIGN", int((cnt > 0).sum()), M, int(cnt.max()),
                         float(cnt.max() / max(len(asg), 1))))
    raw = stats(e, p)
    # centering: 각 슬롯의 위치 고유 성분(= prototype 평균)을 양쪽에서 제거
    mu = p.mean(dim=0, keepdim=True)
    cen = stats(e - mu, p - mu)
    _SIMDIAG_LOG.append((raw, cen))


def _diagnose_perhead(ev_k, proto_k, ev_sp, frame_seqlen, head_mask, radius_grid=None):
    """Is a PER-HEAD argmax more decisive than the flattened consensus one?

    The current cluster path concatenates all heads into one n*d vector and takes a
    single argmax shared by every head.  If averaging across heads is what destroyed
    the top1-top2 margin (measured at 0.003), scoring each head in its own 128-dim
    subspace should widen it.  Also reports how often heads even agree, and what a
    displacement-limited candidate set would do to the margin.
    """
    B, E, n, d = ev_k.shape
    M = proto_k.shape[1]
    sel = head_mask if head_mask is not None else torch.ones(n, dtype=torch.bool, device=ev_k.device)
    hs = torch.nonzero(sel).flatten()[:6]                     # 최대 6개 head 만 표본
    e = ev_k[0].float(); p = proto_k[0].float()               # [E,n,d], [M,n,d]

    # (a) 현재 방식: head 축 flatten -> 배정 1개
    ef = F.normalize(e[:, sel].reshape(E, -1), dim=-1)
    pf = F.normalize(p[:, sel].reshape(M, -1), dim=-1)
    sf = ef @ pf.T                                            # [E, M]
    t2 = sf.topk(2, dim=-1)
    flat_margin = float((t2.values[:, 0] - t2.values[:, 1]).mean())
    flat_assign = sf.argmax(-1)

    # (b) head 별로 각각
    margins, agree_flat, own = [], [], []
    per_assign = []
    for h in hs:
        eh = F.normalize(e[:, h], dim=-1); ph = F.normalize(p[:, h], dim=-1)
        sh = eh @ ph.T                                        # [E, M]
        k2 = sh.topk(2, dim=-1)
        margins.append(float((k2.values[:, 0] - k2.values[:, 1]).mean()))
        a = sh.argmax(-1); per_assign.append(a)
        agree_flat.append(float((a == flat_assign).float().mean()))
        own.append(float((a == ev_sp[0].long()).float().mean()))
    pa = torch.stack(per_assign)                              # [h, E]
    pair_agree = float((pa[:, None, :] == pa[None, :, :]).float().mean())

    # (c) 변위 반경 제한을 걸면 마진이 어떻게 되는가 (head 0 기준)
    rad = {}
    if radius_grid is not None:
        gh, gw = radius_grid
        i = torch.arange(M, device=e.device); ph_, pw_ = i // gw, i % gw
        h0 = hs[0]
        eh = F.normalize(e[:, h0], dim=-1); pp = F.normalize(p[:, h0], dim=-1)
        sh = eh @ pp.T
        oh, ow = ev_sp[0].long() // gw, ev_sp[0].long() % gw
        for r in (1, 2, 3):
            near = ((ph_[None, :] - oh[:, None]).abs() <= r) & ((pw_[None, :] - ow[:, None]).abs() <= r)
            masked = sh.masked_fill(~near, -1e4)
            k = masked.topk(2, dim=-1).values
            rad[r] = (float((k[:, 0] - k[:, 1]).mean()), float(near.sum(1).float().mean()))
    _PHDIAG_LOG.append(dict(flat_margin=flat_margin, per_margin=margins,
                            agree_with_flat=agree_flat, own_slot=own,
                            head_pair_agree=pair_agree, radius=rad,
                            heads=[int(x) for x in hs]))


# wan 1.3B model has a weird channel / head configurations and require max-autotune to work with flexattention
# see https://github.com/pytorch/pytorch/issues/133254
# change to default for other models
flex_attention = torch.compile(
    flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs")


def causal_rope_apply_with_spatial_indices(
    x, grid_sizes, freqs, sink_tokens, num_rolled_tokens, num_recent_tokens, num_new_tokens,
    frame_seqlen, compressed_temporal_indices, compressed_spatial_indices, global_end_frame, use_block_rope,
    local_attn_size, sink_frames, recent_frames
):
    """
    Apply RoPE for Deep Forcing style cache: [Sink] + [Compressed] + [Recent] + [New]

    Block-Relativistic RoPE (same as main branch):
    - Cache: [0, 1, 2, ..., num_cache_frames - 1]
    - Query (New): [local_attn_size - new_frames, ..., local_attn_size - 1]

    Args:
        x: [B, L, H, D] - cache tokens (sink + compressed + recent + new)
        num_rolled_tokens: number of compressed tokens
        num_recent_tokens: number of recent tokens (always preserved)
        compressed_temporal_indices: [B, num_rolled_tokens] - original frame index for each compressed token
        compressed_spatial_indices: original spatial position (0..frame_seqlen-1) of each
            compressed token.  Two accepted shapes:
              [B, num_rolled_tokens]     -- one index per token, shared by all heads
              [B, num_rolled_tokens, H]  -- PER-HEAD indices
            The per-head form exists because different heads can compress the same
            memory slot differently: a spatially-aligned (diagonal) head keeps slot i at
            position i, while a content-clustered head lets slot i drift to whatever it
            merged.  Only the SPATIAL axis differs -- the temporal index is a property of
            the memory frame, so it stays shared.
            With the [B, M] form the result is bit-identical to the previous behaviour.

    VECTORIZED VERSION: Avoids Python loops for performance.
    """
    b, total_tokens, n, c2 = x.shape
    c = c2 // 2
    device = x.device
    f, h, w = int(grid_sizes[0, 0].item()), int(grid_sizes[0, 1].item()), int(grid_sizes[0, 2].item())

    # Split freqs
    freqs_split = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    freq_t, freq_h, freq_w = freqs_split[0], freqs_split[1], freqs_split[2]
    max_t_idx = freq_t.shape[0] - 1
    max_h_idx = freq_h.shape[0] - 1
    max_w_idx = freq_w.shape[0] - 1

    # Calculate frame counts
    new_frame_count = num_new_tokens // frame_seqlen if num_new_tokens > 0 else 0
    recent_frame_count = num_recent_tokens // frame_seqlen if num_recent_tokens > 0 else 0
    compressed_frame_count = (num_rolled_tokens + frame_seqlen - 1) // frame_seqlen if num_rolled_tokens > 0 else 0

    if use_block_rope:
        # Block-Relativistic RoPE: sequential indices starting from 0
        sink_temporal_base = 0
        compressed_temporal_base = sink_frames
        recent_temporal_base = sink_frames + compressed_frame_count
        new_temporal_base = local_attn_size - new_frame_count
    else:
        # Growing RoPE: use original global temporal indices
        sink_temporal_base = 0  # Sink frames always at global frames 0..sink_frames-1
        compressed_temporal_base = sink_frames  # Fallback when no compressed_temporal_indices
        recent_temporal_base = global_end_frame - new_frame_count - recent_frame_count
        new_temporal_base = global_end_frame - new_frame_count

    # Build temporal and spatial indices for all tokens at once
    temporal_indices_list = []
    h_indices_list = []
    w_indices_list = []

    # === SINK TOKENS ===
    if sink_tokens > 0:
        sink_token_indices = torch.arange(sink_tokens, device=device)
        sink_frame_indices = sink_token_indices // frame_seqlen
        sink_temporal = (sink_temporal_base + sink_frame_indices).clamp(0, max_t_idx)
        sink_local = sink_token_indices % frame_seqlen
        sink_h = (sink_local // w).clamp(0, max_h_idx)
        sink_w = (sink_local % w).clamp(0, max_w_idx)
        temporal_indices_list.append(sink_temporal)
        h_indices_list.append(sink_h)
        w_indices_list.append(sink_w)

    # === COMPRESSED TOKENS ===
    if num_rolled_tokens > 0:
        comp_token_indices = torch.arange(num_rolled_tokens, device=device)
        if not use_block_rope and compressed_temporal_indices is not None:
            # Growing RoPE: use actual global frame index per token
            comp_temporal = compressed_temporal_indices[0].long().clamp(0, max_t_idx)
        else:
            # Block-relativistic: sequential based on position in compressed region
            comp_temporal = (compressed_temporal_base + comp_token_indices // frame_seqlen).clamp(0, max_t_idx)

        # Spatial: use stored original positions if available.
        # comp_local is [T] (shared) or [T, H] (per-head); everything downstream
        # keeps whichever rank it gets.
        if compressed_spatial_indices is not None:
            # Use first batch's spatial indices (assume same across batch)
            comp_local = compressed_spatial_indices[0].long()
        else:
            comp_local = comp_token_indices % frame_seqlen
        comp_h = (comp_local // w).clamp(0, max_h_idx)
        comp_w = (comp_local % w).clamp(0, max_w_idx)
        temporal_indices_list.append(comp_temporal)
        h_indices_list.append(comp_h)
        w_indices_list.append(comp_w)

    # === RECENT TOKENS ===
    if num_recent_tokens > 0:
        recent_token_indices = torch.arange(num_recent_tokens, device=device)
        recent_frame_in_region = recent_token_indices // frame_seqlen
        recent_temporal = (recent_temporal_base + recent_frame_in_region).clamp(0, max_t_idx)
        recent_local = recent_token_indices % frame_seqlen
        recent_h = (recent_local // w).clamp(0, max_h_idx)
        recent_w = (recent_local % w).clamp(0, max_w_idx)
        temporal_indices_list.append(recent_temporal)
        h_indices_list.append(recent_h)
        w_indices_list.append(recent_w)

    # === NEW TOKENS ===
    if num_new_tokens > 0:
        new_token_indices = torch.arange(num_new_tokens, device=device)
        new_frame_in_region = new_token_indices // frame_seqlen
        new_temporal = (new_temporal_base + new_frame_in_region).clamp(0, max_t_idx)
        new_local = new_token_indices % frame_seqlen
        new_h = (new_local // w).clamp(0, max_h_idx)
        new_w = (new_local % w).clamp(0, max_w_idx)
        temporal_indices_list.append(new_temporal)
        h_indices_list.append(new_h)
        w_indices_list.append(new_w)

    if not temporal_indices_list:
        return x

    # Concatenate all indices.  Spatial entries may be [L_seg] (shared across heads)
    # or [L_seg, H] (per-head); if ANY segment is per-head, broadcast the rest up to
    # [L_seg, H] first so the concat is well defined.
    per_head_spatial = any(t.dim() == 2 for t in h_indices_list)
    if per_head_spatial:
        h_indices_list = [t if t.dim() == 2 else t.unsqueeze(-1).expand(-1, n)
                          for t in h_indices_list]
        w_indices_list = [t if t.dim() == 2 else t.unsqueeze(-1).expand(-1, n)
                          for t in w_indices_list]

    all_temporal = torch.cat(temporal_indices_list, dim=0)  # [L]  (never per-head)
    all_h = torch.cat(h_indices_list, dim=0)  # [L] or [L, H]
    all_w = torch.cat(w_indices_list, dim=0)  # [L] or [L, H]
    L = all_temporal.shape[0]

    # Gather frequencies for all tokens at once
    freq_temporal = freq_t[all_temporal.long()]  # [L, c_t]
    freq_height = freq_h[all_h.long()]  # [L, c_h] or [L, H, c_h]
    freq_width = freq_w[all_w.long()]  # [L, c_w] or [L, H, c_w]

    if per_head_spatial:
        # [L, c_t] -> [L, H, c_t] so all three concat on the channel axis
        freq_temporal = freq_temporal.unsqueeze(1).expand(-1, n, -1)
        all_freqs = torch.cat([freq_temporal, freq_height, freq_width], dim=-1)  # [L, H, c]
    else:
        all_freqs = torch.cat([freq_temporal, freq_height, freq_width], dim=-1)  # [L, c]
        all_freqs = all_freqs.unsqueeze(1)  # [L, 1, c] -- broadcasts over heads

    # Apply RoPE to x
    # x: [B, L, H, D] -> complex view
    x_view = x[:, :L].to(torch.float64).reshape(b, L, n, -1, 2)
    x_complex = torch.view_as_complex(x_view)  # [B, L, H, c]

    # Broadcast freqs across batch and heads
    result = x_complex * all_freqs.unsqueeze(0)  # [B, L, H, c]
    result = torch.view_as_real(result).flatten(3)  # [B, L, H, D]

    return result.type_as(x)


def causal_rope_apply(x, grid_sizes, freqs, start_frame=0, relative_frame_indices=None):
    """
    Apply causal RoPE (Rotary Position Embedding) to input tensor.
    
    Args:
        x: Input tensor of shape [B, L, num_heads, head_dim]
        grid_sizes: Tensor of shape [B, 3] containing (F, H, W)
        freqs: RoPE frequencies
        start_frame: Starting frame index for sequential RoPE (default: 0)
        relative_frame_indices: Optional tensor of shape [F] specifying explicit frame indices
                               for Block-Relativistic RoPE. If provided, overrides start_frame.
    """
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []

    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        
        # Use relative_frame_indices if provided (Block-Relativistic RoPE),
        # otherwise use sequential indices starting from start_frame
        if relative_frame_indices is not None:
            # relative_frame_indices should be a tensor of shape [f] with explicit frame indices
            frame_indices = relative_frame_indices.long()
            freqs_temporal = freqs[0][frame_indices].view(f, 1, 1, -1).expand(f, h, w, -1)
        else:
            freqs_temporal = freqs[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1)
        
        freqs_i = torch.cat([
            freqs_temporal,
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).type_as(x)



def load_head_types(csv_path, num_layers, num_heads, threshold=None, column="diag_share"):
    """head_types.csv -> head mask [num_layers, num_heads] bool.

    True means "treat like a diagonal head": per-(h,w) spatial EMA.  False means the
    content-matched (cluster) path.

    Columns: layer, head, <column>, ... , type.  If `threshold` is given the mask is
    recomputed from `column` so a split can be swept without regenerating the CSV;
    otherwise the stored `type` column is used verbatim.

    `column` selects WHICH measured property drives the split.  'diag_share' is the
    within-frame spatial structure; 'recent_mass' is how much of a head's attention
    lands on the recent frames.  The two are near-orthogonal, so they give genuinely
    different partitions -- see FINDINGS_role_kv_cache.md.
    """
    import csv as _csv
    mask = torch.zeros(num_layers, num_heads, dtype=torch.bool)
    seen = 0
    with open(csv_path) as fh:
        for row in _csv.DictReader(fh):
            l, h = int(row["layer"]), int(row["head"])
            if l >= num_layers or h >= num_heads:
                continue
            if threshold is None:
                mask[l, h] = row["type"].strip() == "diagonal"
            else:
                if column not in row:
                    raise KeyError(f"{csv_path}: no column {column!r}; has {list(row)}")
                mask[l, h] = float(row[column]) >= threshold
            seen += 1
    if seen != num_layers * num_heads:
        raise ValueError(f"{csv_path}: expected {num_layers*num_heads} rows, got {seen}")
    return mask


def cluster_merge_update(evicted_k, evicted_v, evicted_spatial,
                         proto_k, proto_v, proto_spatial, alpha, head_mask=None):
    """Content-aware online clustering update of memory prototypes.

    Each evicted (un-roped) token is hard-assigned to the most cosine-similar memory
    prototype; every prototype is then EMA-updated toward the mean of the tokens
    assigned to it.  Prototypes that receive no token are left unchanged.  This
    generalizes per-(h,w) EMA: it merges by *content* rather than by spatial slot.

    Deterministic (argmax + matmul aggregation, no scatter_add), so it is safe under
    torch.use_deterministic_algorithms(True).

    Ported from SemanticForcing (wan/modules/causal_model.py:673), dropping the exp3
    proto_count / proto_knorm bookkeeping.

    Args:
        evicted_k/evicted_v: [B, E, n, d] un-roped keys/values leaving the window.
        evicted_spatial:     [B, E] original spatial index (0..frame_seqlen-1).
        proto_k/proto_v:     [B, M, n, d] current memory prototypes.
        proto_spatial:       [B, M] float running-mean spatial position.
        alpha:               scalar EMA rate.
        head_mask:           [n] bool -- restrict the SIMILARITY to these heads.  The
                             update still writes every head; only the assignment is
                             computed from the masked slice.  None = all heads.

    Returns:
        new_proto_k, new_proto_v: [B, M, n, d];  new_proto_spatial: [B, M] float
    """
    B, E, n, d = evicted_k.shape
    M = proto_k.shape[1]

    # Similarity in float32 for stability/determinism (bf16 accumulation is lossy).
    if head_mask is None:
        e_sim = evicted_k.reshape(B, E, n * d).float()
        p_sim = proto_k.reshape(B, M, n * d).float()
    else:
        e_sim = evicted_k[:, :, head_mask].reshape(B, E, -1).float()
        p_sim = proto_k[:, :, head_mask].reshape(B, M, -1).float()
    e_feat = F.normalize(e_sim, dim=-1)
    p_feat = F.normalize(p_sim, dim=-1)
    sim = torch.matmul(e_feat, p_feat.transpose(1, 2))        # [B, E, M]
    assign = sim.argmax(dim=-1)                               # [B, E]

    A = F.one_hot(assign, num_classes=M).float()              # [B, E, M]
    counts = A.sum(dim=1)                                     # [B, M]

    # Assigned-token means via matmul (deterministic), float32 accumulation.
    sum_k = torch.einsum('bem,bend->bmnd', A, evicted_k.float())
    sum_v = torch.einsum('bem,bend->bmnd', A, evicted_v.float())
    sum_s = torch.einsum('bem,be->bm', A, evicted_spatial.float())
    denom = counts.clamp(min=1.0)
    mean_k = sum_k / denom.view(B, M, 1, 1)
    mean_v = sum_v / denom.view(B, M, 1, 1)
    mean_s = sum_s / denom

    # EMA only where a prototype actually received tokens.
    mask = (counts > 0).float()
    mk = mask.view(B, M, 1, 1)
    new_k = proto_k.float() + alpha * mk * (mean_k - proto_k.float())
    new_v = proto_v.float() + alpha * mk * (mean_v - proto_v.float())
    new_s = proto_spatial + alpha * mask * (mean_s - proto_spatial)
    return new_k.type_as(proto_k), new_v.type_as(proto_v), new_s


class CausalWanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 recent_size=0,
                 qk_norm=True,
                 eps=1e-6,
                 use_block_rope=True,
                 compression_method='eviction',
                 ema_alpha_long=0.01,
                 ema_alpha_short=0.1,
                 ema_adaptive=False,
                 ema_alphas=None,
                 ema_alphas_diag=None,
                 ema_alphas_nondiag=None,
                 nondiag_memory='ema',
                 head_types_csv=None,
                 diag_threshold=None):
        """
        Args:
            sink_size: number of sink frames to preserve at the beginning
            recent_size: number of recent frames to preserve
            compression_method: 'eviction' (default) or 'ema'
                - eviction: simple FIFO eviction of oldest tokens
                - ema: [Sink] + [Long-term EMA] + [Short-term EMA] + [Recent] + [New]
                  Two EMA memories with different update rates
            ema_alpha_long: EMA update rate for long-term memory (small = slow update, default 0.01)
            ema_alpha_short: EMA update rate for short-term memory (large = fast update, default 0.1)
            ema_adaptive: if True, use per-token motion-based adaptive alpha (default False)
        """
        assert dim % num_heads == 0
        assert compression_method in ['eviction', 'ema', 'cluster', 'role']
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.recent_size = recent_size
        self.qk_norm = qk_norm
        self.eps = eps
        self.use_block_rope = use_block_rope
        self.compression_method = compression_method
        # [num_heads] bool, injected after construction for 'role' mode
        self.diag_mask = None
        self.ema_alpha_long = ema_alpha_long
        self.ema_alpha_short = ema_alpha_short
        self.ema_adaptive = ema_adaptive
        # One memory frame per alpha.  Defaults to the original
        # [long, short] pair; more alphas = more memory slots, and the
        # recent window shrinks by the same amount (total stays
        # local_attn_size).
        self.ema_alphas = ([float(a) for a in ema_alphas] if ema_alphas
                           else [ema_alpha_long, ema_alpha_short])
        # 'role' only: per-head-type rates.  Both lists have one entry per PHYSICAL
        # memory frame; a head type gets "k memory slots" by having k DISTINCT values
        # among them -- duplicated alphas start from the same seed and therefore stay
        # bit-identical forever, so they act as one memory read twice.  This is the
        # only way to vary slot count per head type: the KV cache is a single tensor
        # and every head must attend the same number of key frames.
        self.ema_alphas_diag = None
        self.ema_alphas_nondiag = None
        # 'role' only: what the non-diagonal heads keep in the memory slots.
        #   'ema'  -> content-matched (cluster) EMA, the default
        #   'sink' -> FROZEN early frames.  At the first eviction the memory region
        #             still holds the raw frames sitting right after the sink, so
        #             leaving it untouched turns those slots into extra sink frames;
        #             block-relative RoPE already places them at those positions.
        self.nondiag_memory = 'ema'
        # Support list/tuple local_attn_size by converting to list first (handles OmegaConf ListConfig)
        if not isinstance(local_attn_size, int) and hasattr(local_attn_size, "__iter__"):
            values = list(local_attn_size)
        else:
            values = [int(local_attn_size)]
        non_neg_vals = [int(v) for v in values if int(v) != -1]
        max_local = max(non_neg_vals) if len(non_neg_vals) > 0 else -1
        self.max_attention_size = 32760 if max_local == -1 else max_local * 1560
        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None,
        sink_recache_after_switch=False,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            block_mask (BlockMask)
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        if cache_start is None:
            cache_start = current_start

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        if kv_cache is None:
            # if it is teacher forcing training?
            is_tf = (s == seq_lens[0].item() * 2)
            if is_tf:
                q_chunk = torch.chunk(q, 2, dim=1)
                k_chunk = torch.chunk(k, 2, dim=1)
                roped_query = []
                roped_key = []
                # rope should be same for clean and noisy parts
                for ii in range(2):
                    rq = rope_apply(q_chunk[ii], grid_sizes, freqs).type_as(v)
                    rk = rope_apply(k_chunk[ii], grid_sizes, freqs).type_as(v)
                    roped_query.append(rq)
                    roped_key.append(rk)

                roped_query = torch.cat(roped_query, dim=1)
                roped_key = torch.cat(roped_key, dim=1)

                padded_length = math.ceil(q.shape[1] / 128) * 128 - q.shape[1]
                padded_roped_query = torch.cat(
                    [roped_query,
                     torch.zeros([q.shape[0], padded_length, q.shape[2], q.shape[3]],
                                 device=q.device, dtype=v.dtype)],
                    dim=1
                )

                padded_roped_key = torch.cat(
                    [roped_key, torch.zeros([k.shape[0], padded_length, k.shape[2], k.shape[3]],
                                            device=k.device, dtype=v.dtype)],
                    dim=1
                )

                padded_v = torch.cat(
                    [v, torch.zeros([v.shape[0], padded_length, v.shape[2], v.shape[3]],
                                    device=v.device, dtype=v.dtype)],
                    dim=1
                )

                x = flex_attention(
                    query=padded_roped_query.transpose(2, 1),
                    key=padded_roped_key.transpose(2, 1),
                    value=padded_v.transpose(2, 1),
                    block_mask=block_mask
                )[:, :, :-padded_length].transpose(2, 1)

            else:
                roped_query = rope_apply(q, grid_sizes, freqs).type_as(v)
                roped_key = rope_apply(k, grid_sizes, freqs).type_as(v)

                padded_length = math.ceil(q.shape[1] / 128) * 128 - q.shape[1]
                padded_roped_query = torch.cat(
                    [roped_query,
                     torch.zeros([q.shape[0], padded_length, q.shape[2], q.shape[3]],
                                 device=q.device, dtype=v.dtype)],
                    dim=1
                )

                padded_roped_key = torch.cat(
                    [roped_key, torch.zeros([k.shape[0], padded_length, k.shape[2], k.shape[3]],
                                            device=k.device, dtype=v.dtype)],
                    dim=1
                )

                padded_v = torch.cat(
                    [v, torch.zeros([v.shape[0], padded_length, v.shape[2], v.shape[3]],
                                    device=v.device, dtype=v.dtype)],
                    dim=1
                )

                x = flex_attention(
                    query=padded_roped_query.transpose(2, 1),
                    key=padded_roped_key.transpose(2, 1),
                    value=padded_v.transpose(2, 1),
                    block_mask=block_mask
                )[:, :, :-padded_length].transpose(2, 1)
        else:
            frame_seqlen = math.prod(grid_sizes[0][1:]).item()
            current_start_frame = current_start // frame_seqlen
            num_new_frames = grid_sizes[0][0].item()  # F from grid_sizes
            
            current_end = current_start + q.shape[1]
            sink_tokens = self.sink_size * frame_seqlen
            sink_frames = self.sink_size
            kv_cache_size = kv_cache["k"].shape[1]
            num_new_tokens = q.shape[1]
            kv_cache_frames = kv_cache_size // frame_seqlen
            
            # Determine if we're in Block-Relativistic RoPE mode (cache is full or rolling)
            is_rolling_mode = self.local_attn_size != -1 and (
                kv_cache["local_end_index"].item() + num_new_tokens > kv_cache_size
            )
            
            # Compute cache update parameters without modifying kv_cache directly
            cache_update_info = None
            is_recompute = current_end <= kv_cache["global_end_index"].item() and current_start > 0
            
            if self.local_attn_size != -1 and (current_end > kv_cache["global_end_index"].item()) and (
                    num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):
                # === ROLLING MODE ===
                # Calculate the number of tokens to evict/compress
                num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
                num_evicted_frames = num_evicted_tokens // frame_seqlen

                # Create temporary k, v for computation - store UN-ROPED K
                temp_k = kv_cache["k"].clone()
                temp_v = kv_cache["v"].clone()

                if self.compression_method in ('ema', 'cluster', 'role'):
                    # === EMA MEMORY COMPRESSION ===
                    # Cache structure: [Sink 3] + [Memory N] + [Recent R] + [New 3] = local_attn_size
                    # N = len(ema_alphas) (default 2: long/short); R absorbs the rest.
                    # Long-term EMA: slow update (small alpha) - retains distant past
                    # Short-term EMA: fast update (large alpha) - captures recent trends
                    #
                    # If ema_adaptive=True: per-token alpha based on motion
                    #   motion[pos] = ||evicted[pos] - old_ema[pos]||
                    #   high motion → large alpha, low motion → small alpha

                    num_ema_frames = len(self.ema_alphas)
                    ema_tokens = num_ema_frames * frame_seqlen
                    current_local_end = kv_cache["local_end_index"].item()

                    # Recent fills the rest: total - sink - ema - new
                    dynamic_recent_frames = self.local_attn_size - self.sink_size - num_ema_frames - num_new_frames
                    recent_tokens = dynamic_recent_frames * frame_seqlen

                    # Memory positions (after sink): num_ema_frames slots of one frame
                    # each, slot i at sink_tokens + i * frame_seqlen.
                    mem_start = sink_tokens
                    mem_end = sink_tokens + ema_tokens
                    # Recent starts after the memory slots
                    recent_start = mem_end
                    recent_end = current_local_end
                    actual_recent_tokens = recent_end - recent_start

                    # Always preserve sink frames
                    temp_k[:, :sink_tokens] = kv_cache["k"][:, :sink_tokens].clone()
                    temp_v[:, :sink_tokens] = kv_cache["v"][:, :sink_tokens].clone()

                    # Variables to pass to _apply_cache_updates
                    cluster_for_cache = None
                    alpha_list_for_cache = list(self.ema_alphas)  # scalars or per-token tensors
                    evicted_k_for_cache = None
                    evicted_v_for_cache = None

                    if is_recompute:
                        # At recompute, cache already has updated layout from t=1000
                        # Just copy EMA and recent as-is, add new k/v
                        temp_k[:, mem_start:mem_end] = kv_cache["k"][:, mem_start:mem_end].clone()
                        temp_v[:, mem_start:mem_end] = kv_cache["v"][:, mem_start:mem_end].clone()

                        local_start_index = current_local_end - num_new_tokens
                        local_end_index = current_local_end
                        num_kept_recent = local_start_index - mem_end

                        if num_kept_recent > 0:
                            temp_k[:, mem_end:local_start_index] = kv_cache["k"][:, mem_end:local_start_index].clone()
                            temp_v[:, mem_end:local_start_index] = kv_cache["v"][:, mem_end:local_start_index].clone()

                        temp_k[:, local_start_index:local_end_index] = k
                        temp_v[:, local_start_index:local_end_index] = v
                    else:
                        # t=1000: Build new layout with EMA update
                        ema_initialized = "ema_initialized" in kv_cache and kv_cache["ema_initialized"]

                        if not ema_initialized and self.compression_method in ('cluster', 'role'):
                            # Seed every memory frame with the first recent frame so
                            # prototype j starts at spatial position j.  The 'ema' init
                            # below broadcasts a GLOBAL mean into all slots, making every
                            # prototype identical -- fatal for content matching, because
                            # identical prototypes give identical cosine similarity and
                            # argmax then collapses all tokens onto one slot.
                            n_mem = len(self.ema_alphas)
                            seed_k = kv_cache["k"][:, recent_start:recent_start + frame_seqlen].clone()
                            seed_v = kv_cache["v"][:, recent_start:recent_start + frame_seqlen].clone()
                            mem_k = seed_k.repeat(1, n_mem, 1, 1)
                            mem_v = seed_v.repeat(1, n_mem, 1, 1)
                            if (self.compression_method == 'role'
                                    and self.nondiag_memory == 'sink'
                                    and self.diag_mask is not None):
                                # Non-diagonal heads keep what is already in the memory
                                # region -- the raw post-sink frames -- instead of the
                                # seed, and never update it afterwards.
                                dmask = self.diag_mask.to(k.device).view(1, 1, -1, 1)
                                mem_k = torch.where(
                                    dmask, mem_k, kv_cache["k"][:, mem_start:mem_end])
                                mem_v = torch.where(
                                    dmask, mem_v, kv_cache["v"][:, mem_start:mem_end])
                            temp_k[:, sink_tokens:sink_tokens + n_mem * frame_seqlen] = mem_k
                            temp_v[:, sink_tokens:sink_tokens + n_mem * frame_seqlen] = mem_v
                            init_sp = torch.arange(frame_seqlen, device=k.device,
                                                   dtype=torch.float32).view(1, 1, -1).expand(b, n_mem, -1).clone()
                            kv_cache["proto_spatial_mem"] = init_sp
                            cluster_for_cache = (mem_k, mem_v, init_sp)
                        elif not ema_initialized:
                            # First time: initialize EMA
                            if num_evicted_tokens > 0:
                                evicted_k = kv_cache["k"][:, recent_start:recent_start + num_evicted_tokens]
                                evicted_v = kv_cache["v"][:, recent_start:recent_start + num_evicted_tokens]
                                if self.ema_adaptive and num_evicted_tokens >= frame_seqlen:
                                    # Per-position mean: preserves spatial structure
                                    num_evicted_frames = num_evicted_tokens // frame_seqlen
                                    evicted_k_mean = evicted_k[:, :num_evicted_frames * frame_seqlen].view(
                                        b, num_evicted_frames, frame_seqlen, n, d).mean(dim=1)
                                    evicted_v_mean = evicted_v[:, :num_evicted_frames * frame_seqlen].view(
                                        b, num_evicted_frames, frame_seqlen, n, d).mean(dim=1)
                                else:
                                    # Global mean (original behavior)
                                    evicted_k_mean = evicted_k.mean(dim=1, keepdim=True).expand(-1, frame_seqlen, -1, -1)
                                    evicted_v_mean = evicted_v.mean(dim=1, keepdim=True).expand(-1, frame_seqlen, -1, -1)
                                temp_k[:, sink_tokens:sink_tokens + ema_tokens] = evicted_k_mean.repeat(1, num_ema_frames, 1, 1)
                                temp_v[:, sink_tokens:sink_tokens + ema_tokens] = evicted_v_mean.repeat(1, num_ema_frames, 1, 1)
                                evicted_k_for_cache = evicted_k_mean
                                evicted_v_for_cache = evicted_v_mean
                            else:
                                seed_k = kv_cache["k"][:, recent_start:recent_start + frame_seqlen].clone()
                                seed_v = kv_cache["v"][:, recent_start:recent_start + frame_seqlen].clone()
                                temp_k[:, sink_tokens:sink_tokens + ema_tokens] = seed_k.repeat(1, num_ema_frames, 1, 1)
                                temp_v[:, sink_tokens:sink_tokens + ema_tokens] = seed_v.repeat(1, num_ema_frames, 1, 1)
                        elif self.compression_method == 'role':
                            # === PER-HEAD ROLE SPLIT, N MEMORY FRAMES ===
                            # One frame per alpha in self.ema_alphas.  Within each frame
                            # the diagonal heads get a per-(h,w) EMA (their slot IS their
                            # identity) and the non-diagonal heads get a content-matched
                            # merge; both produce [B, fs, n, d] so they are spliced on the
                            # head axis.  Each head therefore holds N memories of its own
                            # kind -- never a mix of the two.
                            dm = self.diag_mask
                            if dm is None:
                                raise RuntimeError(
                                    "compression_method='role' needs diag_mask; set "
                                    "head_types_csv in the config")
                            dm = dm.to(k.device)
                            nd = ~dm
                            n_mem = len(self.ema_alphas)
                            mem_lo = [sink_tokens + i * frame_seqlen for i in range(n_mem)]
                            old_k = [kv_cache["k"][:, lo:lo + frame_seqlen].clone() for lo in mem_lo]
                            old_v = [kv_cache["v"][:, lo:lo + frame_seqlen].clone() for lo in mem_lo]
                            if "proto_spatial_mem" not in kv_cache:
                                kv_cache["proto_spatial_mem"] = torch.arange(
                                    frame_seqlen, device=k.device, dtype=torch.float32
                                ).view(1, 1, -1).expand(b, n_mem, -1).clone()
                            ps_mem = kv_cache["proto_spatial_mem"]
                            if num_evicted_tokens > 0:
                                ev_k = kv_cache["k"][:, recent_start:recent_start + num_evicted_tokens]
                                ev_v = kv_cache["v"][:, recent_start:recent_start + num_evicted_tokens]
                                ev_sp = (torch.arange(num_evicted_tokens, device=k.device)
                                         % frame_seqlen).unsqueeze(0).expand(b, -1)
                                # (a) PER-POSITION mean for the diagonal heads.  NOT
                                # ev_k.mean(dim=1): that averages over every evicted token
                                # and broadcasts one vector into all frame_seqlen slots,
                                # erasing the spatial structure these heads exist for.
                                if num_evicted_tokens >= frame_seqlen:
                                    n_ev = num_evicted_tokens // frame_seqlen
                                    ev_k_mean = ev_k[:, :n_ev * frame_seqlen].view(
                                        b, n_ev, frame_seqlen, n, d).mean(dim=1)
                                    ev_v_mean = ev_v[:, :n_ev * frame_seqlen].view(
                                        b, n_ev, frame_seqlen, n, d).mean(dim=1)
                                else:
                                    ev_k_mean = ev_k.mean(dim=1, keepdim=True).expand(-1, frame_seqlen, -1, -1)
                                    ev_v_mean = ev_v.mean(dim=1, keepdim=True).expand(-1, frame_seqlen, -1, -1)
                                if _SIMDIAG and len(_SIMDIAG_LOG) < 60:
                                    _diagnose_similarity(ev_k, old_k[0], ev_sp, frame_seqlen, nd)
                                if _PHDIAG and len(_PHDIAG_LOG) < 8:
                                    _diagnose_perhead(ev_k, old_k[0], ev_sp, frame_seqlen, nd,
                                                      radius_grid=(30, 52))
                                m = dm.view(1, 1, -1, 1)
                                new_k_l, new_v_l, new_ps_l = [], [], []
                                a_diag = self.ema_alphas_diag or self.ema_alphas
                                a_nd = self.ema_alphas_nondiag or self.ema_alphas
                                nd_sink = self.nondiag_memory == 'sink'
                                for i in range(n_mem):
                                    ad, an = a_diag[i], a_nd[i]
                                    sp_k = ad * ev_k_mean + (1 - ad) * old_k[i]
                                    sp_v = ad * ev_v_mean + (1 - ad) * old_v[i]
                                    if nd_sink:
                                        # frozen: the slot keeps its seeded frame, so
                                        # proto_spatial stays the identity as well
                                        cl_k, cl_v, ps_i = old_k[i], old_v[i], ps_mem[:, i]
                                    else:
                                        cl_k, cl_v, ps_i = cluster_merge_update(
                                            ev_k, ev_v, ev_sp, old_k[i], old_v[i],
                                            ps_mem[:, i], an, head_mask=nd)
                                    if _ROLEDIAG and len(_ROLEDIAG_LOG) < 3000:
                                        # 비대각 head 에서 cluster 경로가 spatial 경로와
                                        # 실제로 얼마나 다른 메모리를 만드는가.
                                        # (a) 갱신 타깃 자체의 차이  (b) 갱신 결과의 차이
                                        # 둘 다 old 대비 상대값으로 잰다.
                                        sl = nd
                                        o = old_k[i][:, :, sl].float()
                                        sk = sp_k[:, :, sl].float()
                                        ck = cl_k[:, :, sl].float()
                                        den = o.norm() + 1e-8
                                        _ROLEDIAG_LOG.append((
                                            int(current_start // frame_seqlen), i,
                                            float((ck - sk).norm() / den),      # 결과 차이
                                            float((sk - o).norm() / den),       # spatial 이동량
                                            float((ck - o).norm() / den),       # cluster 이동량
                                        ))
                                    new_k_l.append(torch.where(m, sp_k, cl_k))
                                    new_v_l.append(torch.where(m, sp_v, cl_v))
                                    new_ps_l.append(ps_i)
                                mem_k = torch.cat(new_k_l, dim=1)          # [B, n_mem*fs, n, d]
                                mem_v = torch.cat(new_v_l, dim=1)
                                ps_new = torch.stack(new_ps_l, dim=1)      # [B, n_mem, fs]
                                temp_k[:, sink_tokens:sink_tokens + n_mem * frame_seqlen] = mem_k
                                temp_v[:, sink_tokens:sink_tokens + n_mem * frame_seqlen] = mem_v
                                cluster_for_cache = (mem_k, mem_v, ps_new)
                                if _CLUSTER_DEBUG and len(_CLUSTER_DEBUG_LOG) < 4000:
                                    ident = torch.arange(frame_seqlen, device=k.device,
                                                         dtype=ps_new.dtype)
                                    drift = (ps_new[0, 0] - ident).abs()
                                    _CLUSTER_DEBUG_LOG.append(
                                        (int(current_start // frame_seqlen),
                                         int((drift > 0.5).sum()), float(drift.mean()),
                                         float(drift.max()), int((drift > 5).sum()),
                                         int((drift > 50).sum())))
                            else:
                                for i, lo in enumerate(mem_lo):
                                    temp_k[:, lo:lo + frame_seqlen] = old_k[i]
                                    temp_v[:, lo:lo + frame_seqlen] = old_v[i]
                        elif self.compression_method == 'cluster':
                            # === CONTENT-MATCHED MERGE, N MEMORY FRAMES ===
                            # Same slots as 'ema' but every evicted token is merged into
                            # the most cosine-similar prototype instead of its own (h,w).
                            n_mem = len(self.ema_alphas)
                            mem_lo = [sink_tokens + i * frame_seqlen for i in range(n_mem)]
                            old_k = [kv_cache["k"][:, lo:lo + frame_seqlen].clone() for lo in mem_lo]
                            old_v = [kv_cache["v"][:, lo:lo + frame_seqlen].clone() for lo in mem_lo]
                            if "proto_spatial_mem" not in kv_cache:
                                kv_cache["proto_spatial_mem"] = torch.arange(
                                    frame_seqlen, device=k.device, dtype=torch.float32
                                ).view(1, 1, -1).expand(b, n_mem, -1).clone()
                            ps_mem = kv_cache["proto_spatial_mem"]
                            if num_evicted_tokens > 0:
                                ev_k = kv_cache["k"][:, recent_start:recent_start + num_evicted_tokens]
                                ev_v = kv_cache["v"][:, recent_start:recent_start + num_evicted_tokens]
                                ev_sp = (torch.arange(num_evicted_tokens, device=k.device)
                                         % frame_seqlen).unsqueeze(0).expand(b, -1)
                                if _SIMDIAG and len(_SIMDIAG_LOG) < 60:
                                    _diagnose_similarity(ev_k, old_k[0], ev_sp, frame_seqlen, None)
                                new_k_l, new_v_l, new_ps_l = [], [], []
                                for i, a in enumerate(self.ema_alphas):
                                    ck, cv, ps_i = cluster_merge_update(
                                        ev_k, ev_v, ev_sp, old_k[i], old_v[i], ps_mem[:, i], a)
                                    new_k_l.append(ck); new_v_l.append(cv); new_ps_l.append(ps_i)
                                mem_k = torch.cat(new_k_l, dim=1)
                                mem_v = torch.cat(new_v_l, dim=1)
                                ps_new = torch.stack(new_ps_l, dim=1)
                                temp_k[:, sink_tokens:sink_tokens + n_mem * frame_seqlen] = mem_k
                                temp_v[:, sink_tokens:sink_tokens + n_mem * frame_seqlen] = mem_v
                                cluster_for_cache = (mem_k, mem_v, ps_new)
                                if _CLUSTER_DEBUG and len(_CLUSTER_DEBUG_LOG) < 4000:
                                    ident = torch.arange(frame_seqlen, device=k.device,
                                                         dtype=ps_new.dtype)
                                    drift = (ps_new[0, 0] - ident).abs()
                                    _CLUSTER_DEBUG_LOG.append(
                                        (int(current_start // frame_seqlen),
                                         int((drift > 0.5).sum()), float(drift.mean()),
                                         float(drift.max()), int((drift > 5).sum()),
                                         int((drift > 50).sum())))
                            else:
                                for i, lo in enumerate(mem_lo):
                                    temp_k[:, lo:lo + frame_seqlen] = old_k[i]
                                    temp_v[:, lo:lo + frame_seqlen] = old_v[i]
                        else:
                            # === PER-POSITION EMA, N MEMORY FRAMES ===
                            # One frame per alpha in self.ema_alphas, slow -> fast.
                            n_mem = len(self.ema_alphas)
                            mem_lo = [sink_tokens + i * frame_seqlen for i in range(n_mem)]
                            old_k = [kv_cache["k"][:, lo:lo + frame_seqlen].clone() for lo in mem_lo]
                            old_v = [kv_cache["v"][:, lo:lo + frame_seqlen].clone() for lo in mem_lo]

                            if num_evicted_tokens > 0:
                                evicted_k = kv_cache["k"][:, recent_start:recent_start + num_evicted_tokens]
                                evicted_v = kv_cache["v"][:, recent_start:recent_start + num_evicted_tokens]

                                adaptive = self.ema_adaptive and num_evicted_tokens >= frame_seqlen
                                if adaptive:
                                    # Per-position mean: preserves spatial structure
                                    num_evicted_frames = num_evicted_tokens // frame_seqlen
                                    evicted_k_mean = evicted_k[:, :num_evicted_frames * frame_seqlen].view(
                                        b, num_evicted_frames, frame_seqlen, n, d).mean(dim=1)
                                    evicted_v_mean = evicted_v[:, :num_evicted_frames * frame_seqlen].view(
                                        b, num_evicted_frames, frame_seqlen, n, d).mean(dim=1)
                                else:
                                    # Original: global mean, scalar alpha
                                    evicted_k_mean = evicted_k.mean(dim=1, keepdim=True).expand(-1, frame_seqlen, -1, -1)
                                    evicted_v_mean = evicted_v.mean(dim=1, keepdim=True).expand(-1, frame_seqlen, -1, -1)

                                alphas = []
                                for i, a in enumerate(self.ema_alphas):
                                    if adaptive and i > 0:
                                        # Slot 0 (slowest) keeps a uniform alpha: it is the
                                        # stable global scene summary.  Faster slots get a
                                        # per-token alpha driven by how much that position
                                        # moved -- high motion -> update harder.
                                        motion = (evicted_k_mean - old_k[i]).norm(dim=-1).mean(dim=-1)  # [B, fs]
                                        motion = motion / (motion.max(dim=-1, keepdim=True).values + 1e-8)
                                        a_t = (a * 0.1 + motion * (a * 5.0 - a * 0.1)).unsqueeze(-1).unsqueeze(-1)
                                        alphas.append(a_t)
                                    else:
                                        alphas.append(a)

                                # EMA update (works with both scalar and per-token alpha)
                                for i, (lo, a) in enumerate(zip(mem_lo, alphas)):
                                    temp_k[:, lo:lo + frame_seqlen] = a * evicted_k_mean + (1 - a) * old_k[i]
                                    temp_v[:, lo:lo + frame_seqlen] = a * evicted_v_mean + (1 - a) * old_v[i]

                                # Store for _apply_cache_updates
                                alpha_list_for_cache = alphas
                                evicted_k_for_cache = evicted_k_mean
                                evicted_v_for_cache = evicted_v_mean
                            else:
                                # No evicted tokens, keep old EMA
                                for i, lo in enumerate(mem_lo):
                                    temp_k[:, lo:lo + frame_seqlen] = old_k[i]
                                    temp_v[:, lo:lo + frame_seqlen] = old_v[i]

                        # FIFO shift Recent
                        k_recent = kv_cache["k"][:, recent_start + num_evicted_tokens:recent_end].clone()
                        v_recent = kv_cache["v"][:, recent_start + num_evicted_tokens:recent_end].clone()

                        num_kept_recent = k_recent.shape[1]
                        write_pos = mem_end
                        temp_k[:, write_pos:write_pos + num_kept_recent] = k_recent
                        temp_v[:, write_pos:write_pos + num_kept_recent] = v_recent
                        write_pos += num_kept_recent

                        local_end_index = write_pos + num_new_tokens
                        local_start_index = write_pos

                        temp_k[:, local_start_index:local_end_index] = k
                        temp_v[:, local_start_index:local_end_index] = v

                    # Apply RoPE (Block-Relativistic)
                    num_cache_frames = local_end_index // frame_seqlen
                    cache_grid_sizes = grid_sizes.clone()
                    cache_grid_sizes[0, 0] = num_cache_frames

                    query_relative_indices = torch.arange(
                        self.local_attn_size - num_new_frames,
                        self.local_attn_size,
                        device=q.device
                    )
                    roped_query = causal_rope_apply(
                        q, grid_sizes, freqs, relative_frame_indices=query_relative_indices
                    ).type_as(v)

                    cache_relative_indices = torch.arange(0, num_cache_frames, device=k.device)
                    if self.compression_method in ('cluster', 'role'):
                        # Memory slots no longer sit at their own (h,w): content merging
                        # moved them, so the spatial half of RoPE must follow
                        # proto_spatial.  For 'role', diagonal heads keep the identity
                        # mapping and only non-diagonal heads use the drifted position,
                        # hence a PER-HEAD spatial index [B, n_mem*fs, n].
                        ident = torch.arange(frame_seqlen, device=k.device)
                        n_mem = ema_tokens // frame_seqlen
                        psm = kv_cache.get("proto_spatial_mem")
                        if psm is None:
                            psm = ident.view(1, 1, -1).expand(b, n_mem, -1).float()
                        comp_sp = psm.round().long().clamp(0, frame_seqlen - 1)   # [B, n_mem, fs]
                        comp_sp = comp_sp.reshape(b, n_mem * frame_seqlen)
                        comp_sp = comp_sp.unsqueeze(-1).expand(-1, -1, n)         # [B, n_mem*fs, n]
                        if self.compression_method == 'role' and self.diag_mask is not None:
                            dm = self.diag_mask.to(k.device).view(1, 1, -1)
                            ident2 = ident.repeat(n_mem).view(1, -1, 1).expand(b, -1, n)
                            comp_sp = torch.where(dm, ident2, comp_sp)
                        roped_temp_k = causal_rope_apply_with_spatial_indices(
                            temp_k[:, :local_end_index], grid_sizes, freqs,
                            sink_tokens=sink_tokens, num_rolled_tokens=ema_tokens,
                            num_recent_tokens=local_start_index - (sink_tokens + ema_tokens),
                            num_new_tokens=num_new_tokens, frame_seqlen=frame_seqlen,
                            compressed_temporal_indices=None,
                            compressed_spatial_indices=comp_sp,
                            global_end_frame=current_end // frame_seqlen,
                            use_block_rope=self.use_block_rope,
                            local_attn_size=self.local_attn_size,
                            sink_frames=self.sink_size,
                            recent_frames=(local_start_index - (sink_tokens + ema_tokens)) // frame_seqlen,
                        ).type_as(v)
                    else:
                        roped_temp_k = causal_rope_apply(
                            temp_k[:, :local_end_index].view(b, num_cache_frames, frame_seqlen, n, d).flatten(1, 2),
                            cache_grid_sizes, freqs, relative_frame_indices=cache_relative_indices
                        ).type_as(v)

                    # Compute temporal/spatial indices for new tokens
                    new_token_positions = torch.arange(num_new_tokens, device=q.device)
                    new_temporal_indices = (current_start + new_token_positions) // frame_seqlen
                    new_spatial_indices = (current_start + new_token_positions) % frame_seqlen

                    cache_update_info = {
                        "action": "ema",
                        "sink_tokens": sink_tokens,
                        "ema_tokens": ema_tokens,
                        "local_start_index": local_start_index,
                        "local_end_index": local_end_index,
                        "write_start_index": local_start_index,
                        "write_end_index": local_end_index,
                        "new_k": k,
                        "new_v": v,
                        "new_q": q,
                        "new_temporal_indices": new_temporal_indices,
                        "new_spatial_indices": new_spatial_indices,
                        "current_end": current_end,
                        "is_recompute": is_recompute,
                        "num_evicted_tokens": num_evicted_tokens,
                        "alpha_list": alpha_list_for_cache,
                        "evicted_k_mean": evicted_k_for_cache,
                        "evicted_v_mean": evicted_v_for_cache,
                        "ema_adaptive": self.ema_adaptive,
                        "cluster_result": cluster_for_cache,
                        "num_ema_frames": num_ema_frames,
                    }

                else:
                    # === SIMPLE EVICTION (FIFO) ===
                    num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens

                    # Compute updated local indices
                    local_end_index = kv_cache["local_end_index"].item() + current_end - \
                        kv_cache["global_end_index"].item() - num_evicted_tokens
                    local_start_index = local_end_index - num_new_tokens

                    # Apply rolling update to the temporary cache
                    temp_k[:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                        temp_k[:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                    temp_v[:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                        temp_v[:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

                    # Insert new key/value into the temporary cache (UN-ROPED K!)
                    write_start_index = max(local_start_index, sink_tokens) if is_recompute else local_start_index
                    roped_offset = max(0, write_start_index - local_start_index)
                    write_len = max(0, local_end_index - write_start_index)
                    if write_len > 0:
                        temp_k[:, write_start_index:local_end_index] = k[:, roped_offset:roped_offset + write_len]
                        temp_v[:, write_start_index:local_end_index] = v[:, roped_offset:roped_offset + write_len]

                    # === RoPE Application for Eviction (Block-Relativistic, same as main) ===
                    num_cache_frames = local_end_index // frame_seqlen
                    cache_grid_sizes = grid_sizes.clone()
                    cache_grid_sizes[0, 0] = num_cache_frames

                    # Query: at end of window [local_attn_size - num_new_frames, ..., local_attn_size - 1]
                    query_relative_indices = torch.arange(
                        self.local_attn_size - num_new_frames,
                        self.local_attn_size,
                        device=q.device
                    )
                    roped_query = causal_rope_apply(
                        q, grid_sizes, freqs, relative_frame_indices=query_relative_indices
                    ).type_as(v)

                    # Cache: [0, 1, 2, ..., num_cache_frames - 1]
                    cache_relative_indices = torch.arange(0, num_cache_frames, device=k.device)
                    roped_temp_k = causal_rope_apply(
                        temp_k[:, :local_end_index].view(b, num_cache_frames, frame_seqlen, n, d).flatten(1, 2),
                        cache_grid_sizes, freqs, relative_frame_indices=cache_relative_indices
                    ).type_as(v)

                    # Compute temporal/spatial indices for new tokens
                    new_token_global_start = current_start + roped_offset
                    new_token_positions = torch.arange(write_len, device=q.device)
                    new_temporal_indices = (new_token_global_start + new_token_positions) // frame_seqlen
                    new_spatial_indices = (new_token_global_start + new_token_positions) % frame_seqlen

                    # Cache update info for eviction - store UN-ROPED K!
                    cache_update_info = {
                        "action": "roll_and_insert",
                        "sink_tokens": sink_tokens,
                        "num_rolled_tokens": num_rolled_tokens,
                        "num_evicted_tokens": num_evicted_tokens,
                        "local_start_index": local_start_index,
                        "local_end_index": local_end_index,
                        "write_start_index": write_start_index,
                        "write_end_index": local_end_index,
                        "new_k": k[:, roped_offset:roped_offset + write_len],
                        "new_v": v[:, roped_offset:roped_offset + write_len],
                        "new_q": q[:, roped_offset:roped_offset + write_len],  # For Deep Forcing
                        "new_temporal_indices": new_temporal_indices,  # [write_len]
                        "new_spatial_indices": new_spatial_indices,    # [write_len]
                        "current_end": current_end,
                        "is_recompute": is_recompute
                    }
            else:
                # === DIRECT INSERT MODE ===
                # Before cache is full, we can still use relative indices that grow sequentially
                local_end_index = kv_cache["local_end_index"].item() + current_end - kv_cache["global_end_index"].item()
                local_start_index = local_end_index - num_new_tokens

                # Construct full k, v for attention computation
                temp_k = kv_cache["k"].clone()  # UN-ROPED K
                temp_v = kv_cache["v"].clone()
                
                # Protect sink_tokens only during recomputation
                write_start_index = max(local_start_index, sink_tokens) if is_recompute else local_start_index
                if sink_recache_after_switch:
                    write_start_index = local_start_index
                roped_offset = max(0, write_start_index - local_start_index)
                write_len = max(0, local_end_index - write_start_index)
                if write_len > 0:
                    # Store UN-ROPED K in cache
                    temp_k[:, write_start_index:local_end_index] = k[:, roped_offset:roped_offset + write_len]
                    temp_v[:, write_start_index:local_end_index] = v[:, roped_offset:roped_offset + write_len]

                # === RoPE Application with Relative Indices (moviegen style) ===
                # Current frame position in the window
                current_frame_in_window = local_start_index // frame_seqlen

                # Query: apply RoPE with relative frame indices
                query_relative_indices = torch.arange(
                    current_frame_in_window,
                    current_frame_in_window + num_new_frames,
                    device=q.device
                )
                roped_query = causal_rope_apply(
                    q, grid_sizes, freqs, relative_frame_indices=query_relative_indices
                ).type_as(v)

                # Cached K: apply RoPE dynamically
                num_cache_frames = local_end_index // frame_seqlen
                cache_relative_indices = torch.arange(0, num_cache_frames, device=k.device)

                cache_grid_sizes = grid_sizes.clone()
                cache_grid_sizes[0, 0] = num_cache_frames

                roped_temp_k = causal_rope_apply(
                    temp_k[:, :local_end_index].view(b, num_cache_frames, frame_seqlen, n, d).flatten(1, 2),
                    cache_grid_sizes, freqs, relative_frame_indices=cache_relative_indices
                ).type_as(v)

                # Compute temporal/spatial indices for new tokens
                new_token_global_start = current_start + roped_offset
                new_token_positions = torch.arange(write_len, device=q.device)
                new_temporal_indices = (new_token_global_start + new_token_positions) // frame_seqlen
                new_spatial_indices = (new_token_global_start + new_token_positions) % frame_seqlen

                # Save cache update info - store UN-ROPED K!
                cache_update_info = {
                    "action": "direct_insert",
                    "local_start_index": local_start_index,
                    "local_end_index": local_end_index,
                    "write_start_index": write_start_index,
                    "write_end_index": local_end_index,
                    "new_k": k[:, roped_offset:roped_offset + write_len],  # UN-ROPED K!
                    "new_v": v[:, roped_offset:roped_offset + write_len],
                    "new_q": q[:, roped_offset:roped_offset + write_len],  # For Deep Forcing
                    "new_temporal_indices": new_temporal_indices,  # [write_len]
                    "new_spatial_indices": new_spatial_indices,    # [write_len]
                    "current_end": current_end,
                    "is_recompute": is_recompute
                }

            # Use roped K for attention computation
            # Limit V to same range as roped K (which has local_end_index tokens)
            temp_v_active = temp_v[:, :local_end_index]

            if sink_tokens > 0 and local_end_index > sink_tokens:
                # Concatenate sink tokens and local window tokens
                local_budget = self.max_attention_size - sink_tokens
                k_sink = roped_temp_k[:, :sink_tokens]
                v_sink = temp_v_active[:, :sink_tokens]
                if local_budget > 0:
                    local_start_for_window = max(sink_tokens, local_end_index - local_budget)
                    k_local = roped_temp_k[:, local_start_for_window:local_end_index]
                    v_local = temp_v_active[:, local_start_for_window:local_end_index]
                    k_cat = torch.cat([k_sink, k_local], dim=1)
                    v_cat = torch.cat([v_sink, v_local], dim=1)
                else:
                    k_cat = k_sink
                    v_cat = v_sink

                x = attention(
                    roped_query,
                    k_cat,
                    v_cat,
                    deterministic=True
                )
                if ATTN_LOGGER.active:
                    ATTN_LOGGER.record(roped_query, k_cat)
            else:
                window_start = max(0, local_end_index - self.max_attention_size)

                x = attention(
                    roped_query,
                    roped_temp_k[:, window_start:local_end_index],
                    temp_v_active[:, window_start:local_end_index],
                    deterministic=True
                )
                if ATTN_LOGGER.active:
                    ATTN_LOGGER.record(
                        roped_query, roped_temp_k[:, window_start:local_end_index])

        # output
        x = x.flatten(2)
        x = self.o(x)
        
        # Return both output and cache update info
        if kv_cache is not None:
            return x, (current_end, local_end_index, cache_update_info)
        else:
            return x


class CausalWanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 recent_size=0,
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6,
                 use_block_rope=True,
                 compression_method='eviction',
                 ema_alpha_long=0.01,
                 ema_alpha_short=0.1,
                 ema_adaptive=False):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = CausalWanSelfAttention(dim, num_heads, local_attn_size, sink_size, recent_size, qk_norm, eps, use_block_rope, compression_method, ema_alpha_long, ema_alpha_short, ema_adaptive)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        block_mask,
        kv_cache=None,
        crossattn_cache=None,
        current_start=0,
        cache_start=None,
        sink_recache_after_switch=False,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, F, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        e = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)

        # self-attention
        self_attn_result = self.self_attn(
            (self.norm1(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]).flatten(1, 2),
            seq_lens, grid_sizes,
            freqs, block_mask, kv_cache, current_start, cache_start, sink_recache_after_switch)
        if kv_cache is not None:
            y, cache_update_info = self_attn_result
        else:
            y = self_attn_result
            cache_update_info = None

        # with amp.autocast(dtype=torch.float32):
        x = x + (y.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * e[2]).flatten(1, 2)

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e, crossattn_cache=None):
            x = x + self.cross_attn(self.norm3(x), context,
                                    context_lens, crossattn_cache=crossattn_cache)
            y = self.ffn(
                (self.norm2(x).unflatten(dim=1, sizes=(num_frames,
                 frame_seqlen)) * (1 + e[4]) + e[3]).flatten(1, 2)
            )
            # with amp.autocast(dtype=torch.float32):
            x = x + (y.unflatten(dim=1, sizes=(num_frames,
                     frame_seqlen)) * e[5]).flatten(1, 2)
            return x

        x = cross_attn_ffn(x, context, context_lens, e, crossattn_cache)
        
        if cache_update_info is not None:
            # cache_update_info is already in the format (current_end, local_end_index, cache_update_info)
            return x, cache_update_info
        else:
            return x


class CausalHead(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, F, 1, C]
        """
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        x = (self.head(self.norm(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]))
        return x


class CausalWanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim'
    ]
    _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True


    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 local_attn_size=-1,
                 sink_size=0,
                 recent_size=0,
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 use_block_rope=True,
                 compression_method='eviction',
                 ema_alpha_long=0.01,
                 ema_alpha_short=0.1,
                 ema_adaptive=False,
                 ema_alphas=None,
                 ema_alphas_diag=None,
                 ema_alphas_nondiag=None,
                 nondiag_memory='ema',
                 head_types_csv=None,
                 diag_threshold=None,
                 head_types_column='diag_share'):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            local_attn_size (`int`, *optional*, defaults to -1):
                Window size for temporal local attention (-1 indicates global attention)
            sink_size (`int`, *optional*, defaults to 0):
                Size of the attention sink, we keep the first `sink_size` frames unchanged when rolling the KV cache
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.use_block_rope = use_block_rope

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        self.blocks = nn.ModuleList([
            CausalWanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                                    local_attn_size, sink_size, recent_size, qk_norm, cross_attn_norm, eps, use_block_rope,
                                    compression_method, ema_alpha_long, ema_alpha_short, ema_adaptive)
            for _ in range(num_layers)
        ])
        # Memory-slot rates.  One memory frame per alpha; the recent window shrinks
        # by the same amount so the cache stays `local_attn_size` frames long.
        # Injected after the blocks exist, like the head masks below.
        if ema_alphas:
            for blk in self.blocks:
                blk.self_attn.ema_alphas = [float(a) for a in ema_alphas]
        # 'role' only: override the rate per head type (see CausalWanSelfAttention).
        n_slots = len(ema_alphas) if ema_alphas else 2
        for name, val in (("ema_alphas_diag", ema_alphas_diag),
                          ("ema_alphas_nondiag", ema_alphas_nondiag)):
            if val is None:
                continue
            val = [float(a) for a in val]
            if len(val) != n_slots:
                raise ValueError(
                    f"{name} has {len(val)} entries but there are {n_slots} memory "
                    f"frames; give one alpha per frame (repeat a value to merge slots)")
            for blk in self.blocks:
                setattr(blk.self_attn, name, val)

        if nondiag_memory not in ('ema', 'sink'):
            raise ValueError(f"nondiag_memory must be 'ema' or 'sink', got {nondiag_memory!r}")
        for blk in self.blocks:
            blk.self_attn.nondiag_memory = nondiag_memory

        # 'role' mode: per-layer diagonal/non-diagonal head masks.  Injected after the
        # blocks exist because the split is a measured property, not an architecture one.
        self.head_types_csv = head_types_csv
        if head_types_csv is not None:
            dm = load_head_types(head_types_csv, num_layers, num_heads, diag_threshold,
                                 column=head_types_column)
            for li, blk in enumerate(self.blocks):
                blk.self_attn.diag_mask = dm[li].clone()
            self.diag_mask_all = dm

        # head
        self.head = CausalHead(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
            dim=1)

        if model_type == 'i2v':
            self.img_emb = MLPProj(1280, dim)

        # initialize weights
        self.init_weights()

        self.gradient_checkpointing = False

        self.block_mask = None

        self.num_frame_per_block = 1
        self.independent_first_frame = False

    def _set_gradient_checkpointing(self, module, value=False):
        self.gradient_checkpointing = value

    @staticmethod
    def _prepare_blockwise_causal_attn_mask(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=1, local_attn_size=-1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [1 latent frame] ... [1 latent frame]
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(total_length + padded_length,
                           device=device, dtype=torch.long)

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(
            start=0,
            end=total_length,
            step=frame_seqlen * num_frame_per_block,
            device=device
        )

        for tmp in frame_indices:
            ends[tmp:tmp + frame_seqlen * num_frame_per_block] = tmp + \
                frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            else:
                return ((kv_idx < ends[q_idx]) & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))) | (q_idx == kv_idx)
            # return ((kv_idx < total_length) & (q_idx < total_length))  | (q_idx == kv_idx) # bidirectional mask

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        import torch.distributed as dist


        # import imageio
        # import numpy as np
        # from torch.nn.attention.flex_attention import create_mask

        # mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
        #                    padded_length, KV_LEN=total_length + padded_length, device=device)
        # import cv2
        # mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
        # imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    @staticmethod
    def _prepare_blockwise_causal_attn_mask_i2v(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=4, local_attn_size=-1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [N latent frame] ... [N latent frame]
        The first frame is separated out to support I2V generation
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(total_length + padded_length,
                           device=device, dtype=torch.long)

        # special handling for the first frame
        ends[:frame_seqlen] = frame_seqlen

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(
            start=frame_seqlen,
            end=total_length,
            step=frame_seqlen * num_frame_per_block,
            device=device
        )

        for idx, tmp in enumerate(frame_indices):
            ends[tmp:tmp + frame_seqlen * num_frame_per_block] = tmp + \
                frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            else:
                return ((kv_idx < ends[q_idx]) & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))) | \
                    (q_idx == kv_idx)

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        if not dist.is_initialized() or dist.get_rank() == 0:
            pass

        # import imageio
        # import numpy as np
        # from torch.nn.attention.flex_attention import create_mask

        # mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
        #                    padded_length, KV_LEN=total_length + padded_length, device=device)
        # import cv2
        # mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
        # imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    def _apply_cache_updates(self, kv_cache, cache_update_infos):
        """
        Applies cache updates collected from multiple blocks.
        
        For Block-Relativistic RoPE, this stores UN-ROPED K values in the cache.
        RoPE is applied dynamically during attention based on the token's current
        relative position in the sliding window.
        
        Args:
            kv_cache: List of cache dictionaries for each block
            cache_update_infos: List of (block_index, cache_update_info) tuples
        """
        for block_index, (current_end, local_end_index, update_info) in cache_update_infos:
            if update_info is not None:
                cache = kv_cache[block_index]
                
                if update_info["action"] == "roll_and_insert":
                    # Apply rolling update
                    sink_tokens = update_info["sink_tokens"]
                    num_rolled_tokens = update_info["num_rolled_tokens"]
                    num_evicted_tokens = update_info["num_evicted_tokens"]
                    local_start_index = update_info["local_start_index"]
                    local_end_index = update_info["local_end_index"]
                    write_start_index = update_info.get("write_start_index", local_start_index)
                    write_end_index = update_info.get("write_end_index", local_end_index)
                    new_k = update_info["new_k"]
                    new_v = update_info["new_v"]
                    new_q = update_info.get("new_q")  # For Deep Forcing
                    new_temporal_indices = update_info.get("new_temporal_indices")
                    new_spatial_indices = update_info.get("new_spatial_indices")

                    # Perform the rolling operation for K, V, Q
                    cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                        cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                    cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                        cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                    if "q" in cache:
                        cache["q"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                            cache["q"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

                    # Roll temporal/spatial indices (preserve original positions)
                    if "token_temporal_indices" in cache:
                        cache["token_temporal_indices"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                            cache["token_temporal_indices"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                    if "token_spatial_indices" in cache:
                        cache["token_spatial_indices"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                            cache["token_spatial_indices"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

                    # Insert new key/value/query
                    if write_end_index > write_start_index and new_k.shape[1] == (write_end_index - write_start_index):
                        cache["k"][:, write_start_index:write_end_index] = new_k
                        cache["v"][:, write_start_index:write_end_index] = new_v
                        if new_q is not None and "q" in cache:
                            cache["q"][:, write_start_index:write_end_index] = new_q
                        # Store temporal/spatial indices for new tokens
                        if new_temporal_indices is not None and "token_temporal_indices" in cache:
                            cache["token_temporal_indices"][:, write_start_index:write_end_index] = new_temporal_indices
                        if new_spatial_indices is not None and "token_spatial_indices" in cache:
                            cache["token_spatial_indices"][:, write_start_index:write_end_index] = new_spatial_indices
                    

                elif update_info["action"] == "ema":
                    # EMA: [Sink] + [Long-term EMA] + [Short-term EMA] + [Recent] + [New]
                    sink_tokens = update_info["sink_tokens"]
                    ema_tokens = update_info["ema_tokens"]
                    write_start_index = update_info["write_start_index"]
                    write_end_index = update_info["write_end_index"]
                    local_start_index = update_info["local_start_index"]
                    new_k = update_info["new_k"]
                    new_v = update_info["new_v"]
                    new_q = update_info.get("new_q")
                    new_temporal_indices = update_info.get("new_temporal_indices")
                    new_spatial_indices = update_info.get("new_spatial_indices")
                    is_recompute = update_info.get("is_recompute", False)
                    num_evicted_tokens = update_info.get("num_evicted_tokens", 0)
                    # Alpha tensors from forward() (scalar or per-token tensor)
                    alpha_list = update_info.get("alpha_list", [0.01, 0.1])
                    evicted_k_mean_from_fwd = update_info.get("evicted_k_mean")
                    evicted_v_mean_from_fwd = update_info.get("evicted_v_mean")
                    is_adaptive = update_info.get("ema_adaptive", False)
                    cluster_result = update_info.get("cluster_result")

                    num_ema_frames = update_info.get("num_ema_frames", 2)
                    frame_seqlen = ema_tokens // num_ema_frames
                    mem_start = sink_tokens
                    mem_end = sink_tokens + ema_tokens
                    recent_start = mem_end

                    # Only do cache layout update at t=1000 (not recompute)
                    if not is_recompute:
                        current_local_end = cache["local_end_index"].item()

                        # Check if EMA is initialized
                        ema_initialized = "ema_initialized" in cache and cache["ema_initialized"]

                        if cluster_result is not None:
                            # cluster/role: forward() already produced the memory for this
                            # step -- both the seed at first eviction and every later
                            # content merge.  Write it verbatim; falling through to the
                            # 'ema' init below would overwrite the seed with a global mean
                            # (all prototypes identical -> argmax collapse).
                            mem_k, mem_v, ps_mem = cluster_result
                            cache["k"][:, sink_tokens:sink_tokens + ema_tokens] = mem_k
                            cache["v"][:, sink_tokens:sink_tokens + ema_tokens] = mem_v
                            cache["proto_spatial_mem"] = ps_mem
                            cache["ema_initialized"] = True
                        elif not ema_initialized:
                            # First time: every memory slot starts from the same seed;
                            # they diverge afterwards because each has its own alpha.
                            if evicted_k_mean_from_fwd is not None:
                                seed_k, seed_v = evicted_k_mean_from_fwd, evicted_v_mean_from_fwd
                            elif num_evicted_tokens > 0:
                                evicted_k = cache["k"][:, recent_start:recent_start + num_evicted_tokens]
                                evicted_v = cache["v"][:, recent_start:recent_start + num_evicted_tokens]
                                seed_k = evicted_k.mean(dim=1, keepdim=True).expand(-1, frame_seqlen, -1, -1)
                                seed_v = evicted_v.mean(dim=1, keepdim=True).expand(-1, frame_seqlen, -1, -1)
                            else:
                                seed_k = cache["k"][:, recent_start:recent_start + frame_seqlen].clone()
                                seed_v = cache["v"][:, recent_start:recent_start + frame_seqlen].clone()
                            cache["k"][:, mem_start:mem_end] = seed_k.repeat(1, num_ema_frames, 1, 1)
                            cache["v"][:, mem_start:mem_end] = seed_v.repeat(1, num_ema_frames, 1, 1)
                            cache["ema_initialized"] = True
                        else:
                            # Update EMA using alpha tensors from forward()
                            if num_evicted_tokens > 0:
                                mem_lo = [sink_tokens + i * frame_seqlen for i in range(num_ema_frames)]
                                old_k = [cache["k"][:, lo:lo + frame_seqlen].clone() for lo in mem_lo]
                                old_v = [cache["v"][:, lo:lo + frame_seqlen].clone() for lo in mem_lo]

                                # Use pre-computed evicted mean from forward() if available
                                if evicted_k_mean_from_fwd is not None:
                                    evicted_k_mean = evicted_k_mean_from_fwd
                                    evicted_v_mean = evicted_v_mean_from_fwd
                                else:
                                    evicted_k = cache["k"][:, recent_start:recent_start + num_evicted_tokens]
                                    evicted_v = cache["v"][:, recent_start:recent_start + num_evicted_tokens]
                                    evicted_k_mean = evicted_k.mean(dim=1, keepdim=True).expand(-1, frame_seqlen, -1, -1)
                                    evicted_v_mean = evicted_v.mean(dim=1, keepdim=True).expand(-1, frame_seqlen, -1, -1)

                                # each alpha is either scalar or [B, frame_seqlen, 1, 1]
                                for i, (lo, a) in enumerate(zip(mem_lo, alpha_list)):
                                    cache["k"][:, lo:lo + frame_seqlen] = a * evicted_k_mean + (1 - a) * old_k[i]
                                    cache["v"][:, lo:lo + frame_seqlen] = a * evicted_v_mean + (1 - a) * old_v[i]

                        # FIFO shift Recent
                        remaining_recent = local_start_index - mem_end
                        if remaining_recent > 0 and num_evicted_tokens > 0:
                            cache["k"][:, recent_start:recent_start + remaining_recent] = cache["k"][:, recent_start + num_evicted_tokens:current_local_end].clone()
                            cache["v"][:, recent_start:recent_start + remaining_recent] = cache["v"][:, recent_start + num_evicted_tokens:current_local_end].clone()
                            if "q" in cache:
                                cache["q"][:, recent_start:recent_start + remaining_recent] = cache["q"][:, recent_start + num_evicted_tokens:current_local_end].clone()

                    # Insert new tokens (always)
                    if write_end_index > write_start_index:
                        cache["k"][:, write_start_index:write_end_index] = new_k
                        cache["v"][:, write_start_index:write_end_index] = new_v
                        if new_q is not None and "q" in cache:
                            cache["q"][:, write_start_index:write_end_index] = new_q
                        if new_temporal_indices is not None and "token_temporal_indices" in cache:
                            cache["token_temporal_indices"][:, write_start_index:write_end_index] = new_temporal_indices
                        if new_spatial_indices is not None and "token_spatial_indices" in cache:
                            cache["token_spatial_indices"][:, write_start_index:write_end_index] = new_spatial_indices


                elif update_info["action"] == "direct_insert":
                    # Direct insert
                    local_start_index = update_info["local_start_index"]
                    local_end_index = update_info["local_end_index"]
                    write_start_index = update_info.get("write_start_index", local_start_index)
                    write_end_index = update_info.get("write_end_index", local_end_index)
                    new_k = update_info["new_k"]
                    new_v = update_info["new_v"]
                    new_q = update_info.get("new_q")  # For Deep Forcing
                    new_temporal_indices = update_info.get("new_temporal_indices")
                    new_spatial_indices = update_info.get("new_spatial_indices")

                    # Insert new key/value/query
                    if write_end_index > write_start_index and new_k.shape[1] == (write_end_index - write_start_index):
                        cache["k"][:, write_start_index:write_end_index] = new_k
                        cache["v"][:, write_start_index:write_end_index] = new_v
                        if new_q is not None and "q" in cache:
                            cache["q"][:, write_start_index:write_end_index] = new_q
                        # Store temporal/spatial indices for new tokens
                        if new_temporal_indices is not None and "token_temporal_indices" in cache:
                            cache["token_temporal_indices"][:, write_start_index:write_end_index] = new_temporal_indices
                        if new_spatial_indices is not None and "token_spatial_indices" in cache:
                            cache["token_spatial_indices"][:, write_start_index:write_end_index] = new_spatial_indices
            
            # Update indices: do not roll back pointers during recomputation
            is_recompute = False if update_info is None else update_info.get("is_recompute", False)
            if not is_recompute:
                kv_cache[block_index]["global_end_index"].fill_(current_end)
                kv_cache[block_index]["local_end_index"].fill_(local_end_index)

    def _forward_inference(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        kv_cache: dict = None,
        crossattn_cache: dict = None,
        current_start: int = 0,
        cache_start: int = 0,
        sink_recache_after_switch=False
    ):
        r"""
        Run the diffusion model with kv caching.
        See Algorithm 2 of CausVid paper https://arxiv.org/abs/2412.07772 for details.
        This function will be run for num_frame times.
        Process the latent frames one by one (1560 tokens each)

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """

        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
        
        # print(f"x.device: {x[0].device}, t.device: {t.device}, context.device: {context.device}, seq_len: {seq_len}")

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        # print("patch embedding done")
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat(x)
        """
        torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])
        """

        # time embeddings
        # with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
        # assert e.dtype == torch.float32 and e0.dtype == torch.float32
        # print("time embedding done")
        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))
        # print("text embedding done")
        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            context = torch.concat([context_clip, context], dim=1)


        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            block_mask=self.block_mask,
            sink_recache_after_switch=sink_recache_after_switch,
        )
        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        cache_update_info = None
        cache_update_infos = []  # Collect cache update info for all blocks
        if ATTN_LOGGER.enabled:
            ATTN_LOGGER.begin_forward(current_start, math.prod(grid_sizes[0][1:]).item())

        for block_index, block in enumerate(self.blocks):
            if ATTN_LOGGER.active:
                ATTN_LOGGER.set_layer(block_index)
            # print(f"block_index: {block_index}")
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                kwargs.update(
                    {
                        "kv_cache": kv_cache[block_index],
                        "current_start": current_start,
                        "cache_start": cache_start
                    }
                )
                # print(f"forward checkpointing")
                result = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
                # Handle the result
                if kv_cache is not None and isinstance(result, tuple):
                    x, block_cache_update_info = result
                    cache_update_infos.append((block_index, block_cache_update_info))
                    # Extract base info for subsequent blocks (without concrete cache update details)
                    cache_update_info = block_cache_update_info[:2]  # (current_end, local_end_index)
                else:
                    x = result
            else:
                kwargs.update(
                    {
                        "kv_cache": kv_cache[block_index],
                        "crossattn_cache": crossattn_cache[block_index],
                        "current_start": current_start,
                        "cache_start": cache_start
                    }
                )
                # print(f"forward no checkpointing")
                result = block(x, **kwargs)
                # Handle the result
                if kv_cache is not None and isinstance(result, tuple):
                    x, block_cache_update_info = result
                    cache_update_infos.append((block_index, block_cache_update_info))
                    # Extract base info for subsequent blocks (without concrete cache update details)
                    cache_update_info = block_cache_update_info[:2]  # (current_end, local_end_index)
                else:
                    x = result
        # log_gpu_memory(f"in _forward_inference: {x[0].device}")
        # After all blocks are processed, apply cache updates in a single pass
        if kv_cache is not None and cache_update_infos:
            self._apply_cache_updates(kv_cache, cache_update_infos)

        # head
        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))
        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def forward(
        self,
        *args,
        **kwargs
    ):
        kv_cache = kwargs.get('kv_cache', None)
        if kv_cache is not None:
            # Support attribute-based cache bypass for 2-GPU pipeline parallelism.
            # When dispatch_model's top-level hook copies kwargs across devices,
            # it creates new tensors for caches on other GPUs, breaking in-place
            # updates. Passing kv_cache=True signals to use model-attribute caches.
            if isinstance(kv_cache, bool) and kv_cache is True:
                kwargs['kv_cache'] = self._kv_cache_attr
                kwargs['crossattn_cache'] = self._crossattn_cache_attr
        return self._forward_inference(*args, **kwargs)

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
