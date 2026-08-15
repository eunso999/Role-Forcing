"""Minimal read-only instrumentation: pooled within-frame attention blocks.

Ported from the DeepForcing logger, trimmed to exactly what the diagonal/non-diagonal
head classification needs: for every (layer, head, key-frame slot) it records the
[q_patch x k_patch] attention block, pooled on the patch grid.

Disabled by default; when disabled the only cost on the model's hot path is one
attribute read per self-attention call.  The real `attention()` call is untouched --
the scores are recomputed alongside it -- so generation is unaffected.
"""
import os

import numpy as np
import torch


class AttnLogger:
    def __init__(self):
        self.enabled = False
        self.active = False
        self.log_blocks = set()          # which generation blocks to record
        self.num_frame_per_block = 3
        self.frame_seq_length = 1560
        self.pool = (3, 4)
        self.grid = (30, 52)
        self.q_chunk = 1560

        self._layer = -1
        self._gen_block = -1
        self._call_idx = -1
        self._call_counter = {}
        self._blocks = {}                # (layer, head, slot) -> pooled [n, n]
        self._counts = {}
        self._meta = {}

    def configure(self, blocks, num_frame_per_block, frame_seq_length=1560,
                  pool=(3, 4), grid=(30, 52), q_chunk=1560, meta=None):
        self.enabled = True
        self.log_blocks = {int(b) for b in blocks}
        self.num_frame_per_block = int(num_frame_per_block)
        self.frame_seq_length = int(frame_seq_length)
        self.pool = (int(pool[0]), int(pool[1]))
        self.grid = (int(grid[0]), int(grid[1]))
        self.q_chunk = int(q_chunk)
        self._meta = dict(meta or {})

    def reset(self):
        self._blocks = {}
        self._counts = {}
        self._call_counter = {}
        self.active = False
        self._layer = -1

    def begin_forward(self, current_start, frame_seq_length):
        if not self.enabled:
            self.active = False
            return
        cur_frame = int(current_start) // int(frame_seq_length)
        gen_block = cur_frame // self.num_frame_per_block
        call_idx = self._call_counter.get(gen_block, 0)
        self._call_counter[gen_block] = call_idx + 1
        self.active = gen_block in self.log_blocks
        self._gen_block, self._call_idx = gen_block, call_idx

    def set_layer(self, i):
        self._layer = int(i)

    def end_forward(self):
        self.active = False
        self._layer = -1

    @torch.no_grad()
    def record(self, q, k, batch_index=0):
        """q [B,Lq,H,D], k [B,Lk,H,D] -- exactly the tensors handed to attention()."""
        if not (self.enabled and self.active):
            return
        fs = self.frame_seq_length
        lq, lk = q.shape[1], k.shape[1]
        if lq % fs or lk % fs:
            return
        n_win = lk // fs
        h, d = q.shape[2], q.shape[3]
        gh, gw = self.grid
        ph, pw = self.pool
        nh, nw = gh // ph, gw // pw
        scale = float(d) ** -0.5
        qq, kk = q[batch_index], k[batch_index]

        qc = self.q_chunk if self.q_chunk > 0 else lq
        for h0 in range(h):
            kt = kk[:, h0, :].T.float().contiguous()              # [D, Lk]
            for s0 in range(0, lq, qc):
                s1 = min(s0 + qc, lq)
                s = (qq[s0:s1, h0, :].float() @ kt).mul_(scale)   # [Lqc, Lk]
                s.sub_(s.amax(-1, keepdim=True)).exp_()
                s.div_(s.sum(-1, keepdim=True))
                for f in range(n_win):
                    blk = s[:, f * fs:(f + 1) * fs]               # [Lqc, fs]
                    if blk.shape[0] != fs:
                        continue
                    # pool on the PATCH GRID so the diagonal maps to the diagonal
                    pooled = (blk.reshape(nh, ph, nw, pw, nh, ph, nw, pw)
                                 .sum(dim=(1, 3, 5, 7)).reshape(nh * nw, nh * nw))
                    key = (self._layer, h0, f)
                    add = pooled.to("cpu", torch.float32).numpy()
                    cur = self._blocks.get(key)
                    self._blocks[key] = add if cur is None else cur + add
                    self._counts[key] = self._counts.get(key, 0) + 1
                del s
            del kt

    def save(self, path):
        if not self._blocks:
            return None
        ls = sorted({k[0] for k in self._blocks})
        hs = sorted({k[1] for k in self._blocks})
        fs_ = sorted({k[2] for k in self._blocks})
        n = next(iter(self._blocks.values())).shape[0]
        arr = np.zeros((len(ls), len(hs), len(fs_), n, n), np.float32)
        for (l, hd, f), v in self._blocks.items():
            arr[ls.index(l), hs.index(hd), fs_.index(f)] = v / max(1, self._counts[(l, hd, f)])
        d = os.path.dirname(os.path.abspath(path))
        if d:
            os.makedirs(d, exist_ok=True)
        meta = {}
        for kk, vv in self._meta.items():
            try:
                meta[f"meta_{kk}"] = np.asarray(vv)
            except Exception:
                meta[f"meta_{kk}"] = np.asarray(str(vv))
        np.savez_compressed(path, blocks=arr,
                            layers=np.asarray(ls, np.int64),
                            heads=np.asarray(hs, np.int64),
                            slots=np.asarray(fs_, np.int64),
                            pool=np.asarray(self.pool, np.int64),
                            grid=np.asarray(self.grid, np.int64), **meta)
        return path


ATTN_LOGGER = AttnLogger()
