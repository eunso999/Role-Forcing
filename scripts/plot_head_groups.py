#!/usr/bin/env python
"""Classify every (layer, head) as diagonal vs non-diagonal and contact-sheet each group.

MemRoPE variant: reads the npz written by utils/attn_logger.py, whose cache is
[Sink 3] + [Long EMA 1] + [Short EMA 1] + [Recent 4] + [New 3] = 12 frame slots.
"Past" = every slot except the current block (the trailing num_frame_per_block).

A head's within-frame attention block P[q,k] is approximated by two models that
share the query marginal row(q), so only the KEY-axis structure differs:

    absolute   P_abs [q,k] = row(q) * col(k)      key choice independent of query
    displacement P_disp[q,k] = row(q) * d(k-q)    depends only on relative position

R^2 is measured against base[q,k] = row(q)/N, i.e. the part row(q) alone explains.
diagonality = R2_disp - R2_abs;  > 0 -> diagonal, < 0 -> spatial.

Outputs
    heads_diagonal.png   contact sheet of every diagonal head's mean past block
    heads_spatial.png    same for the spatial heads
    head_types.csv       layer, head, r2_abs, r2_disp, diagonality, type
"""
import argparse
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
DIAG_C, SPAT_C, DIFF_C = "#2a78d6", "#eb6834", "#898781"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#104281", "#0d366b"])


def build_index(nh, nw):
    n = nh * nw
    i = np.arange(n)
    ih, iw = i // nw, i % nw
    dh = ih[None, :] - ih[:, None]
    dw = iw[None, :] - iw[:, None]
    nb = (2 * nh - 1) * (2 * nw - 1)
    return ((dh + nh - 1) * (2 * nw - 1) + (dw + nw - 1)).ravel(), nb, n


def decompose(P, idx, nb, n):
    """P [n,n] summing to 1 -> (R2_abs, R2_disp, contrast, diag_gain).

    contrast  = ‖P − base‖ / ‖base‖ with base = row(q)/n.  This is how much
                KEY-AXIS structure exists at all.  R2 alone cannot say this: for a
                near-uniform head the residual is tiny and whichever model shaves a
                sliver off it "wins", so the type label would be pure noise.
    diag_gain = n · trace(P);  1.0 means a perfectly uniform block.
    """
    row, col = P.sum(1), P.sum(0)
    base = np.outer(row, np.full(n, 1.0 / n))
    absM = np.outer(row, col)
    num = np.bincount(idx, weights=P.ravel(), minlength=nb)
    den = np.bincount(idx, weights=np.repeat(row, n), minlength=nb)
    dispM = (np.repeat(row, n) * (num / np.maximum(den, 1e-12))[idx]).reshape(n, n)
    dispM *= (row / np.maximum(dispM.sum(1), 1e-12))[:, None]
    sst = max(((P - base) ** 2).sum(), 1e-18)
    contrast = np.sqrt(sst) / max(np.sqrt((base ** 2).sum()), 1e-18)
    return (1 - ((P - absM) ** 2).sum() / sst, 1 - ((P - dispM) ** 2).sum() / sst,
            contrast, n * np.trace(P))


def load(pattern, n_new=3):
    """-> mean past-slot block [L,H,n,n] averaged over prompts, plus slot labels."""
    acc = None
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no files matched {pattern}")
    for f in files:
        z = np.load(f)
        b, slots = z["blocks"], z["slots"]
        past = slots < (len(slots) - n_new)          # drop the current block
        m = b[:, :, past].mean(2).astype(np.float64)
        acc = m if acc is None else acc + m
    return acc / len(files), len(files), int(past.sum())


def sheet(blocks, order, meta, path, title, accent, ncol):
    k = len(order)
    nrow = int(np.ceil(k / ncol))
    # small groups get roomier panels; the big sheet stays printable
    pw, fs = (1.85, 8.0) if k <= 60 else (1.30, 5.4)
    # reserve height from the ACTUAL line count, else a 3-line suptitle lands on row 1
    title_h = 0.34 + 0.24 * (title.count("\n") + 1)
    row_h = pw * 1.30                    # panel box + its own one-line title
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * pw, nrow * row_h + title_h))
    fig.patch.set_facecolor(SURFACE)
    axes = np.atleast_1d(axes).ravel()
    for j, (l, h) in enumerate(order):
        ax = axes[j]
        b = blocks[l, h]
        b = b / max(b.sum(), 1e-12)
        ax.imshow(b, cmap=SEQ, norm=LogNorm(vmin=max(b.max() * 1e-3, 1e-12), vmax=max(b.max(), 1e-12)),
                  origin="upper", interpolation="nearest", aspect="auto")
        ax.set_title(f"L{l}h{h}  {meta[(l, h)]}", color=INK2, fontsize=fs, pad=2.5)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(accent); sp.set_linewidth(0.6)
    for j in range(k, axes.size):
        axes[j].set_visible(False)
    figH = nrow * row_h + title_h
    fig.suptitle(title, color=INK, fontsize=12, y=1 - 0.06 / figH, va="top")
    # explicit placement: aspect="auto" keeps each axes exactly inside its box, so
    # a fixed hspace reliably leaves room for the per-panel title
    fig.subplots_adjust(left=0.006, right=0.994, bottom=0.006,
                        top=1 - title_h / figH, hspace=0.30, wspace=0.07)
    fig.savefig(path, dpi=125, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="attn_logs/memrope/attn_idx*.npz")
    ap.add_argument("--out_dir", default="attn_logs/head_groups")
    ap.add_argument("--n_new", type=int, default=3,
                    help="trailing slots that are the current block, not past")
    ap.add_argument("--pool", default="3,4", help="(h,w) pooling used when logging")
    ap.add_argument("--grid", default="30x52")
    ap.add_argument("--min_diag", type=float, default=0.5,
                    help="mass fraction on the main diagonal required to call a head diagonal "
                         "(uniform = 1/N ~ 0.008)")
    args = ap.parse_args()
    gh, gw = (int(v) for v in args.grid.split("x"))
    ph, pw = (int(v) for v in args.pool.split(","))
    nh, nw = gh // ph, gw // pw
    os.makedirs(args.out_dir, exist_ok=True)

    blocks, n_prompt, n_past = load(args.npz, args.n_new)
    L, H = blocks.shape[:2]
    idx, nb, n = build_index(nh, nw)
    print(f"{L} layers x {H} heads, pooled grid {nh}x{nw}={n}, "
          f"{n_prompt} prompt(s), {n_past} past slots")

    ra = np.zeros((L, H)); rd = np.zeros((L, H))
    ct = np.zeros((L, H)); dg = np.zeros((L, H))
    for l in range(L):
        for h in range(H):
            P = blocks[l, h]
            s = P.sum()
            if s <= 0:
                continue
            ra[l, h], rd[l, h], ct[l, h], dg[l, h] = decompose(P / s, idx, nb, n)
    dgy = rd - ra
    # Split on how much mass actually sits ON the main diagonal.  The R2 comparison
    # only says WHICH structure a head has, not how concentrated it is -- a head that
    # spreads widely around the diagonal still counts as "displacement structure".
    dsh = dg / n                              # diag_gain = n*trace(P) -> trace(P)
    is_diag = dsh >= args.min_diag
    print(f"diag_share: median {np.median(dsh):.3f}, uniform = {1/n:.4f}")

    with open(os.path.join(args.out_dir, "head_types.csv"), "w") as f:
        f.write("layer,head,diag_share,contrast,r2_abs,r2_disp,diagonality,type\n")
        for l in range(L):
            for h in range(H):
                t = "diagonal" if is_diag[l, h] else "non_diagonal"
                f.write(f"{l},{h},{dsh[l,h]:.6f},{ct[l,h]:.4f},{ra[l,h]:.6f},"
                        f"{rd[l,h]:.6f},{dgy[l,h]:.6f},{t}\n")

    meta = {(l, h): f"{dsh[l,h]:.2f}" for l in range(L) for h in range(H)}
    d_order = sorted([(l, h) for l in range(L) for h in range(H) if is_diag[l, h]],
                     key=lambda t: -dsh[t])
    s_order = sorted([(l, h) for l in range(L) for h in range(H) if not is_diag[l, h]],
                     key=lambda t: -dsh[t])
    print(f"diagonal {len(d_order)}, non-diagonal {len(s_order)}")

    p1 = sheet(blocks, d_order, meta, os.path.join(args.out_dir, "heads_diagonal.png"),
               f"DIAGONAL heads — {len(d_order)} of {L*H}   "
               f"(diag_share >= {args.min_diag})\n"
               f"at least {args.min_diag:.0%} of the attention lands on the query's OWN patch"
               f"  ·  mean past-offset block, log scale\n"
               f"label = layer·head and diag_share (uniform = {1/n:.3f}), most concentrated first",
               DIAG_C, ncol=15)
    p2 = sheet(blocks, s_order, meta, os.path.join(args.out_dir, "heads_nondiagonal.png"),
               f"NON-DIAGONAL heads — {len(s_order)} of {L*H}   "
               f"(diag_share < {args.min_diag})\n"
               f"attention is spread away from the query's own patch"
               f"  ·  mean past-offset block, log scale\n"
               f"label = layer·head and diag_share (uniform = {1/n:.3f}), most concentrated first",
               SPAT_C, ncol=15)
    for p in (p1, p2, os.path.join(args.out_dir, "head_types.csv")):
        print("wrote", p)


if __name__ == "__main__":
    main()
