#!/usr/bin/env python
"""Contact-sheet the heads that barely read the recent frames.

Every head turned out to spend real attention on the recent slots -- the flattest
group still averages ~13% -- which is why removing recent collapsed generation onto
the sink.  The exception is a small set of heads whose recent mass is under a few
percent.  This script isolates them and draws what they DO look at, so the group can
be characterised instead of assumed.

Each panel is that head's mean within-frame attention block over the PAST slots
(everything except the current block), pooled on the patch grid, log-scaled so the
off-diagonal structure is visible.  The title carries where the head's mass actually
goes: sink / memory / recent / current.

Usage:
  python scripts/plot_low_recent_heads.py --npz <attn_idx*.npz> --max_recent 0.05
"""
import argparse
import glob
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
ACCENT = "#2a78d6"
# sequential, one hue, light -> dark (magnitude encoding; never a rainbow)
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec",
                 "#3987e5", "#256abf", "#104281", "#0d366b"])


def load(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no files matched {pattern}")
    acc = None
    for f in files:
        z = np.load(f)
        b = z["blocks"].astype(np.float64)
        acc = b if acc is None else acc + b
    return acc / len(files), len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out_dir", default="attn_logs/low_recent")
    ap.add_argument("--max_recent", type=float, default=0.05)
    ap.add_argument("--layout", default="3,4,2,3",
                    help="frames per region: sink,memory,recent,new")
    ap.add_argument("--head_types", default="attn_logs/head_groups_sink0/head_types.csv")
    ap.add_argument("--ncol", type=int, default=8)
    args = ap.parse_args()

    n_sink, n_mem, n_rec, n_new = (int(v) for v in args.layout.split(","))
    blocks, n_prompt = load(args.npz)
    L, H, S = blocks.shape[:3]
    assert S == n_sink + n_mem + n_rec + n_new, (S, args.layout)

    mass = blocks.sum(axis=(3, 4))                       # [L, H, S]
    mass /= mass.sum(-1, keepdims=True)
    bounds = np.cumsum([0, n_sink, n_mem, n_rec, n_new])
    reg = {name: mass[:, :, bounds[i]:bounds[i + 1]].sum(-1)
           for i, name in enumerate(["sink", "mem", "recent", "new"])}

    ds = np.full((L, H), np.nan)
    if os.path.exists(args.head_types):
        import csv
        for r in csv.DictReader(open(args.head_types)):
            l, h = int(r["layer"]), int(r["head"])
            if l < L and h < H:
                ds[l, h] = float(r["diag_share"])

    sel = np.argwhere(reg["recent"] < args.max_recent)
    order = [tuple(x) for x in sel[np.argsort(reg["recent"][sel[:, 0], sel[:, 1]])]]
    print(f"{L}x{H} heads, {n_prompt} prompt(s); recent < {args.max_recent:.0%} -> {len(order)} heads")

    # where does the mass go instead?
    m = reg["recent"] < args.max_recent
    print("\n영역별 attention mass 평균")
    print(f"{'':14s} {'sink':>8} {'memory':>8} {'recent':>8} {'current':>8}")
    for label, mask in [("저-recent head", m), ("나머지 head", ~m)]:
        print(f"{label:14s} " + " ".join(
            f"{reg[k][mask].mean() * 100:7.2f}%" for k in ["sink", "mem", "recent", "new"]))
    print(f"\n저-recent head 의 layer 분포: " + ", ".join(
        f"L{l}:{c}" for l, c in zip(*np.unique([o[0] for o in order], return_counts=True))))
    if not np.isnan(ds).all():
        print(f"저-recent head 의 diag_share: 평균 {np.nanmean(ds[m]):.3f} "
              f"(나머지 {np.nanmean(ds[~m]):.3f})")

    os.makedirs(args.out_dir, exist_ok=True)
    past = slice(0, S - n_new)
    k = len(order)
    ncol = min(args.ncol, max(1, k))
    nrow = int(np.ceil(k / ncol))
    pw, fs = 1.85, 7.0
    # figure text stays ASCII: no Korean font is installed, and matplotlib would
    # silently render tofu boxes for every Hangul glyph
    title = (f"Heads that barely read the recent slots  "
             f"({k}/{L * H} heads, recent mass < {args.max_recent:.0%})\n"
             f"panel = mean within-frame attention over past slots (log scale)   "
             f"rows = query patch, cols = key patch")
    title_h = 0.34 + 0.24 * (title.count("\n") + 1)
    row_h = pw * 1.34
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * pw, nrow * row_h + title_h))
    fig.patch.set_facecolor(SURFACE)
    axes = np.atleast_1d(axes).ravel()
    for j, (l, h) in enumerate(order):
        ax = axes[j]
        b = blocks[l, h, past].mean(0)
        b = b / max(b.sum(), 1e-12)
        ax.imshow(b, cmap=SEQ, origin="upper", interpolation="nearest", aspect="auto",
                  norm=LogNorm(vmin=max(b.max() * 1e-3, 1e-12), vmax=max(b.max(), 1e-12)))
        lbl = f"L{l}h{h}  rec {reg['recent'][l, h] * 100:.1f}%"
        sub = (f"sink {reg['sink'][l, h] * 100:.0f} · mem {reg['mem'][l, h] * 100:.0f} · "
               f"cur {reg['new'][l, h] * 100:.0f}")
        if not np.isnan(ds[l, h]):
            sub += f"  |  ds {ds[l, h]:.2f}"
        ax.set_title(f"{lbl}\n{sub}", color=INK2, fontsize=fs, pad=2.5, linespacing=1.25)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(ACCENT); sp.set_linewidth(0.6)
    for j in range(k, axes.size):
        axes[j].set_visible(False)
    figH = nrow * row_h + title_h
    fig.suptitle(title, color=INK, fontsize=12, y=1 - 0.06 / figH, va="top")
    fig.subplots_adjust(left=0.006, right=0.994, bottom=0.008,
                        top=1 - title_h / figH, hspace=0.42, wspace=0.07)
    out = os.path.join(args.out_dir, "heads_low_recent.png")
    fig.savefig(out, dpi=125, facecolor=SURFACE)
    plt.close(fig)
    print(f"\nwrote {out}")

    np.savetxt(os.path.join(args.out_dir, "low_recent_heads.csv"),
               np.array([[l, h, reg["sink"][l, h], reg["mem"][l, h], reg["recent"][l, h],
                          reg["new"][l, h], ds[l, h]] for l, h in order]),
               delimiter=",", header="layer,head,sink,mem,recent,new,diag_share",
               fmt="%.6g", comments="")


if __name__ == "__main__":
    main()
