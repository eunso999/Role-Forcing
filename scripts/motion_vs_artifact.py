"""Split frame-to-frame change into real motion and artifact.

The plain |frame[t+1] - frame[t]| metric cannot tell coherent motion from flicker:
both show up as pixel change.  A video that is visibly static but clean can score
the same as one that moves nicely, and a video full of artifacts scores HIGHER
than either.  So estimate optical flow, warp frame t forward with it, and split:

  motion    = mean |flow|                         -- how far content actually travels
  residual  = mean |frame[t+1] - warp(frame[t])|  -- change the flow CANNOT explain
  raw       = mean |frame[t+1] - frame[t]|        -- the old metric, for reference

Residual is the artifact proxy: flicker, popping and texture churn survive warping,
whereas a smooth pan is almost fully absorbed by it.  `flicker` is a second, flow-free
check -- temporal acceleration |f[t+1] - 2f[t] + f[t-1]| -- high for frame-to-frame
noise, low for steady movement, so it corroborates residual without sharing its
failure modes (flow estimation errors inflate residual but not flicker).

Usage:  python scripts/motion_vs_artifact.py <video.mp4> [<video.mp4> ...] [--stride N]
"""
import sys

import cv2
import imageio.v3 as iio
import numpy as np


def analyse(path, stride=5, max_pairs=180):
    v = iio.imread(path, plugin="pyav")
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in v[::stride]]
    n = min(len(g) - 1, max_pairs)
    h, w = g[0].shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    motion, resid, raw = [], [], []
    for i in range(n):
        a, b = g[i], g[i + 1]
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.2, 0)
        warped = cv2.remap(a, xx + fl[..., 0], yy + fl[..., 1],
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        motion.append(np.linalg.norm(fl, axis=-1).mean())
        resid.append(np.abs(b.astype(np.float32) - warped.astype(np.float32)).mean())
        raw.append(np.abs(b.astype(np.float32) - a.astype(np.float32)).mean())

    # flow-free artifact check: temporal acceleration
    f = np.asarray(g[:n + 1], np.float32)
    flick = np.abs(f[2:] - 2 * f[1:-1] + f[:-2]).mean() if len(f) > 2 else float("nan")
    return (np.asarray(motion), np.asarray(resid), np.asarray(raw), flick)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    stride = 5
    if "--stride" in sys.argv:
        stride = int(sys.argv[sys.argv.index("--stride") + 1])

    print(f"stride={stride} (연속 프레임쌍 기준)\n")
    print(f"{'video':<34} {'motion':>7} {'resid':>7} {'flicker':>8} {'raw':>7} "
          f"{'|  motion Q1→Q4':>22}")
    print("-" * 100)
    for p in args:
        m, r, raw, fl = analyse(p, stride)
        q = [m[i * len(m) // 4:(i + 1) * len(m) // 4].mean() for i in range(4)]
        name = p.split("/")[-2] if "/" in p else p
        print(f"{name:<34} {m.mean():7.3f} {r.mean():7.2f} {fl:8.2f} {raw.mean():7.2f} "
              f"|  " + " ".join(f"{x:5.2f}" for x in q))
