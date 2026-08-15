"""Does the video keep falling back to its opening frames?

Failure mode: generation collapses onto the sink -- the first frames, which stay in
the KV cache forever -- so the clip visibly returns to the beginning.  Neither the
motion nor the artifact metric catches this: a clip cycling A->B->A scores fine on
both, because the cycling itself is smooth, coherent movement.

  sink_sim   mean cosine similarity between every frame and the OPENING frames
             (centered, downsampled grayscale).  High = keeps resembling the start.
  late_sim   the same over the second half only, where drift should have made frames
             LEAST like the opening.  This is the sharp one -- a healthy clip decays,
             a collapsing one stays high.

A healthy long clip shows late_sim well below sink_sim and a monotone decay across
the quartile column.  A flat or rising tail is the collapse.
"""
import sys

import cv2
import imageio.v3 as iio
import numpy as np


def analyse(path, stride=5, size=(64, 36)):
    v = iio.imread(path, plugin="pyav")[::stride]
    g = np.asarray([cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), size).ravel()
                    for f in v], np.float32)
    g -= g.mean(1, keepdims=True)
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-8
    n = len(g)
    ref = g[:max(2, n // 20)].mean(0)                      # 앞 5% = sink 부근
    ref /= np.linalg.norm(ref) + 1e-8
    sim = g @ ref
    return sim.mean(), sim[n // 2:].mean(), sim


if __name__ == "__main__":
    print(f"{'video':<38} {'sink_sim':>9} {'late_sim':>9}   4분할 유사도 (감소해야 정상)")
    print("-" * 92)
    for p in sys.argv[1:]:
        s, l, sim = analyse(p)
        n = len(sim)
        q = [sim[i * n // 4:(i + 1) * n // 4].mean() for i in range(4)]
        print(f"{p.split('/')[-2]:<38} {s:9.3f} {l:9.3f}   " + " ".join(f"{x:6.3f}" for x in q))
