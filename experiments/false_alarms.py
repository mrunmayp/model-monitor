"""How often does each rule report drift when there is none? And does it still catch real drift?

Draws the reference and the current window from the SAME distribution many times and counts
alarms; then shifts the current window by half a standard deviation and counts detections.
  python experiments/false_alarms.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "server"))
from monitor_server import metrics  # noqa: E402

TRIALS, REFERENCE = 2000, 1000
SIZES = (50, 100, 200, 500, 1000)


def rates(size: int, shift: float) -> tuple[float, float]:
    rng = np.random.default_rng([size, int(shift * 10)])  # own random numbers for each job
    simple = ours = 0
    for _ in range(TRIALS):
        reference = rng.normal(0, 1, REFERENCE).tolist()
        result = metrics.compare(reference, rng.normal(shift, 1, size).tolist())
        simple += result["psi"] > metrics.PSI_MODERATE
        ours += result["level"] != "stable"
    return simple / TRIALS, ours / TRIALS


if __name__ == "__main__":  # needed on Windows, where each worker process imports this file
    with ProcessPoolExecutor(max_workers=5) as pool:
        no_drift = pool.map(rates, SIZES, [0.0] * len(SIZES))
        drifted = pool.map(rates, SIZES, [0.5] * len(SIZES))
        print(f"{TRIALS} trials per row, reference = {REFERENCE} predictions")
        print("window | false alarms: PSI>0.1   ours | 0.5 sd shift found: PSI>0.1   ours")
        for size, (fa_simple, fa_ours), (hit_simple, hit_ours) in zip(
            SIZES, no_drift, drifted, strict=True
        ):
            alarms = f"{fa_simple:21.2%} {fa_ours:6.2%}"
            print(f"{size:6} | {alarms} | {hit_simple:27.1%} {hit_ours:6.1%}")
