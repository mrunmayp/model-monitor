"""The statistics. Plain functions on lists and arrays: no database, no web framework.

Quality:  latency percentiles, accuracy with its uncertainty, calibration error (ECE)
Drift:    PSI (population stability index) and the KS test, current window vs reference window
"""

from collections import Counter

import numpy as np
from scipy import stats

MIN_CURRENT = 30  # with fewer predictions than this we don't judge drift
MIN_REFERENCE = 100
PSI_MODERATE, PSI_MAJOR = 0.10, 0.25  # the usual rule-of-thumb limits
DROP_MODERATE, DROP_MAJOR = 0.02, 0.05  # accuracy lost, as a share (0.05 = 5 points)
FALSE_ALARM_RATE = 0.001  # wanted chance that one check calls pure noise "drift"
MAX_CATEGORIES = 20


# ---------- Quality ----------


def summarize(labels, confidences, latencies, true_labels) -> dict:
    """Metrics for one time window. A true label (or latency) is None when it isn't known."""
    known = [i for i, t in enumerate(true_labels) if t is not None]
    correct = np.array([labels[i] == true_labels[i] for i in known], dtype=float)
    confidence = np.array([confidences[i] for i in known], dtype=float)
    latency = [x for x in latencies if x is not None]
    low, high = wilson_interval(correct.sum(), len(correct))
    p50, p95 = np.percentile(latency, [50, 95]) if latency else (None, None)
    return {
        "predictions": len(labels),
        "labeled": len(known),
        "latency_p50_ms": _round(p50, 2),
        "latency_p95_ms": _round(p95, 2),
        "mean_confidence": _round(np.mean(confidences) if len(confidences) else None),
        "accuracy": _round(correct.mean() if known else None),
        "accuracy_low": _round(low),
        "accuracy_high": _round(high),
        "ece": _round(calibration_error(confidence, correct)),
        # Positive = the model claims more than it delivers
        "overconfidence": _round((confidence - correct).mean() if known else None),
        "label_share": {k: _round(c / len(labels)) for k, c in sorted(Counter(labels).items())},
    }


def wilson_interval(successes: float, n: int, z: float = 1.96):
    """95% interval for a proportion: 9 right out of 10 is much less certain than 900 of 1000."""
    if n == 0:
        return None, None
    p = successes / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return max(0.0, center - half), min(1.0, center + half)


def calibration_error(confidence, correct, bins: int = 10) -> float | None:
    """ECE: split predictions into confidence bins; in each, compare the average confidence
    with the share that was right; average the gaps, weighted by bin size."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, float)
    if len(confidence) == 0:
        return None
    which = np.minimum((confidence * bins).astype(int), bins - 1)  # confidence 1.0 -> last bin
    gaps = np.bincount(which, weights=confidence - correct, minlength=bins)
    return float(np.abs(gaps).sum() / len(confidence))


# ---------- Drift ----------


def compare(reference: list, current: list) -> dict:
    """Has one feature's distribution changed? Values are numbers, text, or None (missing)."""
    ref_counts, cur_counts = _bin_counts(reference, current)
    n, m = len(reference), len(current)
    result = {"psi": None, "psi_noise_limit": None, "ks": None, "ks_p_value": None}
    if n < MIN_REFERENCE or m < MIN_CURRENT:
        return result | {"level": "not_enough_data"}

    psi_value = psi(ref_counts, cur_counts)
    limit = psi_noise_limit(len(ref_counts), n, m)
    if psi_value <= max(limit, PSI_MODERATE):
        level = "stable"
    else:
        level = "major" if psi_value > PSI_MAJOR else "moderate"
    result |= {"psi": _round(psi_value), "psi_noise_limit": _round(limit), "level": level}

    ref_numbers, cur_numbers = _numbers(reference), _numbers(current)
    if ref_numbers and cur_numbers:
        ks = stats.ks_2samp(ref_numbers, cur_numbers, method="asymp")
        result |= {"ks": _round(ks.statistic), "ks_p_value": float(ks.pvalue)}
    return result


def accuracy_drop(reference: list, current: list) -> dict:
    """Is the model right less often than in the reference? Values: True, False, None (unknown).

    Fisher's exact test gives the chance of a drop this big if nothing had really changed.
    Like PSI, it takes both: too big to be luck, and big enough to matter.
    """
    ref, cur = _known(reference), _known(current)
    result = {"reference": None, "current": None, "drop": None, "p_value": None}
    if len(ref) < MIN_REFERENCE or len(cur) < MIN_CURRENT:
        return result | {"level": "not_enough_data"}
    ref_right, cur_right = sum(ref), sum(cur)
    drop = ref_right / len(ref) - cur_right / len(cur)
    table = [[ref_right, len(ref) - ref_right], [cur_right, len(cur) - cur_right]]
    p_value = float(stats.fisher_exact(table, alternative="greater").pvalue)
    if p_value >= FALSE_ALARM_RATE or drop < DROP_MODERATE:
        level = "stable"
    else:
        level = "major" if drop >= DROP_MAJOR else "moderate"
    return {
        "reference": _round(ref_right / len(ref)),
        "current": _round(cur_right / len(cur)),
        "drop": _round(drop),
        "p_value": p_value,
        "level": level,
    }


def psi(ref_counts, cur_counts) -> float:
    """Sum over bins of (current share - reference share) * ln(current share / reference share).
    0 = identical. Adding 0.5 to every count avoids ln(0) when a bin is empty on one side."""
    ref, cur = np.asarray(ref_counts, float) + 0.5, np.asarray(cur_counts, float) + 0.5
    ref, cur = ref / ref.sum(), cur / cur.sum()
    return float(((cur - ref) * np.log(cur / ref)).sum())


def psi_noise_limit(bins: int, n: int, m: int) -> float:
    """The PSI that pure chance stays below 99.9% of the time.

    Two samples from the SAME distribution never match exactly, so PSI is never 0. Without
    drift, PSI / (1/n + 1/m) approximately follows a chi-square distribution with bins-1 degrees
    of freedom, so small windows need a higher limit than the usual 0.1.
    """
    if bins < 2:
        return 0.0
    return float(stats.chi2.ppf(1 - FALSE_ALARM_RATE, bins - 1) * (1 / n + 1 / m))


def _bin_counts(reference: list, current: list):
    """Count both samples in the same bins, which come from the reference."""
    has_text = any(isinstance(v, str) for v in reference)
    distinct = set(_numbers(reference))
    if has_text or len(distinct) <= 10:
        # Categories (or a number with few values): one bin per common value, one for the rest
        common = {v for v, _ in Counter(reference).most_common(MAX_CATEGORIES)}

        def to_bin(v):
            return v if v in common else "(other)"
    else:
        # Numbers: 10 bins that each hold about 10% of the reference
        edges = np.unique(np.quantile(_numbers(reference), np.linspace(0.1, 0.9, 9)))

        def to_bin(v):
            return int(np.searchsorted(edges, v))

    # Missing values, and values of a type the reference never had (a number that became text),
    # get bins of their own: both usually mean a broken data pipeline.
    known_types = {isinstance(v, str) for v in reference if v is not None}

    def full_bin(v):
        if v is None:
            return "(missing)"
        return to_bin(v) if isinstance(v, str) in known_types else "(new type)"

    ref_counter = Counter(map(full_bin, reference))
    cur_counter = Counter(map(full_bin, current))
    bins = list(ref_counter | cur_counter)
    return [ref_counter[b] for b in bins], [cur_counter[b] for b in bins]


def _known(values: list) -> list:
    return [v for v in values if v is not None]


def _numbers(values: list) -> list:
    return [v for v in values if v is not None and not isinstance(v, str)]


def _round(value, digits: int = 4):
    return None if value is None else round(float(value), digits)
