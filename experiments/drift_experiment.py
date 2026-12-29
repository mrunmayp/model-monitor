"""How fast does the monitor notice each problem, and how often does it cry wolf?

Needs the predictions from collect.py. Each trial:
  1. splits the normal predictions at random: 1,000 as reference, 1,000 for the stream;
  2. fills the window with 200 normal predictions;
  3. lets the problem start, and checks the last 200 predictions after every 20 new ones.
The delay is how many predictions came in after the problem started, up to the first alarm.
  python experiments/drift_experiment.py
"""

import json
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "server"))
from monitor_server import metrics  # noqa: E402

TRIALS, REFERENCE, WINDOW, STEP, LENGTH = 200, 1000, 200, 20, 400
FEATURES = ("n_words", "avg_word_len", "tokens_per_word")
INPUT_SIGNALS = (*FEATURES, "confidence", "label")  # these need no true labels


def load(name: str) -> list[dict]:
    path = HERE / "data" / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def stream(scenario: str, held_out: list[int], pools: dict, rng: random.Random) -> list[dict]:
    """LENGTH predictions made after the problem started."""
    normal = pools["normal"]
    if scenario == "no_problem":
        return [normal[i] for i in held_out[WINDOW : WINDOW + LENGTH]]
    if scenario in ("typos", "cut_off"):  # the same held-out sentences, damaged
        return [pools[scenario][i] for i in held_out[WINDOW : WINDOW + LENGTH]]
    if scenario == "more_positive":  # 90% of the texts are positive instead of about 56%
        by_label = {"positive": [], "negative": []}
        for i in held_out[WINDOW:]:
            by_label[normal[i]["true_label"]].append(normal[i])
        return [
            rng.choice(by_label["positive" if rng.random() < 0.9 else "negative"])
            for _ in range(LENGTH)
        ]
    if scenario == "meaning_changed":  # same inputs, but 20% of the right answers are now others
        other = {"positive": "negative", "negative": "positive"}
        rows = [normal[i] for i in held_out[WINDOW : WINDOW + LENGTH]]
        return [
            r | {"true_label": other[r["true_label"]]} if rng.random() < 0.2 else r for r in rows
        ]
    return rng.sample(pools[scenario], LENGTH)


def check(signal: str, reference: list[dict], window: list[dict]) -> tuple[bool, bool]:
    """(our alarm, alarm of the usual PSI > 0.1 rule)"""
    if signal == "accuracy":
        right = [[r["label"] == r["true_label"] for r in rows] for rows in (reference, window)]
        return metrics.accuracy_drop(*right)["level"] in ("moderate", "major"), False
    if signal in FEATURES:
        values = [[r["features"][signal] for r in rows] for rows in (reference, window)]
    else:
        values = [[r[signal] for r in rows] for rows in (reference, window)]
    result = metrics.compare(*values)
    return result["level"] in ("moderate", "major"), result["psi"] > metrics.PSI_MODERATE


def run(scenario: str, trials: range) -> dict:
    """Raw results of some trials. Trials are split into small jobs to keep every CPU core busy."""
    files = {"normal", scenario} & {"normal", "typos", "cut_off", "long_reviews", "tweets"}
    pools = {name: load(name) for name in files}
    normal = pools["normal"]
    delays = {signal: [] for signal in (*INPUT_SIGNALS, "accuracy")}  # one delay per alarm
    first_input, simple_alarm, right, total = [], 0, 0, 0
    for trial in trials:
        rng = random.Random(trial)
        order = rng.sample(range(len(normal)), len(normal))
        reference, held_out = [normal[i] for i in order[:REFERENCE]], order[REFERENCE:]
        after = stream(scenario, held_out, pools, rng)
        rows = [normal[i] for i in held_out[:WINDOW]] + after
        right += sum(r["label"] == r["true_label"] for r in after)
        total += len(after)

        waiting, simple, first = list(delays), False, {}
        for seen in range(STEP, LENGTH + 1, STEP):
            window = rows[seen : seen + WINDOW]
            for signal in list(waiting):
                ours, usual = check(signal, reference, window)
                simple |= usual
                if ours:
                    first[signal] = seen
                    waiting.remove(signal)
        for signal, seen in first.items():
            delays[signal].append(seen)
        inputs = [seen for signal, seen in first.items() if signal in INPUT_SIGNALS]
        first_input += [min(inputs)] if inputs else []
        simple_alarm += simple
    return {
        "right": right,
        "total": total,
        "simple": simple_alarm,
        "delays": delays | {"any_input": first_input},
    }


def merge(parts: list[dict]) -> dict:
    delays = {s: summary([d for p in parts for d in p["delays"][s]]) for s in parts[0]["delays"]}
    return {
        "accuracy": sum(p["right"] for p in parts) / sum(p["total"] for p in parts),
        "simple_rule_alarms": sum(p["simple"] for p in parts) / TRIALS,
        "any_input_signal": delays.pop("any_input"),
        "signals": delays,
    }


def summary(delays: list[int]) -> dict:
    return {
        "found": len(delays) / TRIALS,
        "median_delay": statistics.median(delays) if delays else None,
    }


SCENARIOS = (
    "no_problem", "typos", "cut_off", "long_reviews", "tweets", "more_positive", "meaning_changed",
)  # fmt: skip

if __name__ == "__main__":
    chunks = [range(i, i + 20) for i in range(0, TRIALS, 20)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = {name: [pool.submit(run, name, c) for c in chunks] for name in SCENARIOS}
        results = {name: merge([j.result() for j in parts]) for name, parts in jobs.items()}
    (HERE / "drift_results.json").write_text(json.dumps(results, indent=2) + "\n")

    def cell(s):
        return f"{s['found']:.1%} / {s['median_delay']:.0f}" if s["median_delay"] else "0%"

    print(f"{TRIALS} trials. Cells: share of trials with an alarm / median delay in predictions")
    columns = ["any_input_signal", *INPUT_SIGNALS, "accuracy"]
    print(f"{'':16}{'model acc.':>11}" + "".join(f"{c:>18}" for c in columns))
    for name, r in results.items():
        cells = [cell(r["any_input_signal"])] + [cell(r["signals"][c]) for c in columns[1:]]
        print(f"{name:16}{r['accuracy']:>11.1%}" + "".join(f"{c:>18}" for c in cells))
    print(f"no_problem, usual PSI > 0.1 rule: {results['no_problem']['simple_rule_alarms']:.1%}")
