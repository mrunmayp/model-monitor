"""Run the compressed sentiment model on normal and on changed inputs; save its predictions.

Uses the model from the compression project, so run it with that project's Python:
  ..\\model-compression\\.venv\\Scripts\\python.exe experiments\\collect.py
Output: experiments/data/<name>.jsonl, one prediction per line. Then run drift_experiment.py.
"""

import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
COMPRESSION = Path(os.environ.get("COMPRESSION_DIR", HERE.parents[1] / "model-compression"))
MODEL = COMPRESSION / "models" / "heads50_onnx_int8"
LABELS = ["negative", "positive"]
MAX_CHARS = 1000  # the sentiment API's limit


def sst2() -> list[tuple[str, int]]:
    """The 2,000 sentences the compression project held out: never used to train the model."""
    from data import load_sst2

    return [(r["sentence"].strip(), r["label"]) for r in load_sst2()["dev"]]


def typo(word: str, rng: random.Random) -> str:
    """Swap two neighbouring letters."""
    if len(word) < 3:
        return word
    i = rng.randrange(len(word) - 1)
    return word[:i] + word[i + 1] + word[i] + word[i + 2 :]


def typos():
    """30% of the words get a typo."""
    rng = random.Random(0)
    return [
        (" ".join(typo(w, rng) if rng.random() < 0.3 else w for w in text.split()), label)
        for text, label in sst2()
    ]


def cut_off():
    """A bug upstream: only the first 3 words of each text reach the model."""
    return [(" ".join(text.split()[:3]), label) for text, label in sst2()]


def long_reviews():
    """Also movie reviews, but whole ones instead of single sentences (IMDB)."""
    from datasets import load_dataset

    rows = load_dataset("stanfordnlp/imdb", split="test").shuffle(seed=0).select(range(1000))
    return [(r["text"][:MAX_CHARS].strip(), r["label"]) for r in rows]


def tweets():
    """Another kind of text. Neutral tweets are left out: the model only knows two classes."""
    from datasets import load_dataset

    rows = load_dataset("cardiffnlp/tweet_eval", "sentiment", split="test")
    rows = rows.filter(lambda r: r["label"] != 1).shuffle(seed=0).select(range(1000))
    return [(r["text"].strip(), r["label"] // 2) for r in rows]


SOURCES = {
    "normal": sst2, "typos": typos, "cut_off": cut_off,
    "long_reviews": long_reviews, "tweets": tweets,
}  # fmt: skip


def collect(name: str) -> str:
    sys.path.insert(0, str(COMPRESSION / "src"))
    import numpy as np
    import torch

    torch.set_num_threads(2)  # five processes share the CPU
    from predictors import load_predictor

    predictor = load_predictor(MODEL, "cpu")
    right, lines = 0, []
    rows = SOURCES[name]()
    for text, true in rows:
        logits = predictor.logits([text])[0]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        label, words = int(probs.argmax()), text.split()
        right += label == true
        prediction = {
            "label": LABELS[label],
            "confidence": round(float(probs.max()), 4),
            "true_label": LABELS[true],
            "features": {
                "n_words": len(words),
                "avg_word_len": round(sum(map(len, words)) / len(words), 3),
                # Words BERT doesn't know are split into pieces, so typos and slang raise this
                "tokens_per_word": round(len(predictor.tokenizer.tokenize(text)) / len(words), 3),
            },
        }
        lines.append(json.dumps(prediction))
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"{name:13} {len(rows)} texts, accuracy {right / len(rows):.1%}"


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=5) as pool:
        for line in pool.map(collect, SOURCES):
            print(line)
