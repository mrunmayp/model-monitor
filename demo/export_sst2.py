"""Write the 872 SST-2 test sentences with their true labels to demo/sst2.jsonl.

Uses the dataset the compression project already downloaded, so run it with that project's Python:
  ..\\model-compression\\.venv\\Scripts\\python.exe demo\\export_sst2.py
"""

import json
from pathlib import Path

from datasets import load_dataset

rows = load_dataset("nyu-mll/glue", "sst2")["validation"]
path = Path(__file__).with_name("sst2.jsonl")
with path.open("w", encoding="utf-8") as f:
    for row in rows:
        label = ["negative", "positive"][row["label"]]
        f.write(json.dumps({"text": row["sentence"].strip(), "label": label}) + "\n")
print(f"{len(rows)} sentences -> {path}")
