"""Build the blinded human-annotation sheet and its private key.

Usage: python src/make_annotation_sheet.py <ds> [n_contexts=40]
For n contexts: the human turn plus sample 0 of each variant x LLM, shuffled.
Writes annotation/<ds>_sheet.csv (what annotators see) and annotation/<ds>_key.csv (kept private).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from eval_stat import load_turns
from generate import history_text, select_contexts
from statmodels import build_prefixes

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ds = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    turns = load_turns(ds)
    ctx = select_contexts(build_prefixes(turns), 100).sample(n, random_state=21)
    gen = pd.concat([pd.read_json(p, lines=True) for p in (ROOT / "data/generated").glob(f"{ds}_*.jsonl")])
    gen = gen[gen["sample"] == 0].merge(ctx[["conv_id", "turn_idx"]])
    hum = ctx.assign(llm="human", model="H", target_state=None)[["conv_id", "turn_idx", "llm", "model", "target_state", "text"]]
    items = pd.concat([gen[hum.columns], hum], ignore_index=True)
    items = items.sample(frac=1, random_state=22).reset_index(drop=True)
    items["item_id"] = [f"{ds[:1].upper()}{i:04d}" for i in range(len(items))]
    items["prefix"] = [history_text(turns, ds, r.conv_id, r.turn_idx) for r in items.itertuples()]
    out = ROOT / "annotation"
    out.mkdir(exist_ok=True)
    sheet = items[["item_id", "prefix", "text"]].rename(columns={"text": "candidate_turn"})
    for c in ("state", "mixed", "relevance_1to3", "contradiction_yn", "ai_like_yn", "notes"):
        sheet[c] = ""
    sheet.to_csv(out / f"{ds}_sheet.csv", index=False)
    items[["item_id", "conv_id", "turn_idx", "llm", "model", "target_state"]].to_csv(out / f"{ds}_key.csv", index=False)
    print(len(sheet), "items")
