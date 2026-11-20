"""LLM-label every human user turn with the dataset codebook.

Usage: python src/label_human.py esconv qwen7b
ESConv: a fixed random half of conversations per split is labeled (compute budget); these labels are the behavioral states for all downstream modelling.
AnnoMI: the corpus has human labels; LLM labels here only measure labeler validity.
Output: data/labels/{ds}_user_states[_{model}].parquet
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from codebooks import LETTERS, labeler_system, labeler_user
from llm import LM
from statmodels import build_prefixes

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ds, key = sys.argv[1], sys.argv[2]
    t = pd.read_parquet(ROOT / "data/processed" / f"{ds}_turns.parquet")
    if ds == "esconv":
        # labeling budget: a fixed random half of the conversations within each split
        convs = t.drop_duplicates("conv_id")[["conv_id", "split"]]
        keep = convs.groupby("split", group_keys=False).sample(frac=0.5, random_state=5).conv_id
        t = t[t.conv_id.isin(keep)]
    P = build_prefixes(t.assign(state=t.get("state")))
    lm = LM(key)
    letters = LETTERS[ds]
    lm.start_scoring(labeler_system(ds), list(letters))
    rows, t0 = [], time.time()
    for i, r in enumerate(P.itertuples()):
        p, z = lm.score(labeler_user(ds, r.last_couns, r.text))
        rows.append(dict(conv_id=r.conv_id, turn_idx=r.turn_idx, label=letters[max(p, key=p.get)],
                         letter_mass=z, **{f"p_{letters[L]}": v for L, v in p.items()}))
        if i % 500 == 0:
            print(i, len(P), f"{time.time() - t0:.0f}s", flush=True)
    out = ROOT / "data/labels"
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if (ds == "esconv" and key == "qwen7b") else f"_{key}"
    pd.DataFrame(rows).to_parquet(out / f"{ds}_user_states{suffix}.parquet")
    print("done", len(rows), f"{time.time() - t0:.0f}s")
