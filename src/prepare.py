"""Build unified turn tables and conversation-level splits for AnnoMI and ESConv.

Output: data/processed/{annomi,esconv}_turns.parquet with one row per (merged) turn:
  dataset, conv_id, turn_idx, role ('user'|'counselor'), text, state (user turns),
  strategy (counselor turns), topic, quality, split.

Consecutive turns by the same speaker are merged. For merged counselor turns the
strategy of the LAST sub-turn is kept (it is the one immediately preceding the user
response). Splits are fixed here, before any modelling, and never changed afterwards.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
SEED = 20261102


def assign_splits(conv_ids, strata, frac=(0.6, 0.2, 0.2), seed=SEED):
    rng = np.random.default_rng(seed)
    split = {}
    df = pd.DataFrame({"conv_id": conv_ids, "stratum": strata}).drop_duplicates("conv_id")
    for _, g in df.groupby("stratum"):
        ids = g.conv_id.to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        n_tr, n_va = round(frac[0] * n), round(frac[1] * n)
        for i, c in enumerate(ids):
            split[c] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    return split


def prepare_annomi():
    s = pd.read_csv(RAW / "AnnoMI" / "AnnoMI-simple.csv").sort_values(["transcript_id", "utterance_id"])
    rows = []
    for tid, g in s.groupby("transcript_id"):
        idx = 0
        for who, grp in itertools.groupby(g.itertuples(), key=lambda r: r.interlocutor):
            grp = list(grp)
            text = " ".join(str(r.utterance_text) for r in grp)
            if who == "client":
                # merged client runs are label-consistent in this corpus (checked)
                state, strat = grp[-1].client_talk_type, None
            else:
                state, strat = None, grp[-1].main_therapist_behaviour
            rows.append(dict(dataset="annomi", conv_id=f"A{tid}", turn_idx=idx,
                             role="user" if who == "client" else "counselor",
                             text=text, state=state, strategy=strat,
                             topic=grp[0].topic.strip(), quality=grp[0].mi_quality))
            idx += 1
    df = pd.DataFrame(rows)
    split = assign_splits(df.conv_id, df.quality)
    df["split"] = df.conv_id.map(split)
    return df


def prepare_esconv():
    e = json.load(open(RAW / "Emotional-Support-Conversation" / "ESConv.json"))
    rows = []
    for ci, conv in enumerate(e):
        idx = 0
        for who, grp in itertools.groupby(conv["dialog"], key=lambda t: t["speaker"]):
            grp = list(grp)
            text = " ".join(t["content"].strip() for t in grp)
            strat = grp[-1]["annotation"].get("strategy") if who == "supporter" else None
            fb = [int(t["annotation"]["feedback"]) for t in grp if "feedback" in t["annotation"]]
            rows.append(dict(dataset="esconv", conv_id=f"E{ci}", turn_idx=idx,
                             role="user" if who == "seeker" else "counselor",
                             text=text, state=None, strategy=strat,
                             topic=conv["problem_type"].strip().lower(),
                             quality=conv["emotion_type"], situation=conv["situation"],
                             feedback=fb[-1] if fb else np.nan))
            idx += 1
    df = pd.DataFrame(rows)
    split = assign_splits(df.conv_id, df.topic.where(df.topic.map(df.drop_duplicates("conv_id").topic.value_counts()) >= 20, "other"))
    df["split"] = df.conv_id.map(split)
    return df


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("annomi", prepare_annomi), ("esconv", prepare_esconv)]:
        df = fn()
        df.to_parquet(OUT / f"{name}_turns.parquet")
        convs = df.drop_duplicates("conv_id").split.value_counts().to_dict()
        users = df[df.role == "user"].split.value_counts().to_dict()
        print(name, "conversations", convs, "user turns", users)
