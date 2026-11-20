"""Supervised AnnoMI talk-type classifier: mpnet embeddings of (client text, preceding counselor text)
+ multinomial logistic regression, trained on train conversations, tuned on val, reported on test.

Used to read the *realized* state of generated client utterances. Saved to models/annomi_textclf.joblib.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, str(Path(__file__).parent))
from statmodels import build_prefixes

ROOT = Path(__file__).resolve().parents[1]
_ST = None


def embed(texts):
    global _ST
    if _ST is None:
        _ST = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
    return _ST.encode(list(texts), batch_size=64, normalize_embeddings=True)


def features(text, last_couns):
    return np.hstack([embed(text), embed(last_couns)])


class TextStateClassifier:
    def __init__(self, path=ROOT / "models/annomi_textclf.joblib"):
        self.clf = joblib.load(path)

    def predict_proba(self, text, last_couns):
        return self.clf.predict_proba(features(text, last_couns))


if __name__ == "__main__":
    t = pd.read_parquet(ROOT / "data/processed/annomi_turns.parquet")
    P = build_prefixes(t)
    X = {s: features(P[P.split == s].text, P[P.split == s].last_couns) for s in ("train", "val", "test")}
    y = {s: P[P.split == s].y.to_numpy() for s in ("train", "val", "test")}
    best = None
    for C in (0.1, 0.3, 1, 3, 10):
        for cw in (None, "balanced"):
            clf = LogisticRegression(C=C, class_weight=cw, max_iter=5000).fit(X["train"], y["train"])
            f = f1_score(y["val"], clf.predict(X["val"]), average="macro")
            print(C, cw, round(f, 4))
            if best is None or f > best[0]:
                best = (f, C, cw)
    f, C, cw = best
    clf = LogisticRegression(C=C, class_weight=cw, max_iter=5000).fit(np.vstack([X["train"], X["val"]]), np.concatenate([y["train"], y["val"]]))
    pred = clf.predict(X["test"])
    rep = classification_report(y["test"], pred, output_dict=True)
    print(classification_report(y["test"], pred))
    print(pd.crosstab(pd.Series(y["test"], name="human"), pd.Series(pred, name="clf")))
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(clf, ROOT / "models/annomi_textclf.joblib")
    (ROOT / "results/annomi").mkdir(parents=True, exist_ok=True)
    conf = pd.crosstab(pd.Series(y["test"], name="human"), pd.Series(pred, name="clf"), normalize="index")
    json.dump(dict(C=C, class_weight=cw, val_macro_f1=f, test_macro_f1=rep["macro avg"]["f1-score"],
                   test_accuracy=rep["accuracy"], test_confusion_row_norm=conf.round(4).to_dict()),
              open(ROOT / "results/annomi/textclf_validation.json", "w"), indent=1)
