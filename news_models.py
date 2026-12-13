"""Shared preprocessing, a transparent keyword baseline, and data preparation."""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
TRAIN_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv"
TRAIN_MD5 = "b1a00f826fdfbd249f79597b59e1dc12"
TOKEN_PATTERN = r"(?u)\b\w\w+\b"
TOKEN_RE = re.compile(TOKEN_PATTERN)


def normalize_text(text):
    """Use the proposal's lowercasing and whitespace normalization; keep URLs/numbers."""
    return " ".join(str(text).lower().split())


def normalize_texts(texts):
    return [normalize_text(text) for text in texts]


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare_data(data_dir, seed=42, *, write_snapshot=True):
    """Download only the official training file. Do not open the official test set.

    Before splitting, discard conflicting-label exact normalized texts and collapse
    same-label duplicates, so identical inputs cannot cross the development split.
    All splitting decisions are independent of model predictions.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "train.csv"
    if not path.exists():
        urllib.request.urlretrieve(TRAIN_URL, path)
    content = path.read_bytes()
    if hashlib.md5(content).hexdigest() != TRAIN_MD5:
        raise ValueError("AG News train.csv checksum differs from the documented source.")
    df = pd.read_csv(path, header=None, names=["label_id", "title", "description"], keep_default_na=False)
    assert len(df) == 120_000 and set(df.label_id) == {1, 2, 3, 4}
    df["source_row"] = np.arange(len(df))  # zero-based row in official train.csv
    df["label"] = df.label_id.astype(int) - 1
    df["text"] = df.title + " " + df.description
    df["normalized"] = df.text.map(normalize_text)
    original_counts = df.label.value_counts().sort_index()
    empty = df.normalized.eq("")
    nonempty = df.loc[~empty].copy()
    label_counts = nonempty.groupby("normalized").label.nunique()
    conflict_keys = set(label_counts[label_counts > 1].index)
    conflict = nonempty.normalized.isin(conflict_keys)
    unambiguous = nonempty.loc[~conflict].copy()
    cleaned = unambiguous.drop_duplicates("normalized", keep="first").copy()
    train, val = train_test_split(cleaned, test_size=0.10, stratify=cleaned.label, random_state=seed)
    train, val = train.sort_values("source_row"), val.sort_values("source_row")
    assert set(train.normalized).isdisjoint(set(val.normalized))
    assert set(train.source_row).isdisjoint(set(val.source_row))
    assert len(train) + len(val) == len(cleaned)

    stats = {
        "source_url": TRAIN_URL, "source_md5": TRAIN_MD5,
        "source_sha256": hashlib.sha256(content).hexdigest(),
        "seed": seed, "validation_fraction": 0.10,
        "original_train_rows": len(df), "empty_rows_removed": int(empty.sum()),
        "conflicting_text_groups_removed": len(conflict_keys),
        "conflicting_rows_removed": int(conflict.sum()),
        "same_label_duplicate_rows_removed": len(unambiguous) - len(cleaned),
        "cleaned_rows": len(cleaned), "training_rows": len(train), "validation_rows": len(val),
        "exact_normalized_overlap_between_splits": 0,
        "official_test_rows_documented": 7600,
        "official_test_downloaded": False, "official_test_evaluated": False,
        "input": "title + single space + description (not full article body)",
        "normalization": "lowercase and collapse whitespace; regex tokens of >= 2 word characters",
        "deduplication_key": "lowercased, whitespace-normalized title + description",
        "per_class": {},
    }
    for idx, name in enumerate(LABELS):
        stats["per_class"][name] = {
            "original_train": int(original_counts[idx]),
            "training": int((train.label == idx).sum()),
            "validation": int((val.label == idx).sum()),
        }
    for name, frame in [("training", train), ("validation", val)]:
        lengths = frame.text.map(lambda t: len(TOKEN_RE.findall(normalize_text(t))))
        stats[name + "_token_length"] = {
            "mean": float(lengths.mean()), "median": float(lengths.median()),
            "min": int(lengths.min()), "max": int(lengths.max()),
        }
    split = pd.concat([
        train[["source_row", "label"]].assign(split="train"),
        val[["source_row", "label"]].assign(split="validation"),
    ]).sort_values("source_row")
    if write_snapshot:
        split.to_csv(data_dir / "split_manifest.csv", index=False)
        save_json(data_dir / "data_statistics.json", stats)
    return train, val, stats


class KeywordClassifier(ClassifierMixin, BaseEstimator):
    """Manually curated whole-token keywords, with no fitted feature weights.

    Each occurrence contributes one vote. Ties use training class frequency then
    fixed label order (World, Sports, Business, Sci/Tech). fit only records priors.
    """
    def __init__(self, keywords):
        self.keywords = keywords

    def fit(self, X, y):
        self.classes_ = np.arange(len(LABELS))
        self.counts_ = np.bincount(np.asarray(y, dtype=int), minlength=len(LABELS))
        self.priority_ = sorted(self.classes_, key=lambda i: (-self.counts_[i], i))
        self.keyword_sets_ = [set(self.keywords[name]) for name in LABELS]
        return self

    def decision_function(self, X):
        scores = []
        for text in X:
            counts = Counter(TOKEN_RE.findall(normalize_text(text)))
            scores.append([sum(counts[word] for word in words) for words in self.keyword_sets_])
        return np.asarray(scores, dtype=int)

    def predict(self, X):
        scores = self.decision_function(X)
        order = np.asarray(self.priority_)
        return order[np.argmax(scores[:, order], axis=1)]

    def explain(self, text):
        counts = Counter(TOKEN_RE.findall(normalize_text(text)))
        matches = {name: {w: counts[w] for w in sorted(words) if counts[w]}
                   for name, words in zip(LABELS, self.keyword_sets_)}
        scores = self.decision_function([text])[0]
        return {"matches": matches, "scores": dict(zip(LABELS, scores.tolist())),
                "no_match": bool(scores.max() == 0),
                "tie_at_maximum": bool((scores == scores.max()).sum() > 1),
                "tie_priority": [LABELS[i] for i in self.priority_]}


if __name__ == "__main__":
    # Training-only inspection before choosing and freezing keyword rules.
    root = Path(__file__).resolve().parent
    train, _, stats = prepare_data(root / "data")
    print(json.dumps(stats, indent=2))
    for idx, name in enumerate(LABELS):
        print("\nTRAINING EXAMPLES:", name)
        for text in train.loc[train.label == idx, "text"].sample(12, random_state=42):
            print(text[:300])
