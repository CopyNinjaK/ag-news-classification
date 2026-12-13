"""Final evaluation, invoked by run_final.py test after validation selection."""
from pathlib import Path
import hashlib
import json
from urllib.request import urlopen
import joblib
import numpy as np
import pandas as pd
import sklearn
from news_models import LABELS, normalize_text, save_json
from run_experiments import explanation
from run_final import (RULE, LR, NB, ROOT, DATA, TEST_URL, TEST_MD5, sha, choose,
                       build, fit_model, evaluate, prediction_frame, write_tables)


def read_test():
    path = DATA / "test.csv"
    if not path.exists():
        with urlopen(TEST_URL, timeout=60) as response:
            content = response.read()
        if hashlib.md5(content).hexdigest() != TEST_MD5:
            raise ValueError("Unexpected test download. Check the AG News URL.")
        with path.open("xb") as f:
            f.write(content)
    if hashlib.md5(path.read_bytes()).hexdigest() != TEST_MD5:
        raise ValueError("Local test.csv checksum mismatch")
    frame = pd.read_csv(path, header=None, names=["label_id", "title", "description"], keep_default_na=False)
    frame["label"] = frame.label_id - 1
    if frame.label.value_counts().to_dict() != dict.fromkeys(range(4), 1900):
        raise ValueError("Unexpected test label distribution")
    frame["source_row"] = np.arange(len(frame))
    frame["text"] = frame.title + " " + frame.description
    frame["normalized"] = frame.text.map(normalize_text)
    return frame


def check_lock(root, config):
    metrics = root / "validation" / "metrics.csv"
    files = {ROOT / k: v for k, v in config["code_sha256"].items()}
    files.update({metrics: config["metrics_sha256"], DATA / "train.csv": config["train_sha256"],
                  ROOT / "keywords.json": config["keywords_sha256"]})
    for file, expected in files.items():
        if sha(file) != expected:
            raise ValueError(f"{file} changed since validation")
    scores = pd.read_csv(metrics, float_precision="round_trip").to_dict("records")
    if choose(scores) != config["selected"] or sklearn.__version__ != config["sklearn"]:
        raise ValueError("Selection or scikit-learn version changed")


def final_test(root, config, train, val, keywords):
    check_lock(root, config)
    out = root / "test"
    models = root / "models"
    if out.exists() or models.exists():
        raise FileExistsError("Existing evaluation. Use a fresh --output for a separate reproduction.")
    full = pd.concat([train, val]).sort_values("source_row")
    if len(full) != 119827 or not full.normalized.is_unique:
        raise ValueError("Unexpected final training corpus")
    models.mkdir()
    fit_times = {}
    for family, rep in config["selected"].items():
        print("Refitting", family, rep, len(full), flush=True)
        model = build(family, rep, keywords)
        fit_times[family] = fit_model(model, full)
        path = models / f"{family}.joblib"
        joblib.dump(model, path, compress=3)
        probe = full.text.iloc[:100].tolist()
        np.testing.assert_array_equal(model.predict(probe), joblib.load(path).predict(probe))
        del model
    save_json(models / "fit_times.json", fit_times)
    print("All configurations fitted. Checking official test data.", flush=True)
    score(root, config, full, fit_times)


def score(root, config, full, fit_times):
    test = read_test()
    out = root / "test"
    out.mkdir()
    preds = prediction_frame(test)
    # Flag overlap for transparency. Every official test row stays in the primary score.
    preds["seen_exact_text"] = test.normalized.isin(full.normalized)
    audit = dict(test_url=TEST_URL, test_sha256=sha(DATA / "test.csv"), test_md5=TEST_MD5,
                 selection_sha256=sha(root / "selection.json"), evaluation_sha256=sha(Path(__file__)),
                 train_rows=len(full), test_rows=len(test), class_counts=test.label.value_counts().sort_index().tolist(),
                 test_rows_seen_in_training=int(preds.seen_exact_text.sum()),
                 duplicate_test_rows_after_first=int(test.normalized.duplicated().sum()),
                 test_rows_excluded=0, labels=LABELS, model_sha256={})
    rows, classes, examples = [], [], []
    for family, rep in config["selected"].items():
        path = root / "models" / f"{family}.joblib"
        model = joblib.load(path)
        audit["model_sha256"][family] = sha(path)
        rows.append(evaluate(out, family, family, rep, model, fit_times[family], test, preds, classes))
        if family == RULE:
            scores = model.decision_function(test.text.tolist())
            preds["no_keyword"] = (scores.max(axis=1) == 0)
            audit["no_match_rows"] = int(preds.no_keyword.sum())
            audit["fallback_order"] = [LABELS[i] for i in model.priority_]
            audit["rule_fit_note"] = "Class counts only. No comparable manual authoring time."
        del model
    write_tables(out, rows, classes, preds)
    save_json(out / "audit.json", audit)
    # Use the same examples for every classifier, chosen by source order.
    ids = [int(preds.index[preds.true_label == label][0]) for label in LABELS]
    for src, dst in [("Business", "Sci/Tech"), ("Sci/Tech", "Business")]:
        ids.extend(preds.index[(preds.true_label == src) & (preds[LR] == dst)][:2].tolist())
    for family in config["selected"]:
        model = joblib.load(root / "models" / f"{family}.joblib")
        for idx in dict.fromkeys(ids):
            sentence = test.text.iloc[idx]
            examples.append(dict(model=family, source_row=idx, text=sentence,
                                 truth=preds.true_label.iloc[idx], prediction=preds[family].iloc[idx],
                                 evidence=explanation(model, family, sentence)))
        del model
    save_json(out / "explanations.json", examples)
    print("Official test evaluation complete:", out)
