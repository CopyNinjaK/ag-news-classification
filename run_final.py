"""Run the AG News validation comparison, then refit and score the frozen models."""
import argparse
import hashlib
import json
import platform
import time
import warnings
from pathlib import Path
from urllib.request import urlopen

from run_experiments import make_models, explanation
from news_models import LABELS, normalize_text, prepare_data, save_json
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TEST_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv"
TEST_MD5 = "d52ea96a97a2d943681189a97654912d"
SEED = 42
NB, LR, RULE = "naive_bayes", "logistic_regression", "rule_based"
REPS = ("count", "tfidf")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(family, rep, keywords):
    """Swap only the vectorizer. Each estimator is newly constructed."""
    models = make_models(keywords, SEED)
    model = models[family]
    if family != RULE:
        vector = models[{"count": NB, "tfidf": LR}[rep]].named_steps["vectorizer"]
        model.set_params(vectorizer=vector)
    return model


def choose(rows):
    # Compare raw (unrounded) values within each classifier, prefer Count on exact ties.
    configs = {RULE: "keywords"}
    for family in (NB, LR):
        candidates = [r for r in rows if r["family"] == family]
        if sorted(r["representation"] for r in candidates) != sorted(REPS):
            raise ValueError("Incomplete feature comparison")
        best = max(candidates, key=lambda r: (r["macro_f1"], r["accuracy"], r["representation"] == "count"))
        configs[family] = best["representation"]
    return configs


def fit_model(model, train):
    texts, y = train.text.tolist(), train.label.to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        start = time.perf_counter()
        model.fit(texts, y)
        return time.perf_counter() - start


def predict_timed(model, texts):
    first = model.predict(texts)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        repeat = model.predict(texts)
        times.append(time.perf_counter() - start)
        np.testing.assert_array_equal(first, repeat)
    return first, times


def evaluate(out, key, family, rep, model, seconds, frame, predictions, classes):
    pred, times = predict_timed(model, frame.text.tolist())
    y = frame.label.to_numpy()
    predictions[key] = np.array(LABELS)[pred]
    report = classification_report(y, pred, labels=range(4), target_names=LABELS,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(4))
    np.testing.assert_array_equal(cm.sum(axis=1), np.bincount(y, minlength=4))
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(
        out / f"{key}_confusion_matrix.csv", index_label="true_label")
    classes.extend({"model": key, "class": name, **report[name]} for name in LABELS)
    row = dict(model=key, family=family, representation=rep, rows=len(y),
               correct=int((pred == y).sum()), accuracy=float((pred == y).mean()),
               macro_f1=report["macro avg"]["f1-score"], macro_precision=report["macro avg"]["precision"],
               macro_recall=report["macro avg"]["recall"], fit_seconds=None if family == RULE else seconds,
               prediction_median_seconds=float(np.median(times)),
               features=sum(map(len, model.keywords.values())) if family == RULE
               else len(model.named_steps["vectorizer"].vocabulary_))
    clf = None if family == RULE else model.named_steps["classifier"]
    save_json(out / f"{key}_details.json", dict(report=report, prediction_seconds=times,
              iterations=clf.n_iter_.tolist() if family == LR else None,
              classifier=clf.get_params() if clf else None))
    print(f"{key} {rep}: accuracy {row['accuracy']:.6f}, macro-F1 {row['macro_f1']:.6f}, fit {seconds:.3f}s", flush=True)
    return row


def prediction_frame(frame):
    result = frame[["source_row", "title", "description"]].copy()
    result["true_label"] = np.array(LABELS)[frame.label.to_numpy()]
    return result


def write_tables(out, rows, classes, predictions):
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(classes).to_csv(out / "per_class_metrics.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False)


def validation(root, train, val, keywords):
    out = root / "validation"
    out.mkdir(parents=True, exist_ok=False)
    preds = prediction_frame(val)
    rows, classes = [], []
    vocab_hash = None
    for family in (LR, NB):
        for rep in REPS:
            key = family + "_" + rep
            print("Fitting", key, flush=True)
            model = build(family, rep, keywords)
            seconds = fit_model(model, train)
            names = model.named_steps["vectorizer"].get_feature_names_out()
            digest = hashlib.sha256("\n".join(names).encode()).hexdigest()
            if vocab_hash is not None and digest != vocab_hash:
                raise ValueError("Different training vocabularies")
            vocab_hash = digest
            rows.append(evaluate(out, key, family, rep, model, seconds, val, preds, classes))
            write_tables(out, rows, classes, preds)
            del model, names
    return dict(selected=choose(rows), selection="Within family: highest validation macro-F1, then accuracy, then count",
                vocabulary_sha256=vocab_hash, metrics_sha256=sha(out / "metrics.csv"),
                seed=SEED, train_rows=len(train), validation_rows=len(val),
                refit="all cleaned development rows, ordered by source row",
                train_sha256=sha(DATA / "train.csv"), keywords_sha256=sha(ROOT / "keywords.json"),
                code_sha256={s: sha(ROOT / s) for s in ["news_models.py", "run_experiments.py", "run_final.py"]},
                sklearn=sklearn.__version__, platform=platform.platform(), python=platform.python_version(),
                threads=1, timing="one fit incl. vectorization, one warm-up then median of five batch predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validate", "test"])
    parser.add_argument("--output", type=Path, default=ROOT / "final_results")
    args = parser.parse_args()
    root = args.output.resolve()
    train, val, _ = prepare_data(DATA, SEED, write_snapshot=False)
    manifest = DATA / "split_manifest.csv"
    if manifest.exists():
        original = pd.read_csv(manifest)
        for name, part in [("train", train), ("validation", val)]:
            np.testing.assert_array_equal(original.loc[original.split == name, ["source_row", "label"]].to_numpy(),
                                          part[["source_row", "label"]].to_numpy())
    keywords = json.loads((ROOT / "keywords.json").read_text())
    lock = root / "selection.json"
    with threadpool_limits(limits=1):
        if args.stage == "validate":
            config = validation(root, train, val, keywords)
            save_json(lock, config)
            print("Frozen selection:", config["selected"])
        else:
            from score_test import final_test
            final_test(root, json.loads(lock.read_text()), train, val, keywords)


if __name__ == "__main__":
    main()
