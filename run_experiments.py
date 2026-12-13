"""Run one fixed, reproducible AG News development experiment; no test-set access.

Usage: python run_experiments.py
All accuracy/F1 values are proportions, not percentages. Timing is CPU wall time.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_info, threadpool_limits

from news_models import LABELS, TOKEN_PATTERN, KeywordClassifier, normalize_texts, prepare_data, save_json


def make_models(keywords, seed):
    common = dict(ngram_range=(1, 2), min_df=2, lowercase=False, token_pattern=TOKEN_PATTERN)
    return {
        "rule_based": KeywordClassifier(keywords),
        "naive_bayes": Pipeline([
            ("normalize", FunctionTransformer(normalize_texts, validate=False)),
            ("vectorizer", CountVectorizer(**common)),
            ("classifier", MultinomialNB(alpha=1.0)),
        ]),
        "logistic_regression": Pipeline([
            ("normalize", FunctionTransformer(normalize_texts, validate=False)),
            ("vectorizer", TfidfVectorizer(**common, norm="l2", use_idf=True,
                                         smooth_idf=True, sublinear_tf=False)),
            # In sklearn 1.9, l1_ratio=0 specifies L2 (penalty is deprecated).
            ("classifier", LogisticRegression(C=1.0, l1_ratio=0.0, solver="lbfgs",
                                               max_iter=1000, tol=1e-4, random_state=seed)),
        ]),
    }


def explanation(model, key, text):
    """Explain contributions to predicted-class vs runner-up score, not causal claims."""
    if key == "rule_based":
        return model.explain(text)
    vec = model.named_steps["vectorizer"]
    clf = model.named_steps["classifier"]
    x = vec.transform(normalize_texts([text]))
    if key == "naive_bayes":
        scores = np.asarray(x @ clf.feature_log_prob_.T).ravel() + clf.class_log_prior_
        weights, intercept = clf.feature_log_prob_, clf.class_log_prior_
    else:
        scores = np.asarray(clf.decision_function(x)).ravel()
        weights, intercept = clf.coef_, clf.intercept_
    winner, runner = np.argsort(-scores, kind="stable")[:2]
    contributions = x.data * (weights[winner, x.indices] - weights[runner, x.indices])
    margin = float(scores[winner] - scores[runner])
    intercept_margin = float(intercept[winner] - intercept[runner])
    assert np.isclose(contributions.sum() + intercept_margin, margin)
    names = vec.get_feature_names_out()
    order = np.argsort(-np.abs(contributions), kind="stable")[:10]
    return {
        "predicted_class": LABELS[winner], "runner_up": LABELS[runner],
        "score_margin": margin, "intercept_or_prior_margin": intercept_margin,
        "top_word_contributions_to_margin": [
            {"term": str(names[x.indices[i]]), "contribution": float(contributions[i])} for i in order
        ],
        "note": "Positive contributions favor the prediction over the runner-up; top 10 only.",
    }


def plot_results(out, results, matrices, reports):
    sns.set_theme(style="whitegrid", font_scale=1.0)
    names = {"rule_based": "Keyword rules", "naive_bayes": "Naive Bayes", "logistic_regression": "Logistic regression"}
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7))
    for ax, (key, matrix) in zip(axes, matrices.items()):
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=LABELS, yticklabels=LABELS, ax=ax)
        ax.set(title=names[key], xlabel="Predicted class", ylabel="True class")
        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)
    fig.suptitle("AG News validation results — counts, same 11,983 examples" if
                 next(iter(matrices.values())).sum() == 11983 else "AG News validation results — counts")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    f1_rows = [{"Model": names[key], "Class": label, "F1": reports[key][label]["f1-score"]}
               for key in reports for label in LABELS]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    sns.barplot(data=pd.DataFrame(f1_rows), x="Class", y="F1", hue="Model", ax=ax,
                palette=["#8C9BA8", "#3B82A0", "#D68A32"])
    ax.set(title="Per-class F1 on the held-out validation set", ylim=(0, 1.04))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, title=None, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "per_class_f1.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    colors = {"rule_based": "#8C9BA8", "naive_bayes": "#3B82A0", "logistic_regression": "#D68A32"}
    for row in results:
        ax.scatter(row["prediction_ms_per_document"], row["macro_f1"], s=90, color=colors[row["model"]])
        offset = (-8, -19) if row["model"] == "naive_bayes" else (7, 8)
        ax.annotate(names[row["model"]], (row["prediction_ms_per_document"], row["macro_f1"]),
                    xytext=offset, textcoords="offset points", fontsize=10,
                    ha="right" if row["model"] == "naive_bayes" else "left")
    ax.set(xlabel="Median batch prediction time per document (ms; 5 runs)",
           ylabel="Validation macro-F1", title="Observed speed–performance tradeoff")
    ax.margins(x=.35, y=.25)
    fig.tight_layout()
    fig.savefig(out / "speed_vs_performance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    model_dir = out / "models"
    model_dir.mkdir(exist_ok=True)
    train, val, data_stats = prepare_data(ROOT / "data", args.seed)
    raw_rules = (ROOT / "keywords.json").read_bytes()
    keywords = json.loads(raw_rules)
    assert set(keywords) == set(LABELS)
    for words in keywords.values():
        assert len(words) == len(set(words)) and all(w == w.lower() and " " not in w for w in words)
    X_train, y_train = train.text.tolist(), train.label.to_numpy()
    X_val, y_val = val.text.tolist(), val.label.to_numpy()
    print(f"Data: {len(train):,} train / {len(val):,} validation; official test untouched.", flush=True)
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [ROOT / "news_models.py", ROOT / "run_experiments.py", ROOT / "keywords.json"]}
    chip = platform.processor()
    if sys.platform == "darwin":
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            chip = f"{platform.machine()} CPU, exact chip model unavailable"
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(), "cpu": chip,
        "logical_cpus": os.cpu_count(), "numeric_library_threads": args.threads,
        "versions": {p: importlib.metadata.version(p) for p in
                     ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "seaborn", "joblib", "threadpoolctl"]},
        "source_hashes": source_hashes,
        "data": data_stats, "keyword_counts": {k: len(v) for k, v in keywords.items()},
        "rule_design": "30 manually curated tokens/class, using training-only examples and topic knowledge; frozen before first validation run.",
        "rule_authoring_time": "Not measured; not included in rule fit time.",
        "selection": "Single fixed split and fixed settings; no hyperparameter search or rule tuning on validation results.",
        "timing": "fit wall time includes normalization/vectorization; prediction includes normalization, vectorization and classification, excludes disk I/O; median of 5 full-validation runs after warmup; model fits measured once.",
        "models": {},
    }
    all_preds = val[["source_row", "title", "description"]].copy()
    all_preds["true_label"] = [LABELS[i] for i in y_val]
    rows, matrices, reports, explanations, top_rows = [], {}, {}, [], []
    with threadpool_limits(limits=args.threads):
        metadata["threadpools"] = threadpool_info()
        for pool in metadata["threadpools"]:
            if pool.get("filepath"):
                pool["filepath"] = Path(pool["filepath"]).name
        for key, model in make_models(keywords, args.seed).items():
            print(f"Fitting {key}...", flush=True)
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                start = time.perf_counter()
                model.fit(X_train, y_train)
                fit_seconds = time.perf_counter() - start
            if any(issubclass(w.category, ConvergenceWarning) for w in recorded):
                raise RuntimeError(f"{key} did not converge: {[str(w.message) for w in recorded]}")
            pred = model.predict(X_val)  # warm-up and first predictions
            times = []
            for _ in range(5):
                start = time.perf_counter()
                repeat_pred = model.predict(X_val)
                times.append(time.perf_counter() - start)
                assert np.array_equal(pred, repeat_pred)
            report = classification_report(y_val, pred, labels=range(4), target_names=LABELS,
                                           output_dict=True, zero_division=0)
            matrix = confusion_matrix(y_val, pred, labels=range(4))
            assert matrix.sum() == len(val)
            assert np.array_equal(matrix.sum(axis=1), np.bincount(y_val, minlength=4))
            median_seconds = float(np.median(times))
            features = sum(len(v) for v in keywords.values()) if key == "rule_based" else len(model.named_steps["vectorizer"].vocabulary_)
            row = {"model": key, "accuracy": float(accuracy_score(y_val, pred)),
                   "macro_f1": float(f1_score(y_val, pred, average="macro")),
                   "macro_precision": report["macro avg"]["precision"],
                   "macro_recall": report["macro avg"]["recall"],
                   "correct": int((pred == y_val).sum()), "validation_rows": len(val),
                   "fit_seconds": fit_seconds, "prediction_median_seconds": median_seconds,
                   "prediction_ms_per_document": median_seconds * 1000 / len(val),
                   "feature_or_keyword_count": features}
            rows.append(row)
            matrices[key], reports[key] = matrix, report
            all_preds[key] = [LABELS[i] for i in pred]
            save_json(out / f"{key}_classification_report.json", report)
            pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(out / f"{key}_confusion_matrix.csv", index_label="true_label")
            config = {"warnings": [str(w.message) for w in recorded], "prediction_seconds_all_runs": times}
            if key == "rule_based":
                scores = model.decision_function(X_val)
                no_match = scores.max(axis=1) == 0
                ties = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) > 1
                config.update({"training_class_counts": model.counts_.tolist(),
                               "tie_priority": [LABELS[i] for i in model.priority_],
                               "no_match_count": int(no_match.sum()), "tied_max_count_including_no_match": int(ties.sum()),
                               "accuracy_no_match": float((pred[no_match] == y_val[no_match]).mean()) if no_match.any() else None,
                               "accuracy_with_match": float((pred[~no_match] == y_val[~no_match]).mean())})
            else:
                vec, clf = model.named_steps["vectorizer"], model.named_steps["classifier"]
                config.update({"classifier": clf.get_params(), "vectorizer": {
                    "ngram_range": [1, 2], "min_df": 2, "token_pattern": TOKEN_PATTERN,
                    "representation": "counts" if key == "naive_bayes" else "TF-IDF",
                    "tfidf_sublinear_tf": False if key == "logistic_regression" else None,
                    "fitted_vocabulary_size": features}})
                if hasattr(clf, "n_iter_"):
                    config["iterations"] = clf.n_iter_.tolist()
                terms = vec.get_feature_names_out()
                # NB: one-class-versus-other-classes mean log likelihood contrast.
                weights = clf.feature_log_prob_ if key == "naive_bayes" else clf.coef_
                for c in range(4):
                    contrast = weights[c] - np.mean(np.delete(weights, c, axis=0), axis=0)
                    for idx in np.argsort(-contrast, kind="stable")[:15]:
                        top_rows.append({"model": key, "class": LABELS[c], "term": terms[idx],
                                         "contrast_score": float(contrast[idx])})
            metadata["models"][key] = config
            # One correct example per class plus one example per confusion type.
            selected = []
            for c in range(4):
                matches = np.flatnonzero((y_val == c) & (pred == c))
                if len(matches): selected.append(int(matches[0]))
            for c in range(4):
                for d in range(4):
                    if c == d: continue
                    matches = np.flatnonzero((y_val == c) & (pred == d))
                    if len(matches): selected.append(int(matches[0]))
            for idx in selected:
                explanations.append({"model": key, "source_row": int(val.iloc[idx].source_row),
                                     "text": X_val[idx], "true_label": LABELS[y_val[idx]],
                                     "predicted_label": LABELS[pred[idx]], "correct": bool(pred[idx] == y_val[idx]),
                                     "explanation": explanation(model, key, X_val[idx])})
            joblib.dump(model, model_dir / f"{key}.joblib", compress=3)
            restored = joblib.load(model_dir / f"{key}.joblib")
            assert np.array_equal(pred[:100], restored.predict(X_val[:100]))
            pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
            save_json(out / "run_metadata.json", metadata)
            print(f"{key}: accuracy={row['accuracy']:.6f}, macro-F1={row['macro_f1']:.6f}, fit={fit_seconds:.3f}s, prediction={median_seconds:.3f}s", flush=True)
    all_preds.to_csv(out / "validation_predictions.csv", index=False)
    pd.DataFrame(top_rows).to_csv(out / "top_features.csv", index=False)
    save_json(out / "prediction_explanations.json", explanations)
    per_class = [{"model": key, "class": name, **reports[key][name]} for key in reports for name in LABELS]
    pd.DataFrame(per_class).to_csv(out / "per_class_metrics.csv", index=False)
    plot_results(out, rows, matrices, reports)
    metadata["completed_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["verification"] = {"no_exact_text_overlap": True, "confusion_matrix_counts_checked": True,
                                 "repeated_predictions_identical": True, "saved_models_reload_checked": True,
                                 "score_contributions_sum_checked": True, "no_convergence_warnings": True}
    save_json(out / "run_metadata.json", metadata)
    print(f"Complete. Results saved to {out}", flush=True)


if __name__ == "__main__":
    main()
