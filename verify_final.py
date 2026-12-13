"""Verify exported results without retraining or running prediction again."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from news_models import LABELS
from run_final import ROOT, NB, LR, RULE, sha
from score_test import check_lock


def verify_stage(root, stage):
    folder = root / stage
    pred = pd.read_csv(folder / "predictions.csv", keep_default_na=False)
    metrics = pd.read_csv(folder / "metrics.csv")
    classes = pd.read_csv(folder / "per_class_metrics.csv")
    source = pd.read_csv(ROOT / "data" / ("train.csv" if stage == "validation" else "test.csv"),
                         header=None, keep_default_na=False)
    ids = pred.source_row.to_numpy()
    assert len(pred) == pred.source_row.nunique() == (11983 if stage == "validation" else 7600)
    if stage == "test":
        np.testing.assert_array_equal(ids, np.arange(7600))
        assert set(metrics.model) == {NB, LR, RULE}
    np.testing.assert_array_equal(pred.true_label, np.array(LABELS)[source.iloc[ids, 0].to_numpy()-1])
    np.testing.assert_array_equal(pred[["title", "description"]], source.iloc[ids, 1:3])
    for row in metrics.itertuples():
        y, p = pred.true_label, pred[row.model]
        assert p.isin(LABELS).all() and row.correct == (p == y).sum() and row.rows == len(y)
        cm = pd.read_csv(folder / f"{row.model}_confusion_matrix.csv", index_col=0)
        np.testing.assert_array_equal(cm.loc[LABELS, LABELS], confusion_matrix(y, p, labels=LABELS))
        report = classification_report(y, p, labels=LABELS, output_dict=True, zero_division=0)
        np.testing.assert_allclose([row.accuracy, row.macro_f1, row.macro_precision, row.macro_recall],
                                   [report["accuracy"], *[report["macro avg"][k] for k in ("f1-score", "precision", "recall")]])
        for r in classes.loc[classes.model == row.model].to_dict("records"):
            for k, v in report[r["class"]].items():
                np.testing.assert_allclose(r[k], v)
    print(f"{stage}: verified {len(pred)} source rows, {len(metrics)} models, all metrics and confusion matrices.")
    # Compare scores against the published run. Timings depend on the machine.
    reference = ROOT / "final_results" / stage
    score_columns = ["rows", "correct", "features", "accuracy", "macro_f1",
                     "macro_precision", "macro_recall"]
    expected = pd.read_csv(reference / "metrics.csv").set_index("model").sort_index()
    actual = metrics.set_index("model").sort_index()
    pd.testing.assert_frame_equal(actual[score_columns], expected[score_columns],
                                  check_exact=False, rtol=1e-10, atol=1e-12)
    for key in expected.index:
        name = f"{key}_confusion_matrix.csv"
        pd.testing.assert_frame_equal(pd.read_csv(folder / name), pd.read_csv(reference / name))
    print(f"{stage}: scores and confusion matrices match the reference run.")
    if stage == "test":
        audit = json.loads((folder / "audit.json").read_text())
        assert audit["test_sha256"] == sha(ROOT / "data" / "test.csv")
        assert sha(root / "selection.json") == audit["selection_sha256"]
        for key, digest in audit["model_sha256"].items():
            assert sha(root / "models" / f"{key}.joblib") == digest
        for ex in json.loads((folder / "explanations.json").read_text()):
            assert pred.loc[ex["source_row"], ex["model"]] == ex["prediction"]
            if ex["model"] != RULE:
                assert ex["evidence"]["predicted_class"] == ex["prediction"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduction")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if not (args.output / "validation" / "predictions.csv").is_file():
        parser.error("Run validation first with python run_final.py validate --output reproduction")
    if not args.validation_only and not (args.output / "test" / "predictions.csv").is_file():
        parser.error("Run testing first with python run_final.py test --output reproduction")
    selection = json.loads((args.output / "selection.json").read_text())
    check_lock(args.output, selection)
    expected = json.loads((ROOT / "final_results" / "selection.json").read_text())
    for key in ("selected", "seed", "train_rows", "validation_rows", "vocabulary_sha256",
                "keywords_sha256", "train_sha256"):
        if selection[key] != expected[key]:
            raise ValueError(f"Selection differs from reference for {key}")
    verify_stage(args.output, "validation")
    if not args.validation_only:
        verify_stage(args.output, "test")
