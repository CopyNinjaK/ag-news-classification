"""Post-hoc diagnostics from saved predictions only. No model fitting or selection."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score
from news_models import LABELS, save_json

ROOT = Path(__file__).resolve().parent
RULE, NB, LR = "rule_based", "naive_bayes", "logistic_regression"


def analyze(root):
    val = pd.read_csv(root / "validation/predictions.csv", keep_default_na=False)
    test = pd.read_csv(root / "test/predictions.csv", keep_default_na=False)
    clean = test.loc[~test.seen_exact_text]
    rows = []
    for key in [RULE, NB, LR]:
        for subset, frame in [("official", test), ("exclude_exact_train_matches", clean)]:
            y, pred = frame.true_label, frame[key]
            rows.append(dict(model=key, subset=subset, rows=len(y), correct=int((pred == y).sum()),
                             accuracy=float((pred == y).mean()),
                             macro_f1=f1_score(y, pred, labels=LABELS, average="macro")))
    pd.DataFrame(rows).to_csv(root / "test/overlap_sensitivity.csv", index=False)
    test.loc[test.seen_exact_text].to_csv(root / "test/overlap_rows.csv", index=False)
    # Pair predictions by story. Both models may be incorrect on the same input.
    pairs = []
    def compare(stage, frame, a, b):
        first, second = frame[a] == frame.true_label, frame[b] == frame.true_label
        pairs.append(dict(stage=stage, first=a, second=b, first_only_correct=int((first & ~second).sum()),
                          second_only_correct=int((second & ~first).sum()), both_correct=int((first & second).sum()),
                          both_wrong=int((~first & ~second).sum()),
                          accuracy_difference_pp=100*(first.mean() - second.mean())))
    for key in [NB, LR]:
        compare("validation", val, key+"_count", key+"_tfidf")
    for rep in ["count", "tfidf"]:
        compare("validation", val, LR+"_"+rep, NB+"_"+rep)
    compare("test", test, LR, NB)
    pd.DataFrame(pairs).to_csv(root / "paired_comparisons.csv", index=False)
    topic = ["Business", "Sci/Tech"]
    crossed = test.true_label.isin(topic) & test[LR].isin(topic) & (test.true_label != test[LR])
    test.loc[crossed].to_csv(root / "test/lr_business_tech_errors.csv", index=False)
    save_json(root / "test/diagnostics.json", dict(
        lr_errors=int((test.true_label != test[LR]).sum()), lr_business_tech_swaps=int(crossed.sum()),
        rule_no_hit_rows=int(test.no_keyword.sum()),
        rule_no_hit_accuracy=float((test[RULE] == test.true_label)[test.no_keyword].mean()),
        rule_hit_accuracy=float((test[RULE] == test.true_label)[~test.no_keyword].mean())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "final_results")
    analyze(parser.parse_args().output)
