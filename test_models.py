"""Small checks for tie handling, token boundaries and sparse-text pipelines."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from predict import MODELS, model_dir
import numpy as np
from news_models import LABELS, KeywordClassifier, normalize_text
from run_experiments import make_models
from run_final import NB, LR, RULE, REPS, build, choose
from sklearn.feature_extraction.text import TfidfVectorizer


class ModelChecks(unittest.TestCase):
    def setUp(self):
        self.rules = dict(zip(LABELS, [["war"], ["team"], ["stock"], ["software"]]))

    def test_predict_uses_only_complete_final_runs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("results", "final_results", "reproduction"):
                (root / name / "models").mkdir(parents=True)
            for key in MODELS:
                (root / "results" / "models" / f"{key}.joblib").touch()
            self.assertIsNone(model_dir(root))
            for key in MODELS:
                (root / "final_results" / "models" / f"{key}.joblib").touch()
            (root / "reproduction" / "models" / "rule_based.joblib").touch()
            self.assertEqual(model_dir(root), root / "final_results" / "models")
            for key in MODELS:
                (root / "reproduction" / "models" / f"{key}.joblib").touch()
            self.assertEqual(model_dir(root), root / "reproduction" / "models")

    def test_whole_tokens_counts_and_normalization(self):
        model = KeywordClassifier(self.rules).fit([""] * 4, [0, 1, 2, 3])
        self.assertEqual(normalize_text("  A\n B  "), "a b")
        np.testing.assert_array_equal(model.decision_function(["TEAM team teamwork stock"]), [[0, 2, 1, 0]])
        self.assertEqual(model.predict(["TEAM team stock"])[0], 1)

    def test_controlled_features(self):
        texts = ["war soldier", "team sports", "stock finance", "software computer"] * 4
        features = []
        for family in (NB, LR):
            for rep in REPS:
                model = build(family, rep, self.rules).fit(texts, [0, 1, 2, 3] * 4)
                vec = model.named_steps["vectorizer"]
                self.assertEqual(isinstance(vec, TfidfVectorizer), rep == "tfidf")
                self.assertEqual((vec.ngram_range, vec.min_df), ((1, 2), 2))
                features.append(vec.vocabulary_)
                np.testing.assert_array_equal(model.predict(texts[:4]), [0, 1, 2, 3])
        self.assertTrue(all(v == features[0] for v in features))

    def test_selection_prioritizes_macro_f1_then_accuracy(self):
        rows = [dict(family=family, representation=rep, macro_f1=f1, accuracy=acc)
                for family, rep, f1, acc in [(NB, "count", .80, .90), (NB, "tfidf", .81, .89),
                                              (LR, "count", .85, .85), (LR, "tfidf", .85, .84)]]
        self.assertEqual(choose(rows), {RULE: "keywords", NB: "tfidf", LR: "count"})
        with self.assertRaises(ValueError):
            choose(rows[:-1])

    def test_no_match_and_tie_use_training_prior(self):
        model = KeywordClassifier(self.rules).fit([""] * 5, [0, 1, 2, 3, 3])
        self.assertEqual(model.predict(["unknownword"])[0], 3)
        self.assertEqual(model.predict(["war software"])[0], 3)
        model.fit([""] * 4, [0, 1, 2, 3])
        self.assertEqual(model.predict(["war team"])[0], 0)

    def test_statistical_models_and_unseen_words(self):
        texts = ["war soldier", "team sports", "stock finance", "software computer"] * 5
        y = [0, 1, 2, 3] * 5
        for key, model in make_models(self.rules, 42).items():
            model.fit(texts, y)
            np.testing.assert_array_equal(model.predict(texts[:4]), [0, 1, 2, 3])
            self.assertIn(model.predict(["xyzunknown"])[0], range(4))
            if key != "rule_based":
                self.assertNotIn("xyzunknown", model.named_steps["vectorizer"].vocabulary_)


if __name__ == "__main__":
    unittest.main()
