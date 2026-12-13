"""Label one news item with the three fitted AG News classifiers."""
import argparse
import json
from pathlib import Path

import joblib
from news_models import LABELS

ROOT = Path(__file__).resolve().parent
MODELS = ("rule_based", "naive_bayes", "logistic_regression")


def model_dir(root=ROOT):
    """Pick a complete final run. Never mix models from different runs."""
    for name in ("reproduction", "final_results"):
        folder = root / name / "models"
        if all((folder / f"{key}.joblib").is_file() for key in MODELS):
            return folder
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="News headline and optional description")
    parser.add_argument("--models", type=Path, help="Directory of three trusted .joblib files")
    args = parser.parse_args()
    if not args.text.strip():
        parser.error("Enter a non-empty headline or description.")
    folder = args.models if args.models is not None else model_dir()
    if folder is None:
        parser.error(
            "No complete final models found. Run these commands from the project root:\n"
            "  python run_final.py validate --output reproduction\n"
            "  python run_final.py test --output reproduction\n"
            "Or pass --models PATH to a fitted models directory."
        )
    files = {key: folder / f"{key}.joblib" for key in MODELS}
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        parser.error("Missing model files: " + ", ".join(missing))
    answers = {}
    for key, path in files.items():
        model = joblib.load(path)
        answers[key] = LABELS[int(model.predict([args.text])[0])]
    print(json.dumps(answers, indent=2))


if __name__ == "__main__":
    main()
