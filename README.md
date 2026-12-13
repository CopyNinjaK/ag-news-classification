# AG News topic classification

This CS4120 project compares keyword rules, Multinomial Naive Bayes (NB) and logistic regression (LR) on English news titles and descriptions. Each story gets one label from World, Sports, Business and Sci/Tech. I compared accuracy, training and prediction time, and how easily I could explain a decision.

## Results

| Method | Correct out of 7,600 | Accuracy | Macro-F1 | Fit (s) | Predict all (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keyword rules | 4,976 | 65.47% | 0.6599 | — | 0.172 |
| NB with counts | 6,890 | 90.66% | 0.9063 | 5.561 | 0.276 |
| LR with counts | 7,003 | 92.14% | 0.9213 | 43.273 | 0.276 |

LR got 113 more stories right than NB. Both took about the same time to predict the full test set. The rules were easiest to inspect, but 2,175 stories had no keyword match and fell back to World. Rule writing time was not measured.

[Full results and error analysis](final_results/SUMMARY.md) · [Validation scores](final_results/validation/metrics.csv) · [Official test scores](final_results/test/metrics.csv) · [Confusion matrices](final_results/figures/test_confusion_matrices.png)

## Reproduce the experiment

Use Python 3.12 on a CPU. Run the following from the repository root. The reference run used Python 3.12.14 on macOS arm64 and scikit-learn 1.9.1. All direct dependencies are pinned in [requirements.txt](requirements.txt).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_models.py
python run_final.py validate --output reproduction
python run_final.py test --output reproduction
python verify_final.py --output reproduction
python analyze_final.py --output reproduction
python plot_final.py --output reproduction
python predict.py "Scientists discover a new planet using a space telescope."
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. Use the same remaining commands.

1. Validation downloads the training CSV if needed, checks the split and fits the four NB/LR feature combinations. It records the best configuration within each family in `reproduction/selection.json`.
2. Testing checks the selection, refits all three models, then downloads the test CSV if needed. It writes models, predictions, timing and scores under `reproduction/`.
3. Verification checks source rows, prediction labels, metrics, confusion matrices and hashes. It also compares the new scores to the reference tables. Timings vary between runs. Analysis and plotting produce additional CSVs and five PNGs.
4. Prediction uses `reproduction/models/` first, then `final_results/models/` if present locally. The example should return Sci/Tech for all three classifiers. Load only models you trust.

The tracked [reference results](final_results/) contain summary tables, figures, selected explanations and run metadata. The raw dataset, model binaries and full prediction files are generated locally. Run validation and testing before verification or prediction. Existing run directories are protected from overwrites. For another run, use a fresh name such as `reproduction_2` in every `--output` argument and pass `--models reproduction_2/models` to the prediction script. Leave `final_results/` intact.

## Data and methods

The scripts use the [AG News CSV distribution](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv). For an offline run after installation, place [train.csv](https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv) and [test.csv](https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv) in `data/`. The scripts verify the file checksums.

The training file has 120,000 rows. Lowercasing and collapsing whitespace exposed 44 rows with conflicting labels and 129 redundant rows. Removing them left 119,827 stories. A stratified split with seed 42 gave 107,844 training and 11,983 validation stories. [Cleaning statistics](data/data_statistics.json) describe this stage, before test access. The [split manifest](data/split_manifest.csv) uses zero-based row numbers. The [test audit](final_results/test/audit.json) covers all 7,600 official test rows, including 10 matches to normalized training texts.

- **Rules** use 30 fixed [keywords per topic](keywords.json). Each occurrence casts a vote. Training frequency and then a fixed label order resolve ties.
- **NB and LR** use words and adjacent word pairs seen in at least two training stories. Unknown terms are ignored. Both models were tested with raw counts and L2-normalized TF-IDF. NB uses additive smoothing of 1. LR uses L2 regularization, C = 1 and L-BFGS with a 1,000-iteration limit.
- **Selection** uses validation macro-F1, breaking ties by accuracy and then preferring counts. The vocabulary and IDF are fitted only on the training portion at each stage.

## Code

| File | Purpose |
| --- | --- |
| [news_models.py](news_models.py) | Prepare data and apply the keyword rules |
| [run_experiments.py](run_experiments.py) | Provide shared model builders and word-level explanations |
| [run_final.py](run_final.py) and [score_test.py](score_test.py) | Compare features, refit the selected models and evaluate them |
| [verify_final.py](verify_final.py) and [test_models.py](test_models.py) | Check the results and test model behavior |
| [analyze_final.py](analyze_final.py) and [plot_final.py](plot_final.py) | Analyze errors and generate figures |
| [predict.py](predict.py) | Classify a new title or description |

## References

- Zhang, X., Zhao, J. and LeCun, Y. (2015). *Character-level Convolutional Networks for Text Classification*. NeurIPS 28. [AG News dataset](https://huggingface.co/datasets/fancyzhx/ag_news).
- Scikit-learn documentation for [text features](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction), [MultinomialNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html) and [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).
