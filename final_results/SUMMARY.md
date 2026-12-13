# AG News final experiment results

Logistic regression with raw counts classified 7,003 of 7,600 test stories correctly.
It gained 113 correct predictions over Naive Bayes, with similar batch prediction
time and about 7.8 times the fitting time. Both used the same 458,498 features.

## Validation and selection

The original seed-42 split contains 107,844 training and 11,983 validation records.
All four pipelines use the same 421,499 unigrams and bigrams (minimum document
frequency 2). Vocabulary and IDF were learned on the training split only.
NB uses alpha 1.0. LR uses L2, C 1.0, lbfgs, tolerance 0.0001 and a 1,000-iteration limit.
TF-IDF uses smoothed IDF, linear term frequency and L2 document normalization.

| Model | Features | Correct | Accuracy | Macro-F1 | Fit (s) | Batch predict (s) |
|---|---|---:|---:|---:|---:|---:|
| NB | Count | 10,884 | 90.83% | 0.9080 | 4.920 | 0.454 |
| NB | TF-IDF | 10,882 | 90.81% | 0.9078 | 5.194 | 0.401 |
| LR | Count | 11,021 | 91.97% | 0.9195 | 38.280 | 0.371 |
| LR | TF-IDF | 10,983 | 91.65% | 0.9163 | 25.951 | 0.395 |

Count won both comparisons on unrounded macro-F1. Its net gain was 2 stories for
NB and 38 for LR. The NB gap is small. These observations concern one split at
fixed hyperparameters. Changing the vectorizer changes feature scaling as well as IDF.
The comparison does not establish a general advantage for Count.
See [selection](selection.json), [paired counts](paired_comparisons.csv) and
[validation figure](figures/validation_features.png).

## Official test results

After selection, the three pipelines were fitted on all 119,827 cleaned records.
The keyword lists remained fixed. All 7,600 official test records were scored,
including 1,900 per topic. Only the selected representation for each classifier
was evaluated on the official test set.

| Method | Correct | Accuracy | Macro-F1 | Fit (s) | Batch predict (s) |
|---|---:|---:|---:|---:|---:|
| Keyword rules | 4,976 | 65.47% | 0.6599 | N/A | 0.172 |
| NB + Count | 6,890 | 90.66% | 0.9063 | 5.561 | 0.276 |
| LR + Count | 7,003 | 92.14% | 0.9213 | 43.273 | 0.276 |

LR converged in 165 iterations. On the same test stories, LR alone was correct
283 times and NB alone 170 times. Their net difference was 1.49 percentage points.
Fitting includes feature extraction and was timed once per pipeline. Batch prediction
includes preprocessing and classification, with the median of five timed passes
after warm-up. Repeated labels matched. Timings are local to this CPU with one
numeric library thread. Human rule-writing time was not measured.

## Error analysis and overlap

- LR confused 135 Business stories with Sci/Tech and 114 in the opposite direction.
  Together these account for 249 of 597 errors (41.71%). Sports had the highest
  LR F1 (0.9677) and Business the lowest (0.8937).
- The rules had no match on 2,175 stories (28.62%) and assigned them to World.
  Accuracy was 24.32% without a match and 81.97% with a match. World recall was
  91.05% and precision 47.25%. The keyword votes make this fallback easy to trace.
- Ten official test texts matched a cleaned training text after lowercasing and
  whitespace normalization. Excluding them in a secondary analysis of 7,590 saved
  predictions gives 65.47% for rules, 90.66% for NB and 92.13% for LR. Rankings
  were unchanged. The audit covers exact normalized matches only.
- [Explanations](test/explanations.json) compare all three pipelines on the same
  stories. For NB and LR the contributions describe the predicted class relative
  to its runner-up. The saved list shows up to ten terms per example.

## Tables and figures

[Validation metrics](validation/metrics.csv) · [Test metrics](test/metrics.csv) ·
[Per-topic metrics](test/per_class_metrics.csv) · [Error counts](test/diagnostics.json) ·
[Overlap analysis](test/overlap_sensitivity.csv) · [Audit](test/audit.json)

[Overall performance](figures/test_performance.png) ·
[Confusion matrices](figures/test_confusion_matrices.png) ·
[Per-class F1](figures/test_per_class_f1.png) · [Runtime](figures/test_runtime.png)

CSV scores use a 0–1 scale. Figures express accuracy and F1 as percentages.
Source row numbers start at zero within each original CSV. See the
[reproduction guide](../README.md) for commands and references.
