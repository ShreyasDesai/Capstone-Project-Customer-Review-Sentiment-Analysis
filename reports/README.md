# Evaluation evidence

Everything in this folder is **generated**, never hand-written. Regenerate with:

```bash
python -m src.eda --full                 # eda_report.md + EDA figures
python -m src.train_baseline --full      # baseline metrics, figures, artefact
python -m src.train_transformer --sample-size 5000 --epochs 2   # transformer
python -m src.make_reports               # comparison table, charts, evaluation report
```

## Contents

| File | Produced by | Contents |
|---|---|---|
| `eda_report.md` | `src.eda` | Data quality, class balance, length and truncation analysis |
| `eda_stats.json` | `src.eda` | The same EDA numbers, machine-readable |
| `evaluation_report.md` | `src.make_reports` | Full model evaluation and comparison |
| `model_comparison.md` | `src.make_reports` | Just the comparison table |
| `metrics_baseline.json` | `src.train_baseline` | Held-out test metrics, per-class, confusion matrix |
| `metrics_distilbert.json` | `src.train_transformer` | Same, for the transformer |
| `baseline_experiment.json` | `src.train_baseline` | Full manifest: data source, split sizes, hyperparameters, top n-grams |
| `transformer_experiment.json` | `src.train_transformer` | Same, plus the training history |
| `threshold_sweep_*.csv` | `src.evaluate` | Precision/recall/F1/accuracy across 19 thresholds |
| `error_samples_*.csv` | `src.evaluate` | The most confidently wrong predictions |
| `experiment_log.jsonl` | `src.evaluate` | One line per training run, for comparing experiments |
| `figures/` | all of the above | Confusion matrices, ROC, PR, confidence, comparison, EDA, training curve |

## Rules

- Do **not** report `--smoke-test` results as capstone results. The smoke test runs on
  the tiny checked-in sample and exists only to prove the pipeline executes.
- Both models must be evaluated on the same split, at the same threshold, by the same
  code path (`src.evaluate.evaluate_probabilities`). They are.
- If a number appears in `README.md`, `REPORT.md`, or the presentation, it should come
  from one of these files.
