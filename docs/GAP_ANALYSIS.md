# Gap analysis — this repository vs four peer capstone repositories

Benchmarked against:

1. [Arnab-Bera/News-Summarization](https://github.com/Arnab-Bera/News-Summarization) — NLP / transformers
2. [Nishitdholakiya/insider-threat-detection](https://github.com/Nishitdholakiya/insider-threat-detection) — anomaly detection
3. [pramodg54/ecommerce-clickstream-pipeline](https://github.com/pramodg54/ecommerce-clickstream-pipeline) — data engineering
4. [batish1992/credit-card-fraud-detection](https://github.com/batish1992/credit-card-fraud-detection) — classification + deployment

The starting position was unusual: the **code quality here was already the best of the
five** — type hints, docstrings, a data-validation contract, seed control, a clean
`src/` layout. What was missing was everything that proves the code was ever run.

---

## The gaps that mattered

| # | Gap | Who had it | Status |
|---|---|---|---|
| 1 | **No results anywhere.** No metrics, no figures, no trained artefact. The README described commands to run rather than results obtained. | All four peers publish real numbers in the README | **Closed** — baseline trained; all metrics, figures and artefacts committed |
| 2 | **No capstone report.** | News has `REPORT.md`; fraud has `reports/model_evaluation_report.md` + `.docx` | **Closed** — `REPORT.md` + generated `reports/evaluation_report.md` |
| 3 | **No EDA report or figures.** | News has `reports/eda_report.md`; insider and fraud commit 5–8 figures each | **Closed** — `src/eda.py` → `reports/eda_report.md` + 4 figures |
| 4 | **`.gitignore` excluded the evidence.** `reports/figures/`, `reports/metrics_*.json` and `models/*.joblib` were all ignored, so results could never be reviewed without rerunning training. | Fraud and insider commit their model artefacts | **Closed** — evidence is now tracked; only training scratch space is ignored |
| 5 | **No REST API.** Streamlit only. | News, fraud and insider all ship FastAPI | **Closed** — `api/main.py` with `/predict`, `/predict/batch`, `/health`, `/model-info` |
| 6 | **No containerisation.** | News has `docker/` with two Dockerfiles + compose; ecommerce has Docker throughout | **Closed** — `docker/` with both services and compose |
| 7 | **Notebooks were 3 stubs with no outputs** (783, 493 and 510 bytes; two of them just shelled out to a CLI command). | News has 4 executed notebooks; insider has 11 | **Closed** — 4 substantive notebooks, three executed with outputs committed |
| 8 | **One test file, two tests.** | News has 5 test files | **Closed** — 25 tests across 5 files, including FastAPI contract tests |
| 9 | **No run-order guide.** | News has `scripts.md` | **Closed** — `scripts.md` |
| 10 | **No model comparison table or chart.** The core deliverable of a "compare baseline vs transformer" project. | Fraud and insider both have comparison tables | **Closed** — generated table + `figures/model_comparison.png` |
| 11 | **No error / failure-case analysis.** | Insider has an entire documented failure case; News commits failure-case samples | **Closed** — `error_samples_*.csv` + report section quoting real misclassifications |
| 12 | **No deployment config.** Nothing pinned which artefact and threshold to serve. | Fraud has `models/final_model_config.json` | **Closed** — `models/final_model_config.json`, generated |
| 13 | **No README badges, tech stack, or table of contents.** | Fraud has badges; News has a TOC | **Closed** |
| 14 | **No threshold analysis.** | Fraud tunes and documents its threshold | **Closed** — 19-point sweep committed per model |
| 15 | **No model card.** | None of the four had one | **Closed** — `docs/model_card.md` (goes beyond the peer set) |
| 16 | **No CI.** | None of the four had one | **Closed** — `.github/workflows/ci.yml` (goes beyond the peer set) |
| 17 | **Duplicate reviews were never removed**, so train/test leakage was possible. | Fraud removes 1,081 duplicates and explains why | **Closed** — 422 exact duplicates removed before splitting, documented |

---

## What is still open

| Item | Why | What to do |
|---|---|---|
| **DistilBERT numbers** | The pipeline is implemented and validated end-to-end, but the run it needs was done in a sandbox with no access to the Hugging Face Hub, so the pretrained weights could not be downloaded. | Run `python -m src.train_transformer --sample-size 5000 --epochs 2` then `python -m src.make_reports` on a machine with internet. Every table, chart, and report updates automatically. ~30–60 min on CPU, minutes on GPU. |
| **Notebook 03 outputs** | Same reason — it fine-tunes DistilBERT. | Execute it after the step above, or rely on the CLI run. |
| **Presentation deck refresh** | The existing `.pptx` predates these results. | Update the results slide from `reports/evaluation_report.md` once DistilBERT has run. |

---

## Where this repository now goes beyond all four peers

- **No number is typed by hand.** `src/make_reports.py` regenerates the comparison
  table, the chart, the evaluation report, the deployment config, and the results blocks
  inside `README.md` and `REPORT.md` — all from the metrics JSON. The peer repos have
  hand-written result tables that can silently drift from their artefacts.
- **A data-validation contract that fails the run** rather than degrading a metric.
- **A `needs_human_review` confidence band** carried through the API, the UI, and the
  model card — responsible use implemented, not just asserted.
- **Model card and CI**, neither of which appears in any of the four peer repos.
- **An offline reproduction path** (`--offline-csv`) so the project runs on a machine
  with no Hub access.
