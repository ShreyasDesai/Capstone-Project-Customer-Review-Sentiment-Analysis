# Full project run order

Run these **in order** — each step depends on artefacts produced by the previous one.
Commands are given for Windows PowerShell first, then macOS/Linux.

---

## 1. Environment setup

```powershell
# Windows PowerShell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Verify the install before doing anything else:

```bash
pytest -q
```

---

## 2. Exploratory data analysis

Generates `reports/eda_report.md` and every figure in `reports/figures/`.

```bash
python -m src.eda --full
```

Faster smoke version while iterating:

```bash
python -m src.eda --sample-size 5000
```

---

## 3. Train the baseline

TF-IDF + Logistic Regression. Takes well under a minute on CPU.

```bash
python -m src.train_baseline --full
```

Sampled version (first run, or a slow machine):

```bash
python -m src.train_baseline --sample-size 5000
```

Produces:

- `models/baseline_tfidf_logreg.joblib`
- `reports/metrics_baseline.json`
- `reports/baseline_experiment.json`
- `reports/threshold_sweep_baseline.csv`
- `reports/error_samples_baseline.csv`
- `reports/figures/{confusion_matrix,roc_curve,pr_curve,confidence_distribution}_baseline.png`

---

## 4. Fine-tune DistilBERT

> Needs access to the Hugging Face Hub to download `distilbert-base-uncased`.
> A CUDA GPU is strongly recommended. On CPU, expect roughly 30–60 minutes for the
> 5,000-review run and several hours for `--full`.

```bash
python -m src.train_transformer --sample-size 5000 --epochs 2
```

Full-data / longer run:

```bash
python -m src.train_transformer --full --epochs 3 --batch-size 16
```

Produces `models/distilbert_imdb/`, `reports/metrics_distilbert.json`,
`reports/transformer_experiment.json`, `reports/figures/training_curve.png`, and the
matching evaluation figures.

---

## 5. Regenerate every report

**Run this after any training run.** It rewrites the comparison table, the comparison
chart, the evaluation report, the deployment config, and the results blocks inside
`README.md` and `REPORT.md` — directly from the metrics JSON files, so no number is
ever typed by hand.

```bash
python -m src.make_reports
```

---

## 6. Run the applications — pick one

### Option A: run each service directly (development)

```bash
# REST API — Swagger UI at http://127.0.0.1:8000/docs
uvicorn api.main:app --reload --port 8000

# Streamlit UI — http://localhost:8501
streamlit run app.py
```

Quick API check:

```bash
curl -X POST http://127.0.0.1:8000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"text\": \"The plot dragged and the acting was wooden.\"}"
```

```bash
# macOS / Linux
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The plot dragged and the acting was wooden."}'
```

### Option B: run the full stack in Docker

```bash
docker compose -f docker/docker-compose.yml build
docker compose -f docker/docker-compose.yml up
```

- API: <http://localhost:8000/docs>
- UI: <http://localhost:8501>

---

## 7. Run the notebooks

The notebooks reproduce the EDA, the baseline, the transformer run, and the evaluation.

```powershell
python -m ipykernel install --user --name crsa --display-name "Review Sentiment (.venv)"
jupyter notebook
```

Headless execution (writes outputs back into the notebook files):

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/01_data_validation_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/02_baseline_model.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=36000 notebooks/03_distilbert_model.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/04_evaluation.ipynb
```

> ⚠️ Notebook 03 fine-tunes DistilBERT and overwrites `models/distilbert_imdb/`.
> Skip it if the checkpoint from step 4 is the one you want to keep.

---

## 8. Tests

```bash
pytest -q                 # everything
pytest tests/test_api.py -v   # API contract only
```

---

## Offline reproduction (no Hugging Face Hub access)

If the training machine cannot reach the Hugging Face Hub, place the 50,000-row IMDb
review CSV at `data/external/imdb_50k.csv` (columns `review`, `sentiment`) and add
`--offline-csv` to the data-loading commands:

```bash
python -m src.eda --offline-csv data/external/imdb_50k.csv --full
python -m src.train_baseline --offline-csv data/external/imdb_50k.csv --full
```

The loader rebuilds the canonical 25k/25k train/test division with a seeded stratified
split, so the offline path is reproducible even though it does not reuse the Hub's
prebuilt split. The transformer step still needs Hub access for the pretrained weights.
