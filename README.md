# Customer Review Sentiment Analysis using BERT

An end-to-end AI/ML capstone for binary sentiment classification. It uses the [IMDb Large Movie Review Dataset](https://huggingface.co/datasets/stanfordnlp/imdb) to compare a transparent TF-IDF + Logistic Regression baseline with a fine-tuned DistilBERT model, then serves predictions through Streamlit.

## Project goals

- Classify English reviews as negative (`0`) or positive (`1`).
- Establish a reproducible, interpretable baseline before transformer training.
- Evaluate accuracy, precision, recall, F1, ROC-AUC, confusion matrices, and inference latency.
- Provide a lightweight text-input prototype for customer-experience, marketing, product, and support teams.

## Repository structure

```text
app.py                         Streamlit prototype
data/sample_reviews.csv        Tiny smoke-test data only
docs/project_scope.md          Scope, limitations, and responsible-use statement
notebooks/                     EDA, baseline, and transformer walkthroughs
reports/                       Generated metrics, figures, and experiment manifests
src/data.py                    IMDb access, validation, and reproducible splits
src/train_baseline.py          TF-IDF + Logistic Regression pipeline
src/train_transformer.py       DistilBERT fine-tuning pipeline
tests/                         Unit tests for prediction behaviour
```

## Setup

Requirements: Python 3.10+ and, for transformer fine-tuning, a CUDA GPU is recommended but not required.

```bash
git clone https://github.com/ShreyasDesai/Capstone-Project-Customer-Review-Sentiment-Analysis.git
cd customer-review-sentiment-analysis
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install dependencies and verify the project:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install pytest
pytest -q
```

## Reproducible modelling workflow

The pipeline loads `stanfordnlp/imdb` through Hugging Face Datasets, validates the expected `text` and `label` fields, and performs a seed-controlled, stratified validation split. Default `--sample-size 5000` keeps the first run practical. Use `--full` for the complete labelled training set.

### 1. Baseline: TF-IDF + Logistic Regression

```bash
python -m src.train_baseline --sample-size 5000
# Full-data version
python -m src.train_baseline --full
```

Outputs:

- `models/baseline_tfidf_logreg.joblib`
- `reports/metrics_baseline.json`
- `reports/confusion_matrix_baseline.png`
- `reports/baseline_experiment.json`

For an offline smoke test only (never use its metrics in the final report):

```bash
python -m src.train_baseline --smoke-test
```

### 2. Advanced model: fine-tuned DistilBERT

```bash
python -m src.train_transformer --sample-size 5000 --epochs 2
# Full data / longer run
python -m src.train_transformer --full --epochs 3 --batch-size 16
```

The advanced pipeline tokenizes with `distilbert-base-uncased`, truncates reviews at 256 tokens, saves the best model to `models/distilbert_imdb/`, and writes matched held-out metrics and a confusion matrix to `reports/`.

## Run the prototype

Train the baseline once, then start the app. It loads the saved artefact; it never retrains on app start.

```bash
streamlit run app.py
```

Try these examples:

1. `An absorbing film with a terrific cast and a warm ending.`
2. `The plot is confusing, the pacing drags, and the dialogue feels wooden.`
3. `It has some memorable scenes, although the middle act loses momentum.`

Known failure case: sarcasm or mixed sentiment, such as `Wonderful - another three hours of nothing happening.`, may be classified incorrectly because surface positive words can outweigh the intended meaning.

## Evaluation and interpretation

Use the generated JSON files and confusion matrices in the final presentation. Do not invent or copy metrics: run both experiments with the selected data size, record the exact settings from each experiment manifest, and compare models on the same held-out IMDb test split.

Evaluate more than a headline score:

- **Accuracy**: overall proportion of correct predictions.
- **Precision**: of reviews flagged positive, how many are positive.
- **Recall**: of true positive reviews, how many the model finds.
- **F1**: balance of precision and recall.
- **ROC-AUC**: ranking quality across probability thresholds.
- **Confusion matrix and sample errors**: where the model fails.
- **Mean inference latency**: speed per review on the test split.

## Limitations and responsible use

IMDb movie reviews are not a substitute for ecommerce, service, or support language. Long text is truncated in the transformer pipeline; sarcasm, nuanced opinions, and mixed sentiment may be misclassified. Predictions should prioritise human review, not autonomously determine customer-service actions. See [docs/project_scope.md](docs/project_scope.md) for the full scope.

## Future improvements

- Validate on a consented business-review dataset before operational use.
- Add calibrated confidence thresholds and a human-review queue.
- Extend to aspect-based sentiment analysis after collecting labelled aspect data.
- Track experiments and data versions with an MLOps tool such as MLflow or DVC.

## License

This is an academic capstone project. Respect the IMDb dataset's terms and the Hugging Face dataset licence when using or distributing data.
