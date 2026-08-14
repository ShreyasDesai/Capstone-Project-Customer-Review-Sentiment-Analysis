# Step-by-step: finish and publish the capstone update

Everything below runs on **your Windows PC**, in a normal PowerShell window — not
through the Cowork session. Git inside the Cowork mount cannot delete files, which is
what left lock files behind earlier.

Total hands-on time: about 10 minutes, plus 30–60 minutes of unattended training.

---

## Step 0 — Open PowerShell in the project folder

Press `Win`, type `powershell`, open it, then:

```powershell
cd "C:\Shreyas\Hero Vired\PG Data Science - AIML\Capstone Project - Customer_Review_Sentiment_Analysis\customer-review-sentiment-analysis"
```

Confirm you are in the right place and on the right commit:

```powershell
git log --oneline -1
git branch
```

**Expect to see:**

```
3345e80 Add results, evaluation reports, FastAPI service, Docker, and expanded tests

* bundle-feature/results-and-deployment
  bundle-main
  main
```

If `git status` complains about an existing `.lock` file, delete the file it names and
try again. (I moved the ones I created into `..\_to_delete\git-locks\`, so this should
not happen.)

---

## Step 1 — Tidy the branch names

The branch arrived with a `bundle-` prefix because it was transferred as a git bundle.
Rename it and drop the leftover helper branch:

```powershell
git branch -m bundle-feature/results-and-deployment feature/results-and-deployment
git branch -D bundle-main
git branch
```

**Expect:**

```
* feature/results-and-deployment
  main
```

---

## Step 2 — Push the branch to GitHub

```powershell
git push -u origin feature/results-and-deployment
```

If GitHub asks you to sign in, use your browser login or a personal access token.

**Expect** a line ending in:

```
 * [new branch]      feature/results-and-deployment -> feature/results-and-deployment
```

At this point everything I built is safely on GitHub. The steps below add the DistilBERT
numbers.

> **Checkpoint.** Open your repo on GitHub and confirm you can see `REPORT.md`,
> `scripts.md`, the `api/` and `docker/` folders, and `reports/figures/`.

---

## Step 3 — Set up the Python environment

Skip to Step 4 if you already have a working `.venv` in this folder.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Your prompt should now start with `(.venv)`.

> **If PowerShell blocks the activation script** with an execution-policy error, run:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> ```
> then run the `Activate.ps1` line again. This only affects the current window.

> **If `py -3.11` is not found**, try `py -3.12`, `py -3.10`, or just `python`.
> Anything from 3.10 upward works.

---

## Step 4 — Verify the project before training

```powershell
pytest -q
```

**Expect:** `25 passed`.

If tests fail here, stop and send me the output — training on a broken environment
wastes an hour.

---

## Step 5 — Fine-tune DistilBERT

This is the one step I could not run for you: the sandbox had no access to the Hugging
Face Hub, so the pretrained weights could not be downloaded. Your PC has internet, so
this will work.

```powershell
python -m src.train_transformer --sample-size 5000 --epochs 2
```

**What happens:** it downloads `distilbert-base-uncased` (~250 MB, once), fine-tunes for
2 epochs, evaluates on the held-out test split, and prints the metrics.

**How long:** roughly 30–60 minutes on CPU; a few minutes if you have an NVIDIA GPU.
Leave the window open — closing it kills the run.

**Expect** a JSON block at the end, something like:

```json
{
  "accuracy": 0.89,
  "precision": 0.88,
  "recall": 0.90,
  "f1": 0.89,
  "roc_auc": 0.95,
  ...
}
```

The exact numbers are whatever your run produces — that is the point. Do not be alarmed
if accuracy lands close to the baseline's 89.72%: on a 5,000-review sample that is a
normal result, and it is a genuinely interesting finding to discuss in the viva rather
than a failure. See the note at the end of this document.

> **If it runs out of memory**, lower the batch size:
> ```powershell
> python -m src.train_transformer --sample-size 5000 --epochs 2 --batch-size 8
> ```

> **If you have a GPU and want stronger numbers**, use more data:
> ```powershell
> python -m src.train_transformer --full --epochs 3
> ```

---

## Step 6 — Regenerate every report

**Do not skip this.** This is the step that writes the DistilBERT numbers into every
document.

```powershell
python -m src.make_reports
```

**Expect:**

```
Regenerated:
  reports/evaluation_report.md
  reports/model_comparison.md
  reports/figures/model_comparison.png
  models/final_model_config.json
  README.md (results block)
  REPORT.md (results block)
```

Now open `README.md` and check the Results table. Every cell that previously said
`_not yet trained_` should hold a real number.

---

## Step 7 — Commit and push the results

```powershell
git add -A
git status --short
```

**Expect to see** modified `README.md`, `REPORT.md`, `reports/evaluation_report.md`,
`models/final_model_config.json`, plus new `reports/metrics_distilbert.json` and several
new `reports/figures/*_distilbert.png`.

You should **not** see `models/distilbert_imdb/` — the fine-tuned model itself is
deliberately gitignored because it is several hundred megabytes. The metrics, figures
and config that describe it are all committed, which is what a reviewer needs.

```powershell
git commit -m "Add DistilBERT fine-tuning results and regenerated reports"
git push
```

---

## Step 8 — Merge into `main`

Either through the GitHub website:

1. Open your repository on GitHub.
2. Click **Compare & pull request** on the yellow banner.
3. Give it a title, click **Create pull request**, then **Merge pull request**.

Or from PowerShell:

```powershell
git checkout main
git pull
git merge feature/results-and-deployment
git push
```

---

## Step 9 — Check the deployment works

Worth doing before the viva — being able to show a running API is a strong moment.

**Terminal 1:**

```powershell
.venv\Scripts\Activate.ps1
uvicorn api.main:app --reload --port 8000
```

Open <http://127.0.0.1:8000/docs>, expand `POST /predict`, click **Try it out**, paste:

```json
{ "text": "The plot is confusing, the pacing drags, and the dialogue feels wooden." }
```

and click **Execute**. You should get back `"sentiment": "Negative"` with a confidence
score and the responsible-use disclaimer.

**Terminal 2:**

```powershell
.venv\Scripts\Activate.ps1
streamlit run app.py
```

Opens at <http://localhost:8501>. Three tabs: single review, batch CSV scoring, and the
evaluation evidence.

Press `Ctrl+C` in each window to stop.

---

## Step 10 — Clean up

Two leftovers from the file transfer, both safe to delete in File Explorer:

- `..\capstone-update.bundle` — the git bundle used to move the branch onto your PC.
- `..\_to_delete\` — git lock files the Cowork mount would not let me remove.

---

## Optional — Run the notebooks

Notebooks 01, 02 and 04 already contain executed outputs. Notebook 03 (DistilBERT) does
not, because it needs the same weights Step 5 downloads. To fill it in:

```powershell
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=36000 notebooks\03_distilbert_model.ipynb
```

This retrains the model and takes as long as Step 5 again. It is not required — the CLI
run in Step 5 produces the artefacts that the reports use. Do it only if you want the
notebook to show its own outputs during the viva.

---

## A note for the viva

If DistilBERT lands close to the baseline, that is worth **leading with** rather than
apologising for. The honest reading:

- A well-tuned TF-IDF + bigram model is a genuinely strong baseline on IMDb. Published
  work puts linear models around 88–90% on this dataset, which is where yours sits.
- 5,000 training reviews is a small sample for fine-tuning. The transformer's advantage
  widens considerably with more data — `--full` is the experiment that shows it.
- 41.6% of reviews exceed the 256-token window, so the transformer is only reading part
  of the text on nearly half the test set. That is measured in `reports/eda_report.md`,
  not hand-waved.
- The baseline is roughly two orders of magnitude faster and fully interpretable. If the
  accuracy gap is small, the baseline may be the better **product** decision — and being
  able to say that, with numbers, is a stronger answer than "the transformer won".

Examiners tend to reward a candidate who can explain why the expected result did not
appear far more than one who reports a big number without interrogating it.

---

## If something goes wrong

Send me the exact command you ran and the full error text, and I will work through it
with you. The most common issues:

| Symptom | Likely cause | Fix |
|---|---|---|
| `Activate.ps1 cannot be loaded` | PowerShell execution policy | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `Unable to create '.git/index.lock'` | Leftover lock file | Delete the file named in the error |
| `OSError` / connection error in Step 5 | No internet, or a proxy blocking Hugging Face | Check the connection; a corporate VPN may block it |
| `CUDA out of memory` / process killed | Batch size too large | Add `--batch-size 8` |
| Results table still says `_not yet trained_` | Step 6 was skipped | Run `python -m src.make_reports` |
