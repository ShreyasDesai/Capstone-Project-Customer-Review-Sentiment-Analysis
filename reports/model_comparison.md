# Model comparison

| Metric | TF-IDF + Logistic Regression | DistilBERT (fine-tuned) |
|---|---|---|
| Accuracy | 0.8972 | 0.8754 |
| Precision (positive) | 0.8837 | 0.8334 |
| Recall (positive) | 0.9156 | 0.9394 |
| F1 (positive) | 0.8994 | 0.8832 |
| ROC-AUC | 0.9622 | 0.9586 |
| PR-AUC | 0.9611 | 0.9592 |
| Mean inference latency (ms/review) | 0.21 | 131.29 |
| Test reviews evaluated | 24,789 | 5,000 |
