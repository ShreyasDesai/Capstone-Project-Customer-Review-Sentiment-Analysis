# Project Scope and Responsible Use

## Business question

Can a binary classifier identify likely positive and negative customer-review sentiment quickly enough to help customer-experience teams prioritise human review?

## Objective

Build, compare, and deploy a TF-IDF + Logistic Regression baseline and a fine-tuned DistilBERT classifier using the IMDb Large Movie Review Dataset. The final prototype presents sentiment, confidence, and sample outputs for new text.

## Success measures

Evaluate accuracy, precision, recall, F1 score, ROC-AUC, confusion matrix, and mean inference latency on a held-out IMDb test split. A transformer should be compared with the baseline using the same reproducible split logic.

## Scope boundaries

- Binary English-language sentiment classification only: label `0` is negative and `1` is positive.
- No aspect-based or multilingual classification.
- The IMDb domain is a proxy for customer-review text, not evidence of performance on ecommerce or support data.

## Responsible use

Predictions are decision-support signals. A human should review low-confidence predictions, negative-review escalations, and any action that may affect a customer. The model may fail on sarcasm, mixed sentiment, long inputs, or language that differs from movie reviews.
