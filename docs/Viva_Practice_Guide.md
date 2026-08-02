# Viva Practice Guide: Customer Review Sentiment Analysis

## 60-second opening

My capstone addresses a common customer-experience problem: organisations receive more reviews than teams can read manually. I built a binary sentiment-classification workflow using the IMDb Large Movie Review Dataset, where `0` represents negative and `1` represents positive sentiment. The project starts with a transparent TF-IDF plus Logistic Regression baseline and provides a DistilBERT fine-tuning pipeline for a more context-aware comparison. It evaluates models using accuracy, precision, recall, F1, ROC-AUC, a confusion matrix, and inference latency. Finally, the Streamlit prototype loads a saved model artefact and returns a sentiment prediction and confidence for new review text. The system is intended to support human review, especially for low-confidence or high-impact cases, not replace it.

## Questions you are likely to be asked

### 1. What problem are you solving?

Binary sentiment classification: identify whether an English review is positive or negative so teams can prioritise large volumes of feedback for review.

### 2. Why did you use the IMDb dataset?

It is a public, labelled dataset with balanced positive and negative reviews, so it is suitable for a reproducible binary NLP benchmark. I would validate on actual target-domain reviews before production use because movie language differs from ecommerce or support language.

### 3. What are the labels?

`0` means negative and `1` means positive.

### 4. Why do you need a baseline model?

TF-IDF plus Logistic Regression is fast, interpretable, and gives a credible benchmark. It tells me whether transformer complexity gives meaningful additional value and helps reveal data or split issues early.

### 5. How does TF-IDF work?

It converts text into numeric features. A term gets a larger weight when it is important in one review but less common across the whole corpus. I use unigrams and bigrams so phrases such as “not good” can be represented.

### 6. Why Logistic Regression?

It is a strong classifier for sparse text features, trains quickly, returns class probabilities, and is easier to interpret than a deep model.

### 7. Why use DistilBERT rather than BERT?

DistilBERT retains much of BERT’s language understanding while being smaller and faster. It is a practical choice for a capstone prototype, especially when compute is limited.

### 8. What does fine-tuning mean?

Starting with a language model that has already learned general language patterns, then training it further on labelled IMDb sentiment examples so its weights adapt to this classification task.

### 9. How did you avoid data leakage?

The pipeline keeps a held-out test set separate from training. It creates the validation set only from the training split using a fixed random seed and stratification. The test set is used only for final evaluation.

### 10. Why stratify the split?

Stratification preserves the positive/negative class balance in each split. That makes training and evaluation more representative and stable.

### 11. Which metrics matter most, and why?

Accuracy is useful for balanced data, but it is not enough. Precision shows how trustworthy positive flags are, recall shows how many true positives are found, F1 balances both, ROC-AUC assesses probability ranking, the confusion matrix exposes error types, and latency assesses practical usability.

### 12. What is a confusion matrix?

It compares actual and predicted classes: true positives, true negatives, false positives, and false negatives. It shows what kinds of mistakes the model makes, not just how many.

### 13. What is ROC-AUC?

It measures how well predicted probabilities rank positive reviews above negative reviews across classification thresholds. A higher value means better separation.

### 14. What does confidence mean in the app?

For the baseline, it is the larger of the predicted positive and negative probabilities. It is useful for triage but should not be treated as a guarantee of correctness.

### 15. How does the Streamlit app work?

It loads the saved baseline model artefact, accepts review text, calls `predict_proba`, then displays the predicted sentiment, positive probability, and confidence. It does not retrain when the app starts.

### 16. What is a known failure case?

Sarcasm and mixed sentiment. For example, “Wonderful - another three hours of nothing happening” contains positive words but communicates a negative opinion.

### 17. What are the main limitations?

Domain shift from movie reviews to business reviews, transformer truncation of long text, sarcasm and nuanced opinions, and potential changes in language over time.

### 18. How would you improve the project?

Validate on consented target-domain data; calibrate probabilities and set a human-review threshold; perform systematic error analysis; track data and experiments with DVC or MLflow; and consider aspect-based sentiment only after obtaining suitable labels.

### 19. Why is responsible AI relevant here?

Sentiment scores could influence customer-service priorities. Incorrect scores can cause missed problems or unfair actions, so the model must support human judgment and be monitored for errors.

### 20. What would you do if the baseline beats DistilBERT?

Choose the baseline unless the transformer has a demonstrated advantage on the relevant error cases. A more complex model is not automatically better when it is slower, harder to deploy, or does not improve the agreed evaluation metrics.

## If asked for a metric you have not generated

Say this clearly: “I would not state an unverified number. The repository generates the held-out metrics and confusion matrix after training, and I would report the exact saved experiment output.” Then explain what the metric means and how you would use it to choose a model.

## Viva demonstration checklist

1. Open the GitHub repository and point to the README.
2. Explain `src/data.py`: dataset validation and stratified splitting.
3. Explain `src/train_baseline.py`: TF-IDF plus Logistic Regression.
4. Explain `src/train_transformer.py`: DistilBERT fine-tuning configuration.
5. Open `app.py` and show that it loads an artefact rather than retraining.
6. Use three reviews: one positive, one negative, and one mixed/sarcastic example.
7. End with limitations and the human-in-the-loop recommendation.

## Calm, credible closing

The project is designed as an end-to-end, reproducible NLP workflow rather than only a model notebook. Its value is that it combines a practical baseline, an advanced transformer path, complete evaluation, deployment readiness, and explicit safeguards around responsible use.
