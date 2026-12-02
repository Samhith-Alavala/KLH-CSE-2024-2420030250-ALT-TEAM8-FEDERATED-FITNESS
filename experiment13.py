from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# Sample reviews
texts = [
    "excellent product very good quality",
    "amazing product and wonderful service",
    "great experience highly recommended",
    "I love this product",
    "very happy with the purchase",
    "fantastic service and quality",
    "good product worth the money",
    "excellent quality and fast delivery",

    "terrible product very bad quality",
    "awful experience very disappointed",
    "poor service and bad product",
    "I hate this product",
    "very unhappy with the purchase",
    "horrible service and quality",
    "bad product not worth the money",
    "terrible quality and slow delivery"
]

# Labels
# 1 = Positive
# 0 = Negative
y = [1] * 8 + [0] * 8

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    texts,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Create pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(random_state=42))
])

# Train the model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Prediction probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)
recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)
f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)
roc_auc = roc_auc_score(y_test, y_prob)

# Display results
print("Accuracy :", f"{accuracy:.4f}")
print("Precision:", f"{precision:.4f}")
print("Recall   :", f"{recall:.4f}")
print("F1 Score :", f"{f1:.4f}")
print("ROC-AUC  :", f"{roc_auc:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)