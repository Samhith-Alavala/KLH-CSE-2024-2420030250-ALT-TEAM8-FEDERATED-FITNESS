import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("customer_reviews_with_sentiment.csv")

X = df["Review"]
y = df["Sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english"
        )
    ),
    (
        "logistic_regression",
        LogisticRegression(max_iter=1000)
    )
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Test Reviews:")
print(
    pd.DataFrame({
        "Review": X_test.values,
        "Actual": y_test.values,
        "Predicted": y_pred
    })
)

accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:")
print(accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("Confusion Matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=["Negative", "Neutral", "Positive"]
    )
)
