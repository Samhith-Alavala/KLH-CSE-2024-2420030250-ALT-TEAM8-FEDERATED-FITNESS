import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("bank_reviews_dataset.csv")
print("Dataset Preview")
print(df.head())
X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("rf", RandomForestClassifier(n_estimators=100, random_state=42))
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("\nAccuracy:")
print(accuracy_score(y_test, predictions))
print("\nClassification Report")
print(classification_report(y_test, predictions))
print("\nConfusion Matrix")
print(confusion_matrix(y_test, predictions))
print("\nActual vs Predicted")
print(pd.DataFrame({"Actual": y_test.values, "Predicted": predictions}))

new_reviews = [
    "The customer support was excellent.",
    "Hidden charges were very disappointing.",
    "Internet banking is easy to use."
]
new_predictions = model.predict(new_reviews)
print("\nPredictions for New Reviews")
for review, label in zip(new_reviews, new_predictions):
    print(f"{review} --> {label}")
