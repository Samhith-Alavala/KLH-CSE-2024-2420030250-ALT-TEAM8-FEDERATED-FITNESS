import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("news_dataset.csv")
X = df["text"]
y = df["category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("svm", SVC(kernel="linear"))
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report")
print(classification_report(y_test, predictions))
print("\nConfusion Matrix")
print(confusion_matrix(y_test, predictions))

print("\nActual vs Predicted")
print(pd.DataFrame({"Actual": y_test.values, "Predicted": predictions}))

new_text = [
    "Artificial Intelligence is changing industries",
    "The football team won the championship",
    "The government passed a budget"
]
new_predictions = model.predict(new_text)
print("\nPredictions for New Text")
for sentence, category in zip(new_text, new_predictions):
    print(sentence, "->", category)
