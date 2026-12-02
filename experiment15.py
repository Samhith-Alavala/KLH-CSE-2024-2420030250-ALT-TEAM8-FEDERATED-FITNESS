# Experiment 15: End-to-End Text Classification Pipeline

import re
import nltk
import numpy as np

from nltk.corpus import stopwords
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from flask import Flask, request, jsonify


# Download stopwords
nltk.download("stopwords")

stop_words = set(stopwords.words("english"))


# Text preprocessing function
def preprocess_text(text):
    text = text.lower()

    # Remove punctuation and numbers
    text = re.sub(r"[^a-z\s]", "", text)

    # Tokenize
    tokens = text.split()

    # Remove stopwords
    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    return " ".join(tokens)


# Training data
texts = [
    "excellent product and great quality",
    "amazing service and wonderful experience",
    "very good product highly recommended",
    "I love this product",
    "fantastic quality and excellent service",

    "terrible product and poor quality",
    "awful service and horrible experience",
    "very bad product not recommended",
    "I hate this product",
    "terrible quality and poor service"
]

# Labels
# 1 = Positive
# 0 = Negative
labels = [1] * 5 + [0] * 5


# Preprocess training texts
cleaned_texts = [
    preprocess_text(text)
    for text in texts
]


# Create pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer()
    ),
    (
        "classifier",
        LogisticRegression(random_state=42)
    )
])


# Train model
model.fit(cleaned_texts, labels)


# Test texts
test_texts = [
    "excellent product with great quality",
    "terrible service and poor product"
]


# Test predictions
print("Test Predictions:")

for text in test_texts:

    cleaned = preprocess_text(text)

    prediction = model.predict([cleaned])[0]

    probability = model.predict_proba(
        [cleaned]
    )[0][1]

    print("\nOriginal:", text)
    print("Cleaned :", cleaned)

    if prediction == 1:
        print("Prediction: Positive")
    else:
        print("Prediction: Negative")

    print(
        f"Positive probability: {probability:.3f}"
    )


# Flask application
app = Flask(__name__)


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    text = data.get("text", "")

    cleaned_text = preprocess_text(text)

    prediction = model.predict(
        [cleaned_text]
    )[0]

    probability = model.predict_proba(
        [cleaned_text]
    )[0][1]

    if prediction == 1:
        result = "Positive"
    else:
        result = "Negative"

    return jsonify({
        "text": text,
        "prediction": result,
        "positive_probability": float(probability)
    })


# Run Flask server
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )

    