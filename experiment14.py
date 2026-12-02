import shap
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Sample texts
texts = [
    "excellent amazing wonderful great product",
    "very good product and excellent service",
    "amazing quality and wonderful experience",
    "great product highly recommended",
    "good quality and nice service",

    "bad terrible poor product",
    "awful horrible service",
    "terrible quality and bad experience",
    "poor product not recommended",
    "unhappy with the bad service"
]

# Labels
# 1 = Positive
# 0 = Negative
labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]

# Convert text to TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

# Train Logistic Regression
model = LogisticRegression(random_state=42)
model.fit(X, labels)

# Create SHAP explainer
explainer = shap.LinearExplainer(model, X)

# Explain the first document
document_index = 0
document = texts[document_index]

X_document = X[document_index]

shap_values = explainer(X_document)

# Get feature names
feature_names = vectorizer.get_feature_names_out()

# Get SHAP values
values = shap_values.values[0]

# Sort features by absolute SHAP value
top_indices = np.argsort(
    np.abs(values)
)[::-1][:8]

print("Document:")
print(document)

print("\nTop SHAP feature contributions:")

for index in top_indices:
    print(
        f"{feature_names[index]}: "
        f"{values[index]:.4f}"
    )

# Prediction
prediction = model.predict(X_document)[0]

# Positive probability
positive_probability = model.predict_proba(
    X_document
)[0][1]

print("\nPrediction:")

if prediction == 1:
    print("Positive")
else:
    print("Negative")

print(
    f"Positive probability: "
    f"{positive_probability:.4f}"
)