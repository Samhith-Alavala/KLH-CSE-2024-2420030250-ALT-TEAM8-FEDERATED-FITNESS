import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA

documents = [
    "machine learning algorithms analyze data and make predictions",
    "deep learning uses neural networks for complex data analysis",
    "natural language processing analyzes human language and text",
    "text classification uses machine learning for document prediction",
    "neural networks are useful for deep learning applications",
    "natural language processing is used for sentiment analysis",
    "machine learning improves prediction accuracy from data",
    "text mining extracts useful information from documents",
    "deep learning and machine learning are important in AI",
    "sentiment analysis classifies text into positive and negative categories",
    "document classification is a common natural language processing task",
    "data analysis and visualization help understand machine learning results"
]

vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(documents)

print("===== BEFORE PCA =====")
print("Number of documents:", X.shape[0])
print("Number of TF-IDF features:", X.shape[1])
print("Original feature matrix shape:", X.shape)

X_dense = X.toarray()

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_dense)

print("\n===== AFTER PCA =====")
print("Reduced feature matrix shape:", X_pca.shape)
print("Explained variance ratio:")
print(np.round(pca.explained_variance_ratio_, 4))

print(
    "Total variance preserved:",
    round(pca.explained_variance_ratio_.sum(), 4)
)

result = pd.DataFrame(
    X_pca,
    columns=["Principal_Component_1", "Principal_Component_2"]
)

result.index = [
    f"Document_{i+1}"
    for i in range(len(documents))
]

print("\n===== PCA TRANSFORMED FEATURES =====")
print(result.round(4).to_string())

plt.figure(figsize=(9, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    s=80
)

for i in range(len(documents)):
    plt.annotate(
        f"D{i+1}",
        (X_pca[i, 0], X_pca[i, 1]),
        xytext=(5, 5),
        textcoords="offset points"
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Visualization of TF-IDF Text Features")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
