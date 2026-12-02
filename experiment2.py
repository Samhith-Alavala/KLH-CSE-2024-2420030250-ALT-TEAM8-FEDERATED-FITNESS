import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

df = pd.read_csv("cleaned_reviews.csv")

print("Cleaned Reviews:")
print(df["Cleaned_Review"])

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["Cleaned_Review"])

vocabulary = vectorizer.get_feature_names_out()

print("\nVocabulary:")
print(vocabulary)

bow_matrix = X.toarray()

print("\nBag-of-Words Matrix:")
print(bow_matrix)

bow_df = pd.DataFrame(
    bow_matrix,
    columns=vocabulary
)

bow_df.to_csv("bow_features.csv", index=False)

print("\nBag-of-Words features saved as bow_features.csv")
