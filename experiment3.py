import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("cleaned_reviews.csv")

print("Cleaned Reviews:")
print(df["Cleaned_Review"])

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["Cleaned_Review"])

vocabulary = vectorizer.get_feature_names_out()

print("\nVocabulary:")
print(vocabulary)

tfidf_matrix = X.toarray()

print("\nTF-IDF Matrix:")
print(tfidf_matrix)

tfidf_df = pd.DataFrame(
    tfidf_matrix,
    columns=vocabulary
)

tfidf_df.insert(0, "ReviewID", df["ReviewID"])

tfidf_df.to_csv("tfidf_features.csv", index=False)

print("\nTF-IDF features saved as tfidf_features.csv")
