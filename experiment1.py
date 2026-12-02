import pandas as pd
import nltk
import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

df = pd.read_csv("customer_reviews.csv")

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words
        and word not in string.punctuation
    ]

    stemmed_words = [
        stemmer.stem(word)
        for word in tokens
    ]

    lemmatized_words = [
        lemmatizer.lemmatize(word)
        for word in stemmed_words
    ]

    return " ".join(lemmatized_words)

df["Cleaned_Review"] = df["Review"].apply(preprocess_text)

df.to_csv("cleaned_reviews.csv", index=False)

print(df[["Review", "Cleaned_Review"]])
print("\nCleaned reviews saved as cleaned_reviews.csv")
