from gensim import corpora
from gensim.models import LdaModel

# Sample documents
documents = [
    "football team player match goal stadium",
    "football player scored goals team championship",
    "football training player team fitness goals",

    "machine learning artificial intelligence model training",
    "deep learning neural network artificial intelligence",
    "machine learning algorithms data prediction model",

    "online shopping customer product price discount",
    "customers compare product prices shopping online",
    "ecommerce shopping products discount delivery customer"
]

# Preprocess documents
texts = [doc.lower().split() for doc in documents]

# Create dictionary
dictionary = corpora.Dictionary(texts)

# Create Bag of Words corpus
corpus = [
    dictionary.doc2bow(text)
    for text in texts
]

print("Vocabulary size:", len(dictionary))

# Create LDA model
lda_model = LdaModel(
    corpus=corpus,
    id2word=dictionary,
    num_topics=3,
    random_state=42,
    passes=20,
    iterations=100
)

# Display topics
print("\nTopics:")
for topic_id, topic in lda_model.print_topics(
    num_topics=3,
    num_words=5
):
    print(f"Topic {topic_id}: {topic}")

# Display dominant topic for each document
print("\nDominant topic for each document:")

for i, bow in enumerate(corpus, 1):
    topic_distribution = lda_model.get_document_topics(bow)

    dominant_topic = max(
        topic_distribution,
        key=lambda x: x[1]
    )

    print(
        f"Document {i}: "
        f"Topic {dominant_topic[0]} "
        f"(Probability: {dominant_topic[1]:.4f})"
    )