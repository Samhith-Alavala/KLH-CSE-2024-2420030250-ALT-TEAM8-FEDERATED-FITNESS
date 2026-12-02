from gensim.models import Word2Vec
import numpy as np

sentences = [
    "king queen prince princess royal palace",
    "king rules the kingdom and queen rules the palace",
    "prince is the son of king and princess is the daughter of queen",
    "man woman boy girl",
    "man and woman are people",
    "boy and girl are children",
    "paris france london england",
    "paris is the capital of france",
    "london is the capital of england",
    "apple orange banana fruit",
    "apple and orange are fruit",
    "dog cat animal pet",
    "dog and cat are common pets",
    "car bus train vehicle transport",
    "car bus and train are vehicles"
]

tokenized_sentences = [
    sentence.lower().split()
    for sentence in sentences
]

model = Word2Vec(
    sentences=tokenized_sentences,
    vector_size=50,
    window=3,
    min_count=1,
    workers=1,
    sg=1,
    epochs=100,
    seed=42
)

print("===== WORD2VEC MODEL INFORMATION =====")
print("Vocabulary Size:", len(model.wv.index_to_key))
print("Embedding Dimension:", model.vector_size)

word = "king"
print("\nEmbedding of the word:", word)
print(np.round(model.wv[word][:10], 4))

print("\n===== MOST SIMILAR WORDS =====")
words = ["king", "queen", "apple", "dog"]

for word in words:
    similar_words = model.wv.most_similar(word, topn=3)

    print("\n", word)
    for similar_word, similarity in similar_words:
        print(similar_word, "->", round(similarity, 3))

print("\n===== SEMANTIC SIMILARITY =====")
pairs = [
    ("king", "queen"),
    ("man", "woman"),
    ("king", "apple"),
    ("dog", "cat")
]

for word1, word2 in pairs:
    similarity = model.wv.similarity(word1, word2)
    print(
        f"Similarity({word1}, {word2}) = "
        f"{similarity:.3f}"
    )

model.save("word2vec_gensim_model.model")
print("\nWord2Vec model saved successfully.")
