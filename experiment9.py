import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

model_name = "bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()

print("BERT model loaded successfully!")
print("Model:", model_name)
print("Hidden size:", model.config.hidden_size)

sentences = [
    "I went to the bank to deposit money.",
    "The fisherman sat on the bank of the river."
]

all_embeddings = []

for sentence in sentences:
    inputs = tokenizer(
        sentence,
        return_tensors="pt"
    )

    print("\nSentence:")
    print(sentence)

    tokens = tokenizer.convert_ids_to_tokens(
        inputs["input_ids"][0]
    )

    print("\nTokens:")
    print(tokens)

    with torch.no_grad():
        outputs = model(**inputs)

    embeddings = outputs.last_hidden_state

    print("\nEmbedding Shape:")
    print(embeddings.shape)

    all_embeddings.append(
        (tokens, embeddings[0])
    )

print("\n======================================")
print("CONTEXTUAL EMBEDDING OF 'BANK'")
print("======================================")

bank_embeddings = []

for i, (tokens, embeddings) in enumerate(all_embeddings):
    bank_position = tokens.index("bank")
    bank_vector = embeddings[bank_position]
    bank_embeddings.append(bank_vector)

    print("\nSentence", i + 1)
    print(sentences[i])

    print("\nFirst 10 values of BERT embedding:")
    print(np.round(bank_vector[:10].numpy(), 4))

vector1 = bank_embeddings[0]
vector2 = bank_embeddings[1]

cosine_similarity = torch.nn.functional.cosine_similarity(
    vector1.unsqueeze(0),
    vector2.unsqueeze(0)
)

print("\n======================================")
print("CONTEXTUAL SIMILARITY")
print("======================================")

print(
    "Cosine similarity between the two 'bank' embeddings:",
    round(cosine_similarity.item(), 4)
)

print("\n======================================")
print("SENTENCE REPRESENTATIONS")
print("======================================")

for i, (tokens, embeddings) in enumerate(all_embeddings):
    sentence_embedding = embeddings.mean(dim=0)

    print("\nSentence", i + 1)
    print(sentences[i])
    print("Sentence embedding dimension:", sentence_embedding.shape[0])
    print("First 10 values:")
    print(np.round(sentence_embedding[:10].numpy(), 4))

print("\n======================================")
print("LAB COMPLETED SUCCESSFULLY")
print("======================================")
