import pickle
from sklearn.metrics.pairwise import cosine_similarity
import requests

def load_all():
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    with open("vectors.pkl", "rb") as f:
        vectors = pickle.load(f)

    return chunks, vectorizer, vectors


def search(query, chunks, vectorizer, vectors, top_k=3):
    query_vec = vectorizer.transform([query])
    similarity = cosine_similarity(query_vec, vectors)[0]
    top_indices = similarity.argsort()[-top_k:][::-1]
    return [chunks[i] for i in top_indices]


def ask_llm(query, context):
    prompt = f"""
Answer ONLY from the context.
If not found, say "I don't know".

Context:
{context}

Question: {query}
Answer:
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json()["response"]


def main():
    print("🔍 Loading RAG data...")
    chunks, vectorizer, vectors = load_all()

    while True:
        query = input("\n💬 Ask question (type 'exit'): ")

        if query.lower() == "exit":
            break

        results = search(query, chunks, vectorizer, vectors)
        context = "\n\n".join(results)

        print("\n🤖 Generating answer...\n")
        answer = ask_llm(query, context)

        print("✅ Answer:\n")
        print(answer)


if __name__ == "__main__":
    main()