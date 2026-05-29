import faiss
import pickle


def load_all():
    try:
        index = faiss.read_index("faiss_index.bin")

        with open("vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)

        with open("chunks.pkl", "rb") as f:
            chunks = pickle.load(f)

        return index, vectorizer, chunks

    except FileNotFoundError:
        print("❌ Missing files! Run ingest.py first.")
        exit()


def search(query, index, vectorizer, chunks, top_k=5):
    query_vector = vectorizer.transform([query]).toarray().astype("float32")

    distances, indices = index.search(query_vector, top_k)

    results = []
    for idx in indices[0]:
        if idx < len(chunks):
            results.append(chunks[idx])

    return results


if __name__ == "__main__":
    print("🤖 Loading RAG system...\n")

    index, vectorizer, chunks = load_all()

    print("✅ RAG Ready! Type 'exit' to quit\n")

    while True:
        query = input("❓ Ask: ")

        if query.lower() == "exit":
            break

        results = search(query, index, vectorizer, chunks)

        print("\n🧠 Top Results:\n")

        for i, res in enumerate(results):
            print(f"{i+1}. {res[:300]}...\n")

        print("=" * 50)