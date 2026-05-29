import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from PyPDF2 import PdfReader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


def find_pdf():
    if not os.path.exists(DATA_DIR):
        print("📁 'data' folder not found. Creating...")
        os.makedirs(DATA_DIR)
        print("👉 Ab 'data' folder me PDF daal aur dubara run kar")
        exit()

    pdf_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]

    if not pdf_files:
        print("❌ Koi PDF nahi mila!")
        print(f"👉 Yaha daal: {DATA_DIR}")
        exit()

    pdf_path = os.path.join(DATA_DIR, pdf_files[0])
    print(f"✅ PDF mila: {pdf_files[0]}")
    return pdf_path


def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content
    return text


def create_chunks(text, chunk_size=500):
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def main():
    print("🔍 PDF search kar raha hu...")
    pdf_path = find_pdf()

    print("📄 PDF load ho raha hai...")
    text = load_pdf(pdf_path)

    if not text.strip():
        print("❌ PDF empty hai ya read nahi ho raha")
        exit()

    print("✂️ Chunks bana raha hu...")
    chunks = create_chunks(text)
    print(f"📊 Total chunks: {len(chunks)}")

    print("🧠 Embeddings bana raha hu...")
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(chunks)

    print("💾 Save kar raha hu...")

    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    with open("vectors.pkl", "wb") as f:
        pickle.dump(vectors, f)

    print("✅ DONE! Sab save ho gaya")


if __name__ == "__main__":
    main()