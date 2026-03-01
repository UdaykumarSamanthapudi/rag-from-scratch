# ================= IMPORTS =================
from pypdf import PdfReader
import os
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

# ================= LOAD EMBEDDING MODEL =================
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model loaded.\n")


# ================= PDF LOADER =================
def load_pdfs(folder_path):
    documents = []

    for file in os.listdir(folder_path):
        if file.endswith(".pdf"):
            file_path = os.path.join(folder_path, file)

            reader = PdfReader(file_path)
            text = ""

            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"  # ✅ FIXED newline

            documents.append({
                "file_name": file,
                "text": text
            })

    return documents


# ================= CHUNKING =================
def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ================= CREATE EMBEDDINGS =================
def create_embeddings(chunks, batch_size=64):
    embeddings = model.encode(
        chunks,
        batch_size=batch_size,
        show_progress_bar=True
    )
    return embeddings


# ================= COSINE SIMILARITY =================
def cosine_similarity(query_vec, chunk_vecs):
    query_norm = query_vec / np.linalg.norm(query_vec)
    chunk_norms = chunk_vecs / np.linalg.norm(chunk_vecs, axis=1, keepdims=True)

    similarities = np.dot(chunk_norms, query_norm)
    return similarities


# ================= RETRIEVER =================
def retrieve_top_k(query, chunks, embeddings, k=3):
    # embed the query
    query_embedding = model.encode([query])[0]

    # compute similarities
    similarities = cosine_similarity(query_embedding, embeddings)

    # get top-k indices
    top_k_indices = np.argsort(similarities)[-k:][::-1]

    # fetch chunks
    top_chunks = [chunks[i] for i in top_k_indices]

    return top_chunks


# ================= OLLAMA GENERATION =================
def generate_answer(query, context_chunks, model_name="llama3"):
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are a helpful AI assistant.

Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{query}

Answer:
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model_name,
            "prompt": prompt,
            "stream": False
        }
    )

    result = response.json()
    return result["response"]


# ================= MAIN =================
if __name__ == "__main__":
    DATA_PATH = "data"  # your PDFs folder

    docs = load_pdfs(DATA_PATH)

    for doc in docs:
        print(f"\nLoaded: {doc['file_name']}")

        # chunking
        chunks = chunk_text(doc["text"])
        print("Total chunks:", len(chunks))

        # embeddings
        print("\nCreating embeddings...")
        embeddings = create_embeddings(chunks)
        print("Embeddings shape:", embeddings.shape)

        # test query
        query = "What is an instance variable?"

        # retrieval
        print("\nRetrieving top chunks...")
        top_chunks = retrieve_top_k(query, chunks, embeddings, k=3)
        # ✅ ADD DEBUG HERE
        print("\n--- Retrieved Chunks Preview ---\n")
        for i, ch in enumerate(top_chunks, 1):
            print(f"Chunk {i}:")
            print(ch[:400])
            print()


        # generation
        print("\nGenerating final answer from Ollama...")
        answer = generate_answer(query, top_chunks)

        print("\n=========== FINAL ANSWER ===========\n")
        print(answer)
        print("\n====================================\n")