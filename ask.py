import chromadb
import ollama
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("notes")

def ask(question, k=4):
    q_emb = model.encode([question]).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=k)
    chunks = res["documents"][0]
    metas = res["metadatas"][0]
    context = "\n\n".join(
        f"[{m['source']} p.{m['page']}] {c}" for c, m in zip(chunks, metas)
    )
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the documents."
Keep the answer short and clear.

Context:
{context}

Question: {question}
Answer:"""
    reply = ollama.chat(
        model="llama3.2:3b",
        messages=[{"role": "user", "content": prompt}],
    )
    sources = sorted({f"{m['source']} (page {m['page']})" for m in metas})
    return reply["message"]["content"], sources

if __name__ == "__main__":
    while True:
        q = input("\nAsk a question (or type exit): ").strip()
        if q.lower() == "exit":
            break
        answer, sources = ask(q)
        print("\nAnswer:", answer)
        print("Sources:", ", ".join(sources))