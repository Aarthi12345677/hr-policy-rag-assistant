import time
from pathlib import Path
import chromadb
import ollama
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

TESTS = [
    ("How many casual leaves do I get per year?", "12"),
    ("What is the notice period after confirmation?", "60"),
    ("What is the meal allowance limit for domestic travel?", "800"),
    ("My father passed away. How many days of leave do I get?", "5 days"),
    ("I use my own car for office work. How much do I get per km?", "12"),
    ("What is the maximum earned leave I can carry to next year?", "30"),
    ("After my last working day, how soon is my final settlement paid?", "45"),
    ("What happens if I arrive late four times in a month?", "half"),
    ("Which days are usually in-office days?", "Tuesday"),
    ("How long do I have to submit an expense claim?", "30"),
    ("What rating do I need to be considered for promotion?", "4"),
    ("If I lose my laptop, how soon must I report it?", "24"),
]

BASE = """Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the documents."
Keep the answer short and clear.

Context:
{context}

Question: {question}
Answer:"""

STRICT = """You are an HR assistant. Answer using ONLY the context below.
Rules:
- Find the exact sentence that matches the situation in the question (for example two-wheeler vs car, or final settlement vs experience letter).
- Use the number from that exact sentence only.
- If the answer is not in the context, say "I don't know based on the documents."
- Answer in one short sentence.

Context:
{context}

Question: {question}
Answer:"""

CONFIGS = [
    ("A: chunk 800 + base prompt", 800, 100, 4, BASE),
    ("B: chunk 400 + base prompt", 400, 50, 4, BASE),
    ("C: chunk 800 + strict prompt", 800, 100, 4, STRICT),
    ("D: chunk 400 + strict prompt", 400, 50, 4, STRICT),
]

embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.EphemeralClient()
cache = {}

def get_collection(size, overlap):
    if (size, overlap) in cache:
        return cache[(size, overlap)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    docs, ids = [], []
    for pdf in Path("data").glob("*.pdf"):
        for page in PdfReader(pdf).pages:
            for piece in splitter.split_text(page.extract_text() or ""):
                docs.append(piece)
                ids.append(f"c{len(ids)}")
    col = client.create_collection(f"exp_{size}_{overlap}")
    col.add(documents=docs, embeddings=embedder.encode(docs).tolist(), ids=ids)
    cache[(size, overlap)] = (col, len(docs))
    return cache[(size, overlap)]

results = []
for label, size, overlap, k, prompt in CONFIGS:
    col, n_chunks = get_collection(size, overlap)
    hits = correct = 0
    start = time.time()
    for q, kw in TESTS:
        emb = embedder.encode([q]).tolist()
        docs = col.query(query_embeddings=emb, n_results=k)["documents"][0]
        hits += any(kw in d for d in docs)
        msg = prompt.format(context="\n\n".join(docs), question=q)
        reply = ollama.chat(model="llama3.2:3b", messages=[{"role": "user", "content": msg}])
        ans = reply["message"]["content"]
        ok = kw in ans
        correct += ok
        if not ok:
            print("   BAD:", q, "->", ans[:80].replace("\n", " "))
    avg = (time.time() - start) / len(TESTS)
    results.append((label, n_chunks, hits, correct, avg))
    print(f"Done {label}: accuracy {correct}/{len(TESTS)}")

print("\n=== RESULTS TABLE ===")
print(f"{'Config':32} {'Chunks':>6} {'Hit':>6} {'Acc':>6} {'Sec':>6}")
for label, n, h, c, a in results:
    print(f"{label:32} {n:>6} {h:>3}/12 {c:>3}/12 {a:>6.1f}")