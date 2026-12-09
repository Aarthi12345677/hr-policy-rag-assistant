from pathlib import Path
import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# 1. Load PDFs and split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
docs, metas, ids = [], [], []

for pdf in Path("data").glob("*.pdf"):
    reader = PdfReader(pdf)
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for piece in splitter.split_text(text):
            docs.append(piece)
            metas.append({"source": pdf.name, "page": page_no})
            ids.append(f"{pdf.stem}-p{page_no}-{len(ids)}")

print("Chunks:", len(docs))

# 2. Create embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(docs, show_progress_bar=True).tolist()

# 3. Store in Chroma
client = chromadb.PersistentClient(path="chroma_db")
try:
    client.delete_collection("notes")
except Exception:
    pass
collection = client.create_collection("notes")
collection.add(documents=docs, embeddings=embeddings, metadatas=metas, ids=ids)
print("Stored in Chroma:", collection.count())

# 4. Test search
question = "How many casual leaves do I get per year?"
q_emb = model.encode([question]).tolist()
result = collection.query(query_embeddings=q_emb, n_results=3)

print("\nQuestion:", question)
for doc, meta in zip(result["documents"][0], result["metadatas"][0]):
    print("\n--- Page", meta["page"], "---")
    print(doc[:300])