from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = []

for pdf in Path("data").glob("*.pdf"):
    reader = PdfReader(pdf)
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for piece in splitter.split_text(text):
            chunks.append({"text": piece, "source": pdf.name, "page": page_no})

print("Total chunks:", len(chunks))
print(chunks[0] if chunks else "No PDFs found in data folder")