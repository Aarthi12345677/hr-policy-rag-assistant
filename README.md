# HR Policy RAG Assistant

Ask questions about company documents (HR policy, IT security handbook, product FAQ, onboarding guide) and get answers with source pages. Runs fully offline on a CPU-only laptop.

## Problem

Employees ask HR the same questions daily (leave, notice period, expenses). This assistant answers from the policy document and says "I don't know" when the answer is not in it.

## Demo

![Demo](demo.png)

## Tech stack

Python, pypdf, LangChain text splitter, sentence-transformers (all-MiniLM-L6-v2), ChromaDB, Ollama (llama3.2:3b), Streamlit

## How it works

1. The PDFs are split into chunks (800 characters, 100 overlap)
2. Chunks are converted to embeddings and stored in Chroma
3. A question retrieves the top 4 similar chunks
4. The LLM answers only from those chunks and cites the page

## Run it

1. Install Ollama, then run `ollama pull llama3.2:3b`
2. `pip install -r requirements.txt`
3. Put your PDFs in the `data` folder
4. `python build_db.py`, then `python ask.py`
5. `python -m streamlit run app.py` to open the chat UI
6. `python eval.py` or `python experiments.py` for evaluation

## Results: single document (HR policy, 12 questions + 4 out-of-scope)

| Config | Chunks | Retrieval hit | Answer accuracy | Sec/answer |
|---|---|---|---|---|
| Chunk 800 + base prompt | 17 | 12/12 | 11/12 | 20.9 |
| Chunk 400 + base prompt | 30 | 11/12 | 9/12 | 14.0 |
| Chunk 800 + strict prompt | 17 | 12/12 | 9/12 | 21.0 |
| Chunk 400 + strict prompt | 30 | 11/12 | 9/12 | 11.2 |

Out-of-scope questions: 4/4 answered "I don't know".

## Findings

- Smaller chunks (400) lowered retrieval and accuracy
- A stricter prompt did not improve answers
- Remaining error: the 3B model mixes nearby numbers (final settlement 45 days vs experience letter 7 days)

## Results: multi-document test

The assistant was then tested with 4 company documents (HR policy, IT security handbook, product FAQ, onboarding guide) and 20 questions.

| top-k | Retrieval hit |
|---|---|
| 1 | 15/20 (75%) |
| 2 | 19/20 (95%) |
| 4 | 19/20 (95%) |
| 6 | 19/20 (95%) |

- Answer accuracy (k=4): 19/20 (95%)
- Out-of-scope questions: 4/4 answered "I don't know"
- Average time per answer: 11.4 sec on a CPU-only laptop
- With more documents, top-1 retrieval dropped (83% with one document, 75% with four), but top-2 already reached 95%
- The one miss looks like a scoring issue: the model answered "30, 60 and 90 days" and the keyword check expected "30 days"

## Limitations

Small document (17 chunks), only 12 test questions, keyword-based scoring, small 3B model. Scores vary slightly between runs. The HR policy is a sample document written for this project.

## Next steps

Reranker, section-based chunking, a larger model, deployment on Hugging Face Spaces.
