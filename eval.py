import time
from ask import ask, collection, model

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
UNKNOWN = [ "Who is the prime minister of India?",
    "What is the dress code in the office?",
    "How many stock options do employees get?",
    "Who is the CEO of Nexora?",
]

def hit(question, keyword, k):
    emb = model.encode([question]).tolist()
    docs = collection.query(query_embeddings=emb, n_results=k)["documents"][0]
    return any(keyword in d for d in docs)

print("=== Retrieval hit rate ===")
for k in [1, 2, 4, 6]:
    h = sum(hit(q, kw, k) for q, kw in TESTS)
    print(f"top-k={k}: {h}/{len(TESTS)} = {h/len(TESTS):.0%}")

print("\n=== Answer accuracy (k=4) ===")
correct, start = 0, time.time()
for q, kw in TESTS:
    answer, _ = ask(q, k=4)
    ok = kw in answer
    correct += ok
    print("OK " if ok else "BAD", "|", q, "->", answer[:70].replace("\n", " "))
print(f"Accuracy: {correct}/{len(TESTS)} = {correct/len(TESTS):.0%}")
print(f"Avg time per answer: {(time.time()-start)/len(TESTS):.1f} sec")

print("\n=== Out-of-scope questions ===")
for q in UNKNOWN:
    answer, _ = ask(q, k=4)
    ok = "don't know" in answer.lower().replace("’", "'")
    print("OK " if ok else "BAD", "|", q, "->", answer[:70].replace("\n", " "))