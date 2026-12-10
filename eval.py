import time
from ask import ask, collection, model

TESTS = [
    # HR policy
    ("How many casual leaves do I get per year?", "12"),
    ("What is the notice period after confirmation?", "60"),
    ("My father passed away. How many days of leave do I get?", "5 days"),
    # IT security
    ("After how many failed logins is my account locked?", "5"),
    ("My laptop was stolen. How soon must I report it?", "24"),
    ("How long does the security team take to respond to a P1 incident?", "30 minutes"),
    ("What is the screen lock timeout on company laptops?", "5 minutes"),
    ("Which tool should I use to store passwords?", "Vault"),
    ("How many days can deleted files be recovered?", "30"),
    # Product FAQ
    ("How much does the Business plan cost per user per month?", "999"),
    ("How long is the free trial?", "14"),
    ("What is the uptime guarantee for the Business plan?", "99.9"),
    ("Within how many days can I ask for a refund?", "7"),
    ("Where is customer data hosted?", "Mumbai"),
    ("How long is data kept after cancelling?", "60"),
    ("Which plan supports SSO?", "Enterprise"),
    # Onboarding
    ("What time should I report on my first day?", "9:30"),
    ("How much does a cafeteria lunch cost?", "60"),
    ("When are the manager check-ins for new joiners?", "30 days"),
    ("What documents do I need to bring on my first day?", "PAN"),
]
UNKNOWN = [ "Who is the prime minister of India?",
    "What is the dress code in the office?",
    "Who is the CEO of Nexora?",
    "Does NexaTrack have a desktop app for Linux?",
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