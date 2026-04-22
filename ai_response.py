from sentence_transformers import SentenceTransformer
from transformers import pipeline
import faiss
import numpy as np

documents = [
    "Our refund policy allows customers "
    "to return products within 30 days "
    "of purchase with original receipt.",
    "We offer free shipping on orders "
    "over \$50. Standard delivery takes "
    "3-5 business days.",
    "We sell electronics including laptops "
    "phones and tablets. All products come "
    "with 1 year warranty.",
    "Customer support is available 24/7 "
    "via email at support@company.com "
    "or phone 1-800-HELP.",
    "We accept Visa, Mastercard, PayPal "
    "and cryptocurrency. All payments "
    "are encrypted and secure.",
    "Premium members get 20% discount "
    "on all purchases and free express "
    "shipping on every order.",
]

# ── Setup ─────────────────────────────────────
print("Loading models...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
generator = pipeline(
    "text-generation",  # ← changed!
    model="gpt2",  # ← small and works!
)
print("Models ready! ✅")

# ── Build Vector DB ───────────────────────────
doc_embeddings = embedder.encode(documents)
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings.astype(np.float32))
print(f"Vector DB ready! ✅")


# ── Search Function ───────────────────────────
def search(query, top_k=2):
    query_embedding = embedder.encode([query])
    distances, indices = index.search(query_embedding.astype(np.float32), top_k)
    results = []
    for i, idx in enumerate(indices[0]):
        results.append({"document": documents[idx], "distance": distances[0][i]})
    return results


# ── RAG Function ──────────────────────────────
def rag_answer(question):
    # Step 1 : Find relevant docs
    relevant_docs = search(question, top_k=2)

    # Step 2 : Build context
    context = " ".join([doc["document"] for doc in relevant_docs])

    # Step 3 : Build prompt
    prompt = f"Context: {context}\nQuestion: {question}\nAnswer:"

    # Step 4 : Generate answer
    result = generator(
        prompt,
        max_new_tokens=50,  # ← changed!
        do_sample=False,
        pad_token_id=50256,  # ← fixes warning!
    )

    # Extract ONLY the answer part!
    full_text = result[0]["generated_text"]
    answer = full_text.split("Answer:")[-1].strip()

    return {"question": question, "context": context, "answer": answer}


# ── Test! ─────────────────────────────────────
print("\n=== RAG SYSTEM TEST ===\n")

questions = [
    "How do I return a product?",
    "How long does shipping take?",
    "What discount do members get?",
    "How can I contact support?",
]

for question in questions:
    result = rag_answer(question)
    print(f"Q : {result['question']}")
    print(f"A : {result['answer']}")
    print("─" * 45)
