from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Our "company knowledge base"
documents = [
    # Refund Policy
    "Our refund policy allows customers "
    "to return products within 30 days "
    "of purchase with original receipt.",
    # Shipping
    "We offer free shipping on orders "
    "over \$50. Standard delivery takes "
    "3-5 business days.",
    # Products
    "We sell electronics including laptops "
    "phones and tablets. All products come "
    "with 1 year warranty.",
    # Support
    "Customer support is available 24/7 "
    "via email at support@company.com "
    "or phone 1-800-HELP.",
    # Payment
    "We accept Visa, Mastercard, PayPal "
    "and cryptocurrency. All payments "
    "are encrypted and secure.",
    # Membership
    "Premium members get 20% discount "
    "on all purchases and free express "
    "shipping on every order.",
]
# ── Step 1 : Load embedding model ─────────────
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("model loaded")
# ── Step 2 : Embed all documents ──────────────
print("embedding documents")
doc_embedding = embedder.encode(documents)
print(f"Embedded {len(documents)} documents!")
print(f"Each embedding size : {doc_embedding.shape}")
# ── Step 3 : Build FAISS index ────────────────
print("\nBuilding vector database...")
dimension = doc_embedding.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(doc_embedding.astype(np.float32))
print(f"Vector DB ready! {index.ntotal} vectors stored!")


# ── Step 4 : Search function ──────────────────
def search(query, top_k=3):
    query_embedding = embedder.encode([query])
    distances, indices = index.search(query_embedding.astype(np.float32), top_k)

    result = []
    for i, idx in enumerate(indices[0]):
        result.append({"document": documents[idx], "distance": distances[0][i]})
        return result

    # ── Step 5 : Test the search! ─────────────────


print("\n=== TESTING SEARCH ===")
questions = [
    "How do I return a product?",
    "How long does delivery take?",
    "What payment methods do you accept?",
]

for question in questions:
    print(f"\nQuestion : {question}")
    results = search(question, top_k=1)
    print(f"Found    : {results[0]['document']}")
    print(f"Distance : {results[0]['distance']:.4f}")
