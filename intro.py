from transformers import pipeline

# Sentiment Analysis
# (Is text positive or negative?)
classifier = pipeline("sentiment-analysis")

result = classifier("I love learning AI!")
print(result)
# --------------------------
from transformers import pipeline

# ── 1. Sentiment Analysis ─────────────────────
classifier = pipeline("sentiment-analysis")

texts = [
    "I love learning AI!",
    "This is terrible!",
    "The weather is okay I guess",
    "PyTorch is amazing!",
]

print("=== SENTIMENT ANALYSIS ===")
for text in texts:
    result = classifier(text)[0]
    label = result["label"]
    score = result["score"]
    print(f'"{text}"')
    print(f"→ {label} ({score:.2%})\n")


# ── 2. Text Generation ────────────────────────

generator = pipeline("text-generation", model="gpt2")

print("=== TEXT GENERATION ===")
result = generator(
    "Artificial Intelligence is",
    max_length=50,
    num_return_sequences=1,
)
print(result[0]["generated_text"])
# ── 3. Zero Shot Classification ───────────────
zero_shot = pipeline("zero-shot-classification")

print("\n=== ZERO SHOT ===")
result = zero_shot(
    "I need to buy a new laptop",
    candidate_labels=["shopping", "technology", "sports", "cooking"],
)
print(f"Text : {result['sequence']}")
for label, score in zip(result["labels"], result["scores"]):
    print(f"→ {label}: {score:.2%}")
# ── 4. Question Answering ─────────────────────
qa = pipeline("question-answering")

print("\n=== QUESTION ANSWERING ===")
result = qa(
    question="What is PyTorch?",
    context="""PyTorch is an open source
    machine learning framework developed
    by Meta AI. It is widely used for
    deep learning and neural networks.""",
)
print(f"Question : What is PyTorch?")
print(f"Answer   : {result['answer']}")
print(f"Score    : {result['score']:.2%}")
