from transformers import pipeline

classifier = pipeline("sentiment-analysis")
zero_shot = pipeline("zero-shot-classification")

emails = [
    "I am FURIOUS! Your product broke after one day and nobody is helping me!",
    "Hi, I wanted to say your service is absolutely fantastic! Thank you!",
    "I have a question about my invoice for last month. Can you help?",
    "Please cancel my subscription immediately. Not satisfied.",
    "Your new features are incredible! Best update ever!",
]


def classify_email(email, classifier, zero_shot):
    # Step 1 : sentiment
    sentiment = classifier(email)[0]
    sent_label = sentiment["label"]
    sent_score = sentiment["score"]

    # Step 2 : category
    categories = ["complaint", "praise", "question", "cancellation"]
    category = zero_shot(email, candidate_labels=categories)
    top_category = category["labels"][0]  # ← [0] for top!
    top_score = category["scores"][0]

    # Step 3 : priority logic
    if sent_label == "NEGATIVE" and top_category == "complaint":
        priority = "🔴 URGENT"
        action = "Route to senior agent!"

    elif sent_label == "NEGATIVE" and top_category == "cancellation":
        priority = "🟡 HIGH"
        action = "Retention team follow up!"

    elif top_category == "question":
        priority = "🔵 MEDIUM"
        action = "Send to support team!"

    elif sent_label == "POSITIVE":
        priority = "🟢 LOW"
        action = "Send thank you response!"

    else:
        priority = "🔵 MEDIUM"
        action = "Review manually!"

    # Step 4 : return everything
    return {
        "sentiment": f"{sent_label} ({sent_score:.1%})",
        "category": f"{top_category} ({top_score:.1%})",
        "priority": priority,
        "action": action,
    }


def generate_report(emails, classifier, zero_shot):
    print("=== EMAIL CLASSIFIER REPORT ===\n")

    for i, email in enumerate(emails):
        result = classify_email(email, classifier, zero_shot)

        # Print nice report!
        print(f"Email {i + 1} :")
        print(f'"{email[:50]}..."')
        print(f"Sentiment : {result['sentiment']}")
        print(f"Category  : {result['category']}")
        print(f"Priority  : {result['priority']}")
        print(f"Action    : {result['action']}")
        print("─" * 45)


generate_report(emails, classifier, zero_shot)
