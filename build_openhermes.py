import os
import pickle
import re
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("Streaming sample conversations from teknium/OpenHermes-2.5...")
dataset = load_dataset("teknium/OpenHermes-2.5", split="train", streaming=True)

questions = []
answers = []

for row in dataset:
    if row.get("language") not in (None, "English"):
        continue
    convos = row.get("conversations", [])
    if len(convos) >= 2 and convos[0].get("from") == "human" and convos[1].get("from") == "gpt":
        q = convos[0]["value"].strip()
        a = convos[1]["value"].strip()
        # Keep concise, clean Q&A pairs (skip giant code dumps or math proofs)
        if 4 <= len(q) <= 150 and 10 <= len(a) <= 600 and "```" not in q:
            questions.append(q)
            answers.append(a)
    if len(questions) >= 5000:
        break

print(f"Building TF-IDF retrieval index on {len(questions)} OpenHermes Q&A pairs...")
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=15000)
question_matrix = vectorizer.fit_transform(questions)

with open(os.path.join(BASE_DIR, "openhermes_index.pkl"), "wb") as f:
    pickle.dump((vectorizer, question_matrix, questions, answers), f)

print("Saved openhermes_index.pkl successfully!")