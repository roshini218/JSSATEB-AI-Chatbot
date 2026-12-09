import os
import pickle
import zipfile
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(BASE_DIR, "I17-1099.Datasets.zip")

questions = []
answers = []

with zipfile.ZipFile(ZIP_PATH, "r") as z:
    # Find the main dialogues text file inside the zip (even if nested inside another zip/folder)
    txt_files = [f for f in z.namelist() if f.endswith("dialogues_text.txt")]
    if txt_files:
        raw_lines = z.read(txt_files[0]).decode("utf-8", errors="ignore").splitlines()
    else:
        # Handle nested zip inside I17-1099.Datasets.zip if present
        inner_zips = [f for f in z.namelist() if f.endswith(".zip")]
        import io
        with zipfile.ZipFile(io.BytesIO(z.read(inner_zips[0])), "r") as inner_z:
            target = [f for f in inner_z.namelist() if f.endswith("dialogues_text.txt")][0]
            raw_lines = inner_z.read(target).decode("utf-8", errors="ignore").splitlines()

for line in raw_lines:
    turns = [t.strip() for t in line.split("__eou__") if t.strip()]
    for i in range(len(turns) - 1):
        q, a = turns[i], turns[i + 1]
        if 3 <= len(q) <= 120 and 3 <= len(a) <= 200:
            questions.append(q)
            answers.append(a)

print(f"Extracted {len(questions)} conversational Q&A pairs from DailyDialog!")

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=20000)
question_matrix = vectorizer.fit_transform(questions)

with open(os.path.join(BASE_DIR, "dailydialog_index.pkl"), "wb") as f:
    pickle.dump((vectorizer, question_matrix, questions, answers), f)

print("Saved dailydialog_index.pkl successfully!")