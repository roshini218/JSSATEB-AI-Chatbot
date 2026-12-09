import json
import os
import pickle
import re
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)

lemmatizer = WordNetLemmatizer()

SLANG_AND_TYPO_MAP = {
    "r": "are", "u": "you", "ur": "your", "pls": "please", "plz": "please",
    "thx": "thanks", "thnx": "thanks", "ty": "thank you", "clg": "college",
    "adm": "admission", "admn": "admission", "dept": "department",
    "info": "information", "whats": "what is", "wht": "what",
    "hw": "how", "yr": "year", "mgmt": "management", "bro": "", "brooo": "",
    "captial": "capital", "capitol": "capital", "aminal": "animal",
    "definaton": "definition", "defination": "definition",
    "us": "united states", "usa": "united states", "uk": "united kingdom",
    "uae": "united arab emirates",
    "cse": "computer science engineering",
    "ise": "information science engineering",
    "aiml": "artificial intelligence machine learning",
    "ece": "electronics communication engineering",
    "eie": "electronics instrumentation engineering",
    "mech": "mechanical engineering",
    "me": "mechanical engineering"
}

def clean_text(text):
    text = text.lower().strip()
    text = re.sub(r'\b(h+i+|h+e+y+|y+o+)\b', lambda m: m.group(0)[0] + m.group(0)[-1], text)
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    words = re.findall(r'[a-z0-9]+', text)
    expanded = [SLANG_AND_TYPO_MAP.get(w, w) for w in words]
    tokens = nltk.word_tokenize(" ".join(expanded))
    return " ".join([lemmatizer.lemmatize(w) for w in tokens if w.isalnum()])

with open(os.path.join(BASE_DIR, 'intents.json'), 'r', encoding='utf-8') as f:
    data = json.load(f)

training_sentences = []
training_labels = []

for intent in data['intents']:
    for pattern in intent['patterns']:
        training_sentences.append(clean_text(pattern))
        training_labels.append(intent['tag'])

vectorizer = FeatureUnion([
    ('word', TfidfVectorizer(ngram_range=(1, 2))),
    ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5)))
])

X = vectorizer.fit_transform(training_sentences)

model = LogisticRegression(C=5.0, max_iter=1000)
model.fit(X, training_labels)

with open(os.path.join(BASE_DIR, 'chatbot_model.pkl'), 'wb') as f:
    pickle.dump((vectorizer, model, data), f)

with open(os.path.join(BASE_DIR, 'knowledge_base.json'), 'r', encoding='utf-8') as f:
    knowledge_records = json.load(f)['records']

knowledge_vectorizer = FeatureUnion([
    ('word', TfidfVectorizer(ngram_range=(1, 2))),
    ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5)))
])
knowledge_texts = [
    " ".join(
        str(record.get(field, ""))
        for field in ("section", "year", "source_title", "content")
    )
    for record in knowledge_records
]
knowledge_matrix = knowledge_vectorizer.fit_transform(knowledge_texts)
with open(os.path.join(BASE_DIR, 'knowledge_index.pkl'), 'wb') as f:
    pickle.dump((knowledge_vectorizer, knowledge_matrix, knowledge_records), f)

print("Hybrid AI brain trained successfully and saved to chatbot_model.pkl!")
print(
    "Section-aware source index built successfully with "
    f"{len(knowledge_records)} records."
)