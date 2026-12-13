import json
import os
import pickle
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from text_normalization import clean_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)

with open(os.path.join(BASE_DIR, 'intents.json'), 'r', encoding='utf-8') as f:
    data = json.load(f)

training_sentences = []
training_labels = []

training_patterns = [
    pattern
    for intent in data['intents']
    for pattern in intent['patterns']
]
training_vocabulary = {
    word
    for pattern in training_patterns
    for word in re.findall(r'[a-z]+', pattern.lower())
    if len(word) >= 5
}

for intent in data['intents']:
    for pattern in intent['patterns']:
        training_sentences.append(clean_text(pattern, training_vocabulary))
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