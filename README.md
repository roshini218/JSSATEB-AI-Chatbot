# 🎓 JSSATEB Hybrid AI Admission & Knowledge Assistant

An intelligent, hybrid AI chatbot built with **Python**, **Scikit-Learn**, **NLTK**, and **Streamlit** to assist students with **JSS Academy of Technical Education, Bengaluru (JSSATEB)** admissions, 2026–27 fee structures, department details, symbolic math calculations, and general knowledge queries.

---

## ✨ Key Features

- **🏛️ Official JSSATEB Admission & Fee Knowledge Base:** Provides verified 2026–27 B.E. fee structures (CET, SNQ, SC/ST, Cat-1, COMED-K, Management Quota), 2nd-year Lateral Entry fees, Other Fee break-ups, and direct official links for UG, PG (MBA, MCA, M.Tech VLSI & Data Science), Evening College, Research (Ph.D.), and Help Desk contacts.
- **🧠 Multi-Layer Hybrid AI Architecture:**
  1. **Symbolic Math Solver:** Evaluates arithmetic expressions safely via Python's AST module.
  2. **NLP Slang & Typo Normalizer:** Expands SMS abbreviations (`how r u`, `cse`, `ise`, `aiml`, `ece`) and corrects spelling typos via fuzzy matching.
  3. **Custom Supervised ML Classifier:** Uses a `FeatureUnion` of **Word N-grams (1,2)** and **Character N-grams (3,5)** with **Logistic Regression** trained on `intents.json` and `knowledge_base.json`.
  4. **Domain Guardrails & Reasoning (`admission_reasoning.py`):** Prevents branch and college queries from leaking into external fallbacks and explicitly reports when dates/details are absent from official circulars.
  5. **Open-Domain Retrieval & Live Fallbacks:** Supports local TF-IDF cosine-similarity retrieval over **OpenHermes-2.5** and **DailyDialog** datasets, live **Wikipedia API** summaries, and an optional **Google Gemini API** integration in the sidebar.
- **🎨 Interactive Streamlit Chat UI:** Features custom styling, quick-prompt sidebar suggestions, session chat history, and one-click conversation reset.

---

## 📂 Project Structure

```text
JSSATEB-AI-Chatbot/
├── app.py                   # Main Streamlit web application & hybrid response router
├── chatbot.py               # Core conversational engine & context handling
├── admission_reasoning.py   # Domain-specific admission logic, guardrails & structured formatting
├── train.py                 # NLP preprocessing & TF-IDF + Logistic Regression training script
├── intents.json             # Structured intents, patterns & formatted responses
├── knowledge_base.json      # Extended institutional & academic knowledge base
├── chatbot_model.pkl        # Serialized trained vectorizer and classifier
├── build_openhermes.py      # Optional script to stream & index teknium/OpenHermes-2.5
├── build_dailydialog.py     # Optional script to index the DailyDialog corpus
├── PROJECT_REPORT.md        # Academic project report mapped to Course Outcomes (CO1–CO5)
├── tests/
│   └── test_app.py          # Automated unit & routing tests
└── .gitignore               # Excludes __pycache__ and large optional dataset indexes