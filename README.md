# JSSATEB Admission Enquiry Chatbot

The JSSATEB Hybrid AI Admission & Knowledge Assistant is a conversational
interface for prospective students and families seeking information about
JSS Academy of Technical Education, Bengaluru (JSSATEB). It answers common
course, fee, document, contact, and eligibility questions while distinguishing
verified facts from unknown or outdated information.

## Key features

- **Admission and fee information:** Covers undergraduate and postgraduate
  programs, 2026–27 B.E. fees, CET/SNQ/COMED-K/management routes, lateral entry,
  documents, eligibility, and official help-desk contacts.
- **Symbolic math solver:** Evaluates arithmetic expressions using Python's AST
  module, including common natural-language operator wording.
- **NLP normalization:** Expands common slang and abbreviations (`how r u`,
  `cse`, `ise`, `aiml`, `ece`) and corrects spelling mistakes.
- **Supervised classifier:** A TF-IDF word- and character-ngram
  `FeatureUnion` with Logistic Regression, trained on `intents.json` and
  `knowledge_base.json`.
- **Domain reasoning and guardrails:** `admission_reasoning.py` and
  `cutoff_reasoning.py` handle eligibility, admission planning, and cutoff
  questions while avoiding unsupported claims.
- **Local retrieval and optional integrations:** Uses local TF-IDF retrieval
  over OpenHermes and DailyDialog datasets, Wikipedia summaries, and optional
  Google Gemini integration. A paid API or API key is not required for normal
  use.
- **Streamlit chat interface:** Includes clickable example questions, session
  chat history, and a conversation reset.

## How a question is answered

1. Normalize spelling, slang, and abbreviations.
2. Check for deterministic tasks such as mathematics, response revisions,
   source-based B.E. eligibility, and admission planning.
3. Classify supported questions with the trained TF-IDF/character-ngram
   Logistic Regression model.
4. Retrieve relevant local source records using cosine similarity, subject to
   source-section and confidence thresholds.
5. Return a Markdown answer, ask for missing information, or use a clear
   fallback rather than inventing an answer.

Conversation context supports answer-formatting follow-ups. Follow-up requests
do not authorize changes to verified facts.

## Project structure

```text
JSSATEB-AI-Chatbot/
├── app.py                   # Streamlit interface and response routing
├── admission_reasoning.py   # Admission logic, guardrails, and planning
├── cutoff_reasoning.py      # B.E. cutoff data and branch selection
├── chatbot.py               # Core conversational engine and context handling
├── train.py                 # Trains the classifier and local retrieval index
├── intents.json             # Labeled example questions and responses
├── knowledge_base.json      # Sectioned institutional and academic records
├── chatbot_model.pkl        # Trained vectorizer and classifier
├── knowledge_index.pkl      # Local knowledge retrieval index
├── build_openhermes.py      # Optional OpenHermes indexing script
├── build_dailydialog.py     # Optional DailyDialog indexing script
└── tests/
    └── test_app.py          # Automated behavior and regression tests
```

## AI course-outcome coverage

| Outcome | Implementation in this project |
| --- | --- |
| CO1 — Intelligent agents and environment interaction | The Streamlit chat interface receives input, uses recent conversation context for edits, selects a response strategy, and returns a response. |
| CO2 — Problem solving and search | Intent classification, ranking-based TF-IDF/cosine retrieval, symbolic arithmetic, and breadth-first search in the admission-information planner. |
| CO3 — Logic and knowledge representation | Admission intents and sectioned source records represent supported facts; the eligibility evaluator stores candidate subjects, qualification status, category indication, and percentage as structured predicates. |
| CO4 — First-order logic and inference | The first-year B.E. rule evaluates: `PassedPUC(x) AND HasSubject(x, Physics) AND HasSubject(x, Mathematics) AND EXISTS s (AllowedAdditionalSubject(s) AND HasSubject(x, s)) AND AggregatePercentage(x) >= applicable_threshold -> MeetsPublishedBEAcademicCriteria(x)`. Missing facts are treated as unknown and prompt clarification, not as false or true. |
| CO5 — Classical planning | A small state-space planner represents program/route selection, source review, route-material review, and help-desk confirmation as actions with preconditions and effects. Breadth-first search finds an information-verification plan. It is not presented as JSSATEB's official application sequence. |

## Data, implementation, and configuration

- `app.py`: Streamlit interface, conversation routing, and response display.
- `admission_reasoning.py`: Source-bounded B.E. rule inference and
  breadth-first information planner.
- `cutoff_reasoning.py`: Branch/year cutoff selection and table formatting.
- `intents.json`: Labeled example questions and source-backed responses.
- `knowledge_base.json`: Sectioned local records extracted from supplied
  materials.
- `train.py`: Trains the TF-IDF/character-ngram classifier and local retrieval
  index.
- `chatbot_model.pkl` and `knowledge_index.pkl`: Generated model artifacts.
- `tests/test_app.py`: Automated behavioral and regression tests.

The project uses the existing local scikit-learn/NLTK and Streamlit approach;
no paid API, API key, or new external LLM dependency is required.

## Official web sources

- [JSSATEB undergraduate programs and eligibility](https://jssateb.ac.in/pview/graduate)
- [JSSATEB MBA program](https://jssateb.ac.in/pview/mba)
- [JSSATEB Principal page](https://jssateb.ac.in/pview/principal_msg)
- [JSSATEB Admission Help Desk](https://jssateb.ac.in/pview/help_desk)

## Example questions

| User question | Expected behavior |
| --- | --- |
| “Who is JSSATEB’s current principal?” | Return the principal's name with the official Principal page. |
| “What are first-year B.E. eligibility criteria?” | State the official subjects and 45%/40% thresholds with the B.E. page. |
| “I passed PUC with Physics, Mathematics, Chemistry and 42%; which branch can I get?” | Explain the conditional academic minimum, list admission routes and branches, and ask for KCET rank/category/year before discussing allocation. |
| “What is the exact MBA scholarship amount this year?” | State that no current amount is confirmed, separate MBA seat shares from scholarship amounts, and link to the Help Desk. |
| “How should I plan JSSATEB admission?” | Generate a source-verification plan and warn that the supplied checklist is from 2024–25. |
| “What is the current admission deadline?” | Do not infer a date; direct the user to the official Help Desk. |
| “Give the previous answer in bullet points.” | Reformat the previous useful answer while preserving its facts. |

## Run locally

Open PowerShell in the project directory and run:

```powershell
py -3.13 -m streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.
Press **Ctrl+C** in PowerShell to stop the app.

## Training and tests

To retrain the classifier and retrieval index:

```powershell
py -3.13 train.py
```

Run the automated tests with:

```powershell
py -3.13 -m unittest discover -s tests -v
```

Validation on 2026-12-12:

- `py -3.13 -m unittest discover -s tests` — **50 tests passed**.
- The application was also exercised in a local browser across admission,
  eligibility, fees, cutoffs, documents, PDF, math, and general-knowledge
  questions. These are functional checks, not a representative real-world
  accuracy benchmark.

No precision/recall score or production latency claim is made; those require a
separately labeled evaluation set and measured deployment environment.

## Responsible AI, privacy, and limitations

- Admission claims should remain grounded in cited JSSATEB pages or supplied
  source documents. Unverified dates, fees, and eligibility outcomes must not
  be guessed.
- The supplied admission-document checklist is from **2024–25**. Confirm
  current requirements before relying on it.
- Eligibility inference covers only the explicitly implemented academic
  criteria. The official B.E. page lists overall KEA/CET, COMEDK, and
  Management seat shares and branches, but not current branch-wise cutoffs or
  vacancies. A candidate's marks alone cannot determine branch allocation;
  that requires the applicable rank/category and year-specific official KEA
  seat matrix and cutoffs.
- The checked MBA page and supplied fee/admission files do not publish a
  current MBA scholarship amount. The chatbot asks for the scheme or official
  notice instead of inventing a rupee figure.
- The classifier is not a general-purpose language model and cannot reliably
  answer every open-domain question. Unsupported questions should receive a
  fallback or clarification.
- Do not enter personal identification numbers or sensitive information. Chat
  history is held in Streamlit session state; the general-knowledge fallback
  may send an extracted search term to Wikimedia's public API.
- Official webpages and local files can become outdated. Verify current
  requirements with the linked official page or Admission Help Desk.

## Assignment evaluation alignment

The implementation and this README provide evidence for problem definition,
AI concepts, design and implementation, testing and analysis, and responsible
use. Marks remain for the course evaluator to assign; this document does not
claim a score or guarantee full marks.