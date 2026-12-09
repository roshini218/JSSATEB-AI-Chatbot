# JSSATEB Admission Enquiry Chatbot

## Project objective and users

The project provides a conversational interface for prospective students and
families seeking JSS Academy of Technical Education, Bengaluru (JSSATEB)
admission information. It aims to answer common course, fee, document, contact,
and eligibility questions while distinguishing official facts from unknown or
outdated information.

## Conversation and agent design

1. Receive a question and normalize common spelling, slang, and abbreviations.
2. Check for deterministic tasks such as mathematics, response revisions,
   source-based B.E. eligibility, and admission-information planning.
3. Classify supported questions with the trained TF-IDF/character-ngram
   Logistic Regression model.
4. Retrieve relevant local source records using cosine similarity, subject to
   source-section and confidence thresholds.
5. Return concise Markdown with the applicable source link, ask for missing
   information, or use a clear fallback rather than inventing an answer.

Conversation context is used for supported response-formatting follow-ups.
Follow-up requests do not authorize changes to verified facts.

## AI course-outcome coverage

| Outcome | Implementation in this project |
| --- | --- |
| CO1 — Intelligent agents and environment interaction | The Streamlit chat interface receives user input, uses recent conversation context for edits, selects a response strategy, and returns a response. |
| CO2 — Problem solving and search | Intent classification, ranking-based TF-IDF/cosine retrieval, symbolic arithmetic, and breadth-first search in the admission-information planner. |
| CO3 — Logic and knowledge representation | Admission intents and sectioned source records represent supported facts; the eligibility evaluator stores candidate subjects, qualification status, category indication, and percentage as structured predicates. |
| CO4 — First-order logic and inference | The first-year B.E. rule evaluates: `PassedPUC(x) AND HasSubject(x, Physics) AND HasSubject(x, Mathematics) AND EXISTS s (AllowedAdditionalSubject(s) AND HasSubject(x, s)) AND AggregatePercentage(x) >= applicable_threshold -> MeetsPublishedBEAcademicCriteria(x)`. Missing facts are treated as unknown and prompt clarification, not as false or true. |
| CO5 — Classical planning | A small state-space planner represents program/route selection, source review, route-material review, and help-desk confirmation as actions with preconditions and effects. Breadth-first search finds an information-verification plan. It is explicitly not presented as JSSATEB’s official application sequence. |

## Data, implementation, and configuration

- `app.py`: Streamlit interface, conversation routing, and response display.
- `admission_reasoning.py`: source-bounded B.E. rule inference and
  breadth-first information planner.
- `intents.json`: labeled example questions and source-backed responses.
- `knowledge_base.json`: sectioned local records extracted from the supplied
  materials.
- `train.py`: trains the TF-IDF/character-ngram classifier and local retrieval
  index.
- `chatbot_model.pkl` and `knowledge_index.pkl`: generated model artifacts.
- `tests/test_app.py`: automated behavioral and regression tests.

The project uses the existing local scikit-learn/NLTK and Streamlit approach;
no paid API, API key, or new external LLM dependency is required.

### Official web sources used

- [JSSATEB undergraduate programs and eligibility](https://jssateb.ac.in/pview/graduate)
- [JSSATEB MBA program](https://jssateb.ac.in/pview/mba)
- [JSSATEB Principal page](https://jssateb.ac.in/pview/principal_msg)
- [JSSATEB Admission Help Desk](https://jssateb.ac.in/pview/help_desk)

## Example questions for demonstration

| User question | Expected behavior |
| --- | --- |
| “Who is JSSATEB’s current principal?” | Return Dr. P. Mallu with the official Principal page. |
| “What are first-year B.E. eligibility criteria?” | State the official subjects and 45%/40% thresholds with the B.E. page. |
| “I passed PUC with Physics, Mathematics, Chemistry and 42%; which branch can I get?” | Explain the conditional 45%/40% academic minimum, list the official CET/COMEDK/Management route split and branches, and ask for KCET rank/category/year before discussing allocation. |
| “What is the exact MBA scholarship amount this year?” | State that no current amount is published in the checked sources, separate MBA seat shares from scholarship amounts, and link to the Help Desk. |
| “How should I plan JSSATEB admission?” | Generate a source-verification plan and warn that the supplied checklist is from 2024–25. |
| “What is the current admission deadline?” | Do not infer a date; direct the user to the official help desk. |
| “Give the previous answer in bullet points.” | Reformat the previous useful answer while preserving its source and facts. |

## Testing and analysis

Validation on 2026-12-09:

- `python -m unittest discover -s tests -v` — **37 tests passed**.
- `python -m py_compile app.py admission_reasoning.py tests\test_app.py` — passed.
- `python -m json.tool intents.json` — passed.
- The trained model was checked directly: B.E. eligibility and admission-plan
  examples predicted the intended labels.

These are functional regression tests, not a representative real-world
accuracy benchmark. No precision/recall score or production latency claim is
made; those would require a separately labeled evaluation set and measured
deployment environment.

## Responsible AI, privacy, and limitations

- Admission claims should remain grounded in the cited JSSATEB pages or
  supplied source documents. Unverified dates, fees, and eligibility outcomes
  must not be guessed.
- The supplied admission-document checklist is from **2024–25** and must not
  be presented as a current-year requirement without confirmation.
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
- Do not enter personal identification numbers or sensitive information.
  Chat history is held in Streamlit session state; the general-knowledge
  fallback may send an extracted search term to Wikimedia’s public API.
- Official webpages and local files can become outdated. Users should verify
  current requirements with the linked official page or Admission Help Desk.

## Running and retraining

From the project directory:

```powershell
python train.py
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

The local chatbot opens at `http://localhost:8501` by default.

## Assignment evaluation alignment

The implementation and this report provide evidence for problem definition,
AI concepts, design and implementation, testing and analysis, and responsible
use. Marks remain for the course evaluator to assign; this report does not
claim a score or guarantee full marks.
