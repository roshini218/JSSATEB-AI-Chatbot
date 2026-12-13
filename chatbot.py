import os
import pickle
import random
import re

from admission_reasoning import (
    is_college_review_question,
    is_comedk_fee_question,
)
from text_normalization import clean_text as normalize_clean_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "chatbot_model.pkl")
FALLBACK = (
    "I’m not confident I understood that. Please rephrase your question, "
    "or ask about JSSATEB admissions or one of the general-knowledge facts I know."
)
ADMISSION_EMAIL = "admissions.jssateb@gmail.com"

PROGRAMS = (
    ("MBA", r"\bmba\b", "https://jssateb.ac.in/pview/mba"),
    ("MCA", r"\bmca\b", "https://jssateb.ac.in/pview/mca"),
    ("VLSI", r"\bvlsi\b", "https://jssateb.ac.in/pview/ec_engg"),
    ("Data Science", r"\bdata\s+science\b", "https://jssateb.ac.in/pview/is_engg"),
    (
        "Evening B.E. for Working Professionals",
        r"\bevening\b|\bworking\s+professional",
        "https://jssateb.ac.in/pview/evening_college",
    ),
    (
        "Research",
        r"\bresearch\b|\bph\.?\s*d\b|\bdoctorate\b",
        "https://jssateb.ac.in/pview/research_program",
    ),
    (
        "Undergraduate B.E.",
        r"\bundergraduate\b|\bundergrad\b|\bug\b|\bb\.?\s*e\b|\bbe\b|"
        r"\bbachelor(?:'s)?\b|\bcet\b|\bcomedk\b",
        "https://jssateb.ac.in/pview/graduate",
    ),
)

DATE_MARKER = re.compile(
    r"\b(?:date|deadline|due\s+date|last\s+date|closing\s+date|"
    r"application\s+(?:open|opening|start|starting|close|closing|deadline)|"
    r"admission\s+(?:open|opening|start|starting|close|closing|deadline)|"
    r"apply\s+by|still\s+open|open\s+now)\b",
    re.IGNORECASE,
)
WHEN = re.compile(r"\bwhen\b", re.IGNORECASE)
VAGUE_TEMPORAL = re.compile(
    r"\b(?:when\s+is\s+(?:this|that|it)|when\s+does\s+it\s+start|"
    r"when\s+does\s+this\s+start|tell\s+me\s+this\s+date|"
    r"what\s+is\s+the\s+date)\b",
    re.IGNORECASE,
)
FOLLOW_UP = re.compile(
    r"^\s*(?:(?:what|how)\s+about\b|and\s+(?:for\s+)?\b)", re.IGNORECASE
)
JOKE_REQUEST = re.compile(
    r"\b(?:tell|give|share|crack|need|want)\b.{0,40}\bjokes?\b"
    r"|\bjokes?\s+(?:please|me|now)\b|\bfunny\s+jokes?\b"
    r"|\bmake\s+me\s+laugh\b"
    r"|\b(?:tell|share|say)\s+me\s+(?:something\s+)?funny\b",
    re.IGNORECASE,
)


def is_joke_request(text):
    lowered = text.lower()
    if re.search(r"\b(?:not|isn['’]?t|wasn['’]?t)\s+(?:a\s+)?jokes?\b", lowered):
        return False
    return bool(
        JOKE_REQUEST.search(lowered)
        or re.fullmatch(r"\s*jokes?\s*[?.!]*", lowered)
    )


def clean_text(text, vocabulary=()):
    return normalize_clean_text(text, vocabulary)


def _model_vocabulary(vectorizer):
    if hasattr(vectorizer, "transformer_list"):
        word_vectorizer = next(
            (item for name, item in vectorizer.transformer_list if name == "word"),
            None,
        )
        if word_vectorizer is not None:
            return {
                word for word in word_vectorizer.get_feature_names_out()
                if word.isalpha() and len(word) >= 5
            }
    if hasattr(vectorizer, "get_feature_names_out"):
        return {
            word for word in vectorizer.get_feature_names_out()
            if word.isalpha() and len(word) >= 5
        }
    return set()


def _program_from_text(text):
    for label, pattern, url in PROGRAMS:
        if re.search(pattern, text, re.IGNORECASE):
            return label, url
    return None


def _is_admission_date_query(text):
    lowered = text.lower()
    if DATE_MARKER.search(lowered):
        return True
    if WHEN.search(lowered):
        return bool(
            _program_from_text(lowered)
            or re.search(r"\b(?:admission|admissions|apply|application)\b", lowered)
        )
    return False


def _history_program(history):
    for message in reversed(history or []):
        if message.get("role") != "user":
            continue
        text = message.get("content", "")
        program = _program_from_text(text)
        if program:
            return program
        if re.search(
            r"\b(?:admission|admissions|apply|application|eligibility|"
            r"fee|fees|intake|seat|seats|course|program|programme)\b",
            text,
            re.IGNORECASE,
        ):
            return None
    return None


def _history_has_admission_context(history):
    for message in reversed(history or []):
        if message.get("role") != "user":
            continue
        text = message.get("content", "").lower()
        if _is_admission_date_query(text) or _program_from_text(text):
            return True
        if re.search(
            r"\b(?:admission|admissions|apply|application|eligibility|"
            r"fee|fees|intake|seat|seats|course|program|programme)\b",
            text,
        ):
            return True
        if re.search(
            r"\b(?:hi|hello|hey|thanks|thank you|good morning|good evening)\b",
            text,
        ):
            continue
        return False
    return False


def _history_has_date_context(history):
    for message in reversed(history or []):
        if message.get("role") == "user" and _is_admission_date_query(
            message.get("content", "")
        ):
            return True
    return False


def _history_aspect(history):
    for message in reversed(history or []):
        if message.get("role") != "user":
            continue
        text = message.get("content", "").lower()
        if _is_admission_date_query(text):
            return "dates"
        if re.search(r"\b(?:eligible|eligibility|qualify|qualification)\b", text):
            return "eligibility"
        if re.search(r"\b(?:fee|fees|cost|tuition)\b", text):
            return "fees"
        if re.search(r"\b(?:document|documents|paperwork)\b", text):
            return "documents"
        if re.search(r"\b(?:intake|seats?|capacity)\b", text):
            return "intake"
        if re.search(r"\b(?:duration|long|years?|semesters?)\b", text):
            return "duration"
        if re.search(r"\b(?:contact|phone|email|call)\b", text):
            return "contact"
        if re.search(r"\b(?:admission|admissions|apply|application)\b", text):
            return "admission"
    return None


def _admission_date_response(program):
    if program is None:
        page_detail = (
            "I can’t confirm the current application opening date or deadline. "
            "The 2025–26 admission cycle has passed."
        )
    else:
        label, _ = program
        if label == "Data Science":
            page_detail = (
                "I can’t confirm a separate postgraduate Data Science program "
                "or its admission dates."
            )
        else:
            page_detail = (
                f"I can’t confirm the current {label} application opening date "
                "or deadline."
            )
        page_detail += " The 2025–26 admission cycle has passed."

    return (
        "## 📅 Admission dates\n\n"
        f"{page_detail}\n\n"
        "Please confirm current dates with the Admission Help Desk "
        f"or email **{ADMISSION_EMAIL}**."
    )


class CollegeChatbot:
    def __init__(self, model_path=MODEL_PATH):
        with open(model_path, "rb") as model_file:
            self.vectorizer, self.model, self.data = pickle.load(model_file)
        self.intents = {item["tag"]: item for item in self.data["intents"]}
        self.vocabulary = _model_vocabulary(self.vectorizer)

    def _response_for_tag(self, tag):
        intent = self.intents.get(tag)
        if intent is None:
            return None
        return random.choice(intent["responses"])

    def _program_intent(self, program):
        if not program:
            return None
        return {
            "MBA": "mba_admission",
            "MCA": "mca_admission",
            "VLSI": "vlsi_admission",
            "Data Science": "data_science_admission",
            "Evening B.E. for Working Professionals": "evening_college_admission",
            "Research": "research_admission",
            "Undergraduate B.E.": "undergraduate_admission",
        }.get(program[0])

    def _predict_intent(self, text):
        vector = self.vectorizer.transform([clean_text(text, self.vocabulary)])
        probabilities = self.model.predict_proba(vector)[0]
        ranked = probabilities.argsort()[::-1]
        best_index = ranked[0]
        confidence = float(probabilities[best_index])
        margin = confidence - float(probabilities[ranked[1]])
        if confidence < 0.30 or margin < 0.05:
            return None
        return str(self.model.classes_[best_index])

    def get_response(self, user_input, history=None):
        query = user_input.strip()
        if not query:
            return FALLBACK

        if is_joke_request(query):
            return self._response_for_tag("jokes")
        if is_college_review_question(query):
            return self._response_for_tag("college_highlights_review")
        if is_comedk_fee_question(query):
            return self._response_for_tag("comedk_fee_2026_27")

        program = _program_from_text(query)
        if VAGUE_TEMPORAL.search(query) and not program:
            if _history_has_admission_context(history):
                return _admission_date_response(_history_program(history))
            return (
                "Which date do you mean? Please mention the program or whether "
                "you’re asking about an admission opening date or deadline."
            )

        if _is_admission_date_query(query):
            return _admission_date_response(program)

        if FOLLOW_UP.search(query):
            if program:
                if not _history_has_admission_context(history):
                    return (
                        f"What would you like to know about **{program[0]}**—"
                        "eligibility, fees, intake, duration, or admission dates?"
                    )
                aspect = _history_aspect(history)
                if aspect == "dates":
                    return _admission_date_response(program)
                if aspect:
                    query = f"{program[0]} {aspect}"
                else:
                    return (
                        f"What would you like to know about **{program[0]}**—"
                        "eligibility, fees, intake, duration, or admission dates?"
                    )
            elif not _history_has_admission_context(history):
                return (
                    "Could you clarify what you’re asking about? For admission "
                    "questions, include the course and topic, such as **MBA fees** "
                    "or **MCA eligibility**."
                )

        if program:
            lowered = query.lower()
            if re.search(r"\b(?:fee|fees|cost|tuition)\b", lowered):
                if program[0] == "Undergraduate B.E.":
                    return self._response_for_tag("admission_fees")
                return (
                    f"## 💳 {program[0]} fees\n\n"
                    "I can’t confirm a current fee amount for this program. Please "
                    "check with the Admission Help Desk or "
                    f"**{ADMISSION_EMAIL}**."
                )
            if re.search(r"\b(?:document|documents|paperwork|certificates)\b", lowered):
                if program[0] == "Undergraduate B.E.":
                    return self._response_for_tag("admission_documents")
                return (
                    f"## 📄 {program[0]} documents\n\n"
                    "I can’t confirm a program-specific document list. Please "
                    "check current requirements with the Admission Help Desk."
                )
            if re.search(
                r"\b(?:eligible|eligibility|qualify|qualification|requirement|"
                r"requirements|criteria|intake|seats?|duration|course|program|"
                r"programme|admission)\b|how\s+(?:can|do)\s+i\s+(?:get|join)",
                lowered,
            ):
                tag = self._program_intent(program)
                response = self._response_for_tag(tag)
                if response:
                    return response

        if re.fullmatch(
            r"\s*(?:mba|mca|vlsi|data\s+science|(?:b\.?\s*e\.?)|"
            r"undergrad(?:uate)?|research)\s*[?.!]*\s*",
            query,
            re.IGNORECASE,
        ):
            return (
                "What would you like to know about that program—eligibility, fees, "
                "intake, duration, or admission dates?"
            )

        predicted_tag = self._predict_intent(query)
        if predicted_tag is None or predicted_tag not in self.intents:
            return FALLBACK
        return self._response_for_tag(predicted_tag)
