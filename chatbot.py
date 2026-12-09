import os
import pickle
import random
import re

import nltk
from nltk.stem import WordNetLemmatizer


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "chatbot_model.pkl")
FALLBACK = (
    "I’m not confident I understood that. Please rephrase your question, "
    "or ask about JSSATEB admissions or one of the general-knowledge facts I know."
)
HELP_DESK_URL = "https://jssateb.ac.in/pview/help_desk"
ADMISSION_EMAIL = "admissions.jssateb@gmail.com"
LEMMATIZER = WordNetLemmatizer()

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


def clean_text(text):
    tokens = nltk.word_tokenize(text.lower())
    return " ".join(
        LEMMATIZER.lemmatize(word) for word in tokens if word.isalnum()
    )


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
        page_link = f"[Admission Help Desk]({HELP_DESK_URL})"
        page_detail = (
            "I couldn’t find a current application opening date or last date in the "
            "supplied admission pages. The Help Desk page mentions **2025–26** "
            "admissions as open; that does not confirm dates or status for the "
            "current cycle."
        )
    else:
        label, url = program
        page_link = f"[{label} page]({url})"
        if label == "Data Science":
            page_detail = (
                "The linked page is for Information Science and Engineering and "
                "does not explicitly confirm a postgraduate Data Science program "
                "or provide its admission dates."
            )
        else:
            page_detail = (
                f"The supplied {label} page does not state an application opening "
                "date or last date."
            )
        page_detail += (
            " The Help Desk page mentions **2025–26** admissions as open; that "
            "does not confirm dates or status for the current cycle."
        )

    return (
        "## 📅 Admission dates\n\n"
        f"{page_detail}\n\n"
        f"Please confirm current dates with the [official Help Desk]({HELP_DESK_URL}) "
        f"or email **{ADMISSION_EMAIL}**. Source: {page_link}."
    )


class CollegeChatbot:
    def __init__(self, model_path=MODEL_PATH):
        with open(model_path, "rb") as model_file:
            self.vectorizer, self.model, self.data = pickle.load(model_file)
        self.intents = {item["tag"]: item for item in self.data["intents"]}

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
        vector = self.vectorizer.transform([clean_text(text)])
        probabilities = self.model.predict_proba(vector)[0]
        ranked = probabilities.argsort()[::-1]
        best_index = ranked[0]
        confidence = float(probabilities[best_index])
        margin = confidence - float(probabilities[ranked[1]])
        if confidence < 0.30 or margin < 0.04:
            return None
        return str(self.model.classes_[best_index])

    def get_response(self, user_input, history=None):
        query = user_input.strip()
        if not query:
            return FALLBACK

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
                    "I can’t verify a current fee amount from the supplied program "
                    f"page: [{program[0]} page]({program[1]}). Please confirm it "
                    f"with the [official Help Desk]({HELP_DESK_URL}) or "
                    f"**{ADMISSION_EMAIL}**."
                )
            if re.search(r"\b(?:document|documents|paperwork|certificates)\b", lowered):
                if program[0] == "Undergraduate B.E.":
                    return self._response_for_tag("admission_documents")
                return (
                    f"## 📄 {program[0]} documents\n\n"
                    "I can’t verify a program-specific document list from the "
                    f"supplied page: [{program[0]} page]({program[1]}). Please "
                    f"confirm requirements with the [official Help Desk]({HELP_DESK_URL})."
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
