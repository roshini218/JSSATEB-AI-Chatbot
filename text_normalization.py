import re

import nltk
from nltk.stem import WordNetLemmatizer


SLANG_AND_TYPO_MAP = {
    "r": "are",
    "u": "you",
    "ur": "your",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "thnx": "thanks",
    "ty": "thank you",
    "clg": "college",
    "adm": "admission",
    "admn": "admission",
    "admision": "admission",
    "dept": "department",
    "info": "information",
    "whats": "what is",
    "wht": "what",
    "hw": "how",
    "yr": "year",
    "mgmt": "management",
    "bro": "",
    "brooo": "",
    "captial": "capital",
    "csptial": "capital",
    "capitol": "capital",
    "capitla": "capital",
    "aminal": "animal",
    "definaton": "definition",
    "defination": "definition",
    "instaed": "instead",
    "admisson": "admission",
    "admisison": "admission",
    "admissin": "admission",
    "quiry": "query",
    "inquery": "inquiry",
    "enqiry": "enquiry",
    "pepole": "people",
    "peple": "people",
    "contct": "contact",
    "conatct": "contact",
    "whome": "whom",
    "shud": "should",
    "cal": "call",
    "us": "united states",
    "usa": "united states",
    "uk": "united kingdom",
    "uae": "united arab emirates",
    "cse": "computer science engineering",
    "ise": "information science engineering",
    "aiml": "artificial intelligence machine learning",
    "ml": "machine learning",
    "ece": "electronics communication engineering",
    "eie": "electronics instrumentation engineering",
    "mech": "mechanical engineering",
    "me": "mechanical engineering",
}

KNOWN_WORDS = {
    "admission",
    "capital",
    "country",
    "definition",
    "computer",
    "science",
    "engineering",
    "structure",
    "comedk",
    "management",
    "lateral",
    "scholarship",
    "graduate",
    "professional",
    "research",
    "helpdesk",
    "national",
    "flower",
    "animal",
    "bird",
    "query",
    "inquiry",
    "enquiry",
    "people",
    "person",
    "contact",
    "phone",
    "whom",
    "instead",
    "deadline",
    "program",
    "course",
    "document",
    "documents",
    "paperwork",
    "papers",
    "certificate",
    "checklist",
    "required",
    "requirement",
}

_KEYBOARD_COORDINATES = {
    character: (row, column + offset)
    for row, (keys, offset) in enumerate(
        (("qwertyuiop", 0.0), ("asdfghjkl", 0.25), ("zxcvbnm", 0.75))
    )
    for column, character in enumerate(keys)
}
_PRESERVE_LEMMAS = {"pmsss"}
_LEMMATIZER = WordNetLemmatizer()


def _is_keyboard_neighbor(first, second):
    first_position = _KEYBOARD_COORDINATES.get(first)
    second_position = _KEYBOARD_COORDINATES.get(second)
    return bool(
        first_position
        and second_position
        and abs(first_position[0] - second_position[0]) <= 1
        and abs(first_position[1] - second_position[1]) <= 1
    )


def _is_one_typo_apart(word, candidate):
    if len(word) == len(candidate):
        mismatches = [
            index
            for index, (first, second) in enumerate(zip(word, candidate))
            if first != second
        ]
        if len(mismatches) == 1:
            index = mismatches[0]
            return _is_keyboard_neighbor(word[index], candidate[index])
        if len(mismatches) == 2:
            first, second = mismatches
            return (
                second == first + 1
                and word[first] == candidate[second]
                and word[second] == candidate[first]
            )
        return False

    if abs(len(word) - len(candidate)) != 1:
        return False
    shorter, longer = sorted((word, candidate), key=len)
    short_index = 0
    long_index = 0
    skipped = False
    while short_index < len(shorter) and long_index < len(longer):
        if shorter[short_index] == longer[long_index]:
            short_index += 1
            long_index += 1
        elif skipped:
            return False
        else:
            skipped = True
            long_index += 1
    return True


def fix_word(word, vocabulary=()):
    lowered = word.lower()
    if lowered in SLANG_AND_TYPO_MAP:
        return SLANG_AND_TYPO_MAP[lowered]
    if len(lowered) < 5:
        return lowered

    candidates = (
        KNOWN_WORDS | (set(vocabulary) - set(SLANG_AND_TYPO_MAP))
    ) - {lowered}
    matches = [
        candidate
        for candidate in candidates
        if candidate.isalpha() and _is_one_typo_apart(lowered, candidate)
    ]
    return matches[0] if len(matches) == 1 else lowered


def clean_text(text, vocabulary=()):
    text = text.lower().strip()
    text = re.sub(
        r"\b(h+i+|h+e+y+|y+o+)\b",
        lambda match: match.group(0)[0] + match.group(0)[-1],
        text,
    )
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    words = re.findall(r"[a-z0-9]+", text)
    expanded = [fix_word(word, vocabulary) for word in words]
    tokens = nltk.word_tokenize(" ".join(expanded))
    return " ".join(
        word
        if word in _PRESERVE_LEMMAS
        else _LEMMATIZER.lemmatize(word)
        for word in tokens
        if word.isalnum()
    )
