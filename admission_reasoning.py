import re
from collections import deque


BE_SOURCE = "https://jssateb.ac.in/pview/graduate"
MBA_SOURCE = "https://jssateb.ac.in/pview/mba"

BE_REQUIRED_SUBJECTS = {"physics", "mathematics"}
BE_ALLOWED_ADDITIONAL_SUBJECTS = {
    "chemistry",
    "computer science",
    "electronics",
    "biotechnology",
    "biology",
}

BE_ELIGIBILITY_RULE = (
    "PassedPUC(x) AND HasSubject(x, physics) AND HasSubject(x, mathematics) "
    "AND EXISTS s (AllowedAdditionalSubject(s) AND HasSubject(x, s)) "
    "AND AggregatePercentage(x) >= applicable_threshold "
    "IMPLIES MeetsPublishedBEAcademicCriteria(x)"
)

BE_ELIGIBILITY_QUESTION = re.compile(
    r"\b(?:eligib\w*|qualif\w*|can i apply|can i take admission|"
    r"can i get admission|can i join|will i get admission|am i allowed|"
    r"minimum marks?|marks? required|minimum percentage|"
    r"percentage (?:needed|required))\b",
    re.IGNORECASE,
)
RANK_BRANCH_QUESTION = re.compile(
    r"\b(?:which|what)\s+(?:b\.?\s*e\.?\s+)?branch(?:es)?\b.{0,55}"
    r"\b(?:can|could|will)\s+i\s+get\b"
    r"|\b(?:which|what)\s+branch\b.{0,45}"
    r"\b(?:for|with)\s+(?:my\s+)?rank\b"
    r"|\bbranch(?:es)?\s+(?:by|based\s+on)\s+rank\b"
    r"|\bbranch\s+eligibility\b.{0,30}\brank\b"
    r"|\brank\b.{0,30}\b(?:branch|eligible)\b"
    r"|\b(?:can|could|will)\s+i\s+get\b.{0,75}"
    r"\b(?:rank|cet|kcet|comedk)\b.{0,40}"
    r"\b(?:cse|ise|ece|eie|aiml|computer\s+science|"
    r"information\s+science|electronics|mechanical|civil|robotics)\b"
    r"|\b(?:can|could|will)\s+i\s+get\b.{0,55}"
    r"\b(?:cse|ise|ece|eie|aiml|computer\s+science|"
    r"information\s+science|electronics|mechanical|civil|robotics)\b"
    r".{0,40}\b(?:rank|cet|kcet|comedk)\b",
    re.IGNORECASE,
)
BRANCH_SPECIFIC_ELIGIBILITY = re.compile(
    r"\b(?:am i|can i|will i)\s+(?:be\s+)?eligible\b.{0,45}"
    r"\b(?:cse|ise|ece|eie|aiml|computer science|information science|"
    r"electronics|mechanical|civil|robotics)\b",
    re.IGNORECASE,
)
GENERAL_ELIGIBILITY_QUESTION = re.compile(
    r"\b(?:am i|can i|will i)\s+(?:be\s+)?eligible\b",
    re.IGNORECASE,
)
RANK_ELIGIBILITY_PROMPT = "What is your rank?"
BE_PROGRAM_QUESTION = re.compile(
    r"\b(?:b\.?\s*e\.?|engineering|bachelor of engineering|cse|ise|ece|"
    r"civil|mechanical|robotics|information science|computer science|"
    r"electronics and instrumentation)\b",
    re.IGNORECASE,
)
BE_BRANCH_SEAT_QUESTION = re.compile(
    r"\b(?:which|what)\b.{0,40}\b(?:branch(?:es)?|streams?|courses?)\b"
    r"|\b(?:branch(?:es)?|streams?|seats?)\b.{0,35}"
    r"\b(?:available|vacant|chance|cutoff|allot(?:ted|ment)?|apply|get)\b"
    r"|\b(?:available|vacant|allot(?:ted|ment)?|apply|get)\b.{0,35}"
    r"\b(?:branch(?:es)?|streams?|seats?)\b"
    r"|\b(?:cet|kea|management\s+quota)\b.{0,35}"
    r"\b(?:branch(?:es)?|streams?|seats?|available|apply)\b",
    re.IGNORECASE,
)
LATERAL_ENTRY_QUESTION = re.compile(
    r"\b(?:lateral|diploma|dcet)\b", re.IGNORECASE
)
PERSONAL_DETAILS = re.compile(
    r"\b(?:i|my|me|myself|i've|i have|i got|i scored)\b", re.IGNORECASE
)
PUC_OR_12TH = re.compile(
    r"\b(?:puc|12th|10\s*\+\s*2|higher secondary|class 12)\b",
    re.IGNORECASE,
)
PERCENTAGE = re.compile(
    r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*(?:%|percent(?:age)?)(?![a-z])",
    re.IGNORECASE,
)
RESERVED_CATEGORY = re.compile(
    r"\b(?:reserved(?:\s+category)?|sc|st|cat[\s-]*1)\b", re.IGNORECASE
)
MBA_SCHOLARSHIP_QUESTION = re.compile(
    r"\b(?:scholarships?|financial aid|fee waiver|fee concession)\b",
    re.IGNORECASE,
)
COMEDK_MENTION = re.compile(r"\bcomed[\s-]*k\b", re.IGNORECASE)
COMEDK_FEE_TERMS = re.compile(r"\b(?:fee|fees|cost|tuition)\b", re.IGNORECASE)
COMEDK_BRANCH_TERMS = re.compile(r"\b(?:cse|ece|aiml|ml)\b", re.IGNORECASE)
COMEDK_NON_FEE_TOPICS = re.compile(
    r"\b(?:documents?|paperwork|checklist|eligibility|eligible|"
    r"deadline|admission\s+date)\b",
    re.IGNORECASE,
)
COLLEGE_REVIEW_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:is|are)\s+(?:the\s+)?(?:jssateb|jss(?:\s+college)?)"
        r"(?:\s*/\s*jss(?:ateb)?(?:\s+college)?)?.{0,35}"
        r"\b(?:good|a\s+good\s+(?:college|choice)|worth\s+(?:it|joining))\b",
        r"\bhow\s+is\s+(?:the\s+)?(?:jssateb|jss(?:\s+college)?|"
        r"jss\s+academy\s+of\s+technical\s+education)\b",
        r"\breview\s+(?:of\s+)?(?:the\s+)?(?:jssateb|jss(?:\s+college)?|"
        r"jss\s+academy\s+of\s+technical\s+education)\b",
        r"\bwhy\s+join\s+(?:the\s+)?(?:jssateb|jss(?:\s+college)?|"
        r"jss\s+academy\s+of\s+technical\s+education)\b",
    )
)


def is_comedk_fee_question(query):
    if not COMEDK_MENTION.search(query):
        return False
    if COMEDK_FEE_TERMS.search(query):
        return True
    return bool(
        COMEDK_BRANCH_TERMS.search(query)
        and not COMEDK_NON_FEE_TOPICS.search(query)
    )


def is_college_review_question(query):
    return any(pattern.search(query) for pattern in COLLEGE_REVIEW_PATTERNS)


def _be_eligibility_facts(query):
    normalized = query.lower()
    subjects = set()

    if re.search(r"\bphysics\b", normalized):
        subjects.add("physics")
    if re.search(r"\b(?:maths?|mathematics)\b", normalized):
        subjects.add("mathematics")
    for subject in BE_ALLOWED_ADDITIONAL_SUBJECTS:
        if re.search(rf"\b{re.escape(subject)}\b", normalized):
            subjects.add(subject)

    percentage_match = PERCENTAGE.search(normalized)
    percentage = float(percentage_match.group(1)) if percentage_match else None
    has_passed_puc = bool(
        PUC_OR_12TH.search(normalized)
        and re.search(r"\b(?:passed|completed|cleared)\b", normalized)
    )
    explicitly_not_passed = bool(
        re.search(
            r"\b(?:have not|haven't|did not|didn't|not)\s+"
            r"(?:yet\s+)?(?:passed|completed|cleared)\b",
            normalized,
        )
    )

    return {
        "subjects": subjects,
        "percentage": percentage,
        "has_passed_puc": has_passed_puc,
        "explicitly_not_passed": explicitly_not_passed,
        "is_reserved": bool(RESERVED_CATEGORY.search(normalized)),
    }


def _be_route_guidance():
    return (
        "### 🧭 Branches and admission routes\n\n"
        "JSSATEB offers Civil, Mechanical, Information Science & "
        "Engineering, Computer Science & Engineering, Electronics & "
        "Instrumentation Engineering, Electronics & Communication Engineering, "
        "Computer Science & Engineering (Artificial Intelligence and Machine "
        "Learning), and Robotics & Automation.\n\n"
        "**Seat allocation:** 45% of undergraduate seats through KEA/CET, "
        "30% through COMEDK, and "
        "25% through Management. These are overall seat shares, not "
        "branch-specific availability. Lateral entry adds 10% of seats to the "
        "sanctioned intake. KEA allots 5% of seats under SNQ. How SNQ relates "
        "to the other seat shares, and branch-wise lateral-entry/SNQ counts, "
        "aren’t specified.\n\n"
        "Current branch-wise CET cutoffs and vacant seats are not confirmed. "
        "Your 12th-standard percentage alone cannot predict a branch "
        "allotment. For a meaningful CET estimate, the relevant inputs are your "
        "KCET rank, applicable category, and admission year, compared with that "
        "year's KEA seat matrix and cutoffs. "
        "Management-quota applicants must have appeared in CET, COMEDK, JEE, or "
        "another entrance test for a professional program."
    )


def answer_rank_eligibility_query(query):
    if re.search(
        r"\b(?:puc|12th|10\s*\+\s*2|passed|subjects?|marks?|percentage)\b"
        r"|\d+(?:\.\d+)?\s*%",
        query,
        re.IGNORECASE,
    ):
        return None
    if (
        RANK_BRANCH_QUESTION.search(query)
        or BRANCH_SPECIFIC_ELIGIBILITY.search(query)
        or (
            GENERAL_ELIGIBILITY_QUESTION.search(query)
            and not re.search(
                r"\b(?:b\.?\s*e\.?|engineering|admission|course)\b",
                query,
                re.IGNORECASE,
            )
        )
    ):
        return RANK_ELIGIBILITY_PROMPT
    return None


def answer_undergraduate_page_question(query):
    normalized = query.lower()
    has_undergraduate_context = bool(
        re.search(
            r"\b(?:jssateb|jss|undergraduate|undergrad|ug|b\.?\s*e\.?|"
            r"bachelor(?:'s)? of engineering|civil|mechanical|"
            r"information science|computer science|cse|ise|ece|eie|"
            r"robotics|aiml|engineering\s+(?:seats|intake|admission|quota))\b",
            normalized,
        )
    )
    asks_snq = bool(re.search(r"\b(?:snq|supernumerary)\b", normalized))
    asks_pmsss = bool(re.search(r"\b(?:pmsss|pmss)\b", normalized))
    if not (has_undergraduate_context or asks_snq or asks_pmsss):
        return None
    if (asks_snq or asks_pmsss) and re.search(
        r"\b(?:fee|fees|cost|tuition)\b", normalized
    ):
        return None

    if asks_snq:
        return (
            "## 🎓 B.E. Supernumerary Quota (SNQ)\n\n"
            "**5% of seats are allotted by KEA under SNQ, as per Government "
            "order**. Current eligibility, application steps, and how SNQ is "
            "counted against the 45% KEA/CET, 30% COMEDK, and 25% Management "
            "seat shares aren’t specified. I can’t infer that you qualify; "
            "check the current KEA/"
            "Government order for the applicable rules."
        )

    if asks_pmsss:
        return (
            "## 🎓 AICTE-PMSSS and B.E. admission\n\n"
            "Some students from Jammu and Kashmir have been allotted through "
            "AICTE-PMSSS. The seat count, current-cycle availability, and "
            "eligibility are unconfirmed. Don’t assume PMSSS seats are currently "
            "available; check the current scheme requirements "
            "and confirm with JSSATEB."
        )

    asks_admission_hours = bool(
        re.search(
            r"\b(?:office\s*(?:hours?|timings?|time)|working\s*hours|"
            r"when\s+(?:is|does)\s+(?:the\s+)?(?:admission\s+)?office\s+open|"
            r"admission\s+office\s+open)\b",
            normalized,
        )
    )
    if asks_admission_hours:
        return (
            "## 🕘 Admission office hours\n\n"
            "Admission assistance hours are **9:00 AM–4:45 PM Monday–Friday** "
            "and **9:00 AM–1:00 PM on Saturdays**. Sunday hours aren’t listed. "
            "Because hours can change, confirm before visiting through the "
            "Admission Help Desk."
        )

    asks_information_sheet = bool(
        re.search(r"\b(?:information\s*sheet|online\s+form|admission\s+form)\b", normalized)
    )
    if asks_information_sheet:
        return (
            "## 📝 B.E. admission information sheet\n\n"
            "An online information sheet lets the college contact and guide "
            "B.E. applicants. The "
            "form’s destination URL isn’t confirmed, so I can’t provide or guess "
            "one. Contact the Admission Help Desk."
        )

    asks_lateral_seat_count = bool(
        re.search(r"\b(?:lateral|diploma|dcet)\b", normalized)
        and re.search(
            r"\b(?:seat|seats|quota|intake|capacity|how\s+many|percentage|"
            r"percent|additional)\b",
            normalized,
        )
    )
    if asks_lateral_seat_count:
        return (
            "## 🎓 B.E. lateral-entry seats\n\n"
            "**10% of seats are allotted under lateral entry in addition to "
            "the sanctioned intake**. Branch-wise lateral-entry seat counts "
            "and rounding rules aren’t specified. Check the current KEA/DCET "
            "seat matrix for branch-specific details."
        )

    asks_duration = bool(
        re.search(r"\b(?:duration|how\s+long|years?|semesters?)\b", normalized)
    )
    if asks_duration:
        return (
            "## 🎓 B.E. program duration\n\n"
            "B.E. lasts **4 years (8 semesters)**."
        )

    asks_intake = bool(
        re.search(
            r"\b(?:intake|sanctioned|how\s+many\s+seats?|seat\s+count|"
            r"capacity|total\s+seats?|number\s+of\s+seats?)\b",
            normalized,
        )
    )
    if asks_intake:
        branch_intakes = (
            ("Civil Engineering", 60),
            ("Mechanical Engineering", 60),
            ("Information Science & Engineering", 180),
            ("Computer Science & Engineering", 240),
            ("Electronics & Instrumentation Engineering", 60),
            ("Electronics & Communication Engineering", 180),
            ("CSE (Artificial Intelligence and Machine Learning)", 120),
            ("Robotics and Automation", 30),
        )
        details = "\n".join(
            f"* **{branch}:** {intake}" for branch, intake in branch_intakes
        )
        answer = (
            "## 🎓 JSSATEB undergraduate B.E. sanctioned intake\n\n"
            f"{details}\n\n"
            "These are the sanctioned intakes. Lateral-entry seats are "
            "additional to sanctioned intake."
        )
        if re.search(r"\b(?:total|overall|combined|in\s+all)\b", normalized):
            answer += (
                "\n\n**Total of the eight listed intakes:** **930** "
                "(sum of the eight branch figures above)."
            )
        return answer

    asks_seat_routes = bool(
        re.search(r"\b(?:quota|seat\s+share|seat\s+distribution|route|"
                  r"routes|filled\s+through)\b", normalized)
    )
    if asks_seat_routes:
        return (
            "## 🧭 B.E. admission seat routes\n\n"
            + _be_route_guidance()
        )

    return None


def answer_scholarship_question(query):
    if not MBA_SCHOLARSHIP_QUESTION.search(query):
        return None
    is_mba_question = bool(
        re.search(r"\bmba\b|master of business administration", query, re.IGNORECASE)
    )
    has_college_context = bool(
        re.search(
            r"\b(?:jssateb|jss|admission|college|university)\b",
            query,
            re.IGNORECASE,
        )
    )
    if not (is_mba_question or has_college_context):
        return None

    if is_mba_question:
        answer = (
            "## 🎓 MBA scholarship amount\n\n"
            "I can’t confirm an exact current-year MBA scholarship amount or "
            "current scheme. I won’t invent a figure. Please provide the "
            "scholarship scheme name so I can check the amount and eligibility.\n\n"
            "**MBA intake:** **60**, "
            "with **50% through PGCET and 50% through Management quota**. Those "
            "are seat shares, not scholarship amounts. Contact the Admission "
            "Help Desk for current scheme details."
        )
        return answer

    return (
        "## 🎓 JSSATEB scholarship information\n\n"
        "I can’t confirm a current scholarship scheme or amount. That does not "
        "establish that no scholarships are available; please provide the "
        "scholarship scheme name so I can check its amount and eligibility. "
        "You can also contact the Admission Help Desk."
    )


def answer_be_eligibility(query):
    asks_eligibility = bool(BE_ELIGIBILITY_QUESTION.search(query))
    asks_branch_routes = bool(BE_BRANCH_SEAT_QUESTION.search(query))
    has_be_context = bool(BE_PROGRAM_QUESTION.search(query)) or bool(
        asks_branch_routes
        and re.search(
            r"\b(?:jssateb|jss|cet|kea|management\s+quota)\b",
            query,
            re.IGNORECASE,
        )
    )
    if not (has_be_context and (asks_eligibility or asks_branch_routes)):
        return None

    if LATERAL_ENTRY_QUESTION.search(query):
        criteria = (
            "Lateral entry to second-year B.E. is for applicants who "
            "passed a Diploma from an AICTE-approved institution, with at least "
            "**50%** (or **45%** for reserved-category candidates) in an "
            "appropriate Engineering/Technology branch."
        )
        if PERSONAL_DETAILS.search(query):
            return (
                "I can check the lateral-entry conditions, but I can’t "
                "confirm branch equivalence or final admission from the details "
                "provided. "
                + criteria
                + " Please confirm the appropriate branch and current requirements "
                "with the Admission Help Desk."
            )
        return f"## 🎓 B.E. lateral-entry criteria\n\n{criteria}"

    has_personal_eligibility_facts = bool(
        (PERSONAL_DETAILS.search(query) or PERCENTAGE.search(query))
        and (PUC_OR_12TH.search(query) or PERCENTAGE.search(query))
    )
    if not has_personal_eligibility_facts:
        if asks_branch_routes:
            return (
                "## 🧭 JSSATEB B.E. branches and seat routes\n\n"
                + _be_route_guidance()
            )
        if asks_eligibility and PERSONAL_DETAILS.search(query) and not asks_branch_routes:
            return (
                "To check your individual academic eligibility, tell me whether "
                "you’ve passed PUC/10+2, your subjects, your combined percentage, "
                "and whether the reserved-category threshold applies to you."
            )
        return (
            "## 🎓 First-year B.E. academic eligibility\n\n"
            "Applicants must have passed PUC/10+2 "
            "with **Physics and Mathematics** plus one of **Chemistry, Computer "
            "Science, Electronics, Biotechnology, or Biology**. The aggregate "
            "minimum in those subjects is **45%**, or **40%** for candidates "
            "belonging to a reserved category.\n\n"
            + _be_route_guidance()
        )

    facts = _be_eligibility_facts(query)
    if facts["explicitly_not_passed"]:
        return (
            "B.E. academic eligibility requires a **passed PUC/10+2** "
            "qualification, so I can’t infer that you meet them yet."
        )

    if not PUC_OR_12TH.search(query):
        return (
            "To check first-year B.E. eligibility, tell me whether "
            "you’ve **passed PUC/10+2**, your subjects, and your combined "
            "percentage in Physics, Mathematics, and the additional subject. "
            "Please don’t share personal ID numbers."
        )

    if not facts["has_passed_puc"]:
        if asks_branch_routes and facts["percentage"] is not None:
            percentage = facts["percentage"]
            if not 0 <= percentage <= 100:
                return (
                    "Please provide a valid percentage from 0 to 100 for the "
                    "combined PUC/10+2 subjects."
                )
            if 40 <= percentage < 45:
                percentage_guidance = (
                    f"At **{percentage:g}%**, you are below the **45% general "
                    "minimum**. The **40%** threshold applies only if "
                    "the reserved-category rule applies to you."
                )
            elif percentage >= 45:
                percentage_guidance = (
                    f"At **{percentage:g}%**, you meet the **45% general "
                    "percentage minimum**, assuming this is the aggregate across "
                    "the listed subjects."
                )
            else:
                percentage_guidance = (
                    f"At **{percentage:g}%**, you are below both the **45% "
                    "general** and **40% reserved-category** percentage minimums."
                )
            return (
                "You gave your PUC subjects and percentage. You must also have "
                "**passed PUC/10+2**—please confirm "
                "whether you passed. "
                + percentage_guidance
                + "\n\n"
                + _be_route_guidance()
            )
        return (
            "B.E. eligibility requires a **passed PUC/10+2**. Please "
            "confirm whether you passed; I’ll use the subjects and percentage "
            "you’ve already provided."
        )

    if facts["percentage"] is None:
        return (
            "I need your combined percentage in the listed PUC/10+2 subjects to "
            "check the minimum."
        )
    if not 0 <= facts["percentage"] <= 100:
        return (
            "Please provide a valid percentage from 0 to 100 for the combined "
            "PUC/10+2 subjects."
        )

    missing_subjects = BE_REQUIRED_SUBJECTS - facts["subjects"]
    if missing_subjects:
        return (
            "Eligibility requires both **Physics and Mathematics**. "
            "Your message doesn’t list "
            f"{' and '.join(sorted(missing_subjects))}; if you studied it, please "
            "include it so I can check the rule."
        )

    if not (facts["subjects"] & BE_ALLOWED_ADDITIONAL_SUBJECTS):
        options = ", ".join(sorted(BE_ALLOWED_ADDITIONAL_SUBJECTS))
        return (
            "Eligibility also requires one additional subject from "
            f"**{options}**. Your message doesn’t list one; if you studied one, "
            "please name it."
        )

    percentage = facts["percentage"]
    if 40 <= percentage < 45 and not facts["is_reserved"]:
        return (
            f"You reported **{percentage:g}%**, which is below the "
            "**45%** general minimum but above the **40%** reserved-category "
            "minimum. You meet the percentage minimum only if the "
            "reserved-category threshold applies to you; otherwise, you are below "
            "the minimum. The percentage must be the combined score "
            "in the listed subjects.\n\n"
            + _be_route_guidance()
        )

    threshold = 40 if facts["is_reserved"] else 45
    meets_subject_rule = (
        BE_REQUIRED_SUBJECTS <= facts["subjects"]
        and bool(facts["subjects"] & BE_ALLOWED_ADDITIONAL_SUBJECTS)
    )
    meets_academic_rule = percentage >= threshold and meets_subject_rule
    result = "**meet**" if meets_academic_rule else "**do not meet**"
    threshold_description = (
        "the 40% reserved-category minimum"
        if facts["is_reserved"]
        else "the 45% general minimum"
    )
    return (
        f"Based on the details you gave, you {result} the first-year B.E. "
        f"academic minimum ({threshold_description}). This "
        "assumes your percentage is the aggregate across the listed subjects. "
        "This checks only the academic minimum; it is not a guarantee "
        "of admission or a CET seat in any particular branch.\n\n"
        + _be_route_guidance()
    )


PROGRAM_PAGES = (
    (re.compile(r"\b(?:mba|business administration)\b", re.IGNORECASE), "MBA", "https://jssateb.ac.in/pview/mba"),
    (re.compile(r"\bmca\b|computer applications", re.IGNORECASE), "MCA", "https://jssateb.ac.in/pview/mca"),
    (re.compile(r"\bvlsi\b", re.IGNORECASE), "VLSI", "https://jssateb.ac.in/pview/ec_engg"),
    (re.compile(r"\bdata science\b|\binformation science\b", re.IGNORECASE), "Information Science & Engineering", "https://jssateb.ac.in/pview/is_engg"),
    (re.compile(r"\bevening\b|\bworking professionals?\b", re.IGNORECASE), "Evening College", "https://jssateb.ac.in/pview/evening_college"),
    (re.compile(r"\bresearch\b|\bph\.?d\.?\b", re.IGNORECASE), "Research", "https://jssateb.ac.in/pview/research_program"),
    (re.compile(r"\b(?:b\.?\s*e\.?|engineering|undergraduate|ug|cse|ece|ise|aiml)\b", re.IGNORECASE), "B.E.", BE_SOURCE),
)

ADMISSION_PLAN_ACTIONS = (
    ("choose_program", frozenset(), frozenset({"program_known"})),
    ("choose_route", frozenset({"program_known"}), frozenset({"route_known"})),
    (
        "review_program_page",
        frozenset({"program_known"}),
        frozenset({"program_page_reviewed"}),
    ),
    (
        "review_route_material",
        frozenset({"program_known", "route_known"}),
        frozenset({"route_material_reviewed"}),
    ),
    (
        "prepare_helpdesk_confirmation",
        frozenset({"program_page_reviewed", "route_material_reviewed"}),
        frozenset({"confirmation_prepared"}),
    ),
)


def _breadth_first_plan(initial_state, goal, actions):
    initial_state = frozenset(initial_state)
    queue = deque([(initial_state, ())])
    visited = {initial_state}

    while queue:
        state, plan = queue.popleft()
        if goal <= state:
            return plan
        for action in actions:
            name, preconditions, effects = action
            if preconditions <= state and not effects <= state:
                next_state = state | effects
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, plan + (name,)))
    return ()


def create_admission_plan(query):
    asks_for_plan = re.search(
        r"\b(?:plan|planning|steps?|process|what should i do next)\b",
        query,
        re.IGNORECASE,
    )
    asks_about_admission = re.search(
        r"\b(?:admission|admissions|apply|application|jssateb|join)\b",
        query,
        re.IGNORECASE,
    )
    if not (asks_for_plan and asks_about_admission):
        return None

    selected_program = next(
        (
            (name, url)
            for pattern, name, url in PROGRAM_PAGES
            if pattern.search(query)
        ),
        None,
    )
    has_route = bool(
        re.search(
            r"\b(?:cet|kea|comed[\s-]*k|management\s+quota|dcet|pmsss)\b",
            query,
            re.IGNORECASE,
        )
    )
    initial_state = set()
    if selected_program:
        initial_state.add("program_known")
    if has_route:
        initial_state.add("route_known")

    plan = _breadth_first_plan(
        initial_state,
        frozenset({"confirmation_prepared"}),
        ADMISSION_PLAN_ACTIONS,
    )

    route_labels = (
        ("COMED-K", r"\bcomed[\s-]*k\b"),
        ("CET/KEA", r"\b(?:cet|kea)\b"),
        ("DCET", r"\bdcet\b"),
        ("Management quota", r"\bmanagement\s+quota\b"),
        ("AICTE-PMSSS", r"\bpmsss\b"),
    )
    selected_route = next(
        (
            label
            for label, pattern in route_labels
            if re.search(pattern, query, re.IGNORECASE)
        ),
        None,
    )

    steps = []
    for action in plan:
        if action == "choose_program":
            steps.append(
                "Choose the program you intend to apply for (for example, B.E., "
                "MBA, MCA, Evening College, or Research)."
            )
        elif action == "choose_route":
            steps.append(
                "Identify the admission route stated for your program; don’t "
                "assume that every route applies to every program."
            )
        elif action == "review_program_page":
            if selected_program:
                name, _ = selected_program
                steps.append(f"Review the current requirements for **{name}**.")
            else:
                steps.append("Review the current requirements for your program.")
        elif action == "review_route_material":
            route_text = f" for **{selected_route}**" if selected_route else ""
            steps.append(
                "Check the relevant route-specific document requirements"
                f"{route_text}. The available checklist is dated **2024–25**; "
                "requirements may have changed."
            )
        elif action == "prepare_helpdesk_confirmation":
            steps.append(
                "Confirm current deadlines, fees, eligibility, and documents with "
                "the Admission Help Desk."
            )

    return (
        "## 🧭 Admission information plan\n\n"
        "**These are suggested planning steps, not a required application "
        "sequence.** Confirm current details before applying.\n\n"
        + "\n".join(f"{index}. {step}" for index, step in enumerate(steps, 1))
    )
