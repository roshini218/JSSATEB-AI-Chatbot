import re
from collections import deque


BE_SOURCE = "https://jssateb.ac.in/pview/graduate"
MBA_SOURCE = "https://jssateb.ac.in/pview/mba"
HELP_DESK_SOURCE = "https://jssateb.ac.in/pview/help_desk"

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
BE_PROGRAM_QUESTION = re.compile(
    r"\b(?:b\.?\s*e\.?|engineering|bachelor of engineering|cse|ise|ece|"
    r"civil|mechanical|robotics|information science|computer science|"
    r"electronics and instrumentation)\b",
    re.IGNORECASE,
)
BE_BRANCH_SEAT_QUESTION = re.compile(
    r"\b(?:which|what)\b.{0,40}\b(?:branches?|streams?|courses?)\b"
    r"|\b(?:branches?|streams?|seats?)\b.{0,35}"
    r"\b(?:available|vacant|chance|cutoff|allot(?:ted|ment)?|apply|get)\b"
    r"|\b(?:available|vacant|allot(?:ted|ment)?|apply|get)\b.{0,35}"
    r"\b(?:branches?|streams?|seats?)\b"
    r"|\b(?:cet|kea|management\s+quota)\b.{0,35}"
    r"\b(?:branches?|streams?|seats?|available|apply)\b",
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
        "The official page lists Civil, Mechanical, Information Science & "
        "Engineering, Computer Science & Engineering, Electronics & "
        "Instrumentation Engineering, Electronics & Communication Engineering, "
        "Computer Science & Engineering (Artificial Intelligence and Machine "
        "Learning), and Robotics & Automation. It lists **45% of undergraduate "
        "seats through KEA/CET, 30% through COMEDK, and 25% through Management**. "
        "It does not identify a branch as Management-only; these are overall seat "
        "shares, not branch-specific availability.\n\n"
        "The page does not provide current branch-wise CET cutoffs or vacant "
        "seats. Your 12th-standard percentage alone cannot predict a branch "
        "allotment. For a meaningful CET estimate, the relevant inputs are your "
        "KCET rank, applicable category, and admission year, compared with that "
        "year's official KEA seat matrix and cutoffs. The page also says "
        "Management-quota applicants must have appeared in CET, COMEDK, JEE, or "
        "another entrance test for a professional program."
    )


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
            "I can’t quote an exact current-year rupee amount: the official "
            "JSSATEB MBA page and the admission/fee sources in this project do "
            "not publish a verified MBA scholarship amount or current "
            "scholarship notice. I won’t invent a figure. Please provide the "
            "scholarship scheme name or its official notice so I can check the "
            "amount and eligibility.\n\n"
            "**What the MBA page does confirm:** sanctioned intake is **60**, "
            "with **50% through PGCET and 50% through Management quota**. Those "
            "are seat shares, not scholarship amounts."
        )
        return (
            answer
            + f"\n\n🔗 **Official MBA page:** {MBA_SOURCE}"
            + f"\n\nFor confirmation, contact the [official Admission Help Desk]"
            f"({HELP_DESK_SOURCE})."
        )

    return (
        "## 🎓 JSSATEB scholarship information\n\n"
        "The JSSATEB sources available to me do not confirm a current scholarship "
        "scheme or amount. That does not establish that no scholarships are "
        "available; please provide the scholarship scheme name or its official "
        "current-year notice so I can verify the amount and eligibility. Ask the [official "
        "Admission Help Desk]"
        f"({HELP_DESK_SOURCE})."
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
            "The page lists lateral entry to second-year B.E. for applicants who "
            "passed a Diploma from an AICTE-approved institution, with at least "
            "**50%** (or **45%** for reserved-category candidates) in an "
            "appropriate Engineering/Technology branch."
        )
        if PERSONAL_DETAILS.search(query):
            return (
                "I can check the published lateral-entry conditions, but I can’t "
                "confirm branch equivalence or final admission from the details "
                "provided. "
                + criteria
                + " Please confirm the appropriate branch and current requirements "
                f"with the [official Help Desk]({HELP_DESK_SOURCE}).\n\n"
                f"🔗 **Official B.E. page:** {BE_SOURCE}"
            )
        return f"## 🎓 B.E. lateral-entry criteria\n\n{criteria}\n\n🔗 **Official source:** {BE_SOURCE}"

    has_personal_eligibility_facts = bool(
        (PERSONAL_DETAILS.search(query) or PERCENTAGE.search(query))
        and (PUC_OR_12TH.search(query) or PERCENTAGE.search(query))
    )
    if not has_personal_eligibility_facts:
        if asks_branch_routes:
            return (
                "## 🧭 JSSATEB B.E. branches and seat routes\n\n"
                + _be_route_guidance()
                + f"\n\n🔗 **Official source:** {BE_SOURCE}"
            )
        if asks_eligibility and PERSONAL_DETAILS.search(query) and not asks_branch_routes:
            return (
                "To check your individual academic eligibility, tell me whether "
                "you’ve passed PUC/10+2, your subjects, your combined percentage, "
                "and whether the reserved-category threshold applies to you.\n\n"
                f"🔗 **Official source:** {BE_SOURCE}"
            )
        return (
            "## 🎓 First-year B.E. academic eligibility\n\n"
            "JSSATEB’s official page says applicants must have passed PUC/10+2 "
            "with **Physics and Mathematics** plus one of **Chemistry, Computer "
            "Science, Electronics, Biotechnology, or Biology**. The aggregate "
            "minimum in those subjects is **45%**, or **40%** for candidates "
            "belonging to a reserved category.\n\n"
            + _be_route_guidance()
            + "\n\n"
            f"🔗 **Official source:** {BE_SOURCE}"
        )

    facts = _be_eligibility_facts(query)
    if facts["explicitly_not_passed"]:
        return (
            "The official B.E. academic criteria require a **passed PUC/10+2** "
            f"qualification, so I can’t infer that you meet them yet. "
            f"🔗 **Official source:** {BE_SOURCE}"
        )

    if not PUC_OR_12TH.search(query):
        return (
            "To check the published first-year B.E. criteria, tell me whether "
            "you’ve **passed PUC/10+2**, your subjects, and your combined "
            "percentage in Physics, Mathematics, and the additional subject. "
            "Please don’t share personal ID numbers.\n\n"
            f"🔗 **Official source:** {BE_SOURCE}"
        )

    if not facts["has_passed_puc"]:
        if asks_branch_routes and facts["percentage"] is not None:
            percentage = facts["percentage"]
            if not 0 <= percentage <= 100:
                return (
                    "Please provide a valid percentage from 0 to 100 for the "
                    f"combined PUC/10+2 subjects. 🔗 **Official source:** {BE_SOURCE}"
                )
            if 40 <= percentage < 45:
                percentage_guidance = (
                    f"At **{percentage:g}%**, you are below the **45% general "
                    "minimum**. The published **40%** threshold applies only if "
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
                "You gave your PUC subjects and percentage. The official page "
                "also requires that you have **passed PUC/10+2**—please confirm "
                "whether you passed. "
                + percentage_guidance
                + "\n\n"
                + _be_route_guidance()
                + f"\n\n🔗 **Official source:** {BE_SOURCE}"
            )
        return (
            "The official B.E. criteria require a **passed PUC/10+2**. Please "
            "confirm whether you passed; I’ll use the subjects and percentage "
            "you’ve already provided. "
            f"🔗 **Official source:** {BE_SOURCE}"
        )

    if facts["percentage"] is None:
        return (
            "I need your combined percentage in the listed PUC/10+2 subjects to "
            f"check the published minimum. 🔗 **Official source:** {BE_SOURCE}"
        )
    if not 0 <= facts["percentage"] <= 100:
        return (
            "Please provide a valid percentage from 0 to 100 for the combined "
            f"PUC/10+2 subjects. 🔗 **Official source:** {BE_SOURCE}"
        )

    missing_subjects = BE_REQUIRED_SUBJECTS - facts["subjects"]
    if missing_subjects:
        return (
            "The official criteria require both **Physics and Mathematics**. "
            "Your message doesn’t list "
            f"{' and '.join(sorted(missing_subjects))}; if you studied it, please "
            f"include it so I can check the rule. 🔗 **Official source:** {BE_SOURCE}"
        )

    if not (facts["subjects"] & BE_ALLOWED_ADDITIONAL_SUBJECTS):
        options = ", ".join(sorted(BE_ALLOWED_ADDITIONAL_SUBJECTS))
        return (
            "The official criteria also require one additional subject from "
            f"**{options}**. Your message doesn’t list one; if you studied one, "
            f"please name it. 🔗 **Official source:** {BE_SOURCE}"
        )

    percentage = facts["percentage"]
    if 40 <= percentage < 45 and not facts["is_reserved"]:
        return (
            f"You reported **{percentage:g}%**, which is below the page’s "
            "**45%** general minimum but above its **40%** reserved-category "
            "minimum. So, you meet the published percentage minimum only if the "
            "reserved-category threshold applies to you; otherwise, you are below "
            "the published minimum. The percentage must be the combined score "
            "in the listed subjects.\n\n"
            + _be_route_guidance()
            + "\n\n"
            f"🔗 **Official source:** {BE_SOURCE}"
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
        f"Based on the details you gave, you {result} the published first-year B.E. "
        f"academic minimum ({threshold_description}). This "
        "assumes your percentage is the aggregate across the listed subjects. "
        "This confirms only the published academic minimum; it is not a guarantee "
        "of admission or a CET seat in any particular branch.\n\n"
        + _be_route_guidance()
        + "\n\n"
        f"🔗 **Official source:** {BE_SOURCE}"
    )


PROGRAM_PAGES = (
    (re.compile(r"\b(?:mba|business administration)\b", re.IGNORECASE), "MBA", "https://jssateb.ac.in/pview/mba"),
    (re.compile(r"\bmca\b|computer applications", re.IGNORECASE), "MCA", "https://jssateb.ac.in/pview/mca"),
    (re.compile(r"\bvlsi\b", re.IGNORECASE), "VLSI", "https://jssateb.ac.in/pview/ec_engg"),
    (re.compile(r"\bdata science\b|\binformation science\b", re.IGNORECASE), "Information Science & Engineering page (the supplied Data Science link)", "https://jssateb.ac.in/pview/is_engg"),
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
                name, url = selected_program
                steps.append(
                    f"Review the official [{name} program page]({url}) for the "
                    "program information it publishes."
                )
            else:
                steps.append(
                    f"Open the [official JSSATEB admissions pages]({BE_SOURCE}) "
                    "for your selected program."
                )
        elif action == "review_route_material":
            route_text = f" for **{selected_route}**" if selected_route else ""
            steps.append(
                "Check the relevant route-specific document requirements"
                f"{route_text}. The checklist in the chatbot’s supplied files is "
                "from **2024–25**, so don’t treat it as the current-year list."
            )
        elif action == "prepare_helpdesk_confirmation":
            steps.append(
                "Confirm current deadlines, fees, eligibility, and documents with "
                f"the [official Admission Help Desk]({HELP_DESK_SOURCE})."
            )

    return (
        "## 🧭 Source-based admission information plan\n\n"
        "**This is a plan for verifying information, not an official application "
        "sequence.** The chatbot will not mark a detail as confirmed until an "
        "official source supports it.\n\n"
        + "\n".join(f"{index}. {step}" for index, step in enumerate(steps, 1))
    )
