import re
from statistics import median


CUTOFF_CATEGORIES = (
    "1G",
    "2AG",
    "2AR",
    "2BG",
    "3AG",
    "3BG",
    "GM",
    "GMK",
    "GMR",
    "SCG",
    "SCK",
    "SCR",
    "STG",
)

CUTOFF_BRANCH_LABELS = {
    "Civil Engineering": "Civil Engineering",
    "Computer Science and Engineering (Artificial Intelligence and Machine Learning)": (
        "CSE (AI & ML)"
    ),
    "Computer Science and Engineering": "Computer Science & Engineering",
    "Electronics and Communication Engineering": (
        "Electronics & Communication Engineering"
    ),
    "Electronics and Instrumentation Engineering": (
        "Electronics & Instrumentation Engineering"
    ),
    "Information Science and Engineering": "Information Science & Engineering",
    "Mechanical Engineering": "Mechanical Engineering",
    "Robotics and Automation": "Robotics & Automation",
}

CUTOFF_BRANCH_SELECTION_PROMPT = (
    "Which B.E. branch do you want cutoff ranks for? Choose one option below."
)

CUTOFF_RANKS_BY_YEAR = {
    2024: {
        "Civil Engineering": {
            "1G": 236552,
            "2AG": 181331,
            "2BG": 218720,
            "3AG": 172702,
            "3BG": 168635,
            "GM": 165371,
            "GMK": 187412,
            "GMR": 186131,
            "SCG": 189898,
            "SCR": 230345,
            "STG": 246239,
        },
        "CSE (AI & ML)": {
            "1G": 24642,
            "2AG": 28227,
            "2AR": 33072,
            "2BG": 40199,
            "3AG": 22671,
            "3BG": 23446,
            "GM": 22522,
            "GMK": 26727,
            "GMR": 25155,
            "SCG": 79037,
            "SCR": 117574,
            "STG": 99899,
        },
        "Computer Science & Engineering": {
            "1G": 24921,
            "2AG": 22066,
            "2AR": 30018,
            "2BG": 30410,
            "3AG": 18021,
            "3BG": 18329,
            "GM": 17652,
            "GMK": 22881,
            "GMR": 21012,
            "SCG": 62917,
            "SCK": 72938,
            "SCR": 83474,
            "STG": 73949,
        },
        "Electronics & Communication Engineering": {
            "1G": 39299,
            "2AG": 36373,
            "2AR": 44842,
            "2BG": 63796,
            "3AG": 31365,
            "3BG": 30359,
            "GM": 28584,
            "GMK": 37196,
            "GMR": 34091,
            "SCG": 120275,
            "SCK": 151850,
            "SCR": 135910,
            "STG": 126453,
        },
        "Electronics & Instrumentation Engineering": {
            "1G": 80082,
            "2AG": 67507,
            "2AR": 92455,
            "2BG": 93063,
            "3AG": 65795,
            "3BG": 55903,
            "GM": 55537,
            "GMK": 65419,
            "GMR": 75031,
            "SCG": 193264,
            "STG": 179431,
        },
        "Information Science & Engineering": {
            "1G": 28104,
            "2AG": 29920,
            "2AR": 30583,
            "2BG": 45046,
            "3AG": 24001,
            "3BG": 24058,
            "GM": 22555,
            "GMK": 33367,
            "GMR": 27072,
            "SCG": 91563,
            "SCK": 168524,
            "SCR": 92870,
            "STG": 95882,
        },
        "Mechanical Engineering": {
            "1G": 205086,
            "2AG": 151032,
            "2BG": 170420,
            "3AG": 125004,
            "3BG": 141087,
            "GM": 112863,
            "GMR": 145209,
            "SCG": 253082,
            "STG": 189470,
        },
        "Robotics & Automation": {
            "1G": 65123,
            "2AG": 38011,
            "2AR": 78510,
            "2BG": 80534,
            "3BG": 47279,
            "GM": 34118,
            "GMK": 71518,
            "GMR": 46043,
            "SCG": 160245,
            "STG": 163792,
        },
    },
    2025: {
        "Civil Engineering": {
            "1G": 94727,
            "2AG": 102193,
            "2AR": 133013,
            "2BG": 152542,
            "3AG": 98196,
            "3BG": 95811,
            "GM": 90731,
            "GMR": 115839,
            "SCG": 133452,
            "SCR": 170208,
            "STG": 170264,
        },
        "CSE (AI & ML)": {
            "1G": 19574,
            "2AG": 19678,
            "2AR": 20698,
            "2BG": 26749,
            "3AG": 15822,
            "3BG": 16039,
            "GM": 15171,
            "GMK": 24893.5,
            "GMR": 17370,
            "SCG": 65620,
            "SCR": 78049,
            "STG": 57847,
        },
        "Computer Science & Engineering": {
            "1G": 18422,
            "2AG": 17153,
            "2AR": 18833,
            "2BG": 26865,
            "3AG": 14617,
            "3BG": 14260,
            "GM": 14048,
            "GMK": 21197,
            "GMR": 16172,
            "SCG": 62041,
            "SCK": 66853,
            "SCR": 71217,
            "STG": 62496,
        },
        "Electronics & Communication Engineering": {
            "1G": 29000,
            "2AG": 24654,
            "2AR": 29003,
            "2BG": 42920.875,
            "3AG": 21444,
            "3BG": 20998,
            "GM": 19874,
            "GMK": 28397,
            "GMR": 24071,
            "SCG": 88168,
            "SCK": 105584,
            "SCR": 125891,
            "STG": 99117,
        },
        "Electronics & Instrumentation Engineering": {
            "1G": 43169,
            "2AG": 41970,
            "2BG": 84939,
            "3AG": 37405,
            "3BG": 40543,
            "GM": 30173,
            "GMK": 76945.5,
            "GMR": 42861,
            "SCG": 129688,
            "STG": 129745,
        },
        "Information Science & Engineering": {
            "1G": 24120,
            "2AG": 21787,
            "2AR": 26231,
            "2BG": 29340,
            "3AG": 17594,
            "3BG": 18359,
            "GM": 17220,
            "GMK": 25349,
            "GMR": 19417,
            "SCG": 79291,
            "SCK": 121318,
            "SCR": 100047,
            "STG": 82768,
        },
        "Mechanical Engineering": {
            "1G": 104343,
            "2AG": 79980,
            "2AR": 125195,
            "2BG": 124604,
            "3AG": 67411,
            "3BG": 89837,
            "GM": 54711,
            "GMR": 106346,
            "SCG": 160481,
            "SCR": 171017,
            "STG": 179023,
        },
        "Robotics & Automation": {
            "1G": 29872,
            "2AG": 27555,
            "GM": 20341,
            "GMR": 20754,
            "SCG": 89975,
            "STG": 65509,
        },
    },
    2026: {
        "Civil Engineering": {
            "1G": 87589,
            "2AG": 107226,
            "2AR": 110810,
            "2BG": 146885,
            "3AG": 83989,
            "3BG": 91580,
            "GM": 82886,
            "GMK": 101008,
            "GMR": 95350,
            "STG": 184609,
        },
        "CSE (AI & ML)": {
            "1G": 17130,
            "2AG": 19090,
            "2AR": 20816,
            "2BG": 22678,
            "3AG": 15096,
            "3BG": 16519.5,
            "GM": 14934,
            "GMK": 17477,
            "GMR": 19452,
            "STG": 31026,
        },
        "Computer Science & Engineering": {
            "1G": 22026,
            "2AG": 19843,
            "2AR": 20287,
            "2BG": 22871,
            "3AG": 15882,
            "3BG": 16584,
            "GM": 15519,
            "GMK": 26404.5,
            "GMR": 20002,
            "STG": 31016,
        },
        "Electronics & Communication Engineering": {
            "1G": 30851,
            "2AG": 24232,
            "2AR": 33238,
            "2BG": 35134,
            "3AG": 19052,
            "3BG": 20697,
            "GM": 17927,
            "GMK": 34347,
            "GMR": 24863,
            "STG": 45806,
        },
        "Electronics & Instrumentation Engineering": {
            "1G": 47750,
            "2AG": 45289,
            "2AR": 58667,
            "2BG": 101218,
            "3AG": 31597,
            "3BG": 35303,
            "GM": 30984,
            "GMK": 57318.5,
            "GMR": 45313,
        },
        "Mechanical Engineering": {
            "2AG": 73130,
            "2BG": 76784,
            "3AG": 49623,
            "3BG": 48763,
            "GM": 47093,
            "GMK": 74411,
            "GMR": 91008,
            "STG": 78605,
        },
        "Robotics & Automation": {
            "1G": 23357,
            "2AG": 28854,
            "2AR": 74193,
            "3BG": 22049,
            "GM": 21743,
            "GMR": 25996,
            "STG": 37526,
        },
    },
}

MAX_CUTOFF_RANK = max(
    rank
    for year_data in CUTOFF_RANKS_BY_YEAR.values()
    for branch_data in year_data.values()
    for rank in branch_data.values()
    if rank is not None
)

CUTOFF_ROUNDS = {
    2024: "CET Round 2 (General)",
    2025: None,
    2026: None,
}

CUTOFF_TRIGGER = re.compile(
    r"\b(?:cutt?offs?|cut[\s-]+offs?|closing\s+ranks?)\b",
    re.IGNORECASE,
)
YEAR_PATTERN = re.compile(r"\b20\d{2}\b")
ROUND_PATTERN = re.compile(r"\b(?:round|r)\s*([1-4])\b", re.IGNORECASE)
RANK_VALUE_PATTERN = re.compile(
    r"\brank\s*(?:(?:is|of|no\.?|number)\s*)?[:=]?\s*([\d,]+)\b"
    r"|\b([\d,]+)\s+(?:(?:cet|kcet|comedk)\s+)?rank\b",
    re.IGNORECASE,
)
NON_BE_PROGRAM = re.compile(
    r"\b(?:mba|mca|vlsi|ph\.?\s*d|research)\b", re.IGNORECASE
)
BRANCH_PATTERNS = (
    (
        "CSE (AI & ML)",
        re.compile(
            r"\b(?:aiml|ai\s*(?:and|&)\s*(?:ml|machine\s+learning)|"
            r"artificial\s+intelligence\s+and\s+machine\s+learning)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Computer Science & Engineering",
        re.compile(
            r"\b(?:cse|computer\s+science(?:\s*(?:and|&)\s*engineering)?|"
            r"computers?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Information Science & Engineering",
        re.compile(
            r"\b(?:ise|information\s+science(?:\s*(?:and|&)\s*engineering)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Electronics & Communication Engineering",
        re.compile(
            r"\b(?:ece|electronics\s*(?:(?:and|&)\s*)?communication)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Electronics & Instrumentation Engineering",
        re.compile(
            r"\b(?:eie|electronics\s*(?:(?:and|&)\s*)?instrumentation)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Mechanical Engineering",
        re.compile(r"\b(?:mechanical|mech)\b", re.IGNORECASE),
    ),
    ("Civil Engineering", re.compile(r"\bcivil\b", re.IGNORECASE)),
    (
        "Robotics & Automation",
        re.compile(r"\b(?:robotics|automation)\b", re.IGNORECASE),
    ),
)
RANK_BRANCH_NAMES = {
    "CSE (AI & ML)": "CSE-AIML",
    "Computer Science & Engineering": "CSE",
    "Information Science & Engineering": "ISE",
    "Electronics & Communication Engineering": "ECE",
    "Electronics & Instrumentation Engineering": "E&IE",
    "Mechanical Engineering": "Mechanical",
    "Civil Engineering": "Civil",
    "Robotics & Automation": "R&A",
}


def _format_rank(value):
    if value is None:
        return "—"
    if isinstance(value, float) and not value.is_integer():
        return f"{value:,.3f}".rstrip("0").rstrip(".")
    return f"{int(value):,}"


def _requested_branch(query):
    for branch, pattern in BRANCH_PATTERNS:
        if pattern.search(query):
            return branch
    return None


def requested_cutoff_year(query):
    years = {int(year) for year in YEAR_PATTERN.findall(query)}
    if len(years) == 1:
        return next(iter(years))
    return None


def _format_cutoff_table(branch, year=None):
    if year is None:
        years = sorted(CUTOFF_RANKS_BY_YEAR)
        ranks_by_category = {
            category: [
                CUTOFF_RANKS_BY_YEAR[current_year]
                .get(branch, {})
                .get(category)
                for current_year in years
            ]
            for category in CUTOFF_CATEGORIES
        }
        rank_values = {
            category: median(
                [value for value in values if value is not None]
            )
            if any(value is not None for value in values)
            else None
            for category, values in ranks_by_category.items()
        }
        title = "### Approximate cutoff ranks (median of available 2024–2026 data)"
        note = (
            "The 2024 figures are CET Round 2 (General); the 2025 and 2026 "
            "allotment rounds are unspecified. The supplied 2026 table uses "
            "S1–S4 for SC subcategories rather than SCG/SCK/SCR, so those "
            "three categories use comparable 2024–2025 data only. These "
            "historical ranks are not current cutoffs or admission "
            "guarantees."
        )
    else:
        if year not in CUTOFF_RANKS_BY_YEAR:
            raise ValueError(f"No cutoff ranks are available for {year}.")
        rank_values = {
            category: CUTOFF_RANKS_BY_YEAR[year].get(branch, {}).get(category)
            for category in CUTOFF_CATEGORIES
        }
        title = f"### Approximate cutoff ranks — {year}"
        round_label = CUTOFF_ROUNDS[year] or "Allotment round not specified"
        note = (
            f"Round: {round_label}. These historical ranks are not current "
            "cutoffs or admission guarantees."
        )
        if year == 2026:
            note += (
                " The supplied table uses S1–S4 for SC subcategories rather "
                "than SCG/SCK/SCR."
            )

    lines = [
        title,
        "",
        "| Caste | Cutoff ranks (approx) |",
        "|---|---:|",
    ]
    lines.extend(
        f"| {category} | {_format_rank(rank_values[category])} |"
        for category in CUTOFF_CATEGORIES
    )
    lines.extend(
        [
            "",
            f"`—` means no rank was listed. {note}",
        ]
    )
    return "\n".join(lines)


def cutoff_table_for_branch(branch_label, year=None):
    branch = CUTOFF_BRANCH_LABELS.get(branch_label)
    if branch is None:
        raise ValueError(f"Unknown cutoff branch option: {branch_label}")
    return _format_cutoff_table(branch, year)


def rank_range_options():
    ranges = [(1, 1_000), (1_001, 5_000)]
    start = 5_001
    while start <= MAX_CUTOFF_RANK:
        width = 5_000 if start <= 25_001 else 25_000
        end = min(start + width - 1, MAX_CUTOFF_RANK)
        ranges.append((start, end))
        start = end + 1

    return [
        (f"{_format_rank(start)} – {_format_rank(end)}", start, end)
        for start, end in ranges
    ] + [
        (f"Above Cutoff (> {_format_rank(MAX_CUTOFF_RANK)})", MAX_CUTOFF_RANK + 1, None)
    ]


def answer_rank_range(rank_min, rank_max):
    combined_cutoffs = []
    for branch in CUTOFF_BRANCH_LABELS.values():
        ranks = [
            rank
            for year_data in CUTOFF_RANKS_BY_YEAR.values()
            for rank in year_data.get(branch, {}).values()
            if rank is not None
        ]
        if ranks:
            combined_cutoffs.append((branch, median(ranks)))

    if rank_max is None or rank_min > MAX_CUTOFF_RANK:
        return (
            "The selected rank is above the highest cutoff listed in the "
            "available data, so regular merit cutoffs may not match. Consider "
            "applying through the **Management Quota**. 2026–27 Management "
            "Quota fees are **CSE/ECE/AIML: ₹3,49,360/-**, "
            "**EIE/R&A: ₹2,01,710/-**, and **Mechanical/Civil: ₹1,51,710/-**. "
            "Confirm current branch availability with JSSATEB."
        )

    combined_cutoffs.sort(key=lambda item: item[1])
    likely = [
        (RANK_BRANCH_NAMES[branch], cutoff)
        for branch, cutoff in combined_cutoffs
        if cutoff >= rank_max
    ]
    within_range = [
        (RANK_BRANCH_NAMES[branch], cutoff)
        for branch, cutoff in combined_cutoffs
        if rank_min <= cutoff < rank_max
    ]

    if not likely and not within_range:
        return (
            "No branch's combined historical median cutoff reaches this rank "
            "range. Category-specific cutoffs can differ; check the cutoff "
            "for your category and admission year."
        )

    lines = [
        "Based on historical cutoff data, using the combined median of the "
        "supplied 2024–2026 cutoff rows across listed categories:"
    ]
    if likely:
        recommendations = likely[:3]
        formatted_recommendations = ", ".join(
            f"{branch} (~{_format_rank(round(cutoff))})"
            for branch, cutoff in recommendations
        )
        lines.append(
            f"* **Strongest historical matches for the full range:** "
            f"{formatted_recommendations}"
        )
        if len(likely) > len(recommendations):
            lines.append(
                "* Other branches have less competitive combined cutoffs "
                "and may also be within reach."
            )
    if within_range:
        formatted_range_matches = ", ".join(
            f"{branch} (~{_format_rank(round(cutoff))})"
            for branch, cutoff in within_range
        )
        lines.append(
            f"* **Cutoff median falls inside your selected range:** "
            f"{formatted_range_matches}"
        )
    lines.append(
        "\nThese combined medians summarize the supplied category/year data; "
        "actual cutoffs vary by category and year and are not an admission "
        "guarantee."
    )
    return "\n".join(lines)


def answer_rank_query(query, allow_bare_rank=False):
    match = RANK_VALUE_PATTERN.search(query)
    if match:
        rank_text = match.group(1) or match.group(2)
    elif allow_bare_rank and re.fullmatch(r"\s*[\d,]+\s*", query):
        rank_text = query.strip()
    else:
        return None

    rank = int(rank_text.replace(",", ""))
    if rank <= 0:
        return "Please enter a positive rank number."

    branch = _requested_branch(query)
    if branch is None:
        return answer_rank_range(rank, rank)

    branch_name = RANK_BRANCH_NAMES[branch]
    if rank > MAX_CUTOFF_RANK:
        return f"For **{branch_name}**, {answer_rank_range(rank, rank)}"

    branch_ranks = [
        cutoff
        for year_data in CUTOFF_RANKS_BY_YEAR.values()
        for cutoff in year_data.get(branch, {}).values()
        if cutoff is not None
    ]
    combined_median = median(branch_ranks)
    lowest_cutoff = min(branch_ranks)
    highest_cutoff = max(branch_ranks)
    if rank <= lowest_cutoff:
        assessment = (
            "better than every listed historical closing rank for this branch"
        )
    elif rank <= combined_median:
        assessment = (
            "at or better than the combined historical median cutoff for "
            "this branch"
        )
    elif rank <= highest_cutoff:
        assessment = (
            "beyond the combined median, but some listed category/year "
            "cutoffs extend far enough to include it"
        )
    else:
        return (
            f"For **{branch_name}**, rank **{_format_rank(rank)}** is beyond "
            f"the highest supplied historical cutoff "
            f"({_format_rank(highest_cutoff)}). The available data does not "
            "show a match for this branch at that rank."
        )

    return (
        f"For **{branch_name}**, rank **{_format_rank(rank)}** is {assessment}. "
        f"The supplied 2024–2026 cutoff rows range from "
        f"{_format_rank(lowest_cutoff)} to {_format_rank(highest_cutoff)}; "
        f"their combined median is about {_format_rank(round(combined_median))}. "
        "This is a historical estimate, not an allotment guarantee; the "
        "applicable category, counselling year, and round matter."
    )


def answer_cutoff_query(query):
    if not CUTOFF_TRIGGER.search(query) or NON_BE_PROGRAM.search(query):
        return None

    years_in_query = {int(year) for year in YEAR_PATTERN.findall(query)}
    unsupported_years = years_in_query - CUTOFF_RANKS_BY_YEAR.keys()
    if unsupported_years:
        requested = ", ".join(str(year) for year in sorted(unsupported_years))
        return (
            f"I don’t have JSSATEB B.E. cutoff ranks for {requested}. "
            "The available historical trend covers 2024–2026."
        )

    round_match = ROUND_PATTERN.search(query)
    requested_round = int(round_match.group(1)) if round_match else None
    year = requested_cutoff_year(query)
    if requested_round:
        if year is None:
            return (
                "Please specify a year for a round-specific cutoff. The "
                "2024 figures are CET Round 2 (General); the rounds for "
                "2025 and 2026 are not specified."
            )
        if CUTOFF_ROUNDS[year] is None:
            return (
                f"I can’t confirm a Round {requested_round} cutoff for {year}; "
                "the available year’s allotment round is not specified."
            )
        if requested_round != 2:
            return (
                "The available 2024 cutoff data is for CET Round 2 (General), "
                f"not Round {requested_round}."
            )

    branch = _requested_branch(query)
    if branch is None:
        return CUTOFF_BRANCH_SELECTION_PROMPT
    return _format_cutoff_table(branch, year)
