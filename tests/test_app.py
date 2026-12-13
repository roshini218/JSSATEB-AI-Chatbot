import json
import os
import re
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

import app
from chatbot import CollegeChatbot, clean_text as chatbot_clean_text


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self, size=-1):
        return self.payload if size < 0 else self.payload[:size]


class FakeBinaryResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self, size=-1):
        return self.payload if size < 0 else self.payload[:size]


class AppAnswerTests(unittest.TestCase):
    def test_worded_arithmetic_is_evaluated(self):
        for question, result in (
            ("What is 23 times 44?", "1012"),
            ("What is 10 minus 5?", "5"),
            ("What is 12 divided by 3?", "4"),
        ):
            with self.subTest(question=question):
                self.assertIn(f"**{result}**", app.get_response(question))

    def test_division_by_zero_returns_a_math_error(self):
        self.assertIn("division by zero", app.get_response("4 / 0").lower())

    def test_example_question_button_uses_the_chat_flow(self):
        app_test = AppTest.from_file(
            os.path.join(os.path.dirname(__file__), "..", "app.py"),
            default_timeout=10,
        ).run()
        self.assertFalse(app_test.exception)

        app_test.button(key="example-question-General & Fun-2").click().run()

        self.assertFalse(app_test.exception)
        self.assertEqual(
            app_test.session_state["messages"][0],
            {"role": "user", "content": "4 * 8"},
        )
        self.assertIn("**32**", app_test.session_state["messages"][1]["content"])

    def test_typed_chat_input_is_not_overridden_by_quick_prompt(self):
        app_test = AppTest.from_file(
            os.path.join(os.path.dirname(__file__), "..", "app.py"),
            default_timeout=10,
        ).run()
        self.assertFalse(app_test.exception)

        app_test.button(key="quick-prompt-0").click().run()
        app_test.chat_input[0].set_value("Capital of India").run()

        self.assertFalse(app_test.exception)
        self.assertEqual(
            app_test.session_state["messages"][-2],
            {"role": "user", "content": "Capital of India"},
        )

    def test_contact_paraphrases_return_admission_contacts(self):
        for question in (
            "admission quiry people name",
            "whom should i call",
            "which people should i contact",
        ):
            with self.subTest(question=question):
                answer = app.get_response(question)
                self.assertIn("JSSATEB admission contacts", answer)
                self.assertIn("Veeresh C S", answer)
                self.assertIn("https://jssateb.ac.in/pview/help_desk", answer)

    def test_common_spelling_error_still_answers(self):
        answer = app.get_response("What is the captial of India?")
        self.assertIn("New Delhi", answer)

    def test_typo_normalization_handles_adjacent_and_transposed_errors(self):
        expected = app.clean_text("capital of india")
        for typo in ("csptial of india", "captial of india"):
            with self.subTest(typo=typo):
                self.assertEqual(expected, app.clean_text(typo))
                self.assertEqual(expected, chatbot_clean_text(typo))

        admission = app.clean_text("admission details")
        self.assertEqual(admission, app.clean_text("admision details"))
        self.assertEqual(admission, chatbot_clean_text("admision details"))

    def test_us_capital_typo_returns_the_fact_without_links(self):
        answer = app.get_response("captial of us")
        self.assertIn("Washington, D.C.", answer)
        self.assertNotIn("https://", answer)

    def test_ambiguous_admission_typo_asks_for_program_instead_of_guessing(self):
        answer = app.get_response("admision details")
        self.assertIn("Which program", answer)
        self.assertNotIn("Undergraduate B.E. programs", answer)
        self.assertNotIn("can’t confirm", answer)

    def test_random_gibberish_uses_fallback_instead_of_an_unrelated_intent(self):
        with patch.object(app, "search_openhermes", return_value=None), patch.object(
            app, "search_dailydialog", return_value=None
        ), patch.object(app, "fetch_general_knowledge", return_value=None):
            answer = app.get_response("qzxvly asdfgh")

        self.assertIn("not completely sure", answer)
        self.assertNotIn("Undergraduate B.E. programs", answer)

    def test_rank_eligibility_prompts_for_rank_and_renders_clickable_options(self):
        for query in (
            "which branch can I get?",
            "am I eligible?",
            "am I eligible for CSE?",
            "can i get cse with my cet rank",
            "branch eligibility by rank",
            "what branch will I get for my rank?",
        ):
            with self.subTest(query=query):
                self.assertEqual(
                    "What is your rank?",
                    app.get_response(query),
                )

        app_test = AppTest.from_file(
            os.path.join(os.path.dirname(__file__), "..", "app.py"),
            default_timeout=10,
        ).run()
        app_test.chat_input[0].set_value("which branch can I get?").run()
        self.assertEqual(
            "What is your rank?",
            app_test.session_state["messages"][1]["content"],
        )
        self.assertTrue(app_test.session_state["messages"][1]["rank_range_selector"])
        app_test.button(key="rank-range-1-0").click().run()
        self.assertIn(
            "historical cutoff data",
            app_test.session_state["messages"][1]["rank_range_result"],
        )

    def test_specific_cet_rank_is_checked_against_the_requested_branch(self):
        answer = app.get_response("can i get cse with my cet rank 678")
        self.assertIn("For **CSE**, rank **678**", answer)
        self.assertIn("better than every listed historical closing rank", answer)
        self.assertIn("not an allotment guarantee", answer)
        self.assertNotIn("ISE", answer)

        follow_up = app.get_response(
            "678",
            history=[
                {"role": "user", "content": "can i get cse with my cet rank"},
                {"role": "assistant", "content": "What is your rank?"},
            ],
        )
        self.assertIn("For **CSE**, rank **678**", follow_up)

    def test_rank_range_extends_through_cutoff_data_and_management_fallback(self):
        options = app.rank_range_options()
        self.assertEqual("1 – 1,000", options[0][0])
        self.assertIn("253,082", options[-1][0])
        answer = app.answer_rank_range(253_083, None)
        self.assertIn("regular merit cutoffs may not match", answer)
        self.assertIn("Management Quota", answer)
        self.assertIn("CSE/ECE/AIML: ₹3,49,360/-", answer)
        self.assertIn("EIE/R&A: ₹2,01,710/-", answer)
        self.assertIn("Mechanical/Civil: ₹1,51,710/-", answer)

    def test_rank_recommendations_use_combined_cutoffs_and_change_by_range(self):
        top_rank_answer = app.answer_rank_range(1, 1_000)
        self.assertIn("CSE (~21,612)", top_rank_answer)
        self.assertIn("CSE-AIML (~22,674)", top_rank_answer)
        self.assertIn("ISE (~28,722)", top_rank_answer)
        self.assertNotIn("Civil (~140,168)", top_rank_answer)

        higher_rank_answer = app.answer_rank_range(50_001, 60_000)
        self.assertIn("Mechanical (~109,604)", higher_rank_answer)
        self.assertIn("Civil (~140,168)", higher_rank_answer)
        self.assertIn("E&IE (~57,993)", higher_rank_answer)
        self.assertNotIn("CSE (~21,612)", higher_rank_answer)

    def test_jssateb_principal_question_variants_return_name_without_provenance(self):
        for question in (
            "what is jss principal current name?",
            "Who is the current principal of JSSATEB?",
            "Name of the JSSATEB principal",
        ):
            with self.subTest(question=question):
                answer = app.get_response(question)
                self.assertIn("Dr. P. Mallu", answer)
                self.assertNotIn("official page", answer.lower())

    def test_be_eligibility_general_answer_uses_clear_criteria(self):
        answer = app.get_response("What are the first-year B.E. eligibility criteria?")
        self.assertIn("Physics and Mathematics", answer)
        self.assertIn("Chemistry", answer)
        self.assertIn("45%", answer)
        self.assertIn("40%", answer)
        self.assertNotIn("official source", answer.lower())
        self.assertNotIn("page says", answer.lower())

    def test_first_order_eligibility_rule_checks_all_listed_facts(self):
        eligible = app.get_response(
            "I passed PUC with Physics, Mathematics and Chemistry, got 50% aggregate. "
            "Can I take admission to B.E.?"
        )
        self.assertIn("you **meet**", eligible)
        self.assertIn("45% general minimum", eligible)
        self.assertNotIn("45% minimum (the page lists", eligible)
        self.assertIn("not a guarantee of admission", eligible)
        self.assertIn("45% of undergraduate seats through KEA/CET", eligible)
        self.assertIn("25% through Management", eligible)
        self.assertIn("KCET rank", eligible)
        self.assertIn("Computer Science & Engineering", eligible)
        self.assertNotIn("official source", eligible.lower())

        missing_subject = app.get_response(
            "I passed PUC with Physics and Chemistry and got 50%. "
            "Am I eligible for B.E.?"
        )
        self.assertIn("requires both **Physics and Mathematics**", missing_subject)

        missing_mark = app.get_response(
            "I passed PUC with Physics, Mathematics and Chemistry. "
            "Am I eligible for B.E.?"
        )
        self.assertIn("combined percentage", missing_mark)

    def test_reserved_category_threshold_and_unknown_category_are_not_assumed(self):
        reserved = app.get_response(
            "I passed PUC with Physics, Mathematics and Biology, belong to a "
            "reserved category, and scored 42%. Am I eligible for B.E.?"
        )
        self.assertIn("you **meet**", reserved)
        self.assertIn("40% reserved-category minimum", reserved)

        unclear = app.get_response(
            "I passed PUC with Physics, Mathematics and Biology and scored 42%. "
            "Am I eligible for B.E.?"
        )
        self.assertIn("only if the reserved-category threshold applies", unclear)
        self.assertIn("otherwise, you are below the minimum", unclear)
        self.assertIn("KCET rank", unclear)
        self.assertIn("45% of undergraduate seats through KEA/CET", unclear)

    def test_be_branch_query_explains_route_split_without_claiming_allotment(self):
        answer = app.get_response(
            "I passed PUC with Physics, Mathematics and Chemistry and scored 42%. "
            "Which B.E. branches can I get through CET?"
        )
        self.assertIn("Civil", answer)
        self.assertIn("Robotics & Automation", answer)
        self.assertIn("45% of undergraduate seats through KEA/CET", answer)
        self.assertIn("overall seat shares, not branch-specific availability", answer)
        self.assertIn("Current branch-wise CET cutoffs and vacant seats are not confirmed", answer)
        self.assertNotIn("you can get", answer)

        pass_status_missing = app.get_response(
            "I got 42% in PUC with Physics, Mathematics and Chemistry. "
            "Which branches could I get through CET?"
        )
        self.assertIn("You gave your PUC subjects and percentage", pass_status_missing)
        self.assertIn("please confirm whether you passed", pass_status_missing)
        self.assertIn("only if the reserved-category rule applies", pass_status_missing)
        self.assertIn("KCET rank", pass_status_missing)
        self.assertNotIn("tell me your subjects", pass_status_missing)

    def test_be_cutoff_query_prompts_for_a_branch(self):
        answer = app.get_response("What is the JSSATEB B.E. cutoff?")

        self.assertEqual(
            answer,
            "Which B.E. branch do you want cutoff ranks for? "
            "Choose one option below.",
        )

    def test_cutoff_table_shows_only_caste_and_approximate_median_rank(self):
        answer = app.get_response(
            "What are the cutoff ranks for Information Science and Engineering?"
        )

        self.assertIn(
            "### Approximate cutoff ranks (median of available 2024–2026 data)",
            answer,
        )
        self.assertIn("| Caste | Cutoff ranks (approx) |", answer)
        self.assertIn("| 1G | 26,112 |", answer)
        self.assertIn("| 2AG | 25,853.5 |", answer)
        self.assertIn("| 2AR | 28,407 |", answer)
        self.assertIn("| 2BG | 37,193 |", answer)
        self.assertIn("| 3AG | 20,797.5 |", answer)
        self.assertIn("| 3BG | 21,208.5 |", answer)
        self.assertIn("| GM | 19,887.5 |", answer)
        self.assertIn("| GMK | 29,358 |", answer)
        self.assertIn("| GMR | 23,244.5 |", answer)
        self.assertIn("| SCG | 85,427 |", answer)
        self.assertIn("| SCK | 144,921 |", answer)
        self.assertIn("| SCR | 96,458.5 |", answer)
        self.assertIn("| STG | 89,325 |", answer)
        self.assertNotIn("Information Science", answer)
        self.assertNotIn("| Branch |", answer)
        self.assertIn("SCG/SCK/SCR", answer)

    def test_all_branch_options_generate_two_column_cutoff_tables(self):
        expected_categories = (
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
        for branch_label, branch_name in app.CUTOFF_BRANCH_LABELS.items():
            with self.subTest(branch=branch_label):
                answer = app.cutoff_table_for_branch(branch_label)
                rows = [
                    line
                    for line in answer.splitlines()
                    if line.startswith("|") and not line.startswith("|---")
                ]
                self.assertEqual(len(rows), len(expected_categories) + 1)
                self.assertEqual(
                    [row.split("|")[1].strip() for row in rows[1:]],
                    list(expected_categories),
                )
                self.assertNotIn(branch_name, answer)

    def test_cutoff_query_supports_year_branch_and_spelling_variants(self):
        answer = app.get_response("What was the 2024 cuttoff for ECE?")

        self.assertIn("### Approximate cutoff ranks — 2024", answer)
        self.assertIn("Round: CET Round 2 (General)", answer)
        self.assertIn("| 3AG | 31,365 |", answer)
        self.assertIn("| 3BG | 30,359 |", answer)
        self.assertNotIn("Electronics & Communication Engineering", answer)

        unsupported_round = app.get_response("What is the 2026 R2 CSE cutoff?")
        self.assertIn("can’t confirm a Round 2 cutoff for 2026", unsupported_round)

        mba_cutoff = app.get_response("What is the MBA cutoff?")
        self.assertNotIn("Approximate cutoff ranks", mba_cutoff)

    def test_branch_and_management_route_question_works_without_marks(self):
        answer = app.get_response(
            "Which JSSATEB engineering streams have CET seats and which need "
            "Management quota?"
        )
        self.assertIn("45% of undergraduate seats through KEA/CET", answer)
        self.assertIn("30% through COMEDK", answer)
        self.assertIn("25% through Management", answer)
        self.assertIn("overall seat shares, not branch-specific availability", answer)
        self.assertIn("Management-quota applicants must have appeared", answer)

        follow_up = app.get_response("Which streams need Management quota?")
        self.assertIn("25% through Management", follow_up)
        self.assertIn("overall seat shares, not branch-specific availability", follow_up)
        self.assertNotIn("First-year B.E. academic eligibility", follow_up)

    def test_lateral_entry_eligibility_explains_its_separate_rule(self):
        answer = app.get_response("What is B.E. lateral entry eligibility?")
        self.assertIn("AICTE-approved institution", answer)
        self.assertIn("50%", answer)
        self.assertIn("45%", answer)
        self.assertIn("appropriate Engineering/Technology branch", answer)

    def test_admission_planner_uses_breadth_first_steps_and_currentness_caveat(self):
        general_plan = app.get_response("How should I plan my JSSATEB admission?")
        self.assertIn("Choose the program", general_plan)
        self.assertIn("Identify the admission route", general_plan)
        self.assertIn("not a required application sequence", general_plan)
        self.assertIn("Admission Help Desk", general_plan)
        self.assertNotIn("https://", general_plan)

        route_plan = app.get_response(
            "How do I plan B.E. admission through CET?"
        )
        self.assertIn("current requirements for **B.E.**", route_plan)
        self.assertIn("for **CET/KEA**", route_plan)
        self.assertIn("2024–25", route_plan)
        self.assertIn("Admission Help Desk", route_plan)
        self.assertNotIn("https://", route_plan)

    def test_trained_model_has_eligibility_and_planning_intents(self):
        cases = (
            ("What are the eligibility requirements for B.E.?", "be_eligibility"),
            ("What is the JSSATEB B.E. cutoff?", "be_cutoff"),
            ("How should I plan JSSATEB admission?", "admission_information_plan"),
            ("Give me a joke", "jokes"),
            ("Is JSS college good?", "college_highlights_review"),
            ("What is the SNQ quota for JSSATEB B.E.?", "ug_admissions"),
            (
                "How many seats are there in each undergraduate branch?",
                "ug_admissions",
            ),
        )
        for question, expected_tag in cases:
            with self.subTest(question=question):
                cleaned = app.clean_text(question)
                prediction = app.model.predict(
                    app.vectorizer.transform([cleaned])
                )[0]
                self.assertEqual(prediction, expected_tag)

    def test_trained_responses_do_not_expose_internal_provenance(self):
        provenance = re.compile(
            r"\b(?:official page|official source|"
            r"supplied (?:page|PDF|source)|the page (?:says|states|lists)|"
            r"sources?:)",
            re.IGNORECASE,
        )
        for intent in app.data["intents"]:
            for response in intent["responses"]:
                with self.subTest(tag=intent["tag"]):
                    self.assertIsNone(provenance.search(response))

    def test_only_admission_helpdesk_intent_contains_a_portal_url(self):
        for intent in app.data["intents"]:
            with self.subTest(tag=intent["tag"]):
                serialized = json.dumps(intent)
                if intent["tag"] == "admission_helpdesk":
                    self.assertIn("https://jssateb.ac.in/pview/help_desk", serialized)
                else:
                    self.assertNotIn("https://", serialized)

    def test_multiple_typos_in_admission_query_are_normalized(self):
        answer = app.get_response("computer scince admision")
        self.assertIn("Computer Science & Engineering", answer)
        self.assertNotIn("official page", answer.lower())

    def test_mba_response_includes_program_details_and_fee_caveat(self):
        answer = app.get_response("Tell me about MBA and its fee structure")
        self.assertIn("Master of Business Administration", answer)
        self.assertIn("2-year postgraduate management program", answer)
        self.assertIn("intake of **60**", answer)
        self.assertIn("don’t have a confirmed current MBA fee amount", answer)
        self.assertNotIn("Master of Computer Applications", answer)
        self.assertNotIn("official page", answer.lower())

    def test_mca_response_includes_duration_intake_and_fee_caveat(self):
        answer = app.get_response("What is MCA and how much are the fees?")
        self.assertIn("Master of Computer Applications", answer)
        self.assertIn("2 years (4 semesters)", answer)
        self.assertIn("intake of **60**", answer)
        self.assertIn("don’t have a confirmed current MCA fee amount", answer)
        self.assertNotIn("official page", answer.lower())

    def test_vlsi_and_data_science_answers_respect_source_limits(self):
        vlsi = app.get_response("M.Tech VLSI course and fees")
        self.assertIn("VLSI Design & Embedded System", vlsi)
        self.assertIn("intake of **12**", vlsi)
        self.assertIn("confirmed current fee amount", vlsi)
        self.assertNotIn("official page", vlsi.lower())

        data_science = app.get_response("Does JSSATEB offer postgraduate Data Science?")
        self.assertIn("can’t confirm", data_science)
        self.assertNotIn("official page", data_science.lower())

    def test_mba_and_mca_combined_question_returns_both_programs(self):
        answer = app.get_response("Tell me about MBA and MCA admission")
        self.assertIn("Master of Business Administration", answer)
        self.assertIn("Master of Computer Applications", answer)

    def test_undergraduate_course_answers_keep_fee_year_without_provenance(self):
        answer = app.get_response("CSE fees and admission")
        self.assertIn("**Fees (2026–27):**", answer)
        self.assertIn("₹3,49,360", answer)
        self.assertNotIn("official source", answer.lower())

    def test_joke_requests_return_jokes_instead_of_engineering_intents(self):
        answer = app.get_response("give me a joke")
        jokes_intent = next(
            intent for intent in app.data["intents"] if intent["tag"] == "jokes"
        )
        self.assertIn(answer, jokes_intent["responses"])
        self.assertNotIn("Mechanical", answer)
        self.assertNotIn("Civil Engineering", answer)

        chatbot = CollegeChatbot()
        chatbot_answer = chatbot.get_response("give me a joke")
        self.assertIn(chatbot_answer, jokes_intent["responses"])
        self.assertNotIn("Mechanical", chatbot_answer)
        self.assertNotIn("Civil Engineering", chatbot_answer)

    def test_comedk_branch_fee_queries_always_use_the_2026_27_fee_intent(self):
        for question in (
            "comedk fees for CSE ECE ml",
            "COMED-K fee for CSE, ECE and AIML",
        ):
            with self.subTest(question=question):
                answer = app.get_response(question)
                self.assertIn("2026–27 (COMED-K Quota)", answer)
                self.assertIn("₹3,49,360/-", answer)
                self.assertIn("₹27,360/-", answer)
                self.assertNotIn("MBA teaching", answer)
                self.assertNotIn("learning innovations", answer)
                self.assertIsNone(
                    app.search_source_knowledge(app.clean_text(question))
                )

        documents = app.get_response("COMED-K CSE admission documents")
        self.assertIn("COMED-K-allotted admission checklist", documents)

        chatbot = CollegeChatbot()
        chatbot_answer = chatbot.get_response("COMED-K fee for CSE, ECE and AIML")
        self.assertIn("2026–27 (COMED-K Quota)", chatbot_answer)
        self.assertIn("₹27,360/-", chatbot_answer)

    def test_jssateb_review_queries_return_institutional_highlights(self):
        for question in (
            "is JSS college good?",
            "how is JSSATEB?",
            "review of JSS Academy of Technical Education",
            "why join JSSATEB?",
        ):
            with self.subTest(question=question):
                answer = app.get_response(question)
                self.assertIn("NAAC with A+ Grade", answer)
                self.assertIn("NBA", answer)
                self.assertIn("VTU, Belagavi", answer)
                self.assertIn("Training & Placement", answer)
                self.assertIn("skill labs", answer)
                self.assertNotIn("I can’t confirm that JSSATEB detail", answer)

    def test_branch_fee_details_use_aligned_quota_bullets(self):
        cse = app.get_response("CSE fees and admission")
        self.assertIn("* **CET — CSE / CSE (AIML):**", cse)
        self.assertIn("* **COMED-K — CSE / ECE / CSE (AIML):**", cse)
        self.assertIn("* **Management — CSE / ECE / CSE (AIML):**", cse)

        mechanical = app.get_response("Mechanical engineering fees")
        self.assertIn("* **CET — Mechanical / Civil / Robotics & Automation:**", mechanical)
        self.assertIn("* **Management — Mechanical / Civil:**", mechanical)

    def test_undergraduate_facts_are_answered_without_source_language(self):
        snq = app.get_response("What is the SNQ quota for JSSATEB B.E. admission?")
        self.assertIn("5% of seats are allotted by KEA under SNQ", snq)
        self.assertIn("Current eligibility", snq)
        self.assertIn("aren’t specified", snq)
        self.assertIn("I can’t infer that you qualify", snq)

        pmsss = app.get_response(
            "Does JSSATEB have AICTE-PMSSS seats for Jammu and Kashmir students?"
        )
        self.assertIn("Some students", pmsss)
        self.assertIn("seat count", pmsss)
        self.assertIn("unconfirmed", pmsss)
        self.assertNotIn("page", pmsss.lower())

        lateral = app.get_response("How many B.E. lateral entry seats are there?")
        self.assertIn("10% of seats", lateral)
        self.assertIn("in addition to the sanctioned intake", lateral)
        self.assertIn("Branch-wise lateral-entry seat counts", lateral)

        intake = app.get_response("What is the total JSSATEB undergraduate intake?")
        self.assertIn("CSE (Artificial Intelligence and Machine Learning):** 120", intake)
        self.assertIn("Total of the eight listed intakes:** **930**", intake)
        self.assertIn("sum of the eight branch figures", intake)

        duration = app.get_response("How long is the B.E. program at JSSATEB?")
        self.assertIn("4 years (8 semesters)", duration)

    def test_undergraduate_admission_hours_form_and_document_version_are_caveated(self):
        hours = app.get_response("What are the B.E. admission office timings?")
        self.assertIn("9:00 AM–4:45 PM Monday–Friday", hours)
        self.assertIn("9:00 AM–1:00 PM on Saturdays", hours)
        self.assertIn("Sunday hours aren’t listed", hours)

        form = app.get_response("Where is the B.E. online information sheet?")
        self.assertIn("destination URL isn’t confirmed", form)
        self.assertNotIn("official page", form.lower())

        documents = app.get_response("Where is the 2025-26 B.E. admission document list?")
        self.assertIn("The checklist is dated **2024–25**", documents)
        self.assertIn("Requirements may have changed", documents)
        self.assertNotIn("webpage", documents.lower())

        snq_fee = app.get_response("What is the SNQ fee for CET B.E. admission?")
        self.assertIn("₹47,360", snq_fee)

    def test_ece_evening_and_research_answers_include_details_without_source_links(self):
        cases = (
            (
                "ECE admission",
                "Electronics & Communication Engineering",
            ),
            (
                "Evening college for working professionals",
                "DCET 2026",
            ),
            (
                "Research programs admission",
                "M.Sc. (Engg) by research",
            ),
        )
        for question, expected_fact in cases:
            with self.subTest(question=question):
                answer = app.get_response(question)
                self.assertIn(expected_fact, answer)
                self.assertIn("fee", answer.lower())
                self.assertNotIn("official page", answer.lower())

    def test_missing_postgraduate_fee_uses_local_course_details_without_key(self):
        answer = app.get_response("MBA fee structure")
        self.assertIn("Master of Business Administration", answer)
        self.assertIn("confirmed current MBA fee amount", answer)
        self.assertNotIn("enter a Gemini API key", answer)

    def test_generic_admission_documents_question_explains_route_differences(self):
        answer = app.get_response("Which documents are required for admission?")
        self.assertIn("2024–25", answer)
        self.assertIn("Aadhaar Card", answer)
        self.assertIn("Management", answer)
        self.assertIn("COMED-K", answer)
        self.assertIn("CET/KEA", answer)
        self.assertIn("DCET", answer)
        self.assertIn("AICTE-PMSSS", answer)
        self.assertIn("Admission Help Desk", answer)
        self.assertNotIn("https://", answer)

    def test_route_specific_admission_document_checklists_do_not_mix_routes(self):
        cases = (
            (
                "management quota admission documents",
                "Rank Card (CET / COMED-K)",
                "Seat Allotment Letter",
            ),
            (
                "documents needed for COMED-K admission",
                "Fee Receipt",
                "Provisional admission order issued by KEA",
            ),
            (
                "CET admission document checklist",
                "Provisional admission order issued by KEA",
                "AICTE-PMSSS Application final copy",
            ),
            (
                "DCET admision documnts",
                "Diploma Marks Cards (all semesters including backlogs)",
                "2nd PU / XII standard Marks Card",
            ),
            (
                "AICTE-PMSSS admission papers",
                "Domicile Certificate",
                "Diploma Marks Cards",
            ),
        )
        for question, expected, unrelated in cases:
            with self.subTest(question=question):
                answer = app.get_response(question)
                self.assertIn(expected, answer)
                self.assertNotIn(unrelated, answer)
                self.assertIn("2024–25", answer)

    def test_follow_up_can_shorten_a_previous_answer_without_losing_key_facts(self):
        question = "Tell me about MBA admission and fees"
        original = app.get_response(question)
        history = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": original},
        ]

        revised = app.get_response("Please make it shorter", history=history)

        self.assertLess(len(revised), len(original))
        self.assertIn("MBA", revised)
        self.assertIn("fee amount", revised.lower())
        self.assertNotIn("official page", revised.lower())

    def test_follow_up_can_reformat_and_remove_emojis(self):
        question = "Which documents are required for admission?"
        original = app.get_response(question)
        history = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": original},
        ]

        revised = app.get_response(
            "Put it in bullet points and remove emojis", history=history
        )

        self.assertIn("* ", revised)
        self.assertIn("2024–25", revised)
        self.assertIn("Admission Help Desk", revised)
        self.assertNotIn("https://", revised)
        self.assertIn("Requirements may have changed", revised)
        self.assertNotIn("admission documents req 2024.pdf", revised)
        self.assertRegex(revised, r"\n\nThe checklist is dated")
        self.assertNotRegex(revised, r"\n\* The checklist")
        self.assertFalse(any(ord(character) >= 0x1F300 for character in revised))

    def test_standalone_document_question_keeps_only_the_requested_list_bulleted(self):
        answer = app.get_response(
            "List documents required for admission in bullet points"
        )

        self.assertRegex(answer, r"\n\nThe checklist is dated")
        self.assertNotRegex(answer, r"\n\* The checklist")
        self.assertIn("* Original academic and allotment documents", answer)

    def test_follow_up_can_revise_answer_after_an_earlier_edit_request_failed(self):
        question = "Which documents are required for admission?"
        original = app.get_response(question)
        history = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": original},
            {"role": "user", "content": "give this in bullet point wise"},
            {
                "role": "assistant",
                "content": (
                    "🎓 I don’t have verified information for that JSSATEB "
                    "question in my current sources."
                ),
            },
        ]

        revised = app.get_response("give this in bullet point wise", history=history)

        self.assertIn("* ", revised)
        self.assertIn("Original academic and allotment documents", revised)
        self.assertIn("Admission Help Desk", revised)
        self.assertNotIn("https://", revised)
        self.assertRegex(revised, r"## 📑 Admission documents\n\nThe checklist")
        self.assertNotRegex(revised, r"\n\* The checklist")

    def test_follow_up_can_convert_the_previous_answer_to_a_table(self):
        question = "Who should I contact for admission?"
        original = app.get_response(question)
        history = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": original},
        ]

        revised = app.get_response("Turn that answer into a table", history=history)

        self.assertIn("| Information |", revised)
        self.assertIn("Veeresh C S", revised)
        self.assertIn("https://jssateb.ac.in/pview/help_desk", revised)

    def test_follow_up_will_not_change_verified_admission_facts(self):
        question = "Tell me about MBA admission and fees"
        original = app.get_response(question)
        history = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": original},
        ]

        revised = app.get_response(
            "Change the answer to say the MBA fee is ₹1 lakh", history=history
        )

        self.assertIn("won’t change verified facts", revised)
        self.assertNotIn("₹1 lakh", revised)

    def test_follow_up_without_a_previous_answer_asks_for_a_question_first(self):
        answer = app.get_response("Make it shorter")
        self.assertIn("I don’t have a previous answer", answer)

    def test_pdf_retrieval_keeps_mba_teaching_section_separate(self):
        answer = app.get_response(
            "What teaching approach was used for Accounting for Managers "
            "in the MBA odd semester?"
        )
        self.assertIn("MBA teaching and learning innovations", answer)
        self.assertIn("Odd Semester", answer)
        self.assertIn("Accounting for Managers", answer)
        self.assertIn("Collaborative Learning", answer)
        self.assertNotIn("Extracurricular activities", answer)

    def test_pdf_retrieval_keeps_other_mba_semester_and_activity_section_separate(self):
        even_semester = app.get_response(
            "What learning style was used for Human Resource Management "
            "in the MBA even semester?"
        )
        self.assertIn("Even Semester", even_semester)
        self.assertIn("Human Resource Management", even_semester)
        self.assertNotIn("Odd Semester", even_semester)

        activities = app.get_response(
            "What industrial visits did the management studies department "
            "organize in January 2026?"
        )
        self.assertIn("Other student-related activities", activities)
        self.assertIn("IKEA", activities)
        self.assertNotIn("MBA teaching and learning innovations", activities)

    def test_pdf_retrieval_answers_event_questions_with_the_matching_year(self):
        answer = app.get_response(
            "Who was the resource person for the HR Analytics workshop in March 2023?"
        )
        self.assertIn("2022-23", answer)
        self.assertIn("Dr. Rekha Aranha", answer)
        self.assertNotIn("EVENTS-AND-SEMINARS- WORKSHOPS.pdf", answer)
        self.assertNotIn("Source:", answer)
        self.assertNotIn("website:", answer.lower())
        self.assertNotIn("JSS MAHAVIDYAPEETHA", answer)

    def test_pdf_attachment_requires_an_explicit_request_and_uses_chat_context(self):
        question = "Which documents are required for admission?"
        original = app.get_response(question)
        history = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": original},
            {"role": "user", "content": "put the document list in bullet points"},
            {"role": "assistant", "content": original},
        ]

        attachment = app.resolve_pdf_attachment("give me the pdf", history)
        reply = app.get_response("give me the pdf", history=history)

        self.assertEqual(
            app.PDF_DOWNLOADS["admission_documents"]["filename"],
            attachment["filename"],
        )
        self.assertIn("Here is the JSSATEB admission documents checklist PDF", reply)
        self.assertIn("2024–25", reply)
        self.assertIsNone(app.resolve_pdf_attachment("What PDF is available?", history))
        self.assertIsNone(app.resolve_pdf_attachment("send MBA documents PDF"))
        unavailable = app.get_response("send MBA documents PDF")
        self.assertIn("verified downloadable copy", unavailable)

    def test_pdf_download_accepts_only_allowlisted_pdf_content(self):
        pdf_url = app.PDF_DOWNLOADS["admission_documents"]["url"]
        pdf_bytes = b"%PDF-1.4\nsample"
        app.fetch_pdf.clear()
        with patch.object(
            app.urllib.request,
            "urlopen",
            return_value=FakeBinaryResponse(pdf_bytes),
        ):
            self.assertEqual(pdf_bytes, app.fetch_pdf(pdf_url))

        app.fetch_pdf.clear()
        with self.assertRaises(ValueError):
            app.fetch_pdf("https://example.com/untrusted.pdf")

        app.fetch_pdf.clear()
        with patch.object(
            app.urllib.request,
            "urlopen",
            return_value=FakeBinaryResponse(b"not a pdf"),
        ):
            with self.assertRaises(ValueError):
                app.fetch_pdf(pdf_url)

    def test_missing_admission_date_is_not_guessed_without_key(self):
        answer = app.get_response("When is the MBA admission deadline?")
        self.assertIn("I can’t confirm the current application opening date or deadline", answer)
        self.assertIn("A fee schedule date is not an admission deadline", answer)

    def test_unknown_admission_question_uses_safe_official_fallback_without_key(self):
        with patch.object(
            app.model,
            "predict_proba",
            return_value=np.array([np.zeros(len(app.model.classes_))]),
        ):
            answer = app.get_response(
                "Tell me about an unlisted JSSATEB admission policy"
            )

        self.assertIn("I can’t confirm that JSSATEB detail", answer)
        self.assertIn("Admission Help Desk", answer)
        self.assertNotIn("https://", answer)
        self.assertIn("ask about a specific course, quota, eligibility, fee", answer)
        self.assertNotIn("Gemini API key", answer)

    def test_unsupported_jssateb_topic_uses_helpdesk_fallback_without_key(self):
        answer = app.get_response("Does JSSATEB offer scholarships?")
        self.assertIn("can’t confirm a current scholarship scheme or amount", answer)
        self.assertIn("scholarship scheme name", answer)
        self.assertIn("Admission Help Desk", answer)
        self.assertNotIn("https://", answer)
        self.assertNotIn("Gemini API key", answer)

    def test_mba_scholarship_answer_is_specific_and_separates_quota_from_amount(self):
        answer = app.get_response(
            "What is the exact MBA scholarship amount for this year?"
        )
        self.assertIn("can’t confirm an exact current-year MBA scholarship amount", answer)
        self.assertIn("won’t invent a figure", answer)
        self.assertIn("50% through PGCET and 50% through Management quota", answer)
        self.assertIn("Those are seat shares, not scholarship amounts", answer)
        self.assertNotIn("official MBA page", answer.lower())
        self.assertIn("Admission Help Desk", answer)
        self.assertNotIn("https://", answer)
        self.assertNotIn("I don’t have verified information", answer)

    def test_unknown_admission_detail_and_dates_trigger_grounded_search(self):
        for question in (
            "What scholarships does JSSATEB provide?",
            "When is the MBA admission deadline?",
        ):
            with self.subTest(question=question):
                with patch.object(
                    app,
                    "ask_gemini_llm",
                    return_value="Grounded JSSATEB answer",
                ) as search:
                    answer = app.get_response(question, api_key="test-key")

                self.assertEqual("Grounded JSSATEB answer", answer)
                self.assertTrue(search.call_args.kwargs["jssate_search"])

    def test_college_fallback_uses_google_without_showing_provenance(self):
        payload = {
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": (
                            "The official page lists admission details. "
                            "[Official source](https://jssateb.ac.in/pview/help_desk) [1]"
                        )
                    }]
                },
                "groundingMetadata": {
                    "groundingChunks": [
                        {"web": {
                            "uri": "https://jssateb.ac.in/pview/help_desk",
                            "title": "JSSATEB Admission Help Desk",
                        }},
                        {"web": {
                            "uri": "https://jssateb.ac.in.evil.example/fake",
                            "title": "Untrusted page",
                        }},
                    ]
                },
            }]
        }
        with patch.object(
            app.model,
            "predict_proba",
            return_value=np.array([np.zeros(len(app.model.classes_))]),
        ), patch.object(
            app.urllib.request,
            "urlopen",
            return_value=FakeResponse(payload),
        ) as urlopen:
            answer = app.get_response(
                "JSSATEB admission information for an unlisted program",
                api_key="test-key",
            )

        self.assertEqual("admission details.", answer)
        self.assertNotIn("page", answer.lower())
        self.assertNotIn("https://", answer)
        self.assertNotIn("evil.example", answer)
        self.assertNotIn("Official source", answer)
        request_payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual([{"google_search": {}}], request_payload["tools"])

    def test_grounded_answer_without_official_sources_is_not_returned(self):
        payload = {
            "candidates": [{
                "content": {"parts": [{"text": "An unverified answer."}]},
                "groundingMetadata": {
                    "groundingChunks": [
                        {"web": {"uri": "https://example.com", "title": "Other site"}}
                    ]
                },
            }]
        }
        with patch.object(
            app.urllib.request,
            "urlopen",
            return_value=FakeResponse(payload),
        ):
            answer = app.ask_gemini_llm(
                "admission question",
                "test-key",
                [],
                jssate_search=True,
            )

        self.assertIn("I can’t confirm that detail", answer)
        self.assertNotIn("An unverified answer.", answer)


if __name__ == "__main__":
    unittest.main()
