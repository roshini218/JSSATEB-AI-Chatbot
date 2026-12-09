import json
import unittest
from unittest.mock import patch

import numpy as np

import app


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return self.payload


class AppAnswerTests(unittest.TestCase):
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

    def test_jssateb_principal_question_variants_return_official_name_and_source(self):
        for question in (
            "what is jss principal current name?",
            "Who is the current principal of JSSATEB?",
            "Name of the JSSATEB principal",
        ):
            with self.subTest(question=question):
                answer = app.get_response(question)
                self.assertIn("Dr. P. Mallu", answer)
                self.assertIn(
                    "https://jssateb.ac.in/pview/principal_msg", answer
                )

    def test_be_eligibility_general_answer_uses_official_criteria(self):
        answer = app.get_response("What are the first-year B.E. eligibility criteria?")
        self.assertIn("Physics and Mathematics", answer)
        self.assertIn("Chemistry", answer)
        self.assertIn("45%", answer)
        self.assertIn("40%", answer)
        self.assertIn("https://jssateb.ac.in/pview/graduate", answer)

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
        self.assertIn("https://jssateb.ac.in/pview/graduate", eligible)

        missing_subject = app.get_response(
            "I passed PUC with Physics and Chemistry and got 50%. "
            "Am I eligible for B.E.?"
        )
        self.assertIn("require both **Physics and Mathematics**", missing_subject)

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
        self.assertIn("otherwise, you are below the published minimum", unclear)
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
        self.assertIn("does not identify a branch as Management-only", answer)
        self.assertIn("does not provide current branch-wise CET cutoffs", answer)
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

    def test_branch_and_management_route_question_works_without_marks(self):
        answer = app.get_response(
            "Which JSSATEB engineering streams have CET seats and which need "
            "Management quota?"
        )
        self.assertIn("45% of undergraduate seats through KEA/CET", answer)
        self.assertIn("30% through COMEDK", answer)
        self.assertIn("25% through Management", answer)
        self.assertIn("does not identify a branch as Management-only", answer)
        self.assertIn("Management-quota applicants must have appeared", answer)

        follow_up = app.get_response("Which streams need Management quota?")
        self.assertIn("25% through Management", follow_up)
        self.assertIn("does not identify a branch as Management-only", follow_up)
        self.assertNotIn("First-year B.E. academic eligibility", follow_up)

    def test_lateral_entry_eligibility_cites_its_separate_source_rule(self):
        answer = app.get_response("What is B.E. lateral entry eligibility?")
        self.assertIn("AICTE-approved institution", answer)
        self.assertIn("50%", answer)
        self.assertIn("45%", answer)
        self.assertIn("appropriate Engineering/Technology branch", answer)

    def test_admission_planner_uses_breadth_first_steps_and_current_source_caveat(self):
        general_plan = app.get_response("How should I plan my JSSATEB admission?")
        self.assertIn("Choose the program", general_plan)
        self.assertIn("Identify the admission route", general_plan)
        self.assertIn("not an official application sequence", general_plan)
        self.assertIn("https://jssateb.ac.in/pview/help_desk", general_plan)

        route_plan = app.get_response(
            "How do I plan B.E. admission through CET?"
        )
        self.assertIn("[B.E. program page]", route_plan)
        self.assertIn("for **CET/KEA**", route_plan)
        self.assertIn("2024–25", route_plan)
        self.assertIn("https://jssateb.ac.in/pview/help_desk", route_plan)

    def test_trained_model_has_eligibility_and_planning_intents(self):
        cases = (
            ("What are the eligibility requirements for B.E.?", "be_eligibility"),
            ("How should I plan JSSATEB admission?", "admission_information_plan"),
        )
        for question, expected_tag in cases:
            with self.subTest(question=question):
                cleaned = app.clean_text(question)
                prediction = app.model.predict(
                    app.vectorizer.transform([cleaned])
                )[0]
                self.assertEqual(prediction, expected_tag)

    def test_multiple_typos_in_admission_query_are_normalized(self):
        answer = app.get_response("computer scince admision")
        self.assertIn("Computer Science & Engineering", answer)
        self.assertIn("https://jssateb.ac.in/pview/graduate", answer)

    def test_mba_response_includes_program_details_and_fee_caveat(self):
        answer = app.get_response("Tell me about MBA and its fee structure")
        self.assertIn("Master of Business Administration", answer)
        self.assertIn("2-year program", answer)
        self.assertIn("intake of 60", answer)
        self.assertIn("do not provide a verified MBA fee amount", answer)
        self.assertNotIn("Master of Computer Applications", answer)
        self.assertTrue(answer.rstrip().endswith("https://jssateb.ac.in/pview/mba"))

    def test_mca_response_includes_duration_intake_and_fee_caveat(self):
        answer = app.get_response("What is MCA and how much are the fees?")
        self.assertIn("Master of Computer Applications", answer)
        self.assertIn("2 years (4 semesters)", answer)
        self.assertIn("intake of 60", answer)
        self.assertIn("do not provide a verified MCA fee amount", answer)
        self.assertTrue(answer.rstrip().endswith("https://jssateb.ac.in/pview/mca"))

    def test_vlsi_and_data_science_answers_respect_source_limits(self):
        vlsi = app.get_response("M.Tech VLSI course and fees")
        self.assertIn("VLSI Design & Embedded System", vlsi)
        self.assertIn("intake of 12", vlsi)
        self.assertIn("does not provide a verified fee amount", vlsi)
        self.assertTrue(vlsi.rstrip().endswith("https://jssateb.ac.in/pview/ec_engg"))

        data_science = app.get_response("Does JSSATEB offer postgraduate Data Science?")
        self.assertIn("does not explicitly confirm", data_science)
        self.assertIn("https://jssateb.ac.in/pview/is_engg", data_science)

    def test_mba_and_mca_combined_question_returns_both_programs(self):
        answer = app.get_response("Tell me about MBA and MCA admission")
        self.assertIn("Master of Business Administration", answer)
        self.assertIn("Master of Computer Applications", answer)

    def test_undergraduate_course_answers_keep_fee_year_and_source(self):
        answer = app.get_response("CSE fees and admission")
        self.assertIn("**Fees (2026–27, supplied notices):**", answer)
        self.assertIn("₹3,49,360", answer)
        self.assertIn("https://jssateb.ac.in/pview/graduate", answer)

    def test_ece_evening_and_research_answers_include_details_and_final_links(self):
        cases = (
            (
                "ECE admission",
                "Electronics & Communication Engineering",
                "https://jssateb.ac.in/pview/ec_engg",
            ),
            (
                "Evening college for working professionals",
                "DCET 2026",
                "https://jssateb.ac.in/pview/evening_college",
            ),
            (
                "Research programs admission",
                "M.Sc. (Engg) by research",
                "https://jssateb.ac.in/pview/research_program",
            ),
        )
        for question, expected_fact, official_url in cases:
            with self.subTest(question=question):
                answer = app.get_response(question)
                self.assertIn(expected_fact, answer)
                self.assertIn("Fees", answer)
                self.assertTrue(answer.rstrip().endswith(official_url))

    def test_missing_postgraduate_fee_uses_local_course_details_without_key(self):
        answer = app.get_response("MBA fee structure")
        self.assertIn("Master of Business Administration", answer)
        self.assertIn("verified MBA fee amount", answer)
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
        self.assertIn("https://jssateb.ac.in/pview/help_desk", answer)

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

    def test_follow_up_can_shorten_a_previous_answer_without_losing_its_source(self):
        question = "Tell me about MBA admission and fees"
        original = app.get_response(question)
        history = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": original},
        ]

        revised = app.get_response("Please make it shorter", history=history)

        self.assertLess(len(revised), len(original))
        self.assertIn("MBA", revised)
        self.assertIn("https://jssateb.ac.in/pview/mba", revised)
        self.assertIn("verified MBA fee amount", revised)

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
        self.assertIn("https://jssateb.ac.in/pview/help_desk", revised)
        self.assertFalse(any(ord(character) >= 0x1F300 for character in revised))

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
        self.assertIn("admission documents req 2024.pdf", revised)
        self.assertIn("https://jssateb.ac.in/pview/help_desk", revised)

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
        self.assertIn("EVENTS-AND-SEMINARS- WORKSHOPS.pdf", answer)

    def test_missing_admission_date_is_not_guessed_without_key(self):
        answer = app.get_response("When is the MBA admission deadline?")
        self.assertIn("does not list a current application opening or closing date", answer)
        self.assertIn("that is the fee-notice date, not an admission deadline", answer)

    def test_unknown_admission_question_uses_safe_official_fallback_without_key(self):
        with patch.object(
            app.model,
            "predict_proba",
            return_value=np.array([np.zeros(len(app.model.classes_))]),
        ):
            answer = app.get_response(
                "Tell me about an unlisted JSSATEB admission policy"
            )

        self.assertIn("I don’t have verified information", answer)
        self.assertIn("https://jssateb.ac.in/pview/help_desk", answer)
        self.assertIn("ask about a specific course, quota, eligibility, fee", answer)
        self.assertNotIn("Gemini API key", answer)

    def test_unsupported_jssateb_topic_uses_helpdesk_fallback_without_key(self):
        answer = app.get_response("Does JSSATEB offer scholarships?")
        self.assertIn("do not confirm a current scholarship scheme or amount", answer)
        self.assertIn("scholarship scheme name", answer)
        self.assertIn("https://jssateb.ac.in/pview/help_desk", answer)
        self.assertNotIn("Gemini API key", answer)

    def test_mba_scholarship_answer_is_specific_and_separates_quota_from_amount(self):
        answer = app.get_response(
            "What is the exact MBA scholarship amount for this year?"
        )
        self.assertIn("can’t quote an exact current-year rupee amount", answer)
        self.assertIn("won’t invent a figure", answer)
        self.assertIn("50% through PGCET and 50% through Management quota", answer)
        self.assertIn("Those are seat shares, not scholarship amounts", answer)
        self.assertIn("https://jssateb.ac.in/pview/mba", answer)
        self.assertIn("https://jssateb.ac.in/pview/help_desk", answer)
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

    def test_college_fallback_uses_google_and_only_shows_official_citations(self):
        payload = {
            "candidates": [{
                "content": {"parts": [{"text": "The official page lists admission details."}]},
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

        self.assertIn("The official page lists admission details.", answer)
        self.assertIn("https://jssateb.ac.in/pview/help_desk", answer)
        self.assertNotIn("evil.example", answer)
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

        self.assertIn("couldn’t verify an answer from an official JSSATEB page", answer)
        self.assertNotIn("An unverified answer.", answer)


if __name__ == "__main__":
    unittest.main()
