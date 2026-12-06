import unittest
from redactor_qa import run_qa_pipeline


class TestRedactorQA(unittest.TestCase):
    def test_auto_redacts_high_confidence_and_flags_ambiguous_spans(self) -> None:
        records = [
            {
                "ticket_id": "TCK-201",
                "customer_name": "Samira Ali",
                "notes": "Email samira@example.com or +254 700 111 222. Ref code 987654321.",
            }
        ]
        result = run_qa_pipeline(records)
        notes_out = result["redacted_dataset"][0]["notes"]

        self.assertEqual(result["redacted_dataset"][0]["customer_name"], "[REDACTED_CUSTOMER_NAME]")
        self.assertIn("[REDACTED_EMAIL]", notes_out)
        self.assertIn("[REDACTED_PHONE]", notes_out)
        # Ambiguous standalone 9-digit number stays in text until human review
        self.assertIn("987654321", notes_out)
        self.assertEqual(result["qa_summary"]["flagged_for_review"], 1)
        self.assertEqual(result["review_queue"][0]["candidate_span"], "987654321")

    def test_tracks_clean_records_without_flags(self) -> None:
        records = [{"ticket_id": "TCK-202", "notes": "Resolved standard shipping question."}]
        result = run_qa_pipeline(records)

        self.assertEqual(result["qa_summary"]["flagged_for_review"], 0)
        self.assertEqual(result["qa_summary"]["records_without_flags"], 1)
        self.assertEqual(result["review_queue"], [])


if __name__ == "__main__":
    unittest.main()
