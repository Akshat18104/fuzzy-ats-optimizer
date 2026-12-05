import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from fuzzy_eng import (
    ATSscore,
    GetAllProbabilityMemberships,
    GetProbabilityMembership,
    evaluate_fuzzy_ats,
)


class TestFuzzyEngine(unittest.TestCase):
    def test_high_scores_produce_guaranteed(self):
        result = evaluate_fuzzy_ats(kw_val=92, rel_val=9.0, form_val=9.5, impact_val=9.0)
        self.assertGreaterEqual(result["pass_probability"], 80.0)
        self.assertEqual(result["final_membership"], "Guaranteed")
        self.assertTrue(len(result["fired_rules"]) > 0)

    def test_low_scores_produce_discard_or_unlikely(self):
        result = evaluate_fuzzy_ats(kw_val=5, rel_val=1.0, form_val=1.5, impact_val=1.0)
        self.assertLessEqual(result["pass_probability"], 25.0)
        self.assertIn(result["final_membership"], {"Discard", "Unlikely"})

    def test_poor_formatting_softened_for_strong_candidate(self):
        # Strong keyword + strong relevance + high impact with poor formatting should not force 0% Discard
        result = evaluate_fuzzy_ats(kw_val=90, rel_val=9.0, form_val=1.0, impact_val=8.5)
        self.assertGreater(result["pass_probability"], 25.0)
        self.assertIn(result["final_membership"], {"Unlikely", "Borderline"})

    def test_monotonicity_across_inputs(self):
        low = ATSscore(20, 3.0, 6.0, 3.0)
        mid = ATSscore(55, 6.0, 7.0, 6.0)
        high = ATSscore(90, 9.0, 9.5, 9.0)
        self.assertLess(low, mid)
        self.assertLess(mid, high)

    def test_input_clamping_resilience(self):
        res_low = evaluate_fuzzy_ats(-50, -5, -2, -1)
        res_high = evaluate_fuzzy_ats(150, 25, 18, 99)
        self.assertEqual(res_low["clamped_inputs"], {"keyword": 0.0, "relevance": 0.0, "formatting": 0.0, "impact": 0.0})
        self.assertEqual(res_high["clamped_inputs"], {"keyword": 100.0, "relevance": 10.0, "formatting": 10.0, "impact": 10.0})
        self.assertGreaterEqual(res_low["pass_probability"], 0.0)
        self.assertLessEqual(res_high["pass_probability"], 100.0)

    def test_xai_membership_degrees_and_rules_sorted(self):
        res = evaluate_fuzzy_ats(65, 7.0, 7.5, 6.5)
        degrees = res["membership_degrees"]
        self.assertEqual(set(degrees.keys()), {"Discard", "Unlikely", "Borderline", "Probable", "Guaranteed"})
        self.assertEqual(GetProbabilityMembership(res["pass_probability"]), res["final_membership"])
        self.assertEqual(GetAllProbabilityMemberships(res["pass_probability"]), degrees)

        strengths = [r["strength"] for r in res["fired_rules"]]
        self.assertEqual(strengths, sorted(strengths, reverse=True))
        self.assertTrue(all(s > 0.0 for s in strengths))


if __name__ == "__main__":
    unittest.main()
