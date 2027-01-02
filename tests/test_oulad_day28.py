import importlib.util
import pathlib
import tempfile
import unittest
import pandas as pd
import numpy as np
P=pathlib.Path(__file__).resolve().parents[1]/"scripts"/"oulad_day28.py"
spec=importlib.util.spec_from_file_location("day28", P)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

class Day28Test(unittest.TestCase):
    def test_boundary_and_unknown(self):
        ids=list(range(7))
        info=pd.DataFrame({"code_module":"FFF","code_presentation":"2013J",
            "id_student":ids,"final_result":["Pass","Withdrawn","Withdrawn","Pass","Pass","Withdrawn","Fail"]})
        reg=info[mod.KEY].assign(date_registration=[-1,-1,-1,28,np.nan,-1,27],
                                date_unregistration=[np.nan,27,28,np.nan,np.nan,np.nan,np.nan])
        c,a=mod.risk_set(info,reg)
        self.assertEqual(c.id_student.tolist(),[0,2,6])
        self.assertEqual(a["missing_registration_or_row"],1)
        self.assertEqual(a["withdrawn_missing_withdrawal_date"],1)
    def test_features_window_duplicates_and_no_activity(self):
        cohort=pd.DataFrame({"code_module":"FFF","code_presentation":"2013J","id_student":[1,2],"final_result":["Pass","Fail"]})
        rows=[("FFF","2013J",1,-1,900),("FFF","2013J",1,0,2),("FFF","2013J",1,0,3),
              ("FFF","2013J",1,27,7),("FFF","2013J",1,28,900),("FFF","2013J",7,1,900)]
        with tempfile.TemporaryDirectory() as t:
            d=pathlib.Path(t)
            pd.DataFrame(rows,columns=mod.KEY+["date","sum_click"]).to_csv(d/"studentVle.csv",index=False)
            f=mod.features(d,cohort)
            self.assertEqual(f[mod.FEATURES].iloc[0].tolist(),[5,0,0,7,2])
            self.assertEqual(f[mod.FEATURES].iloc[1].tolist(),[0,0,0,0,0])
    def test_top_budget_and_ties(self):
        a=mod.metrics(np.array([1,0,0,0,0,0,0,0,0,0,0]),np.zeros(11))
        self.assertEqual(a["budget"],2)
        self.assertAlmostEqual(a["average_precision"],1/11)


    def test_paired_bootstrap_equal_predictions(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        score = np.array([.1, .8, .2, .5, .3, .7])
        result = mod.paired_ap_interval(y, score, score, replicates=100)
        self.assertEqual(result["delta_ap"], {"point": 0.0, "interval": [0.0, 0.0]})
        self.assertEqual(result, mod.paired_ap_interval(y, score, score, replicates=100))

    def test_paired_bootstrap_perfect_vs_inverse(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        result = mod.paired_ap_interval(y, 1-y, y, replicates=100)
        self.assertEqual(result["candidate_ap"]["interval"], [1., 1.])
        self.assertGreater(result["delta_ap"]["interval"][0], 0)
        self.assertEqual(result["replicates"], 100)

    def test_paired_bootstrap_rejects_malformed_input(self):
        y = np.array([0, 0, 1, 1])
        for labels, baseline, candidate in [
            (y, [1, 2], y), (y, [0, 0, 1, np.nan], y),
            ([0, 0, 0, 0], y, y), ([0, 0, 1, 2], y, y)
        ]:
            with self.subTest(labels=labels):
                with self.assertRaises(ValueError):
                    mod.paired_ap_interval(labels, baseline, candidate, replicates=100)
        with self.assertRaises(ValueError):
            mod.paired_ap_interval(y, y, y, replicates=99)

    def test_unknown_outcome_fails_closed(self):
        info = pd.DataFrame({"code_module":["FFF"], "code_presentation":["2013J"],
                             "id_student":[1], "final_result":["unknown"]})
        reg = info[mod.KEY].assign(date_registration=-1, date_unregistration=np.nan)
        with self.assertRaisesRegex(ValueError, "unknown final outcome"):
            mod.risk_set(info, reg)

    def test_missing_activity_day_is_not_silently_discarded(self):
        cohort = pd.DataFrame({"code_module":["FFF"], "code_presentation":["2013J"],
                               "id_student":[1], "final_result":["Pass"]})
        row = cohort[mod.KEY].assign(date=np.nan, sum_click=7)
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            row.to_csv(d/"studentVle.csv", index=False)
            with self.assertRaisesRegex(ValueError, "invalid activity day"):
                mod.features(d, cohort)

    def test_evaluate_returns_only_aggregates_with_opt_in(self):
        frame = pd.DataFrame({"id_student":range(8), "final_result":["Pass","Fail"]*4})
        for i, f in enumerate(mod.FEATURES):
            frame[f] = np.arange(8) + i
        result = mod.evaluate(frame, frame.copy(), True, bootstrap_replicates=100)
        self.assertIn("paired_ap_uncertainty", result)
        self.assertNotIn("id_student", str(result))
        expected = result["logistic"]["average_precision"] - result["low_activity"]["average_precision"]
        self.assertAlmostEqual(result["paired_ap_uncertainty"]["delta_ap"]["point"], expected)

    def test_empty_activity_file_returns_all_zeros(self):
        cohort = pd.DataFrame({"code_module":["FFF"], "code_presentation":["2013J"],
                               "id_student":[1], "final_result":["Pass"]})
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            pd.DataFrame(columns=mod.KEY+["date", "sum_click"]).to_csv(d/"studentVle.csv", index=False)
            result = mod.features(d, cohort)
            self.assertEqual(result[mod.FEATURES].iloc[0].tolist(), [0]*5)
