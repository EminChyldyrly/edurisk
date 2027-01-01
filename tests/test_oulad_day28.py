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
