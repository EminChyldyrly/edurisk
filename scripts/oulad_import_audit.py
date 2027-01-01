"""Cross-check raw CSV aggregates against adapter; print aggregates only."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from edurisk.oulad import load_oulad
p=Path(sys.argv[1])
info=pd.read_csv(p/"studentInfo.csv",na_values=["?"])
courses=pd.read_csv(p/"courses.csv",na_values=["?"])
key=["code_module","code_presentation","id_student"]
assert not info.duplicated(key).any()
w=load_oulad(str(p))
assert w.n_students==info.id_student.nunique()
assert w.n_courses==len(courses)
assert int(w.enrolled.sum())==len(info)
assert int(w.dropped.sum())==int((info.final_result=="Withdrawn").sum())
assert int(w.passed.sum())==int(info.final_result.isin(["Pass","Distinction"]).sum())
week_clicks=0
for v in pd.read_csv(p/"studentVle.csv",usecols=key+["date","sum_click"],chunksize=500_000):
    v=v[v.date.between(0,6)].merge(info[key],on=key,how="inner",validate="many_to_one")
    week_clicks+=int(v.sum_click.sum())
assert week_clicks==int(np.nansum(w.minutes[:,:,0],dtype=np.float64))
print({"unique_students":w.n_students,"enrollments":len(info),"module_presentations":len(courses),
       "modules":courses.code_module.nunique(),"labels":info.final_result.value_counts().to_dict(),"week1_clicks":week_clicks})
