"""Aggregate-only, prospective-style VLE baseline; no student-level output."""
from pathlib import Path
import argparse, json, math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

KEY = ["code_module", "code_presentation", "id_student"]
TRAIN, TEST, MODULE = "2013J", "2014J", "FFF"
FEATURES = [f"clicks_w{i}" for i in range(4)] + ["active_days"]

def risk_set(info, reg):
    joined = info.merge(reg, on=KEY, how="left", validate="one_to_one", indicator=True)
    missing = (joined._merge != "both") | joined.date_registration.isna()
    uncertain = (joined.final_result == "Withdrawn") & joined.date_unregistration.isna()
    late = joined.date_registration >= 28
    early = joined.date_unregistration < 28
    active = ~(missing | uncertain | late | early)
    return joined.loc[active].copy(), {"enrollments":len(joined),
        "missing_registration_or_row":int(missing.sum()),
        "withdrawn_missing_withdrawal_date":int(uncertain.sum()),
        "registration_on_or_after_28":int(late.sum()),
        "withdrawal_before_28":int(early.sum()), "active":int(active.sum())}

def features(folder, cohort):
    parts = []
    for v in pd.read_csv(folder/"studentVle.csv", usecols=KEY+["date","sum_click"], chunksize=500_000):
        v = v.merge(cohort[KEY], on=KEY, how="inner", validate="many_to_one")
        v = v[(v.date >= 0) & (v.date < 28)]
        if (v.sum_click < 0).any() or v.sum_click.isna().any(): raise ValueError("invalid click counts")
        v = v.groupby(KEY+["date"], as_index=False).sum_click.sum()
        parts.append(v)
    daily = pd.concat(parts).groupby(KEY+["date"],as_index=False).sum_click.sum()
    daily["week"] = daily.date//7
    wide = daily.groupby(KEY+["week"]).sum_click.sum().unstack(fill_value=0).reindex(columns=range(4),fill_value=0)
    wide.columns = FEATURES[:4]
    wide["active_days"] = daily[daily.sum_click>0].groupby(KEY).date.nunique()
    return cohort.merge(wide.reset_index(),on=KEY,how="left",validate="one_to_one").fillna({f:0 for f in FEATURES})

def metrics(y, score):
    n = len(y); k = math.ceil(.1*n)
    # Seeded, label-independent tie break; never use student ID as a feature.
    order = np.lexsort((np.random.default_rng(42).permutation(n), -score))
    return {"average_precision":float(average_precision_score(y,score)),
        "recall_top10pct":float(y[order[:k]].sum()/y.sum()),"budget":k}

def evaluate(train,test,include_withdrawn):
    if not include_withdrawn:
        train=train[train.final_result!="Withdrawn"];test=test[test.final_result!="Withdrawn"]
    ytr=train.final_result.isin(["Fail","Withdrawn"]).to_numpy()
    yte=test.final_result.isin(["Fail","Withdrawn"]).to_numpy()
    if len(set(ytr))<2 or len(set(yte))<2: raise ValueError("both classes required")
    xtr=train[FEATURES].to_numpy();xte=test[FEATURES].to_numpy()
    model=make_pipeline(StandardScaler(), LogisticRegression(C=1,max_iter=1000,random_state=42))
    model.fit(np.log1p(xtr),ytr)
    return {"train_n":len(train),"test_n":len(test),"train_positive":int(ytr.sum()),
       "test_positive":int(yte.sum()),"prevalence":float(yte.mean()),
       "constant_training_prevalence":metrics(yte,np.full(len(test),ytr.mean())),
       "low_activity":metrics(yte,-xte[:,:4].sum(axis=1)),
       "logistic":metrics(yte,model.predict_proba(np.log1p(xte))[:,1])}

def run(folder):
    info=pd.read_csv(folder/"studentInfo.csv",usecols=KEY+["final_result"],na_values=["?"])
    reg=pd.read_csv(folder/"studentRegistration.csv",na_values=["?"])
    select=(info.code_module==MODULE)&info.code_presentation.isin([TRAIN,TEST])
    cohort,audit=risk_set(info[select],reg)
    # Exclude every enrolled ID from later presentation from train, even if not active on day 28.
    all_test_ids=set(info.loc[(info.code_module==MODULE)&(info.code_presentation==TEST),"id_student"])
    data=features(folder,cohort)
    train=data[data.code_presentation==TRAIN]
    before=len(train);train=train[~train.id_student.isin(all_test_ids)]
    test=data[data.code_presentation==TEST]
    assert set(train.id_student).isdisjoint(test.id_student)
    return {"module":MODULE,"train":TRAIN,"test":TEST,"day":28,"risk_set":audit,
      "removed_training_repeat_ids":before-len(train),
      "train_outcomes":train.final_result.value_counts().to_dict(),"test_outcomes":test.final_result.value_counts().to_dict(),
      "primary_fail_or_later_withdrawn":evaluate(train,test,True),
      "sensitivity_fail_among_nonwithdrawn":evaluate(train,test,False)}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder", type=Path)
    print(json.dumps(run(p.parse_args().folder),indent=2))
