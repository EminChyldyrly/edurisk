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
    # Fail closed rather than silently treating an unknown target as Pass/Distinction.
    if info[KEY].isna().any().any() or reg[KEY].isna().any().any():
        raise ValueError("missing enrollment key")
    if not info.final_result.isin(["Pass", "Distinction", "Fail", "Withdrawn"]).all():
        raise ValueError("unknown final outcome")
    reg = reg.copy()
    for col in ["date_registration", "date_unregistration"]:
        reg[col] = pd.to_numeric(reg[col], errors="raise")
        values = reg[col].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all() or not (values == np.floor(values)).all():
            raise ValueError("nonfinite or fractional registration date")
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
    with pd.read_csv(folder/"studentVle.csv", usecols=KEY+["date","sum_click"], chunksize=500_000) as reader:
        for v in reader:
            v = v.merge(cohort[KEY], on=KEY, how="inner", validate="many_to_one")
            v["date"] = pd.to_numeric(v.date, errors="raise")
            days = v.date.to_numpy(dtype=float)
            if not np.isfinite(days).all() or not (days == np.floor(days)).all():
                raise ValueError("invalid activity day")
            v = v[(v.date >= 0) & (v.date < 28)].copy()
            v["sum_click"] = pd.to_numeric(v.sum_click, errors="raise")
            clicks = v.sum_click.to_numpy(dtype=float)
            if not np.isfinite(clicks).all() or (clicks < 0).any() or not (clicks == np.floor(clicks)).all():
                raise ValueError("invalid click counts")
            v = v.groupby(KEY+["date"], as_index=False).sum_click.sum()
            parts.append(v)
    if not parts or all(p.empty for p in parts):
        return cohort.assign(**{f: 0 for f in FEATURES})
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

def paired_ap_interval(y, baseline, candidate, *, replicates=1000, seed=42):
    """Stratified paired holdout bootstrap, conditional on prevalence and fitted models.

    Both scores are evaluated on each identical resample. No refitting or tuning
    on the holdout; no student-level records are returned.
    """
    y = np.asarray(y)
    baseline = np.asarray(baseline, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if (y.ndim != 1 or baseline.shape != y.shape or candidate.shape != y.shape
            or not np.isin(y, [0, 1]).all() or not np.isfinite(baseline).all()
            or not np.isfinite(candidate).all()):
        raise ValueError("aligned binary labels and finite scores required")
    if type(replicates) is not int or not 100 <= replicates <= 10000:
        raise ValueError("replicates must be between 100 and 10000")
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if min(len(positive), len(negative)) < 2:
        raise ValueError("at least two observations per class required")
    rng = np.random.default_rng(seed)
    values = np.empty((replicates, 3))
    for i in range(replicates):
        idx = np.concatenate((rng.choice(positive, len(positive), replace=True),
                              rng.choice(negative, len(negative), replace=True)))
        b = average_precision_score(y[idx], baseline[idx])
        c = average_precision_score(y[idx], candidate[idx])
        values[i] = b, c, c-b
    bounds = np.quantile(values, [.025, .975], axis=0)
    point_b = average_precision_score(y, baseline)
    point_c = average_precision_score(y, candidate)
    return {
        "method": "paired_stratified_holdout_percentile_bootstrap",
        "replicates": replicates, "seed": seed, "confidence_level": .95,
        "baseline_ap": {"point": float(point_b), "interval": bounds[:, 0].tolist()},
        "candidate_ap": {"point": float(point_c), "interval": bounds[:, 1].tolist()},
        "delta_ap": {"point": float(point_c-point_b), "interval": bounds[:, 2].tolist()},
    }


def evaluate(train,test,include_withdrawn, *, bootstrap_replicates=0):
    if not include_withdrawn:
        train=train[train.final_result!="Withdrawn"];test=test[test.final_result!="Withdrawn"]
    ytr=train.final_result.isin(["Fail","Withdrawn"]).to_numpy()
    yte=test.final_result.isin(["Fail","Withdrawn"]).to_numpy()
    if len(set(ytr))<2 or len(set(yte))<2: raise ValueError("both classes required")
    xtr=train[FEATURES].to_numpy();xte=test[FEATURES].to_numpy()
    model=make_pipeline(StandardScaler(), LogisticRegression(C=1,max_iter=1000,random_state=42))
    model.fit(np.log1p(xtr),ytr)
    activity = -xte[:,:4].sum(axis=1)
    predictions = model.predict_proba(np.log1p(xte))[:,1]
    result = {"train_n":len(train),"test_n":len(test),"train_positive":int(ytr.sum()),
       "test_positive":int(yte.sum()),"prevalence":float(yte.mean()),
       "constant_training_prevalence":metrics(yte,np.full(len(test),ytr.mean())),
       "low_activity":metrics(yte,activity),
       "logistic":metrics(yte,predictions)}
    if bootstrap_replicates:
        result["paired_ap_uncertainty"] = paired_ap_interval(
            yte, activity, predictions, replicates=bootstrap_replicates)
    return result

def run(folder, *, bootstrap_replicates=0):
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
      "primary_fail_or_later_withdrawn":evaluate(train,test,True,bootstrap_replicates=bootstrap_replicates),
      "sensitivity_fail_among_nonwithdrawn":evaluate(train,test,False,bootstrap_replicates=bootstrap_replicates)}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder", type=Path)
    p.add_argument("--bootstrap", type=int, default=0, metavar="N",
                   help="paired stratified AP bootstrap (100–10000 replicates; default disabled)")
    args = p.parse_args()
    if args.bootstrap != 0 and not 100 <= args.bootstrap <= 10000:
        p.error("--bootstrap must be 0 or between 100 and 10000")
    print(json.dumps(run(args.folder, bootstrap_replicates=args.bootstrap),indent=2, allow_nan=False))

