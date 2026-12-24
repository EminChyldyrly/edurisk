"""Reproducible, cohort-held-out benchmark for the synthetic T1 risk case.

This experiment deliberately fits/tunes on different simulated cohorts, not just
a row split inside a cohort. It is not evidence of performance on real students.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score

from .costs import bayes_threshold, mean_cost, weighted_recall_at_n, ze_weights
from .curriculum import FORMS
from .dataset import MODEL_FEATURES, build_dataset
from .explain import GROUPS, explain_text, group_shapley
from .metrics import paired_bootstrap, summarize
from .models import BoostModel, Calibrated, LogitModel, RuleModel
from .world import simulate_world


@dataclass(frozen=True)
class BenchmarkConfig:
    n_train: int = 1000
    n_cal: int = 400
    n_val: int = 500
    n_test: int = 500
    train_seed: int = 101
    cal_seed: int = 404
    val_seed: int = 202
    test_seed: int = 303
    weeks: tuple[int, ...] = (4, 8)
    cost_ratio: float = 3.0
    ze_gamma: float = 2.0
    top_share: float = 0.1
    n_boot: int = 200

    def __post_init__(self):
        if len({self.train_seed, self.cal_seed, self.val_seed, self.test_seed}) != 4:
            raise ValueError("train/calibration/validation/test need distinct world seeds")
        if min(self.n_train, self.n_cal, self.n_val, self.n_test) < 20:
            raise ValueError("each cohort needs at least 20 simulated students")
        if not self.weeks or len(set(self.weeks)) != len(self.weeks) or any(
            week < 1 or week > 16 for week in self.weeks
        ):
            raise ValueError("weeks must be unique integers in [1, 16]")
        if self.cost_ratio <= 0 or self.ze_gamma < 0 or not 0 < self.top_share <= 1 or self.n_boot < 1:
            raise ValueError("invalid cost, budget or bootstrap configuration")


class PrevalenceBaseline:
    """A constant risk estimate learned from training outcomes only."""

    def fit(self, X, y):
        self.p_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return np.full(len(X), self.p_)


def cohort_frame(world, week: int, cohort: str) -> pd.DataFrame:
    """Keep provenance outside the feature matrix: local student IDs recur across worlds."""
    result = build_dataset(world, weeks=(week,))
    result["cohort"] = cohort
    result["student_key"] = result["cohort"] + ":" + result["student_id"].astype(str)
    return result


def assert_held_out(*parts):
    """Reject duplicate provenance or overlapping (cohort, student) identities."""
    identities = [set(d.student_key) for d in parts]
    cohorts = [set(d.cohort) for d in parts]
    for i, j in ((i, j) for i in range(len(parts)) for j in range(i + 1, len(parts))):
        if identities[i] & identities[j] or cohorts[i] & cohorts[j]:
            raise ValueError("train, calibration, validation and test cohorts must be disjoint")
    if set(MODEL_FEATURES) & {"y", "student_key", "student_id", "cohort", "gender", "origin"}:
        raise ValueError("target or identity in model features")


def fit_models(train, calibration, seed):
    """Fit preprocessing/model on training only; fit isotonic calibration on separate calibration cohort only."""
    X = train[MODEL_FEATURES]
    y = train.y.to_numpy()
    logit = LogitModel(seed=seed).fit(X, y)
    boost = BoostModel(seed).fit(X, y)
    return {
        "prevalence": PrevalenceBaseline().fit(X, y),
        "rule": RuleModel().fit(X, y),
        "logit": logit,
        "boost": boost,
        "boost_cal": Calibrated(boost).fit_calibration(calibration[MODEL_FEATURES], calibration.y.to_numpy()),
    }


def confusion(y, p, threshold):
    y = np.asarray(y, bool)
    flagged = np.asarray(p) >= threshold
    tp, fp, tn, fn = [int(x.sum()) for x in (y & flagged, ~y & flagged, ~y & ~flagged, y & ~flagged)]
    ratio = lambda a, b: float(a / b) if b else None
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": ratio(tp, tp + fn), "precision": ratio(tp, tp + fp),
        "false_negative_rate": ratio(fn, tp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
        "flag_rate": ratio(tp + fp, len(y)),
    }


def evaluate(test, p, mean_ze, config):
    y = test.y.to_numpy()
    p = np.asarray(p, float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("predictions must be finite probabilities")
    threshold = bayes_threshold(config.cost_ratio)
    weights = ze_weights(test.ze, config.ze_gamma, mean_ze)
    result = summarize(y, p)
    result.update(confusion(y, p, threshold))
    result.update(
        rows=len(y),
        positive_rate=float(y.mean()),
        mean_prediction=float(p.mean()),
        cost=mean_cost(y, p >= threshold, weights, config.cost_ratio),
        weighted_recall_top_budget=weighted_recall_at_n(
            y, p, weights, max(1, int(config.top_share * len(y))), config.cost_ratio
        ),
    )
    return result


def error_slices(test, p, threshold):
    """Confusion counts and rates by form of assessment; descriptive, not causal."""
    slices = {}
    for form in FORMS:
        mask = test[f"form_{form}"].to_numpy(bool)
        if mask.any():
            y, pred = test.y.to_numpy()[mask], np.asarray(p)[mask]
            slices[form] = {"rows": int(mask.sum()), "positive_rate": float(y.mean()),
                            **confusion(y, pred, threshold)}
    return slices


def error_examples(model, test, p, background, threshold):
    """Select highest-score FP and lowest-score FN (if present): illustrative extremes."""
    y, p = test.y.to_numpy(bool), np.asarray(p)
    examples = []
    for kind, idx in (("false_positive", np.flatnonzero(~y & (p >= threshold))),
                      ("false_negative", np.flatnonzero(y & (p < threshold)))):
        if len(idx) == 0:
            continue
        i = int(idx[np.argmax(p[idx]) if kind == "false_positive" else np.argmin(p[idx])])
        row = test.iloc[[i]][MODEL_FEATURES]
        contributions = group_shapley(model.predict_proba, row, background[MODEL_FEATURES])
        total = contributions["_base"] + sum(contributions[g] for g in GROUPS)
        if not np.isclose(total, p[i], atol=1e-10):
            raise AssertionError("explanation fails local additivity")
        examples.append({
            "kind": kind, "actual": int(y[i]), "probability": float(p[i]),
            "form": next(form for form in FORMS if int(row[f"form_{form}"].iloc[0]) == 1),
            "semester": int(test.semester.iloc[i]) + 1,
            "explanation": {g: float(contributions[g]) for g in GROUPS},
            "background_mean": float(contributions["_base"]),
            "additivity_error": float(abs(total - p[i])),
            "teacher_text_ru": explain_text(row.iloc[0], contributions),
        })
    return examples


def run_benchmark(config: BenchmarkConfig = BenchmarkConfig()) -> dict:
    train_world = simulate_world(config.n_train, seed=config.train_seed)
    calibration_world = simulate_world(config.n_cal, seed=config.cal_seed)
    validation_world = simulate_world(config.n_val, seed=config.val_seed)
    test_worlds = {
        "S0_heldout": simulate_world(config.n_test, seed=config.test_seed),
        "S2_shifted": simulate_world(config.n_test, seed=config.test_seed, scenario="S2", cohort_year=1),
    }
    mean_ze = float(train_world.curriculum.ze.mean())
    threshold = bayes_threshold(config.cost_ratio)
    result = {
        "schema_version": 1,
        "data": "synthetic only: independent simulated train/calibration/validation/test populations, shared curriculum",
        "config": asdict(config), "threshold": threshold,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit_learn": sklearn.__version__},
        "features": list(MODEL_FEATURES), "weeks": {},
        "notes": ["S0/S2 test scenarios reuse the held-out seed to isolate the simulator shift; "
                  "neither participates in model selection or calibration.",
                  "Model selection uses validation weighted cost; isotonic calibration uses a separate cohort.",
                  "Bootstrap resamples entire synthetic students; confidence bounds are conditional on the "
                  "single generated test world, not a population-wide uncertainty estimate.",
                  "The cohort-relative activity feature uses contemporaneous activity across the simulated "
                  "course, not future data; new cohorts are not part of fitting."],
    }
    for week in config.weeks:
        train = cohort_frame(train_world, week, "train")
        calibration = cohort_frame(calibration_world, week, "calibration")
        validation = cohort_frame(validation_world, week, "validation")
        assert_held_out(train, calibration, validation)
        models = fit_models(train, calibration, config.train_seed)
        validation_results = {name: evaluate(validation, model.predict_proba(validation[MODEL_FEATURES]),
                                              mean_ze, config) for name, model in models.items()}
        selected = min(validation_results, key=lambda name: (validation_results[name]["cost"], name))
        entry = {
            "selected_on_validation_cost": selected, "train_rows": len(train),
            "calibration_rows": len(calibration), "validation_rows": len(validation), "validation_cost": {
                name: values["cost"] for name, values in validation_results.items()}, "tests": {},
        }
        background = train.sample(min(32, len(train)), random_state=config.train_seed)
        for scenario, world in test_worlds.items():
            test = cohort_frame(world, week, scenario)
            assert_held_out(train, calibration, validation, test)
            predictions = {name: model.predict_proba(test[MODEL_FEATURES]) for name, model in models.items()}
            probabilities = predictions[selected]
            entry["tests"][scenario] = {
                "models": {name: evaluate(test, probs, mean_ze, config) for name, probs in predictions.items()},
                "selected_error_slices": error_slices(test, probabilities, threshold),
                "selected_examples": error_examples(models[selected], test, probabilities, background, threshold),
                "selected_minus_rule_auc_student_bootstrap": paired_bootstrap(
                    roc_auc_score, test.y, probabilities, predictions["rule"],
                    test.student_key, n_boot=config.n_boot, seed=config.test_seed
                ),
            }
        result["weeks"][str(week)] = entry
    return result
