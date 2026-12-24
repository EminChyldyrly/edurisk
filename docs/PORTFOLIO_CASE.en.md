# EduRisk — reproducible ML portfolio case

[Full Russian case study](PORTFOLIO_CASE.md) · [Measured JSON results](portfolio_benchmark.json)

**Research prototype; synthetic data only.** EduRisk estimates the risk of failing the first
assessment attempt (including non-admission or withdrawal) using LMS activity available by week
4 or 8 of a 16-week term and outcomes from earlier semesters only. It is an instructor support
prototype, not a basis for automated decisions about students.

## Reproducible evaluation

```bash
python -m pip install -r requirements-benchmark.txt
python scripts/portfolio_benchmark.py --output /tmp/edurisk-benchmark.json
python -m unittest discover -s tests -v
python scripts/run_demo.py
```

Hold out whole simulated populations: 1,000 training students (seed 101),
400 for isotonic calibration (404), 500 for validation model selection (202),
and 500 held-out students (303). The simulator uses a common synthetic curriculum.
Week-specific models use the same fixed feature list; the imputer/scaler are
fitted only on training, calibration and selection occur on separate cohorts.
The held-out seed is used for both S0 and the S2 shift stress scenario; these are
not independent replications. Model selection minimises validation credit-weighted
cost with a fixed decision threshold 0.25 (false negative cost 3, false positive cost 1).
Those values are illustrative, not university policy.

| Week | Independent S0 test model | ROC-AUC | AP | Brier | Weighted cost |
|---:|---|---:|---:|---:|---:|
| 4 | Training prevalence baseline | .500 | .176 | .145 | .617 |
| 4 | Rule | .653 | .296 | .129 | .472 |
| 4 | Logistic regression | .864 | .672 | .093 | .331 |
| 4 | Boosting | .860 | .672 | .092 | .327 |
| 4 | **Calibrated boosting** | .859 | .656 | .093 | .328 |
| 8 | Training prevalence baseline | .500 | .176 | .145 | .617 |
| 8 | Rule | .702 | .352 | .120 | .435 |
| 8 | Logistic regression | .925 | .799 | .070 | .237 |
| 8 | **Boosting** | .924 | .800 | .070 | .231 |
| 8 | Calibrated boosting | .922 | .785 | .070 | .233 |

Bold models were selected on validation, not test. Rule comparison:
week 4 AUC difference +.207 (student-cluster bootstrap 95% interval .186–.225),
week 8 +.222 (.203–.239); conditional on the single test world.
The synthetic data do not establish that boosting outperforms logistic regression.

## Error analysis and explanations

Week 8 counts are course-student rows (not unique students):

| Scenario | TP | FP | TN | FN | Recall | Precision | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 | 1302 | 731 | 7079 | 363 | 78.2% | 64.0% | .011 |
| S2 | 1850 | 602 | 6543 | 585 | 76.0% | 75.4% | .040 |

Under S2 the actual failure rate rises from 17.57% to 25.42%, whereas
mean predicted risk changes from 17.99% to 21.46%. Ranking stays similar
(AUC .924 vs .920) but calibration worsens. Monitoring and independently
validated recalibration would be necessary if actual future labels arrive.

The S0 week-8 highest-score false alert receives 99.15% predicted risk despite
a successful synthetic outcome; its assessment group contributes +64.76 percentage
points (background 19.04%). The lowest-score missed failure receives only 0.18%
despite failing. These are deliberately selected extremes, not typical cases.
Exact grouped Shapley values and the baseline reconstruct the predictions to
numerical precision; they explain model behavior, not causes or effects of an intervention.
The teacher-facing interface now explicitly describes the background sample and the
uncertainty of all model scores.

The benchmark is reproducible with fixed seeds, a single numerical thread and
recorded dependency versions. The existing teacher dashboard is locally runnable
using demo tokens; it independently fits a calibrated boosting model rather than
automatically deploying the benchmark's selected model. The dashboard and offline benchmark
are prototypes. No real student outcomes, external deployment, successful
university integration or intervention impact are claimed. Real-data validation and
ethical governance are prerequisites to any actual pilot.
