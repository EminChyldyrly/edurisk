# OULAD: local import audit and day-28 VLE-only baseline

**Scope:** a retrospective experiment, no deployment, no database writes, no raw data or individual predictions committed. This is separate from the synthetic EduRisk evaluation and does not demonstrate performance on GUAP students.

## Source and reproducibility

Kuzilek, J., Hlosta, M., Zdrahal, Z. (2017), Open University Learning Analytics dataset, Scientific Data 4:170171, https://doi.org/10.1038/sdata.2017.171. Dataset released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per [Open University](https://research.stem.open.ac.uk/ouanalyse/open-dataset-more/).

OU's published download `https://schools.stem.open.ac.uk/cdn/files/anonymisedData.zip` returned HTTP 404 on 2027-01-01. The old MD5 link redirects to OU Analyse home; publisher checksum was not available. Instead downloaded the creators' [UCI donation](https://doi.org/10.24432/C5KK69) from [UCI dataset 349](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset), also CC BY 4.0.

Archive 46,748,244 bytes; observed SHA256 `f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4`; all 8 ZIP entries passed CRC; seven CSV plus OULAD.names, total uncompressed 464,413,754 bytes. The local SHA is a reproduction fingerprint, not independently authenticated publisher checksum.

With Python 3.12.16, pandas 2.2.3, sklearn 1.8.0, numpy per requirements:

```sh
curl -fL 'https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip' -o oulad.zip
sha256sum oulad.zip
unzip -t oulad.zip
unzip oulad.zip -d /path/outside/repo/oulad
python scripts/load_oulad.py /path/outside/repo/oulad
python scripts/oulad_import_audit.py /path/outside/repo/oulad
python scripts/oulad_day28.py /path/outside/repo/oulad
python -m unittest discover -s tests -p 'test_oulad*.py'
```

The original importer failed on UCI's `?` sentinel for assessment date/score (TypeError when comparing string/date). Minimal fix parses `?` as missing; regression test covers date and score. Existing CLI subsequently succeeded, without writing DB. Independent raw CSV aggregations matched adapter: 28,785 unique student IDs, 32,593 enrollments, 7 modules, 22 module-presentations; Pass 12,361, Distinction 3,024, Fail 7,052, Withdrawn 10,156. Week one (days 0–6) total **2,013,077** clicks across matched enrollments, identical adapter aggregate (stored in field historically named minutes, but actually clicks). CLI summary: combined fail/withdrawn 52.8%, withdrawals 31.2%, empty activity weeks 41.5%, scheduled checkpoints 61. This is integration evidence, not predictive validation.

## Model design

Fixed FFF 2013J (train) → 2014J (holdout); same module and autumn calendar, chosen for large enrollment counts, not holdout performance. Active at start of day 28 = registered before day 28, not withdrawn earlier (day 28 withdrawal included). Unknown registration or unmatched join excluded; people labelled Withdrawn with unknown withdrawal date excluded because active status cannot be established. Across the full registration table 45 registration dates and 22,521 withdrawal dates are missing (including expected absence for completers). Audit categories nonexclusive: 4,648 enrollments, 3 missing registration/join, 25 withdrawn with missing date, 1 late registration, 805 withdrawals before cutoff, 3,817 active. Remove 107 train records with any ID enrolled in later offering (even if later ineligible); train 1,875, test 1,835. Outcomes determined after cutoff: Fail or Withdrawn on/after day 28 vs Pass/Distinction. No assessment marks, demographics, registration/future activity as model predictors, IDs, or label-dependent features. Five features: log1p click totals for four 7-day bins (days 0–27) and number of distinct active days, zero for enrolled with no observed events. Logistic regression C=1, max_iter=1000, StandardScaler fit on train only, no tuning. Baselines constant training prevalence and ascending total clicks (low activity higher risk). AP (not ROC-AUC); review budget ceil(10% of test rows), recall, deterministic label-independent random tie break (seed42). Sensitivity re-fits on known nonwithdrawn outcomes only; not an operational screening cohort.

| Test outcome | N train/test | test prevalence | AP constant / activity / logistic | recall top 10% constant / activity / logistic |
|---|---:|---:|---|---|
| Fail or later Withdrawn | 1875/1835 | .3913 | .3913 / .6635 / .6739 | .0989 / .2075 / .2228 |
| Fail among nonwithdrawn | 1588/1509 | .2598 | .2598 / .5726 / .5969 | .0867 / .2679 / .2832 |

[Machine-readable aggregate](oulad_day28_aggregate.json). One train/test split, no uncertainty intervals, no model selection, no intervention or fairness claims. Excluding the 25 missing-date Withdrawn uses retrospective labels for ascertainment; this is an evaluable known-eligibility cohort, not a fully deployable prospective policy; active students with no recorded withdrawal dates and known completion treated as active. Sensitivity conditions on future completion and cannot be used prospectively. Data and institution differences preclude extrapolation to GUAP grades/admission or student support efficacy.


## Optional uncertainty evaluation and data contract checks (2027-01-02)

Run the same fixed holdout with `python scripts/oulad_day28.py /path/outside/repo/oulad --bootstrap 1000`. The output adds paired 95% percentile bootstrap intervals for AP of the activity heuristic and logistic model, and especially their **difference**. Samples are drawn with replacement within the positive and negative strata of the holdout; both models use identical sampled rows. Seed 42; class counts are fixed; models are neither refit nor tuned on the holdout. This is uncertainty conditional on this holdout's prevalence, fitted models, and within-class exchangeability—not a confidence interval for performance at a new institution, a causal effect, or uncertainty over training cohorts. An interval crossing zero does not establish a reliable improvement over the heuristic.

The importer now fails closed on unknown labels, missing enrollment keys, invalid date values, and invalid activity counts; missing activity events for an enrolled student still imply zero observed activity. Unit tests use synthetic fixtures and validate deterministic paired resampling, zero difference for identical scores, invalid input rejection, empty activity and aggregate-only output.

[OULAD aggregate reproduction workflow](../.github/workflows/oulad-reproduction.yml) downloads the same fingerprinted CC BY 4.0 archive from UCI to runner temporary storage, verifies SHA-256, computes aggregate output, uploads only aggregate JSON and removes source data. The archived original aggregate above remains unchanged. [CI reproduction 2027-01-02](https://github.com/EminChyldyrly/edurisk/actions/runs/53241334203) succeeded and the [aggregate results](oulad_day28_reproduction_20270102.json) were captured from the verified job output.

| Conditional holdout | Logistic minus heuristic AP | Paired 95% percentile interval |
|---|---:|---:|
| Fail or later Withdrawn (n=1,835) | +0.0104 | [-0.0026, +0.0230] |
| Fail among known nonwithdrawn (n=1,509) | +0.0244 | [+0.0073, +0.0422] |

For the primary target, the interval contains zero: the observed modest advantage is **inconclusive**, not proof of superiority. The retrospective sensitivity set excludes withdrawn students using their eventual outcomes and is not an operational screening cohort. It cannot establish the primary claim.
