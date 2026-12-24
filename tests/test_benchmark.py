import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from edurisk.benchmark import BenchmarkConfig, assert_held_out, confusion, run_benchmark


class BenchmarkTests(unittest.TestCase):
    def test_confusion_threshold_and_totals(self):
        actual = np.array([1, 1, 0, 0])
        predicted = [0.25, 0.1, 0.2, 0.8]
        result = confusion(actual, predicted, 0.25)
        self.assertEqual((result["tp"], result["fp"], result["tn"], result["fn"]), (1, 1, 1, 1))
        self.assertEqual(result["precision"], .5)
        self.assertIsNone(confusion([0], [.1], .25)["recall"])

    def test_repeated_world_seed_rejected(self):
        with self.assertRaises(ValueError):
            BenchmarkConfig(train_seed=202, val_seed=202)

    def test_cohort_overlap_is_rejected(self):
        d = pd.DataFrame({"cohort": ["train"], "student_key": ["train:1"]})
        v = pd.DataFrame({"cohort": ["validation"], "student_key": ["validation:1"]})
        t = pd.DataFrame({"cohort": ["test"], "student_key": ["test:1"]})
        assert_held_out(d, v, t)  # student_id may repeat across independent worlds
        with self.assertRaises(ValueError):
            assert_held_out(d, v, d)

    def test_end_to_end_and_reproducibility(self):
        cfg = BenchmarkConfig(n_train=80, n_cal=60, n_val=60, n_test=60, weeks=(4,), n_boot=8)
        with threadpool_limits(limits=1):
            first = run_benchmark(cfg)
            second = run_benchmark(cfg)
        self.assertEqual(first, second)
        item = first["weeks"]["4"]
        selected = item["selected_on_validation_cost"]
        self.assertEqual(selected, min(item["validation_cost"], key=lambda k: (item["validation_cost"][k], k)))
        for s in ("S0_heldout", "S2_shifted"):
            m = item["tests"][s]["models"][selected]
            self.assertEqual(m["rows"], sum(m[k] for k in ("tp", "fp", "tn", "fn")))
            self.assertEqual(m["rows"], sum(x["rows"] for x in item["tests"][s]["selected_error_slices"].values()))
            for e in item["tests"][s]["selected_examples"]:
                self.assertLess(e["additivity_error"], 1e-10)
                self.assertEqual(e["actual"], int(e["kind"] == "false_negative"))
