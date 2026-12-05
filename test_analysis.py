import tempfile
import unittest
from pathlib import Path

import numpy as np

import analysis as A
from helpers import make_repo


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.root = make_repo(cls.tmp.name)
        cls.df = A.collect(cls.root); cls.edges, cls.ext = A.resolve(cls.df, cls.root)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_layer_of(self):
        self.assertEqual(A.layer_of("packages/app/src/main/x.ts"), "main")
        self.assertEqual(A.layer_of("packages/core/src/x.ts"), "core")
        self.assertEqual(A.layer_of("packages/app/e2e/x.ts"), "e2e")
        self.assertEqual(A.layer_of("README.ts"), "other")

    def test_collect_counts_and_flags_tests(self):
        self.assertEqual(len(self.df), 13)
        self.assertTrue(self.df.set_index("file").loc["packages/app/src/main/a.test.ts", "is_test"])

    def test_resolve_relative_edges_and_index_files(self):
        pairs = set(map(tuple, self.edges.values))
        self.assertIn(("packages/app/src/main/a.ts", "packages/app/src/main/b.ts"), pairs)
        self.assertIn(("packages/app/src/main/index.ts", "packages/app/src/main/a.ts"), pairs)

    def test_external_packages_collected(self):
        self.assertIn("react", set(self.ext.pkg)); self.assertIn("electron", set(self.ext.pkg))

    def test_rule_checks_find_the_planted_violations(self):
        res = {name: (n, hits) for name, n, hits in A.rule_checks(self.df, self.edges, self.ext)}
        self.assertEqual(res["fiddle/ must not import electron"][0], 1)
        self.assertEqual(res["renderer must not import electron"][0], 1)
        self.assertEqual(res["renderer must not import main"][0], 1)

    def test_cycles_finds_the_two_file_cycle(self):
        cy = A.cycles(self.edges); self.assertEqual(len(cy), 1)
        self.assertEqual({Path(f).name for f in cy[0]}, {"s1.ts", "s2.ts"})

    def test_coupling_fan_in_out(self):
        c = A.coupling(self.df, self.edges).set_index("file")
        self.assertEqual(c.loc["packages/app/src/main/b.ts", "fan_in"], 3)
        self.assertEqual(c.loc["packages/app/src/main/a.ts", "fan_out"], 2)

    def test_layer_matrix_is_square_with_counts(self):
        m = A.layer_matrix(self.df, self.edges); self.assertEqual(list(m.index), list(m.columns))
        self.assertEqual(int(m.loc["renderer", "main"]), 1)

    def test_numpy_autoencoder_reduces_loss(self):
        X = np.random.default_rng(0).normal(size=(80, 5)); ae = A.NumpyAE([5, 6, 2, 6, 5]).fit(X, epochs=300)
        self.assertLess(ae.loss[-1], ae.loss[0]); self.assertEqual(ae.encode(X).shape, (80, 2))

    def test_recommendations_mention_violation_and_cycle(self):
        c = A.coupling(self.df, self.edges); rules = A.rule_checks(self.df, self.edges, self.ext)
        text = "\n".join(A.recommendations(self.df, c, A.cycles(self.edges), rules))
        self.assertIn("renderer must not import main", text); self.assertIn("import cycle", text)


if __name__ == "__main__":
    unittest.main()
