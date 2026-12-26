import math
import random
import unittest
from fractions import Fraction as F
from itertools import combinations

from listest.core import (
    alias_bayes_risk, alias_posterior, allocation_risk,
    brute_force_list_risk, covering_lower_bound, crt_alias_count,
    crt_bayes_risk, cube_grid_risk, entropy_bits,
    entropy_power_style_bound, gaussian_quantizer, list_risk,
    lock_bayes_risk, lock_posterior, lloyd_list, normalize,
    optimal_cover, optimal_list, optimal_list_restricted,
)


class TestOptimalList(unittest.TestCase):
    def test_dp_matches_brute_force_grid(self):
        rng = random.Random(7)
        for _ in range(30):
            n = rng.randint(2, 7)
            xs = sorted(rng.sample(range(0, 15), n))
            post = normalize({F(x): F(rng.randint(1, 5)) for x in xs})
            grid = [F(i, 2) for i in range(0, 29)]
            for k in (1, 2, 3):
                risk, cand = optimal_list(post, k)
                self.assertEqual(list_risk(post, cand), risk)
                brute, _ = brute_force_list_risk(post, k, grid)
                self.assertLessEqual(risk, brute)

    def test_dp_abs_matches_brute_force(self):
        post = normalize({F(0): F(4), F(2): F(1), F(10): F(1), F(12): F(4)})
        risk, cand = optimal_list(post, 2, "abs")
        self.assertEqual((risk, cand), (F(2, 5), [F(0), F(12)]))
        brute, _ = brute_force_list_risk(
            post, 2, [F(i) for i in range(13)], "abs")
        self.assertEqual(risk, brute)

    def test_single_candidate_is_posterior_variance(self):
        post = normalize({F(0): F(1), F(4): F(3)})
        risk, cand = optimal_list(post, 1)
        self.assertEqual(cand, [F(3)])
        self.assertEqual(risk, F(3))

    def test_k_at_least_support_size_zero_risk(self):
        post = normalize({F(0): F(1), F(5): F(2), F(9): F(1)})
        self.assertEqual(optimal_list(post, 3)[0], F(0))
        self.assertEqual(optimal_list(post, 10)[0], F(0))

    def test_risk_nonincreasing_in_k(self):
        post = alias_posterior(64, 8, 0)
        risks = [optimal_list(post, k)[0] for k in range(1, 10)]
        self.assertEqual(risks, sorted(risks, reverse=True))

    def test_restricted_never_beats_free(self):
        post = alias_posterior(64, 8, 0)
        for k in range(1, 9):
            self.assertGreaterEqual(optimal_list_restricted(post, k)[0],
                                    optimal_list(post, k)[0])
        self.assertEqual(optimal_list_restricted(post, 4)[0], F(32))
        self.assertEqual(optimal_list(post, 4)[0], F(16))

    def test_cover(self):
        post = alias_posterior(64, 8, 0)
        unc, cand = optimal_cover(post, 2, F(4))
        self.assertEqual(unc, F(1, 2))
        covered = sum(w for x, w in post.items()
                      if min(abs(x - c) for c in cand) <= 4)
        self.assertEqual(covered, F(1, 2))
        self.assertEqual(optimal_cover(post, 4, F(4))[0], F(0))
        self.assertEqual(optimal_cover(post, 2, F(3))[0], F(3, 4))


class TestAliasChannel(unittest.TestCase):
    def test_clean_alias_risks_exact(self):
        self.assertEqual([alias_bayes_risk(64, 8, k) for k in range(1, 9)],
                         [F(336), F(80), F(36), F(16), F(12), F(8),
                          F(4), F(0)])

    def test_zero_risk_iff_k_times_m_at_least_n(self):
        for m in (2, 4, 8, 16, 32):
            for k in (1, 2, 4, 8, 16, 32):
                self.assertEqual(alias_bayes_risk(64, m, k) == 0,
                                 k * m >= 64, (m, k))

    def test_residue_almost_worthless_at_fixed_k(self):
        # k=1: m=1 -> 1365/4, m=8 -> 336, m=16 -> 320
        self.assertEqual(alias_bayes_risk(64, 1, 1), F(1365, 4))
        self.assertEqual(alias_bayes_risk(64, 8, 1), F(336))
        self.assertEqual(alias_bayes_risk(64, 16, 1), F(320))

    def test_topk_and_lifts_catastrophic(self):
        self.assertEqual(alias_bayes_risk(64, 8, 4, strategy="topk"), F(240))
        self.assertEqual(alias_bayes_risk(64, 8, 4, strategy="lifts"), F(240))
        self.assertEqual(alias_bayes_risk(64, 8, 4), F(16))

    def test_lloyd_reaches_oracle_on_alias(self):
        post = alias_posterior(64, 8, 0)
        for k in range(1, 9):
            self.assertEqual(list_risk(post, lloyd_list(post, k)),
                             optimal_list(post, k)[0])

    def test_noisy_alias_risk_increases_with_p(self):
        for k in (1, 2, 4, 8):
            risks = [alias_bayes_risk(64, 8, k, p_flip=p)
                     for p in (F(0), F(1, 10), F(1, 2), F(9, 10))]
            self.assertEqual(risks, sorted(risks))

    def test_pigeonhole_bound_valid_but_loose(self):
        for k in range(1, 8):
            bound = covering_lower_bound(8, F(8), k)
            self.assertLessEqual(bound, alias_bayes_risk(64, 8, k))
        self.assertEqual(covering_lower_bound(8, F(8), 1), F(14))
        # bound/oracle rises to exactly 1/2 for k >= 4
        for k in (4, 5, 6, 7):
            self.assertEqual(covering_lower_bound(8, F(8), k),
                             alias_bayes_risk(64, 8, k) / 2)

    def test_posterior_sums_to_one(self):
        post = alias_posterior(64, 8, 3, p_flip=F(1, 5))
        self.assertEqual(sum(post.values()), F(1))


class TestLockChannel(unittest.TestCase):
    def test_endpoints(self):
        self.assertEqual(lock_bayes_risk(32, 1, F(0)), F(0))
        self.assertEqual(lock_bayes_risk(32, 1, F(1)), F(341, 4))
        self.assertEqual(lock_bayes_risk(32, 2, F(1)), F(85, 4))
        self.assertEqual(lock_bayes_risk(32, 8, F(1)), F(5, 4))

    def test_list_eliminates_threshold(self):
        half = F(32 * 32 - 1, 24)
        self.assertGreater(lock_bayes_risk(32, 1, F(1, 2)), half)
        for k in (2, 4, 8):
            self.assertLess(lock_bayes_risk(32, k, F(1)), half)

    def test_posterior(self):
        post = lock_posterior(8, 3, F(1, 4))
        self.assertEqual(sum(post.values()), F(1))
        self.assertGreater(post[F(3)], post[F(0)])


class TestDimensionAndGaussian(unittest.TestCase):
    def test_cube_grid_risk_formula(self):
        for d in range(1, 5):
            for r in range(1, 5):
                self.assertEqual(cube_grid_risk(d, r), F(d, 12 * r * r))
        # k = r^d points: risk = (d/12) k^{-2/d}
        self.assertEqual(cube_grid_risk(2, 4), F(1, 96))

    def test_allocation(self):
        self.assertEqual(allocation_risk(1, 8), (F(1, 768), (8,)))
        self.assertEqual(allocation_risk(2, 4)[0], F(1, 24))
        self.assertEqual(allocation_risk(4, 64), (F(7, 144), (2, 3, 3, 3)))
        # more candidates never hurt; higher dimension hurts at fixed k
        for d in range(1, 5):
            risks = [allocation_risk(d, k)[0] for k in (1, 2, 4, 8, 16, 64)]
            self.assertEqual(risks, sorted(risks, reverse=True))
        self.assertLess(allocation_risk(1, 16)[0],
                        allocation_risk(4, 16)[0])

    def test_gaussian_dk(self):
        self.assertEqual(gaussian_quantizer(1)[0], 1.0)
        d2, pts2 = gaussian_quantizer(2)
        self.assertAlmostEqual(d2, 1 - 2 / math.pi, places=5)
        self.assertAlmostEqual(pts2[1], math.sqrt(2 / math.pi), places=3)
        ds = [gaussian_quantizer(k)[0] for k in range(1, 9)]
        self.assertEqual(ds, sorted(ds, reverse=True))
        # k^2 D_k increases toward the Panter-Dite constant from below
        scaled = [(k + 1) ** 2 * d for k, d in enumerate(ds)]
        self.assertEqual(scaled, sorted(scaled))
        self.assertLess(scaled[-1], math.sqrt(3) * math.pi / 2)


class TestBoundsAndCrt(unittest.TestCase):
    def test_discrete_entropy_bound_not_scale_covariant(self):
        post = {F(1, 10) * i: F(1, 8) for i in range(8)}
        self.assertAlmostEqual(entropy_bits(post), 3.0)
        self.assertLess(float(optimal_list(post, 1)[0]),
                        entropy_power_style_bound(post, 1))
        point = {F(0): F(1)}
        self.assertEqual(optimal_list(point, 1)[0], F(0))
        self.assertGreater(entropy_power_style_bound(point, 1), 0)

    def test_crt(self):
        counts = crt_alias_count(60, [4, 3, 5])
        self.assertEqual(len(counts), 60)
        self.assertTrue(all(v == 1 for v in counts.values()))
        self.assertEqual(crt_bayes_risk(60, [4, 3, 5], 1), F(0))
        self.assertEqual(crt_bayes_risk(60, [6, 5], 2), F(0))
        self.assertEqual(crt_bayes_risk(60, [6, 5], 1), F(225))

    def test_randomisation_never_helps(self):
        post = normalize({F(0): F(3), F(3): F(2), F(7): F(1), F(9): F(2)})
        lists = list(combinations([F(i) for i in range(10)], 2))
        risks = [list_risk(post, list(c)) for c in lists]
        best = min(risks)
        # integer-grid lists cannot reach the fractional oracle centres
        self.assertEqual(best, F(7, 4))
        self.assertGreater(best, optimal_list(post, 2)[0])
        for r1 in risks:
            for r2 in risks:
                self.assertGreaterEqual((r1 + r2) / 2, best)

    def test_two_point(self):
        post = {F(-4): F(1, 4), F(4): F(3, 4)}
        self.assertEqual(optimal_list(post, 1)[0], F(12))
        self.assertEqual(optimal_list(post, 2)[0], F(0))


if __name__ == "__main__":
    unittest.main()
