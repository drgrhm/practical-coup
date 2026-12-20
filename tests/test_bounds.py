import math
import unittest
from decimal import Decimal, localcontext

from bounds import gamma, kl, kl_lower, kl_upper, radius


def reference_kl(p, q):
    """Literal formula in high precision, independent of the float solver."""
    p, q = Decimal(p), Decimal(q)
    if p == q:
        return Decimal(0)
    if q in (0, 1):
        return Decimal("Infinity")
    return sum(x * (x / y).ln() for x, y in ((p, q), (1 - p, 1 - q)) if x)


class TestBounds(unittest.TestCase):
    def test_kl_conventions(self):
        for p in (0, 0.25, 1):
            self.assertEqual(kl(p, p), 0)
            self.assertEqual(kl_lower(p, 0), p)
            self.assertEqual(kl_upper(p, 0), p)
        self.assertEqual(kl(0, 0.5), math.log(2))
        self.assertEqual(kl(1, 0.5), math.log(2))
        for p, q in ((1, 0), (0, 1), (0.2, 0), (0.4, 1)):
            self.assertEqual(kl(p, q), math.inf)

    def test_kl_precision(self):
        with localcontext(prec=90):
            for p, q in ((0.2, 0.7), (0.75, 0.1), (1e-12, 1e-10),
                         (0.5, math.nextafter(0.5, 1.0)), (0.1, 5e-324)):
                with self.subTest(p=p, q=q):
                    expected = float(reference_kl(p, q))
                    self.assertAlmostEqual(kl(p, q), expected, delta=expected * 1e-13)

    def test_endpoints_are_conservative_and_tight(self):
        # KL is monotone on each side of p. Check that the reported endpoint
        # lies outside the exact interval, and a small step inward lies inside.
        with localcontext(prec=90):
            for p in (0.0, 1e-12, 0.001, 0.23, 0.5, 0.9, 1 - 1e-12, 1.0):
                for a in (1e-19, 1e-10, 0.0029578918775212157, 0.2, 10.0):
                    with self.subTest(p=p, a=a):
                        lower, upper = kl_lower(p, a), kl_upper(p, a)
                        self.assertTrue(0 <= lower <= p <= upper <= 1)
                        for bound in (lower, upper):
                            if bound == p:
                                self.assertIn(p, (0, 1))
                                continue
                            inward = min(p, lower + 1e-14) if bound < p else max(p, upper - 1e-14)
                            self.assertGreaterEqual(reference_kl(p, bound), Decimal(a))
                            self.assertLessEqual(reference_kl(p, inward), Decimal(a))

    def test_rare_events(self):
        # The lower endpoint can be representable but far below a fixed grid.
        p, a = 0.01, 2.0
        lower = kl_lower(p, a)
        self.assertTrue(0 < lower < 1e-80)
        with localcontext(prec=130):
            self.assertGreaterEqual(reference_kl(p, lower), Decimal(a))
            self.assertLess(reference_kl(p, lower * (1 + 1e-10)), Decimal(a))
        self.assertEqual(kl_lower(1e-6, 1.0), 0.0)
        self.assertEqual(kl_upper(1 - 1e-6, 1.0), 1.0)

    def test_radius_and_budget(self):
        for n, m, p in ((1, 1, 0), (3, 9, 1), (100, 1234, 7)):
            a = radius(n, m, 2**p, 0.01)
            # The per-tail allocation uses p+1, where p counts doublings.
            target = 0.01 / (36 * n**2 * m**2 * (p + 1)**2)
            self.assertAlmostEqual(math.exp(-m * a), target, delta=target * 5e-14)
            self.assertGreater(radius(n + 1, m, 2**p, 0.01), a)
        self.assertTrue(math.isfinite(radius(10, 5, 2, 5e-324)))

    def test_gamma_clips_and_uses_random_draw_count(self):
        self.assertEqual(gamma(1, 0.01), 1)
        for r in (50, 10000):
            target = 3 * 0.01 / (math.pi**2 * r**2)
            self.assertAlmostEqual(math.exp(-r * gamma(r, 0.01)), target, delta=target * 5e-14)

    def test_invalid_inputs(self):
        for fn, args in ((kl, (-0.2, 0.5)), (kl, (0, math.nan)),
                         (kl_lower, (0.5, -1)), (kl_upper, (1.1, 1)),
                         (radius, (1, 0, 2, 0.1)), (radius, (1, 1, 1, 1)),
                         (gamma, (0, 0.01)), (gamma, (math.nan, 0.01)), (gamma, (1, 0))):
            with self.assertRaises(ValueError):
                fn(*args)
