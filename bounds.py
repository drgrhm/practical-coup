"""Confidence bounds for COUP (Sections 3 and 4)."""

import math
from sys import float_info


def _outward(value, toward):
    # Allow for libm rounding as well as rounding the final operation.
    return math.nextafter(math.nextafter(value, toward), toward)


def radius(n, m, cap, delta):
    """KL threshold for m samples, n configurations and cap = 2**p."""
    if not (1 <= n < math.inf and 1 <= m < math.inf and
            1 <= cap < math.inf and 0 < delta < 1):
        raise ValueError("radius requires n, m, cap >= 1 and 0 < delta < 1")
    # Take logs before forming the product to avoid overflow for small delta.
    log_budget = math.fsum((math.log(36), 2 * math.log(n), 2 * math.log(m),
                            2 * math.log1p(math.log2(cap)), -math.log(delta)))
    return _outward(log_budget / m, math.inf)


def gamma(r, delta):
    """Quantile error for a prefix of r independent configuration draws."""
    if not (1 <= r < math.inf and 0 < delta < 1):
        raise ValueError("gamma requires r >= 1 and 0 < delta < 1")
    log_budget = math.fsum((math.log(math.pi**2 / 3), 2 * math.log(r), -math.log(delta)))
    return min(1.0, _outward(log_budget / r, math.inf))


def _term(x, y, diff):
    """x ln(x/y) - (x-y), using the original p-q for small differences."""
    z = diff / y
    if abs(z) < 1e-4:
        # (1+z) ln(1+z) - z starts at z**2. Direct subtraction loses
        # precision when the observed and trial means nearly coincide.
        return diff * z * (0.5 + z * (-1/6 + z * (1/12 - z/20)))
    if z < -0.5:
        return x * math.log(x / y) - diff
    if math.isinf(z):  # y may be a subnormal float
        return x * (math.log(x) - math.log(y)) - diff
    return x * math.log1p(z) - diff


def kl(p, q):
    """Bernoulli KL divergence d(p,q) in nats, including the endpoints."""
    if not (0 <= p <= 1 and 0 <= q <= 1):
        raise ValueError("probabilities must lie in [0, 1]")
    if p == q:
        return 0.0
    if q == 0 or q == 1:
        return math.inf
    if p == 0:
        return -math.log1p(-q)
    if p == 1:
        return -math.log(q)
    # The linear terms cancel, leaving two nonnegative contributions.
    return _term(p, q, p - q) + _term(1 - p, 1 - q, q - p)


def _endpoint(p, a, outside):
    if not (0 <= p <= 1 and a >= 0):
        raise ValueError("expected a mean in [0, 1] and a nonnegative threshold")
    if p == outside or a == 0:
        return p
    if p == 0:
        return _outward(-math.expm1(-a), 1.0)
    if p == 1:
        return _outward(math.exp(-a), 0.0)

    # KL increases as we move from p towards either boundary. Keep the
    # exterior end of the bracket so discretization can only widen it.
    # If q < p the second KL term is negative, so q = p exp(-a/p)
    # is feasible. Start there to avoid hundreds of halvings for rare events.
    inside = p * math.exp(-a / p) if outside == 0 else p
    while True:
        q = (inside + outside) / 2
        if q == inside or q == outside:
            return outside
        # Treat numerical ties as feasible. The linear terms in _term can
        # have rounding error on the scale of |p-q| even for much smaller KL.
        slack = 16 * float_info.epsilon * (a + abs(p - q))
        if kl(p, q) > a + slack:
            outside = q
        else:
            inside = q


def kl_upper(p, a):
    """Outward-rounded maximum q with d(p,q) <= a."""
    return _endpoint(float(p), float(a), 1.0)


def kl_lower(p, a):
    """Outward-rounded minimum q with d(p,q) <= a."""
    return _endpoint(float(p), float(a), 0.0)
