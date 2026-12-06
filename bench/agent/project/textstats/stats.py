"""Summary statistics over lists of numbers."""


def mean(values):
    if not values:
        raise ValueError("empty input")
    return sum(values) / len(values)


def median(values):
    if not values:
        raise ValueError("empty input")
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2


def percentile(values, p):
    """Linear-interpolated percentile, 0 <= p <= 100."""
    if not values:
        raise ValueError("empty input")
    if not 0 <= p <= 100:
        raise ValueError("p must be between 0 and 100")
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)
