"""95% Wilson interval for a proportion, and x offsets so series' error bars don't overlap."""
from math import sqrt


def wilson(hits, n, z=1.96):
    if n == 0:
        return float('nan'), float('nan')
    p, d = hits / n, 1 + z * z / n
    center, half = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return center - half, center + half


def offsets(count, width=0.36):
    return [0.0] if count == 1 else [(i - (count - 1) / 2) * width / (count - 1) for i in range(count)]
