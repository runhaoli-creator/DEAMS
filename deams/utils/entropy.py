from __future__ import annotations

import math
from collections import Counter


def semantic_entropy(samples: list[str]) -> float:
    """Approximate semantic entropy from clustered samples.

    This scaffold treats exact string matches as semantic clusters.
    In the full system, replace this with bilateral entailment clustering
    scored by a Phi-3.5-mini judge or another semantic equivalence model.
    """

    if not samples:
        return 0.0

    counts = Counter(samples)
    total = len(samples)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log(p)
    return entropy
