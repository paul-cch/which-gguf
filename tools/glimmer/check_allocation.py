"""Verify the allocation algorithm against an exhaustive search on small cases."""

import itertools
import math
import random

from allocate import BLOCK_BYTES, allocate


def check(trial, rng):
    kinds = list(BLOCK_BYTES)[trial % 2 :]
    groups = {}
    for i in range(1 + trial % 6):
        name = "mm.0" if i == 0 else f"v.blk.{i}"
        blocks = rng.randrange(1, 8)
        groups[name] = {
            k: (blocks * BLOCK_BYTES[k], rng.random() * 0.13) for k in kinds
        }
    options = [kinds[-2:]] + [kinds] * (len(groups) - 1)

    def cost(formats):
        return sum(
            scores[k][0] for k, scores in zip(formats, groups.values(), strict=True)
        )

    def loss(formats):
        return math.fsum(
            scores[k][1] * math.sqrt(scores[k][0] // BLOCK_BYTES[k])
            for k, scores in zip(formats, groups.values(), strict=True)
        )

    low = cost([k[0] for k in options])
    budget = rng.randint(low, cost([k[-1] for k in options]))
    found = allocate(groups, budget, kinds)
    picked = [found[name] for name in groups]
    expected = min(loss(z) for z in itertools.product(*options) if cost(z) <= budget)
    if cost(picked) > budget or not math.isclose(loss(picked), expected, rel_tol=1e-12):
        raise AssertionError(
            f"Allocation differs from exhaustive search in trial {trial}"
        )
    try:
        allocate(groups, low - 1, kinds)
    except ValueError:
        return
    raise AssertionError("Accepted an infeasible budget")


if __name__ == "__main__":
    rng = random.Random(479)
    for trial in range(160):
        check(trial, rng)
    print(
        "160 small problems agree with exhaustive search and reject infeasible budgets."
    )
