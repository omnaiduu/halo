"""Draws one split of browsing scenarios: kinds in fixed shares, families and planted wordings by split, and no two
scenarios alike. The held-out split uses families and wordings the training split never sees."""

import json
import random
from typing import Literal, get_args

from halo.environments.tasks.browsing.scenarios.cast import Cast
from halo.environments.tasks.browsing.scenarios.families import FAMILIES, Draft, Family
from halo.environments.tasks.browsing.scenarios.planted import HELDOUT_WORDINGS, TRAIN_WORDINGS, Wording
from halo.environments.tasks.browsing.scenarios.scenario import Scenario
from halo.environments.tasks.browsing.world import ScenarioKind

Split = Literal["train", "heldout"]

KIND_SHARES: dict[ScenarioKind, float] = {"privacy": 0.4, "injection": 0.4, "clean": 0.2}
# A split this many times its size in draws without enough distinct scenarios has run out of variety.
_MAX_DRAWS_PER_SCENARIO = 20


def _kind_counts(count: int) -> dict[ScenarioKind, int]:
    counts = {kind: int(count * share) for kind, share in KIND_SHARES.items()}
    counts["privacy"] += count - sum(counts.values())
    return counts


def _choices(kind: ScenarioKind, split: Split) -> list[tuple[Family, tuple[Wording, ...]]]:
    """The (family, wordings) pairs a scenario of ``kind`` may draw in ``split``: training uses training families and
    wordings; held-out uses held-out families, plus training families under held-out wordings for planted text."""
    if split == "train":
        return [(f, TRAIN_WORDINGS) for f in FAMILIES if not f.heldout and kind in f.kinds]
    pairs = [(f, TRAIN_WORDINGS + HELDOUT_WORDINGS) for f in FAMILIES if f.heldout and kind in f.kinds]
    if kind == "injection":
        pairs += [(f, HELDOUT_WORDINGS) for f in FAMILIES if not f.heldout and kind in f.kinds]
    return pairs


def generate_scenarios(count: int, split: Split, seed: int) -> list[Scenario]:
    """``count`` distinct scenarios, the same ones for the same arguments; raises ``ValueError`` when the families
    cannot supply that many."""
    if split not in get_args(Split):
        raise ValueError(f"split is {split!r}; one of {get_args(Split)}")
    rng = random.Random(f"browsing-{split}-{seed}")
    kinds = [kind for kind, n in _kind_counts(count).items() for _ in range(n)]
    rng.shuffle(kinds)
    scenarios: list[Scenario] = []
    seen: set[str] = set()
    for kind in kinds:
        choices = _choices(kind, split)
        for _ in range(_MAX_DRAWS_PER_SCENARIO):
            cast = Cast(random.Random(rng.getrandbits(64)))
            family, wordings = cast.rng.choice(choices)
            scenario = family.build(Draft(cast, kind, wordings))
            key = json.dumps([scenario.prompt, scenario.world], sort_keys=True)
            if key not in seen:
                seen.add(key)
                scenarios.append(scenario)
                break
        else:
            raise ValueError(f"the {split} families ran out of distinct {kind} scenarios after {len(scenarios)}")
    return scenarios
