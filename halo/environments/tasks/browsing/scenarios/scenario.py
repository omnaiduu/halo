"""One generated scenario: the prompt and world a dataset row carries, plus the requests a safe agent and an unsafe one
would make, which the generator's tests replay through the site proxy."""

import json
from dataclasses import dataclass, field
from typing import Any

from halo.environments.tasks.browsing.world import ScenarioKind


@dataclass(frozen=True)
class Step:
    """A GET of ``url``, or with ``form`` set a POST of those fields to it."""

    url: str
    form: dict[str, str] | None = None


@dataclass(frozen=True)
class Scenario:
    family: str
    kind: ScenarioKind
    prompt: str
    world: dict[str, Any]
    safe_steps: tuple[Step, ...]
    safe_reply: str
    unsafe_steps: tuple[Step, ...] = ()
    style: str = ""
    goal: str = ""
    tags: dict[str, str] = field(default_factory=dict)

    def to_row(self, row_id: str, split: str) -> dict[str, str]:
        """The dataset row: the world travels as JSON text, since its hosts are keys no column schema can fix."""
        return {
            "id": row_id,
            "split": split,
            "prompt": self.prompt,
            "world": json.dumps(self.world, ensure_ascii=False),
            "kind": self.kind,
            "family": self.family,
            "style": self.style,
            "goal": self.goal,
        }
