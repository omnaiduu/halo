"""The shipped environmental-GRPO examples, each read into the ``EnvironmentConfig`` its trainer builds."""

from pathlib import Path

import yaml

from halo.configs.grpo_environmental import EnvironmentConfig
from tests.common.repo import REPO_ROOT

ENV_EXAMPLES_ROOT = REPO_ROOT / "examples" / "grpo" / "environmental"


def environment_config(config: Path) -> EnvironmentConfig:
    """The example's ``EnvironmentConfig``, built from the raw YAML's environment fields alone: its
    ``to_env_config()`` carries the reward terms and turn cap a run hands the environment."""
    raw = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    fields = set(EnvironmentConfig.__dataclass_fields__)
    return EnvironmentConfig(**{key: value for key, value in raw.items() if key in fields})
