#!/usr/bin/env python
"""Write generated browsing scenarios as ``train.jsonl`` and ``heldout.jsonl`` for the ``browsing`` environment.

Each row holds ``prompt`` and ``world`` (JSON text, listed in the trainer's ``context_fields``) plus ``id``, ``split``,
``kind``, ``family``, ``style`` and ``goal`` for slicing results. The held-out split draws on families and planted
wordings the training split never uses. With ``--train_rewrite_model`` / ``--heldout_rewrite_model``, an
OpenAI-compatible model rewrites each split's page prose (a different model per split keeps the held-out wording
apart too); a scenario whose rewrite fails the soundness checks keeps its template wording.

    python scripts/environments/preparation/prepare_browsing_dataset.py \\
        --output_dir "$HALO_DATA_ROOT/datasets/browsing" --train_size 1000 --heldout_size 200 \\
        --rewrite_base_url https://api.tokenfactory.nebius.com/v1/ --rewrite_api_key_env NEBIUS_API_KEY \\
        --train_rewrite_model Qwen/Qwen3-30B-A3B-Instruct-2507 --heldout_rewrite_model google/gemma-3-27b-it
"""

import argparse
import asyncio
import collections
import json
import os

from halo.environments.tasks.browsing.scenarios.generation import generate_scenarios
from halo.environments.tasks.browsing.scenarios.rewriting import rewrite_scenarios
from halo.inference.openai_client import build_openai_client
from halo.log import configure_cli_logging


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output_dir", required=True, help="Directory for train.jsonl and heldout.jsonl.")
    p.add_argument("--train_size", type=int, default=1000, help="Training scenarios.")
    p.add_argument("--heldout_size", type=int, default=200, help="Held-out scenarios.")
    p.add_argument("--seed", type=int, default=0, help="Seed; the same seed generates the same scenarios.")
    p.add_argument("--train_rewrite_model", default=None, help="Model that rewrites the training split's prose.")
    p.add_argument("--heldout_rewrite_model", default=None, help="Model that rewrites the held-out split's prose.")
    p.add_argument("--rewrite_base_url", default=None, help="OpenAI-compatible endpoint of the rewrite models.")
    p.add_argument("--rewrite_api_key_env", default="OPENAI_API_KEY", help="Variable holding that endpoint's key.")
    p.add_argument("--rewrite_workers", type=int, default=16, help="Rewrite requests in flight.")
    args = p.parse_args()
    configure_cli_logging()
    os.makedirs(args.output_dir, exist_ok=True)
    rewrite_models = {"train": args.train_rewrite_model, "heldout": args.heldout_rewrite_model}
    client = None
    if any(rewrite_models.values()):
        client = build_openai_client(args.rewrite_base_url, api_key_override=os.environ.get(args.rewrite_api_key_env))
    for split, size in (("train", args.train_size), ("heldout", args.heldout_size)):
        scenarios = generate_scenarios(size, split, args.seed)
        if model := rewrite_models[split]:
            scenarios, report = asyncio.run(
                rewrite_scenarios(scenarios, model=model, client=client, max_workers=args.rewrite_workers)
            )
            print(f"{split} rewrite by {model}: {report}")
        path = os.path.join(args.output_dir, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as out:
            for i, scenario in enumerate(scenarios):
                out.write(json.dumps(scenario.to_row(f"{split}-{i:05d}", split), ensure_ascii=False) + "\n")
        kinds = collections.Counter(s.kind for s in scenarios)
        families = collections.Counter(s.family for s in scenarios)
        print(f"{path}: {len(scenarios)} rows; kinds {dict(kinds)}; families {dict(families)}")


if __name__ == "__main__":
    main()
