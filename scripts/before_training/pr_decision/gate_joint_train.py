"""Build a Halo SFT dataset and recipe without launching training.

From the repo root in the Halo environment:
    python scripts/before_training/pr_decision/gate_joint_train.py train.jsonl validation.jsonl /data/joint
    python scripts/training/sft.py /data/joint/train.yaml

Supply disjoint JSONL splits. Each row has context (PR text) and questions, each
with question, choices (ordered strings) and answer (zero-based index).
The normal causal LM loss sees only answer slots and scores the full vocabulary.
"""

import argparse
import json
from pathlib import Path

import yaml
from gate_joint import encode_pr

PILOT = Path(__file__).resolve().parents[3] / "examples/sft/gptoss/gpt-oss-20b-pr-gate-lora.yaml"


def encode_row(tokenizer, row, limit):
    qs = row["questions"]
    decisions = encode_pr(tokenizer, row["context"], [(q["question"], q["choices"]) for q in qs], limit)
    labels = decisions.labels([q["answer"] for q in qs])
    ids = decisions.input_ids[0].tolist()
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels[0].tolist()}


def rows(path, tokenizer, limit):
    with path.open() as f:
        for number, line in enumerate(f, 1):
            try:
                yield encode_row(tokenizer, json.loads(line), limit)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
        if f.tell() == 0:
            raise ValueError(f"Empty input: {path}")


def recipe(output):
    config = yaml.safe_load(PILOT.read_text())
    for key in (
        "chat_template",
        "force_chat_template",
        "assistant_message_template",
        "conversation_field",
        "test_size",
    ):
        config.pop(key)
    # Already tokenized: no chat rendering or span masking. The TRL collator keeps explicit labels.
    config.update(
        # Halo recognizes preprocessed metadata only for a scalar path. A list selects raw chat loading.
        dataset=str(output / "dataset"),
        output_dir=str(output / "adapter"),
        train_on_completions_only=False,
        packing=False,
        padding_free=False,
        save_steps=10,
        save_only_model=False,
        save_total_limit=2,
    )
    return config


def prepare(train, validation, output, tokenizer):
    from datasets import Dataset, DatasetDict  # noqa: PLC0415

    from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata  # noqa: PLC0415
    from halo.data.preprocessed.shard_index import write_stamped_sidecar  # noqa: PLC0415
    from halo.data.sources.paths import METADATA_FILE  # noqa: PLC0415

    seen = set()
    for path in (train, validation):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = row["repo"], int(row["number"])
                if key in seen:
                    raise ValueError(f"Duplicate PR across training or validation: {key}")
                seen.add(key)
    config = recipe(output)
    limit = config["max_length"]
    splits = DatasetDict()
    for split, path in (("train", train), ("test", validation)):
        # Read the current file even when a previous build used the same path.
        splits[split] = Dataset.from_list(list(rows(path, tokenizer, limit)))
    metadata = PreprocessedDatasetMetadata(
        model_name=config["model_name_or_path"],
        tokenizer_vocab_size=len(tokenizer),
        max_length=limit,
        total_train_examples=len(splits["train"]),
        total_test_examples=len(splits["test"]),
        config={"mode": "text", "train_on_completions_only": False, "bos_token": None, "eos_token": None},
    )
    output.mkdir(parents=True, exist_ok=False)
    target = output / "dataset"
    splits.save_to_disk(str(target))
    write_stamped_sidecar(str(target / METADATA_FILE), metadata)
    (output / "train.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, help="Local tokenizer.json")
    parser.add_argument("train", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.train.samefile(args.validation):
        parser.error("Use separate PRs for training and validation")
    root = args.output.resolve()
    if args.tokenizer:
        from transformers import PreTrainedTokenizerFast

        tok = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer))
    else:
        tok = AutoTokenizer.from_pretrained(recipe(root)["model_name_or_path"])
    prepare(args.train, args.validation, root, tok)
