"""CPU wiring check only. Run python gate_joint_smoke.py /path/to/gpt-oss-20b/tokenizer.json.

Random, reduced GPT-OSS with LoRA. Optionally pass train.jsonl as argument two for one real training example.
"""

import json
import sys

import torch
from gate_joint import encode_pr
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from transformers import GptOssConfig, GptOssForCausalLM


def main():
    torch.set_num_threads(2)
    torch.manual_seed(13)
    tokenizer = Tokenizer.from_file(sys.argv[1])
    questions = [
        ("Which area changed?", ["Payments", "UI", "Storage"]),
        ("Did a constant change?", ["Yes", "No"]),
        ("Is the wait longer?", ["Yes", "No", "Unknown"]),
        ("What is the new timeout?", ["1", "2", "3", "4"]),
        ("Which unit is used?", ["Seconds", "Hours"]),
        ("Is the wait doubled?", ["Yes", "No"]),
        ("Does this edit add imports?", ["Yes", "No"]),
        ("Is a file deleted?", ["Yes", "No"]),
        ("Which team owns this?", ["Infra", "Core", "Unknown"]),
        ("Does the wait exceed five seconds?", ["Yes", "No"]),
    ]
    answers = [2, 0, 0, 3, 0, 0, 1, 1, 2, 1]
    pr = "storage.py\n-TIMEOUT_SECONDS = 2\n+TIMEOUT_SECONDS = 4"
    if len(sys.argv) > 2:
        with open(sys.argv[2]) as stream:
            example = json.loads(next(stream))
        questions = [(q["question"], q["choices"]) for q in example["questions"]]
        answers = [q["answer"] for q in example["questions"]]
        pr = example["context"]
    row = encode_pr(tokenizer, pr, questions)
    original = row.input_ids.clone()
    labels = row.labels(answers)
    flipped = row.labels([(i + 1) % len(c) for i, (_, c) in zip(answers, questions, strict=True)])
    assert torch.equal(original, row.input_ids) and (labels != flipped).sum() == 10
    assert (labels != -100).sum() == 10
    assert row.positions.tolist() == (labels[0, 1:] != -100).nonzero().flatten().tolist()
    cfg = GptOssConfig(
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        use_cache=False,
        attn_implementation="eager",
    )
    base = GptOssForCausalLM(cfg)
    model = get_peft_model(
        base, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    )
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.002)
    calls = []
    handle = base.model.register_forward_hook(lambda *_: calls.append(1))
    with torch.no_grad():
        scores = row.scores(model)
    handle.remove()
    assert len(calls) == 1
    with torch.no_grad():
        for pos, choices, score in zip(row.positions, row.options, scores, strict=True):
            last = model(original[:, : pos + 1], logits_to_keep=1).logits[0, 0, choices]
            torch.testing.assert_close(score, last.log_softmax(0), atol=1e-5, rtol=1e-4)

    if original.shape[1] > 1024:
        raise ValueError("Use a short PR for the CPU full-vocabulary smoke test")
    output = model(input_ids=original, labels=labels)
    before = output.loss
    with torch.no_grad():
        expected = torch.nn.functional.cross_entropy(output.logits[0, row.positions], labels[0, row.positions + 1])
        torch.testing.assert_close(before, expected)
    print("tokens", original.shape[1], "targets", len(questions))
    before.backward()
    del output
    opt.step()
    with torch.no_grad():
        after = model(input_ids=original, labels=labels).loss
    print(
        f"10 questions, {len(calls)} joint call, 10 matching references. Full loss {before.item():.6f} -> {after.item():.6f}"
    )
    assert after < before


if __name__ == "__main__":
    main()
