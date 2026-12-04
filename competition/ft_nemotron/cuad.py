"""CUAD v1 contracts for the nine clause types of the ft-nemotron entry, in FarseenSh/contract-extraction's splits.

Usage: python competition/ft_nemotron/cuad.py <out_dir>
Downloads CUAD_v1.json (CC BY 4.0, The Atticus Project) from its Hugging Face copy, checks its SHA-256, and writes
<out_dir>/{test,calib,train}.jsonl and <out_dir>/categories.json. Each cell holds the same gold spans and offsets as that
harness's data/v1 rows, in offset order.
"""

import hashlib
import json
import os
import re
import sys
import urllib.request

CUAD_URL = "https://huggingface.co/datasets/theatticusproject/cuad/resolve/main/CUAD_v1/CUAD_v1.json"
CUAD_SHA256 = "ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae"
CATEGORIES = (
    "License Grant",
    "Cap On Liability",
    "Audit Rights",
    "Revenue/Profit Sharing",
    "Exclusivity",
    "Effective Date",
    "Insurance",
    "Minimum Commitment",
    "Anti-Assignment",
)
SPLITS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits.json")
_CATEGORY_RE = re.compile(r'related to "(.+?)"')
_DETAILS_RE = re.compile(r"Details:\s*(.+)$", re.S)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_cuad(path):
    """Make `path` hold CUAD_v1.json with the pinned SHA-256, downloading it if absent; raises on a mismatch."""
    if not os.path.exists(path):
        partial = path + ".partial"
        urllib.request.urlretrieve(CUAD_URL, partial)
        os.replace(partial, path)
    found = _sha256(path)
    if found != CUAD_SHA256:
        raise ValueError(f"{path} has SHA-256 {found}, expected {CUAD_SHA256}: delete it and download again")
    return path


def load_contracts(cuad_path):
    """Return (contracts, descriptions): one row per contract with its verbatim gold spans per clause type."""
    with open(cuad_path, encoding="utf-8") as f:
        docs = json.load(f)["data"]
    descriptions = {}
    contracts = []
    for doc in docs:
        if len(doc["paragraphs"]) != 1:
            raise ValueError(f"expected one paragraph per contract: {doc['title']!r}")
        para = doc["paragraphs"][0]
        text = para["context"]
        gold = {c: [] for c in CATEGORIES}
        offsets = {c: [] for c in CATEGORIES}
        for qa in para["qas"]:
            match = _CATEGORY_RE.search(qa["question"])
            category = match.group(1) if match else qa["id"].rsplit("__", 1)[-1]
            if category not in gold:
                continue
            details = _DETAILS_RE.search(qa["question"])
            if details:
                descriptions.setdefault(category, details.group(1).strip())
            for answer in qa["answers"]:
                raw, start = answer["text"], answer["answer_start"]
                if text[start : start + len(raw)] != raw:
                    raise ValueError(f"answer_start does not index the span: {doc['title']!r} / {category}")
                lead = len(raw) - len(raw.lstrip())
                span = raw.strip()
                if span and span not in gold[category]:
                    gold[category].append(span)
                    offsets[category].append([start + lead, start + lead + len(span)])
        for category in CATEGORIES:
            pairs = sorted(zip(offsets[category], gold[category], strict=True))
            offsets[category] = [list(o) for o, _ in pairs]
            gold[category] = [span for _, span in pairs]
        title = doc["title"].strip()
        contracts.append(
            {
                "contract_id": hashlib.sha1(title.encode("utf-8")).hexdigest()[:12],
                "title": title,
                "text": text,
                "gold": gold,
                "gold_offsets": offsets,
            }
        )
    contracts.sort(key=lambda c: c["contract_id"])
    if len({c["contract_id"] for c in contracts}) != len(contracts):
        raise ValueError("contract_id collision")
    missing = [c for c in CATEGORIES if c not in descriptions]
    if missing:
        raise ValueError(f"no CUAD description found for {missing}")
    return contracts, descriptions


def split_contracts(contracts):
    """Assign each contract to test, calib or train by the ids in splits.json; raises if an id is absent.

    Train leaves out the contracts splits.json lists as near-duplicates of a test or calib contract."""
    with open(SPLITS_PATH, encoding="utf-8") as f:
        splits = json.load(f)
    by_id = {c["contract_id"]: c for c in contracts}
    held = {name: set(splits[name]) for name in ("test", "calib", "train_excluded")}
    absent = set().union(*held.values()) - by_id.keys()
    if absent or held["test"] & held["calib"]:
        raise ValueError(f"splits.json names {len(absent)} unknown ids or overlaps test with calib")
    return {
        "test": [c for c in contracts if c["contract_id"] in held["test"]],
        "calib": [c for c in contracts if c["contract_id"] in held["calib"]],
        "train": [c for c in contracts if c["contract_id"] not in set().union(*held.values())],
    }


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    contracts, descriptions = load_contracts(ensure_cuad(os.path.join(out_dir, "CUAD_v1.json")))
    for name, rows in split_contracts(contracts).items():
        with open(os.path.join(out_dir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} contracts")
    with open(os.path.join(out_dir, "categories.json"), "w", encoding="utf-8") as f:
        json.dump([{"name": c, "description": descriptions[c]} for c in CATEGORIES], f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1])
