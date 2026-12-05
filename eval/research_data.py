"""Prepare blind model inputs and separate scoring keys for paired QA experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "research"
HF_REV = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
HF_REPO = "datasets/dgslibisey/MuSiQue"
SEED = "42"
HASHES = {
    "musique_ans_v1.0_train.jsonl": "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a",
    "musique_ans_v1.0_dev.jsonl": "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
    "dureader.jsonl": "09d1054f8b2610ffd3f5f0b7710e8c77a58c3afeb90c3da60ffda5ad7e94eedf",
    "multifieldqa_zh.jsonl": "e5b4fd1a437c53c1c9e4e31eda7a259110b06d14be79c3ec455008c11fb9fab5",
}
# Indices in the byte-pinned LongBench files, from multi_agent/evals/longctx_items.jsonl.
OLD_LONG = {"dureader": {2, 4, 5, 7}, "multifieldqa_zh": {0, 1, 2, 3}}
SPLITS = ("development", "test", "transfer")


def _digest(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def _rank(key):
    return hashlib.sha256((SEED + ":" + key).encode()).hexdigest()


def _jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _checked(path, filename):
    if _digest(path) != HASHES[filename]:
        raise ValueError(f"SHA-256 mismatch for {path}, expected {HASHES[filename]}")
    return path


def _download_checked(url, dest, expected=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "dot-agent-research/1"})
    with urllib.request.urlopen(request, timeout=90) as remote:
        with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".partial", delete=False) as out:
            shutil.copyfileobj(remote, out)
            partial = Path(out.name)
    if expected:
        _checked(partial, expected)
    os.replace(partial, dest)
    return dest


def _raw(data_dir, name, sources):
    roots = [data_dir / "raw", *sources]
    sibling = ROOT.parent / "multi_agent"
    roots.extend([sibling / "runs/research/data/raw", sibling / "data/longbench/data"])
    for folder in roots:
        candidate = folder / name
        if candidate.is_file():
            return _checked(candidate, name)
    dest = data_dir / "raw" / name
    if name.startswith("musique_"):
        errors = []
        for domain in ("huggingface.co", "hf-mirror.com"):
            url = f"https://{domain}/{HF_REPO}/resolve/{HF_REV}/{name}"
            try:
                return _download_checked(url, dest, name)
            except OSError as exc:
                errors.append(str(exc))
        raise RuntimeError(f"Unable to download {name}: {errors}")
    archive = dest.parent / "longbench.zip"
    if not archive.is_file():
        _download_checked("https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip", archive)
    with zipfile.ZipFile(archive) as bundle:
        with bundle.open("data/" + name) as source:
            data = source.read()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"LongBench archive contains an unexpected version of {name}")
    _publish(dest, data)
    return dest


def _publish(path, content):
    """Identical reruns reuse outputs; write complete bytes before publication."""
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Frozen artifact differs: {path}. Use a fresh output directory.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".partial") as out:
        out.write(content)
        tmp = out.name
    os.replace(tmp, path)


def _musique(raw, split, per_hop, seen_questions):
    groups = defaultdict(list)
    for row in _jsonl(raw):
        if row["answerable"]:
            topology = row["id"].split("__")[0]
            hops = len(row["question_decomposition"])
            if hops != int(topology[0]):
                raise ValueError(f"Unexpected hop count for {row['id']}")
            groups[hops, topology].append((_rank(row["id"]), row["id"], row["question"].casefold().strip()))

    selected = set()
    for hops in (2, 3, 4):
        shapes = sorted(t for h, t in groups if h == hops)
        queues = [iter(sorted(groups[hops, t])) for t in shapes]
        for slot in range(per_hop):
            for _, identity, question in queues[slot % len(shapes)]:
                if question not in seen_questions and identity not in selected:
                    selected.add(identity)
                    seen_questions.add(question)
                    break
            else:
                raise ValueError(f"Insufficient distinct {hops}-hop items")

    pairs = []
    for row in _jsonl(raw):
        if row["id"] not in selected:
            continue
        evidence = {f"P{p['idx']}": p["title"] + "\n" + p["paragraph_text"] for p in row["paragraphs"]}
        item = dict(id=row["id"], dataset="musique", split=split, question=row["question"], evidence=evidence)
        decomposition = row["question_decomposition"]
        truth = dict(id=row["id"], dataset="musique", split=split, answers=[row["answer"], *row["answer_aliases"]],
                     support_ids=[f"P{p['idx']}" for p in row["paragraphs"] if p["is_supporting"]],
                     decomposition=decomposition, hops=len(decomposition), topology=row["id"].split("__")[0])
        pairs.append((item, truth))
    if len(pairs) != 3 * per_hop:
        raise ValueError(f"Unexpected selected item count in {split}")
    return pairs


def _passages(context, size=900):
    """Preserve every character; prefer paragraph boundaries for Chinese retrieval."""
    parts = {}
    start = 0
    while start < len(context):
        end = min(start + size, len(context))
        if end < len(context):
            newline = context.rfind("\n", start + size // 2, end)
            if newline >= 0:
                end = newline + 1
        parts[f"P{len(parts)}"] = context[start:end]
        start = end
    return parts


def _longbench(raw, dataset):
    rows = list(_jsonl(raw))
    excluded = {rows[i]["input"].strip() for i in OLD_LONG[dataset]}
    ranked = sorted(rows, key=lambda r: _rank(dataset + ":" + r["_id"]))
    pairs = []
    for row in ranked:
        question = row["input"].strip()
        if question in excluded:
            continue
        excluded.add(question)
        identity = dataset + ":" + row["_id"]
        item = dict(id=identity, dataset=dataset, split="transfer", question=question, evidence=_passages(row["context"]))
        truth = dict(id=identity, dataset=dataset, split="transfer", answers=row["answers"], support_ids=[],
                     decomposition=[], hops=None, topology=None)
        pairs.append((item, truth))
        if len(pairs) == 50:
            return pairs
    raise ValueError(f"Insufficient {dataset} records after exclusions")


def prepare(data_dir=DEFAULT_DATA_DIR, *, source_dirs=()):
    """Fetch or reuse byte-pinned source files, then publish deterministic lists."""
    base = Path(data_dir)
    raw = {name: _raw(base, name, [Path(p) for p in source_dirs]) for name in HASHES}
    seen = set()
    dev = _musique(raw["musique_ans_v1.0_train.jsonl"], "development", 40, seen)
    test = _musique(raw["musique_ans_v1.0_dev.jsonl"], "test", 100, seen)
    transfer = [pair for dataset in OLD_LONG for pair in _longbench(raw[dataset + ".jsonl"], dataset)]
    all_ids = [item["id"] for item, _ in dev + test + transfer]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Duplicate item IDs across experiment splits")
    manifest = {
        "seed": SEED, "musique_official": "https://github.com/StonyBrookNLP/musique",
        "musique_source": f"https://huggingface.co/{HF_REPO}/tree/{HF_REV}",
        "longbench_source": "https://huggingface.co/datasets/THUDM/LongBench",
        "sources_sha256": HASHES, "excluded_longbench_indices": {k: sorted(v) for k, v in OLD_LONG.items()},
        "splits": {},
    }
    for split, pairs in zip(SPLITS, (dev, test, transfer)):
        pairs.sort(key=lambda pair: _rank("order:" + pair[0]["id"]))
        info = {"count": len(pairs), "datasets": dict(Counter(x[0]["dataset"] for x in pairs)),
                "topologies": dict(Counter(x[1]["topology"] for x in pairs if x[1]["topology"]))}
        for index, role in enumerate(("inputs", "gold")):
            buf = "".join(json.dumps(p[index], ensure_ascii=False) + "\n" for p in pairs).encode("utf-8")
            _publish(base / role / f"{split}.jsonl", buf)
            info[f"{role}_sha256"] = hashlib.sha256(buf).hexdigest()
        manifest["splits"][split] = info
    _publish(base / "manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return manifest


def _load(split, data_dir, role):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split!r}")
    base = Path(data_dir)
    path = base / role / f"{split}.jsonl"
    spec = json.loads((base / "manifest.json").read_text(encoding="utf-8"))["splits"][split]
    if _digest(path) != spec[f"{role}_sha256"]:
        raise ValueError(f"Frozen {role} do not match manifest for {split}")
    return list(_jsonl(path))


def load_items(split, data_dir=DEFAULT_DATA_DIR):
    return _load(split, data_dir, "inputs")


def load_gold(split, data_dir=DEFAULT_DATA_DIR):
    return {row["id"]: row for row in _load(split, data_dir, "gold")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--source-dir", type=Path, action="append", default=[])
    opts = parser.parse_args()
    print(json.dumps(prepare(opts.data_dir, source_dirs=opts.source_dir), indent=2))
