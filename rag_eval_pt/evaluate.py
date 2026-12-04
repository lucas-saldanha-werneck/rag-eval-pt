import json
from pathlib import Path

from .bm25 import BM25
from .metrics import recall_at_k, reciprocal_rank
from .text import tokenize

CONFIGS = {
    "baseline (lowercase only)": dict(fold=False, stop=False, stemming=False),
    "+ accent folding": dict(fold=True, stop=False, stemming=False),
    "+ stopwords": dict(fold=True, stop=True, stemming=False),
    "+ light stemming": dict(fold=True, stop=True, stemming=True),
}


def load_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def evaluate(corpus: list[dict], questions: list[dict], k: int, **tok) -> dict:
    ids = [d["id"] for d in corpus]
    index = BM25([tokenize(d["text"], **tok) for d in corpus])
    recalls, rrs, misses = [], [], []
    for q in questions:
        ranked = [ids[i] for i in index.rank(tokenize(q["question"], **tok))]
        rel = set(q["relevant"])
        r = recall_at_k(ranked, rel, k)
        recalls.append(r)
        rrs.append(reciprocal_rank(ranked, rel))
        if r < 1.0:
            misses.append(q["question"])
    n = len(questions) or 1
    return {"recall": sum(recalls) / n, "mrr": sum(rrs) / n, "misses": misses}


def run_all(corpus_path, questions_path, k: int = 3) -> dict:
    corpus, questions = load_jsonl(corpus_path), load_jsonl(questions_path)
    return {name: evaluate(corpus, questions, k, **cfg) for name, cfg in CONFIGS.items()}


def to_markdown(results: dict, k: int, n_docs: int, n_q: int) -> str:
    lines = [
        f"{n_docs} documents, {n_q} questions, k={k}",
        "",
        f"| Config | Recall@{k} | MRR | Missed |",
        "|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(f"| {name} | {r['recall']:.2f} | {r['mrr']:.2f} | {len(r['misses'])} |")
    lines += flips(results)
    last = list(results.values())[-1]
    if last["misses"]:
        lines += ["", "Still missed by the last config:"] + [f"- {m}" for m in last["misses"]]
    return "\n".join(lines) + "\n"


def flips(results: dict) -> list[str]:
    """Questions that got worse or better between two consecutive configs."""
    out = []
    names = list(results)
    for a, b in zip(names, names[1:]):
        lost = sorted(set(results[b]["misses"]) - set(results[a]["misses"]))
        gained = sorted(set(results[a]["misses"]) - set(results[b]["misses"]))
        for q in lost:
            out.append(f"- {b}: now misses \"{q}\"")
        for q in gained:
            out.append(f"- {b}: now finds \"{q}\"")
    return (["", "Changes between steps:"] + out) if out else []
