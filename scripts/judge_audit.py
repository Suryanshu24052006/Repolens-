"""Check the claim judge against a human: sample judged claims into a sheet, label them, measure agreement.

    python scripts/judge_audit.py sample results/answering_qwen.jsonl --n 100   # writes results/judge_audit.csv
    # open the CSV, read each claim and its code, put yes or no in the "human" column, save
    python scripts/judge_audit.py score                                        # writes results/judge_audit.md

Only claims the judge actually ruled on (supported / unsupported) are sampled; the sample is stratified so
both verdicts appear, and seeded so it can be redrawn exactly.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from repolens.evals.localize import checkout_index
from repolens.metrics import cohen_kappa

SHEET = Path("results/judge_audit.csv")
REPORT = Path("results/judge_audit.md")
FIELDS = ["n", "question_id", "system", "claim", "citations", "code", "judge", "human"]


def _code(index, citations: list[str], max_lines: int = 40) -> str:
    out = []
    for c in citations:
        path, span = c.rsplit(":", 1)
        start, end = (int(x) for x in span.split("-"))
        lines = index.file_lines.get(path, [])
        end = min(end, start + max_lines - 1, len(lines))
        out.append(f"{path}\n" + "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1)))
    return "\n\n".join(out)


def sample(rows_path: Path, questions_path: Path, n: int, seed: int) -> int:
    questions = {q["id"]: q for q in map(json.loads, questions_path.read_text().splitlines()) if q}
    claims = [(r, c) for r in map(json.loads, rows_path.read_text(encoding="utf-8").splitlines()) if r
              for c in r.get("claims", []) if c["status"] in ("supported", "unsupported")]
    if not claims:
        sys.exit(f"No judged claims in {rows_path}: rerun the benchmark (rows now store each claim's verdict).")
    rng = random.Random(seed)
    by_verdict = {v: [x for x in claims if x[1]["status"] == v] for v in ("supported", "unsupported")}
    picked = []
    for group in by_verdict.values():
        rng.shuffle(group)
        picked += group[: n // 2]
    rng.shuffle(picked)
    cache = Path.home() / ".cache" / "repolens" / "check"
    indexes: dict = {}
    with SHEET.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for i, (row, claim) in enumerate(picked, 1):
            q = questions[row["id"]]
            key = (q["repo"], q["commit"])
            if key not in indexes:
                indexes[key] = checkout_index(q["repo"], q["commit"], cache, None, "", None)
            w.writerow({"n": i, "question_id": row["id"], "system": row["system"], "claim": claim["sentence"],
                        "citations": " ".join(claim["citations"]), "code": _code(indexes[key], claim["citations"]),
                        "judge": "yes" if claim["status"] == "supported" else "no", "human": ""})
    print(f"{len(picked)} claims -> {SHEET}: fill the 'human' column with yes or no, then run: score")
    return 0


def score() -> int:
    rows = [r for r in csv.DictReader(SHEET.open(encoding="utf-8")) if r["human"].strip().lower() in ("yes", "no")]
    if not rows:
        sys.exit(f"No labelled rows in {SHEET} yet.")
    judge = [int(r["judge"] == "yes") for r in rows]
    human = [int(r["human"].strip().lower() == "yes") for r in rows]
    agree = sum(j == h for j, h in zip(judge, human, strict=True)) / len(rows)
    kappa = cohen_kappa(judge, human)
    false_yes = sum(j and not h for j, h in zip(judge, human, strict=True))
    false_no = sum(h and not j for j, h in zip(judge, human, strict=True))
    text = (f"# Claim judge vs human labels\n\n{len(rows)} claims labelled by hand.\n\n"
            f"| Agreement | Cohen's kappa | Judge said supported, human no | Judge said unsupported, human yes |\n"
            f"| --- | --- | --- | --- |\n| {100 * agree:.1f}% | {kappa:.2f} | {false_yes} | {false_no} |\n")
    REPORT.write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("rows", type=Path)
    s.add_argument("--questions", type=Path, default=Path("data/questions.jsonl"))
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--seed", type=int, default=0)
    sub.add_parser("score")
    args = p.parse_args(argv)
    return sample(args.rows, args.questions, args.n, args.seed) if args.cmd == "sample" else score()


if __name__ == "__main__":
    sys.exit(main())
