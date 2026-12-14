"""Check every gold range in data/questions.jsonl against the repo at its pinned commit.

Usage: python scripts/check_questions.py [data/questions.jsonl]
"""
import json
import sys
from pathlib import Path

from repolens.evals.localize import checkout_index


def main(path: str = "data/questions.jsonl") -> int:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    cache = Path.home() / ".cache" / "repolens" / "check"
    problems = []
    for r in rows:
        idx = checkout_index(r["repo"], r["commit"], cache, None, "", None)
        for g in r["gold"]:
            lines = idx.file_lines.get(g["path"])
            if lines is None:
                problems.append(f"{r['id']}: no file {g['path']}")
            elif g["end"] > len(lines):
                problems.append(f"{r['id']}: {g['path']}:{g['start']}-{g['end']} past end ({len(lines)} lines)")
    for p in problems:
        print(p)
    print(f"{len(rows)} questions {'OK' if not problems else f'with {len(problems)} problems'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
