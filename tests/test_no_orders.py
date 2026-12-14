r"""Hard rule 1 check (Master Prompt v2, section 2): no code in this project may import or call a broker's order, GTT or
position-changing API. Runs with pytest or on its own; exit code 1 if anything is found.
    .venv\Scripts\python.exe tests\test_no_orders.py
The forbidden names are assembled from pieces so this file does not match itself.
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = "".join
FORBIDDEN = [J(["place", r"_?", "order"]), J(["modify", r"_?", "order"]), J(["cancel", r"_?", "order"]),
             J(["place", r"_?", "gtt"]), J(["modify", r"_?", "gtt"]), J(["cancel", r"_?", "gtt"]),
             J(["Order", r"Api\b"]), J(["Order", r"ApiV\d"]), J(["Gtt", "Api"]), J(["GTT", "Api"]),
             J([r"PlaceOrder\w*", "Request"]), J(["exit", r"_?", "all", r"_?", "positions"]),
             J(["exit", r"_?", "positions"]), J(["convert", r"_?", "positions"]), J(["submit", r"_?", "order"]),
             J([r"\bkite\.", "place"]), J(["order", r"_?", r"place\b"])]
EXT = {".py", ".js", ".mjs", ".ts", ".html", ".bat", ".ps1"}
SKIP = {".venv", "__pycache__", ".git", "node_modules", "data"}


def scan():
    rx = re.compile("|".join(FORBIDDEN), re.I)
    me = Path(__file__).resolve()
    hits = []
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP]
        for f in files:
            p = Path(root) / f
            if p.suffix.lower() not in EXT or p.resolve() == me:
                continue
            for n, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{p.relative_to(ROOT)}:{n}: {line.strip()[:140]}")
    return hits


def test_no_order_code():
    hits = scan()
    assert not hits, "order / GTT / position-changing code found:\n" + "\n".join(hits)


if __name__ == "__main__":
    found = scan()
    print("\n".join(found) if found else "OK: no order, GTT or position-changing broker calls in the project code")
    sys.exit(1 if found else 0)
