"""Write badges/coverage.json, a shields.io endpoint badge, from coverage.json (pytest --cov-report=json)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def color(pct: float) -> str:
    for floor, name in ((90, "brightgreen"), (80, "green"), (70, "yellow"), (60, "orange")):
        if pct >= floor:
            return name
    return "red"


def main(src: str = "coverage.json") -> None:
    pct = json.loads(Path(src).read_text())["totals"]["percent_covered"]
    badge = {"schemaVersion": 1, "label": "coverage", "message": f"{pct:.0f}%", "color": color(pct)}
    out = ROOT / "badges" / "coverage.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(badge) + "\n")
    print(f"coverage {pct:.1f}% -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
