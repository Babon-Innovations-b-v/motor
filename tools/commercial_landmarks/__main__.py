"""The commercial body's landmark set and centres, started (#16): MyoFullBody's research set with each arm landmark and
joint centre carried to the same bone of the commercial body (`_carry`), written in place as
`motor/landmarks/_table.py`'s COMMERCIAL_LANDMARKS and COMMERCIAL_CENTRES and the measure's COMMERCIAL_CENTRES in
`motor/following/__init__.py`; each arm landmark's carry and surface step printed. A start, run once: level 1 then
tunes the commercial tables' links, trusts and centres in place, and a second run would write over them. Runs in
MOTOR's own Python, from the repository's root:
    .venv/bin/python tools/commercial_landmarks
"""
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _carry  # noqa: E402
from motor import following, run  # noqa: E402
from motor.landmarks import _table  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
TABLE = ROOT / "motor" / "landmarks" / "_table.py"
MEASURE = ROOT / "motor" / "following" / "__init__.py"


def source(name, rows, split=None):
    """`rows` ({name: row}) written as a Python table called `name` as _table.py writes it: a row on one line, or
    on two from its item `split` on."""
    lines = [f"{name} = {{"]
    for key, row in rows.items():
        if split is None:
            lines.append(f"    {key!r}: {row!r},".replace("'", '"'))
        else:
            first, second = (", ".join(repr(item) for item in part) for part in (row[:split], row[split:]))
            lines += [f"    {key!r}: ({first},".replace("'", '"'), f"        {second}),".replace("'", '"')]
    return "\n".join(lines + ["}"])


def tables(folder):
    """The commercial tables carried on the models in `folder`, as their files write them ({file: {name: source}}),
    and each arm landmark's (carry's move, surface's step) in metres."""
    built = _carry.models(folder)
    rows, moves = _carry.landmark_rows(built, _table.RESEARCH_LANDMARKS)
    return {TABLE: {"COMMERCIAL_LANDMARKS": source("COMMERCIAL_LANDMARKS", rows, split=4),
                    "COMMERCIAL_CENTRES": source("COMMERCIAL_CENTRES",
                                                 _carry.centre_rows(built, _table.RESEARCH_CENTRES))},
            MEASURE: {"COMMERCIAL_CENTRES": source("COMMERCIAL_CENTRES",
                                                   _carry.centre_rows(built, following.RESEARCH_CENTRES))}}, moves


def replaced(text, name, table):
    """`text` with its table `name` (from `name = {` to its closing `}` line) replaced by `table`; refused when
    `text` has no such table."""
    pattern = re.compile(rf"^{name} = {{\n.*?^}}$", re.MULTILINE | re.DOTALL)
    if not pattern.search(text):
        raise ValueError(f"{name} is not a table of the file")
    return pattern.sub(lambda _: table, text, count=1)


def main():
    """Write the commercial tables into their files, each arm landmark's moves printed."""
    written, moves = tables(run.VENDORED)
    for path, named in written.items():
        text = path.read_text()
        for name, table in named.items():
            text = replaced(text, name, table)
        path.write_text(text)
    for name, (move, step) in moves.items():
        print(f"{name}: carried {move * 1000:.2f} mm, onto the surface {step * 1000:.2f} mm")


if __name__ == "__main__":
    main()
