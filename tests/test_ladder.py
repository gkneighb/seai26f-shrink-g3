"""Behaviour-only tests of the hand-written ladder (machine/, treatment T7).

For each skill and each domain, the ladder is run through the same adapter
that scores it (harness/t7.py), on the file the harness prepares for trial
number 1:

    python3 machine/<file> <skill> data.csv [row numbers]

A test passes when the ladder exits with code 0 and its last RESULT line is
valid for that skill (harness/README.md lists the formats). Nothing here
looks at function names or at the wording of the output.

These tests fail until the ladder exists. That is expected.

Run: python3 -m pytest -q tests      (or: python3 tests/test_ladder.py)
"""
import os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "harness"))
import score, t7  # noqa: E402


def check(domain, skill):
    ran, out, sc = t7.run_ladder(domain, skill, 1)
    assert ran, f"{skill} on {domain}: exit code was not 0\n{out[-2000:]}"
    assert sc["valid"], f"{skill} on {domain}: {sc['note']}\n{out[-2000:]}"


for _domain in score.DATA:
    for _skill in score.SKILLS:
        globals()[f"test_{_domain}_{_skill}"] = (lambda d=_domain, s=_skill: check(d, s))


if __name__ == "__main__":
    failed = 0
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try: f(); print("ok  ", name)
            except Exception as e: failed += 1; print("FAIL", name, "-", str(e).splitlines()[0])
    sys.exit(failed)
