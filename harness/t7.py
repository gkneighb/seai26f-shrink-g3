#!/usr/bin/env python3
"""t7.py: score the hand-written ladder (T7) through the same path as the
LLM arms. Never writes to machine/.

    python3 harness/t7.py [--file machine/<file>.py] [--trials 10]

For each domain, each skill and trial numbers 1..N, the harness prepares the
same file it prepares for the LLM arms and runs

    python3 <file> <skill> data.csv [row numbers]

in a scratch directory holding copies of machine/*.py. The RESULT line is
scored with harness/score.py. One record per (domain, trial, skill) goes to
results/t7.jsonl, which harness/aggregate.py reads. That gives T7 N quality
scores per skill on the same inputs as the LLM arms; its line count is a
single observation, read from the tags step1..step10.

The ladder file is --file, else the LADDER environment variable, else the
only .py file in machine/.
"""
import argparse, glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import ladder, score  # noqa: E402


def ladder_file(given=None):
    f = given or os.environ.get("LADDER")
    if not f:
        found = sorted(glob.glob(os.path.join(ROOT, "machine", "*.py")))
        if len(found) != 1:
            raise FileNotFoundError(f"machine/ holds {len(found)} .py files; name the ladder's entry file with "
                                    "--file or the LADDER environment variable")
        f = found[0]
    f = f if os.path.isabs(f) else os.path.join(ROOT, f)
    if not os.path.exists(f): raise FileNotFoundError(f"{f} does not exist")
    return f


def run_ladder(domain, skill, trial, file=None):
    """Run the ladder on one prepared file. Returns (ran, output, {valid, quality, note})."""
    f = ladder_file(file)
    step = score.SKILLS.index(skill) + 1
    ran, out, key, secs, run = ladder.run_script(os.path.dirname(f), os.path.basename(f), domain, skill,
                                                 trial, step, front=(skill,))
    ladder.shutil.rmtree(run, ignore_errors=True)
    return ran, out, score.score(domain, skill, out, key)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--file", default=None); ap.add_argument("--trials", type=int, default=10)
    a = ap.parse_args()
    rows = []
    for domain in score.DATA:
        for n in range(1, a.trials + 1):
            for step, skill in enumerate(score.SKILLS, 1):
                ran, out, sc = run_ladder(domain, skill, n, a.file)
                rows.append(dict(domain=domain, treat="T7", trial=n, step=step, skill=skill, ran=ran,
                                 valid=sc["valid"], quality=sc["quality"], score_note=sc["note"]))
    out = os.path.join(ROOT, "results", "t7.jsonl")
    with open(out, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} steps, {sum(not r['ran'] for r in rows)} failed, "
          f"{sum(not r['valid'] for r in rows)} without a valid RESULT -> results/t7.jsonl")


if __name__ == "__main__":
    main()
