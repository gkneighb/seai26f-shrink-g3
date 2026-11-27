#!/usr/bin/env python3
"""t7.py: score the hand-written ladder (T7) through the same path as the
LLM arms. Never writes to machine/.

    python3 harness/t7.py [--file machine/<file>.py] [--trials 10] [--domain smells,deeparch]
    python3 harness/t7.py --tag step10        (then --tag xfer2, --tag xfer3)

For each domain, each skill and trial numbers 1..N, the harness prepares the
same file it prepares for the LLM arms and runs

    python3 <file> <skill> data.csv [row numbers]

in a scratch directory holding copies of machine/*.py. The RESULT line is
scored with harness/score.py. One record per (domain, trial, skill) goes to
results/t7.jsonl, which harness/aggregate.py reads. That gives T7 N quality
scores per skill on the same inputs as the LLM arms; its line count is a
single observation, read from the tags step1..step10.

The ladder file is --file, else the LADDER environment variable, else the
only .py file in machine/, else machine/main.py when machine/ holds several.

With --tag the ladder is scored as it stood at that tag (PREREG section 9):
machine/ is read out of git at the tag into a scratch directory, so the
working tree is neither used nor changed, and a tag can be scored at any
later time. The domains default to the ones the ladder is meant to handle
at that tag: smells at step10, smells and deeparch at xfer2, all three at
xfer3. So an earlier domain is scored again after each later transfer. The
records, each carrying the tag and its commit, go to results/t7-<tag>.jsonl,
which harness/aggregate.py reads for the transfer section.
"""
import argparse, glob, json, os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import ladder, score  # noqa: E402


TAGS = {t: tuple(score.DATA)[:k] for k, t in enumerate(("step10", "xfer2", "xfer3"), 1)}   # tag -> domains at it


def ladder_file(given=None, root=None):
    """The ladder's entry file. root: the folder that holds machine/ (this repo, or a scratch copy at a tag)."""
    root = root or ROOT
    f = given or os.environ.get("LADDER")
    if not f:
        found = sorted(glob.glob(os.path.join(root, "machine", "*.py")))
        main = [x for x in found if os.path.basename(x) == "main.py"]
        if len(found) != 1 and not main:
            raise FileNotFoundError(f"machine/ holds {len(found)} .py files and no main.py; name the ladder's "
                                    "entry file with --file or the LADDER environment variable")
        f = found[0] if len(found) == 1 else main[0]
    f = f if os.path.isabs(f) else os.path.join(root, f)
    if not os.path.exists(f): raise FileNotFoundError(f"{f} does not exist")
    return f


def machine_at(tag):
    """A scratch folder holding machine/ as it stood at a tag, read out of git, and the tag's commit.
    Nothing in the working tree is read or written."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True)
    sha = git("rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}")
    if sha.returncode: raise FileNotFoundError(f"no tag {tag} in this repo")
    root = tempfile.mkdtemp(prefix="shrink-t7-")
    names = git("ls-tree", "-r", "--name-only", tag, "--", "machine/").stdout.decode().splitlines()
    for name in names:
        dest = os.path.join(root, *name.split("/"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f: f.write(git("show", f"{tag}:{name}").stdout)
    os.makedirs(os.path.join(root, "machine"), exist_ok=True)
    return root, sha.stdout.decode().strip()


def run_ladder(domain, skill, trial, file=None, root=None):
    """Run the ladder on one prepared file. Returns (ran, output, {valid, quality, note})."""
    f = ladder_file(file, root)
    step = score.SKILLS.index(skill) + 1
    ran, out, key, secs, run = ladder.run_script(os.path.dirname(f), os.path.basename(f), domain, skill,
                                                 trial, step, front=(skill,))
    ladder.rmtree(run, strict=False)
    return ran, out, score.score(domain, skill, out, key)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--file", default=None); ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--tag", default=None, choices=sorted(TAGS), help="score machine/ as it stood at this tag; "
                    "output goes to results/t7-<tag>.jsonl")
    ap.add_argument("--domain", default=None, help="a comma list, or all; default: all, or with --tag the "
                    "domains the ladder handles at that tag")
    a = ap.parse_args()
    rows, name = score_ladder(a.file, a.trials, a.tag, a.domain)
    print(f"{len(rows)} steps, {sum(not r['ran'] for r in rows)} failed, "
          f"{sum(not r['valid'] for r in rows)} without a valid RESULT -> results/{name}")


def domains_for(tag=None, domain=None):
    if domain and domain != "all":
        want = [d.strip() for d in domain.split(",") if d.strip()]
        bad = [d for d in want if d not in score.DATA]
        if bad: raise ValueError(f"unknown domain {bad}; choose from {list(score.DATA)}")
        return [d for d in score.DATA if d in want]
    return list(score.DATA) if domain == "all" or not tag else list(TAGS[tag])


def score_ladder(file=None, trials=10, tag=None, domain=None):
    """Score the ladder and write the records. Returns (records, the file's name under results/)."""
    root, sha = machine_at(tag) if tag else (None, None)
    rows = []
    try:
        for dom in domains_for(tag, domain):
            for n in range(1, trials + 1):
                for step, skill in enumerate(score.SKILLS, 1):
                    ran, out, sc = run_ladder(dom, skill, n, file, root)
                    row = dict(domain=dom, treat="T7", trial=n, step=step, skill=skill, ran=ran,
                               valid=sc["valid"], quality=sc["quality"], score_note=sc["note"])
                    rows.append(dict(row, tag=tag, commit=sha) if tag else row)
    finally:
        if root: ladder.rmtree(root, strict=False)
    name = f"t7-{tag}.jsonl" if tag else "t7.jsonl"
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", name), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    return rows, name


if __name__ == "__main__":
    main()
