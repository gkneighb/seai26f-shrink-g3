#!/usr/bin/env python3
"""reexec.py: run every saved trial script again and score it again. Never
calls the LLM, never edits a trial file, never changes a line count.

    python3 harness/reexec.py                                  # check: do the saved scores reproduce?
    python3 harness/reexec.py --only T5,T6 --settings '{"few": 64}' --out results/tune-01.jsonl

Each script is run the way the ladder ran it: the harness prepares the same
file again from the trial number and step, and passes the same row numbers.
--settings is handed to the ezr library through the EZR_SETTINGS environment
variable, so T5/T6 scripts can be re-executed under other settings without
being edited (the tuning step). Rows go to --out (default <base>/reexec.jsonl).
"""
import argparse, glob, json, os, shutil, sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import ladder, score  # noqa: E402


def redo_trial(done, settings):
    cwd = os.path.dirname(done)
    env = {"EZR_SETTINGS": json.dumps(settings)} if settings else None
    out = []
    for r in json.load(open(done)):
        ran, text, key, secs, run = ladder.run_script(cwd, f"ask{r['step']}.py", r["domain"], r["skill"],
                                                      r["trial"], r["step"], env=env)
        ladder.rmtree(run, strict=False)
        sc = score.score(r["domain"], r["skill"], text, key)
        out.append(dict(domain=r["domain"], treat=r["treat"], trial=r["trial"], step=r["step"], skill=r["skill"],
                        lines=r["lines"], ran=ran, valid=sc["valid"], quality=sc["quality"], score_note=sc["note"],
                        row_errors=sc.get("row_errors"), mean_errors=sc.get("mean_errors"),
                        row_mre=sc.get("row_mre"), mean_mre=sc.get("mean_mre"),
                        settings=settings or None, secs_run=round(secs, 2),
                        same_file=key["sha256"] == r.get("prepared_sha256"),
                        was=dict(ran=r["ran"], valid=r["valid"], quality=r["quality"])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="trials"); ap.add_argument("--only", default="")
    ap.add_argument("--settings", default=""); ap.add_argument("--out", default="")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    base = os.path.join(ROOT, a.base)
    settings = json.loads(a.settings) if a.settings else {}
    only = set(a.only.split(",")) if a.only else None
    dones = [d for d in sorted(glob.glob(os.path.join(base, "*", "*", "trial*", "done.json")))
             if only is None or os.path.basename(os.path.dirname(os.path.dirname(d))) in only]
    with ThreadPoolExecutor(a.jobs) as pool:
        rows = [r for rs in pool.map(lambda d: redo_trial(d, settings), dones) for r in rs]
    out = os.path.join(ROOT, a.out) if a.out else os.path.join(base, "reexec.jsonl")
    with open(out, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    agree = sum(r["ran"] == r["was"]["ran"] and r["valid"] == r["was"]["valid"]
                and abs(r["quality"] - r["was"]["quality"]) < 1e-9 for r in rows)
    print(f"{len(dones)} trials, {len(rows)} steps; {agree} reproduce their recorded outcome; "
          f"{sum(not r['same_file'] for r in rows)} prepared files differ from the first run; "
          f"mean quality {sum(r['quality'] for r in rows) / max(1, len(rows)):.3f} -> {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
