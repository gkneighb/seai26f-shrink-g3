#!/usr/bin/env python3
"""demo.py: run one skill of the hand-written ladder (T7) and show what it prints.

    python3 harness/demo.py <domain> <skill> [--trial 1]
    python3 harness/demo.py deeparch guess
    python3 harness/demo.py xomo all

<domain> is smells, deeparch or xomo. <skill> is one of the ten skills, or
all. The skill runs through the same path as a scored step (t7.run_ladder):
on the file the harness prepares for that domain, skill and trial, with the
row numbers the harness passes. So guess gets rows with hidden goals,
certify its coin column, spot its planted rows, justify and fix their rows.

Prints the ladder's own output, then the harness's 0-to-1 quality for it.
Long output is trimmed for the screen: lines past --width are cut, and past
--lines only the first few and the RESULT line are shown (guess prints one
line per hidden row). The score is of the full output. Writes nothing: no
file under results/ or machine/ is made or changed.
"""
import argparse, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score, t7  # noqa: E402


def demo(domain, skill, trial=1, file=None, width=160, most=14):
    """Run one skill; return the text to show and the harness's score for it."""
    ran, out, sc = t7.run_ladder(domain, skill, trial, file)
    cut = lambda s: s if len(s) <= width else s[:width - 4] + " ..."
    lines = [f"--- {domain} {skill}, trial {trial}"]
    body = out.rstrip().splitlines()
    if len(body) > most:
        body = body[:most - 2] + [f"... {len(body) - most + 1} more lines ..."] + body[-1:]
    lines += [cut(s) for s in body]
    lines += [f"--- {'ran' if ran else 'DID NOT RUN'}; {'valid' if sc['valid'] else 'NOT VALID'}; "
              f"quality {sc['quality']:.2f}" + (f" ({sc['note']})" if sc.get("note") else "")]
    return "\n".join(lines), sc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("domain", choices=list(score.DATA))
    ap.add_argument("skill", choices=score.SKILLS + ["all"])
    ap.add_argument("--trial", type=int, default=1, help="which of the prepared files, 1 to 10 in the trials")
    ap.add_argument("--file", default=None, help="the ladder's entry file; default as in t7.py")
    ap.add_argument("--width", type=int, default=160, help="cut longer output lines to this many characters")
    ap.add_argument("--lines", type=int, default=14, help="show at most this many lines of the ladder's output")
    a = ap.parse_args()
    for skill in (score.SKILLS if a.skill == "all" else [a.skill]):
        print(demo(a.domain, skill, a.trial, a.file, a.width, a.lines)[0])


if __name__ == "__main__":
    main()
