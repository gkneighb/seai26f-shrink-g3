#!/usr/bin/env python3
"""check_ezr.py: is harness/ezr.py the same library as the Lua it was ported from?

    python3 harness/check_ezr.py [--quick]

Needs `lua` (5.3 or later) on the PATH. For each data file and seed, it runs
harness/ezr-lua/trace.lua on a Lua library and harness/ezr-lua/trace.py on
harness/ezr.py. Each prints about 130 to 210 lines: column summaries,
distances, random numbers, halving, the cluster tree, active learning at two
budgets, three decision trees (dumped and printed), every pruning, the
holdout rig, labelling through a model, forgetting, and the statistics. The
two outputs are compared line by line, numbers to 9 significant figures.

It is run against both Lua libraries: ezr.lua, the class's original, which
the port was made from, and ezr-verbose.lua, a long-hand rewrite of it.

Lua itself does not give one answer in three places, and lines that differ
only there are counted apart and not as failures:
  - `table.sort` is not stable. trace.lua replaces it with a stable sort, as
    Python's is, so ties come out in the same order on both sides.
  - `pairs` visits a dictionary in no fixed order, and the order changes
    from run to run. That decides (a) which of two equal-scoring cuts on a
    symbol column wins, such as "batch_size == 0" against "batch_size == 1",
    which are one split named from either side, and (b) the mode of symbols
    that tie. Python uses the order in which symbols were first seen.
The exit code is the number of lines that differ for any other reason.
"""
import argparse, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LUA = os.path.join(HERE, "ezr-lua")
FILES = [os.path.join(LUA, "auto93.csv")] + [os.path.join(ROOT, "data", f"{d}.csv") for d in ("smells", "deeparch", "xomo")]
SEEDS = [1, 7, 99, 2026, 1234567891]
ORDER = re.compile(r"^(treesym-stats|tree30|tree200) |( == | ~= )")   # lines that depend on Lua's `pairs` order


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if r.returncode: raise RuntimeError(f"{' '.join(cmd)}\n{r.stderr[-2000:]}")
    return r.stdout.splitlines()


def compare(file, seed, module):
    """(lines compared, lines that differ, of which explained by Lua's dictionary order)"""
    py = run([sys.executable, "-B", os.path.join(LUA, "trace.py"), HERE, file, str(seed)])
    lu = run(["lua", os.path.join(LUA, "trace.lua"), LUA, module, file, str(seed), "stable"])
    if len(py) != len(lu): return max(len(py), len(lu)), abs(len(py) - len(lu)) + 1, 0
    bad = [(a, b) for a, b in zip(lu, py) if a != b]
    return len(py), len(bad), sum(bool(ORDER.search(a)) for a, _ in bad)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="one data file, two seeds")
    a = ap.parse_args()
    if not shutil.which("lua"):
        print("lua is not installed: nothing compared"); sys.exit(2)
    files, seeds = (FILES[:1], SEEDS[:2]) if a.quick else (FILES, SEEDS)
    lines = differ = order = 0
    for module in ("ezr-verbose", "ezr"):
        for file in files:
            for seed in seeds:
                n, d, o = compare(file, seed, module)
                lines += n; differ += d; order += o
                if d: print(f"{module} {os.path.basename(file)} seed {seed}: {d} of {n} lines differ ({o} by dictionary order)")
    print(f"{lines} lines compared over {2 * len(files) * len(seeds)} runs: {differ - order} differ; "
          f"{order} more differ only where Lua's dictionary order decides")
    sys.exit(differ - order)


if __name__ == "__main__":
    main()
