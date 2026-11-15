#!/usr/bin/env python3
"""check_ezr.py: run each homework week's own tests (eg1..eg6 test_all)
against the merged harness/ezr.py instead of the week's own code.

    python3 harness/check_ezr.py [--homework harness/homework]

For week N: import egN (and, through it, eg0..egN-1), then point every
library name in those modules at the merged file (each week's Tbl at the
merged Tbl<N>, eg6's at Tbl), share one settings object set to the week's
own defaults, and call egN.test_all() from the week's folder. Prints PASS or
FAIL per week; the exit code is the number of weeks that failed.
"""
import argparse, contextlib, importlib, io, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--homework", default=os.path.join(HERE, "homework"))
    a = ap.parse_args()
    hw = os.path.abspath(a.homework)
    for d in ("eg0", "eg1", "eg2", "eg3", "eg4", "eg5", "eg6"):
        sys.path.insert(0, os.path.join(hw, d))
    sys.path.insert(0, HERE)
    import ezr
    lib = {k: v for k, v in vars(ezr).items() if not k.startswith("__")}
    failed = 0
    for week in range(1, 7):
        mods = [importlib.import_module("rand")] + [importlib.import_module(f"eg{k}") for k in range(1, week + 1)]
        own = vars(mods[-1].the).copy()
        for k, v in own.items(): setattr(ezr.the, k, v)
        for m in mods:
            for k in list(vars(m)):
                if k in ("the", "Tbl") or k.startswith(("test_", "__")) or k in ("main", "sync", "settings", "EGS", "HERE"):
                    continue
                if k in lib and callable(lib[k]): setattr(m, k, lib[k])
            if hasattr(m, "Tbl"):
                n = int(m.__name__[2:])
                m.Tbl = ezr.Tbl if n == 6 else getattr(ezr, f"Tbl{n}")
            if hasattr(m, "the"): m.the = ezr.the
        cwd = os.getcwd()
        os.chdir(os.path.join(hw, f"eg{week}"))
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                mods[-1].test_all()
            ok = True
        except BaseException:
            ok = False
        finally:
            os.chdir(cwd)
        failed += not ok
        print(f"eg{week}: {'PASS' if ok else 'FAIL'}")
    sys.exit(failed)


if __name__ == "__main__":
    main()
