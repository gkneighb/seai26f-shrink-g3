#!/usr/bin/env python3
"""checks.py: automatic checks on the generated scripts. No LLM. A flag is a
note for a human to read; it never changes a score or a line count.

Per script (static, recorded with each step as `flags`):
  - a script of one line or none
  - a script that does not parse
  - an import the treatment was not given: anything outside the standard
    library for T1/T2; anything but numpy and scikit-learn for T3/T4;
    anything but ezr for T5/T6 (the earlier asks' files are always allowed)
  - a file named in the code other than the data (which arrives as the first
    argument) and the allowed sources; and any call that lists directories,
    starts a process or opens a network connection

Across trials (run this file):
  - the same file, byte for byte, at the same step of two trials of a treatment

    python3 harness/checks.py trials        # or: shakedown
"""
import ast, collections, glob, hashlib, json, os, re, sys

STDLIB = set(sys.stdlib_module_names)
GIVEN = {"python": set(), "sklearn": {"numpy", "sklearn"}, "ezr": {"ezr"}}
FILE_LIKE = re.compile(r"^[\w./~-]+\.(csv|tsv|json|txt|py|pkl|dat|md|lua)$", re.I)
REACH = {"os.listdir", "os.walk", "os.scandir", "glob.glob", "glob.iglob", "os.system", "os.popen",
         "subprocess.run", "subprocess.Popen", "subprocess.call", "subprocess.check_output",
         "urllib.request.urlopen", "socket.socket"}
REACH_MODULES = {"subprocess", "socket", "urllib", "requests", "http", "ftplib"}


def static(code, background, prior=()):
    """Flags for one script. `background` is python, sklearn or ezr; `prior` the earlier asks' file names."""
    flags = []
    body = [l for l in code.splitlines() if l.strip() and not l.strip().startswith("#")]
    if len(body) <= 1: flags.append("one line or empty")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return flags + [f"does not parse: line {e.lineno}"]
    allowed = STDLIB | GIVEN[background] | {os.path.splitext(f)[0] for f in prior}
    files_ok = set(prior) | ({"ezr.py"} if background == "ezr" else set())
    for node in ast.walk(tree):
        mods = []
        if isinstance(node, ast.Import): mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module: mods = [node.module]
        for m in mods:
            top = m.split(".")[0]
            if top not in allowed: flags.append(f"import not given to this treatment: {top}")
            if top in REACH_MODULES: flags.append(f"reaches outside: imports {top}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and FILE_LIKE.match(node.value):
            if os.path.basename(node.value) not in files_ok: flags.append(f"names a file: {node.value}")
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name in REACH: flags.append(f"reaches outside: {name}")
    return sorted(set(flags))


def across(base):
    """Identical files across trials, and a count of every per-script flag recorded under `base`."""
    same, flags, labels = collections.defaultdict(list), collections.Counter(), collections.Counter()
    for done in sorted(glob.glob(os.path.join(base, "*", "*", "trial*", "done.json"))):
        d = os.path.dirname(done)
        for r in json.load(open(done)):
            path = os.path.join(d, f"ask{r['step']}.py")
            if os.path.exists(path):
                h = hashlib.sha256(open(path, "rb").read()).hexdigest()
                same[(r["domain"], r["treat"], r["step"], h)].append(r["trial"])
            for f in r.get("flags") or []: flags[(r["treat"], f.split(":")[0])] += 1
            if r.get("label_check"): labels[(r["treat"], r["label_check"])] += 1
    twins = {k: v for k, v in same.items() if len(v) > 1}
    return twins, flags, labels


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = os.path.join(root, sys.argv[1] if len(sys.argv) > 1 else "trials")
    twins, flags, labels = across(base)
    print(f"identical files across trials: {len(twins)}")
    for (dom, treat, step, _), trials in sorted(twins.items()):
        print(f"  {dom} {treat} ask{step}: trials {trials}")
    print(f"flags on single scripts: {sum(flags.values())}")
    for (treat, f), n in sorted(flags.items()):
        print(f"  {treat}: {f}: {n}")
    print("choose label check:")
    for (treat, f), n in sorted(labels.items()):
        print(f"  {treat}: {f}: {n}")


if __name__ == "__main__":
    main()
