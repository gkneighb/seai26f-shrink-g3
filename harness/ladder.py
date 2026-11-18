#!/usr/bin/env python3
"""ladder.py: climb the ten-ask ladder six ways with an LLM (T1-T6).

    python3 harness/ladder.py --domain smells --treatment T1,T2 --trials 3 --label shakedown
    python3 harness/ladder.py --domain all --treatment T2,T4 --trials 10

Run it with a Python that has the numpy and scikit-learn of requirements.txt;
the generated scripts run under the harness's own interpreter.

For each (domain, treatment, trial): a fresh directory with a fresh git
repository; for each of the ten asks, one `claude -p` call. The reply's code
block is saved as askN.py, run on the file the harness prepared for that ask
(harness/score.py), scored, committed and tagged stepN inside the trial's
repository. New lines per step come from `git diff --numstat`.

The prompt for ask i holds only: the client and the goal columns with their
directions; the header convention; the background note (for T5/T6, the ezr
library's full source); for T2, T4 and T6 the files for asks 1..i-1 and one
sentence telling the model to reuse them; and the client's ask, verbatim from
docs/requirements.md, plus an output note saying what to print. The system
prompt says: one Python 3 script, run as `python3 <file> <csv> [row numbers]`.
No row number is ever in a prompt or a saved script; the harness passes them
on the command line when it runs the script.

Reset protocol: --tools "" --no-session-persistence --setting-sources ""
--strict-mcp-config --disable-slash-commands and a replaced system prompt; no
CLAUDE.md in the trial directory or above it; a fresh call per ask.

Output: trials/<domain>/<treatment>/trialNN/ (with --label X: X/<domain>/...),
holding for every step the prompt, the reply, the script and what it printed,
plus manifest.json, done.json and history.bundle (the trial's own git history).
One record per step is appended to results/trials.jsonl (X/trials.jsonl).
"""
import argparse, datetime, hashlib, importlib.metadata, json, os, platform, re, shutil, stat, subprocess, sys
import tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import checks, score  # noqa: E402

MODEL = "claude-sonnet-5-5"   # pinned; change only through GOALPOSTS.md
SKILLS = score.SKILLS
ONESHOT = False               # the one-shot arms T8-T10: a switch, off, and not defined yet
TIMEOUT_RUN = 300             # seconds a generated script may run
TIMEOUT_LLM = 600

DOMAINS = {
    "smells": dict(client="a tech lead reviewing Java pull requests",
                   goals="Is_LM+ and Is_FE+ (1 = the method has the smell; the client wants to find smelly "
                         "methods, so higher is better)"),
    "deeparch": dict(client="an ML engineer who trains convolutional networks on rented cloud GPUs and pays for the time",
                     goals="Aws-theano- (the training bill; lower is better)"),
    "xomo": dict(client="a project manager planning the build of flight guidance software",
                 goals="EFFORT-, MONTHS-, DEFECTS- and RISKS- (predicted effort, calendar months, defects and "
                       "risk of a project plan; lower is better)"),
}

TREATMENTS = {
    "T1": dict(background="python", reuse=False),
    "T2": dict(background="python", reuse=True),
    "T3": dict(background="sklearn", reuse=False),
    "T4": dict(background="sklearn", reuse=True),
    "T5": dict(background="ezr", reuse=False),
    "T6": dict(background="ezr", reuse=True),
}

SYSTEM = ("You write one Python 3 script. Reply with exactly one ```python code block and nothing "
          "else: no prose before or after it. The script must run as `python3 <file> <csv> [row numbers]`, "
          "read the data from the csv file named by its first argument, and print its result. Do not "
          "read any other file except, if provided, the Python files named in the request. Put the work in "
          "functions and run it only under `if __name__ == \"__main__\":`, so that importing the script does "
          "nothing.")

CONVENTION = ("Column names decide roles: a name whose first letter is upper case is a number, "
              "otherwise a symbol; a trailing + or - marks a goal to maximise or minimise; a trailing "
              "upper-case X marks a column to ignore; '?' is a missing value.")

BACKGROUND = {
    "python": "Use only the Python 3 standard library.",
    "sklearn": "You may use numpy and scikit-learn (they are installed) as well as the standard library.",
    "ezr": ("A library, ezr.py, is in the working directory; its full source is below. Use it: import from it "
            "rather than rewriting what it already does."),
}
REUSE = ("The scripts for the client's earlier requests are in the working directory; their full source is "
         "below. Reuse them: import from them rather than rewriting what they already do. Write only what "
         "is new.")
EZR = os.path.join(ROOT, "harness", "ezr.py")


class ClaudeDown(Exception):
    pass


STOP = threading.Event()      # set when claude -p stops answering or the call cap is hit; ends the run
LOCK = threading.Lock()
CALLS = dict(made=0, cap=None)


# ------------------------------------------------------------------ asks and prompts

def asks(domain):
    """Asks 1-10 of a domain, verbatim, from docs/requirements.md, read at run time."""
    path = os.path.join(ROOT, "docs", "requirements.md")
    out, here = {}, None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"##\s+\d+\.\s+(\w+)", line)
        if m: here = m.group(1).lower(); continue
        if line.startswith("## "): here = None; continue
        m = re.match(r"\|\s*(\d+)\s*\|\s*(.+?)\s*\|\s*(\w+)\s*\|\s*$", line)
        if m and here == domain and 1 <= int(m.group(1)) <= 10:
            text = m.group(2).strip()
            if len(text) >= 2 and text[0] in "\"“" and text[-1] in "\"”":
                text = text[1:-1]
            out[int(m.group(1))] = (text, m.group(3))
    got = [out.get(i, (None, None))[1] for i in range(1, 11)]
    if got != SKILLS:
        raise ValueError(f"{path}, {domain}: asks 1-10 must be tagged {SKILLS} in order; found {got}")
    return [out[i][0] for i in range(1, 11)]


def prompt_for(domain, treat, step, prior_files, cwd):
    """The whole user prompt for ask step+1 (step counts from 0)."""
    d, t = DOMAINS[domain], TREATMENTS[treat]
    header = ",".join(score.load(domain)[0])
    parts = [f"You are helping {d['client']}. The data is a csv file; its header is:\n{header}\n"
             f"Goals: {d['goals']}.", CONVENTION, BACKGROUND[t["background"]]]
    if t["background"] == "ezr":
        parts.append("--- ezr.py ---\n" + read_text(EZR) + "--- end ---")
    if prior_files and t["reuse"]:
        parts.append(REUSE)
        for f in prior_files:
            parts.append(f"--- {f} ---\n" + read_text(os.path.join(cwd, f)) + "--- end ---")
    parts.append(f"The client asks: \"{asks(domain)[step]}\"\n\n" + score.output_note(domain, SKILLS[step]))
    return "\n\n".join(parts)


# ------------------------------------------------------------------ calling and running

def rmtree(path, strict=True):
    """Remove a folder, read-only files included: on Windows git marks the files under .git/objects read-only
    and plain shutil.rmtree cannot delete them. With strict, a delete that still fails stops the run, so no
    trial carries on over stale files; without it (scratch folders) the failure is ignored."""
    def writable(func, p, _):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    if not os.path.exists(path): return
    try:
        shutil.rmtree(path, **({"onexc": writable} if sys.version_info >= (3, 12) else {"onerror": writable}))
    except OSError:
        if strict: raise


def read_text(path):
    return open(path, encoding="utf-8").read()


def write_text(path, text):
    """Trial files are UTF-8 on every platform (Windows would otherwise use cp1252 and fail on a character
    such as an arrow in a reply)."""
    with open(path, "w", encoding="utf-8") as f: f.write(text)


def sh(cmd, cwd, timeout=600, inp=None, env=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, input=inp, env=env)


def claude_cmd():
    """The command for every call: headless, no tools, no session kept, no settings read, no MCP servers, no
    slash commands, and our own system prompt in place of the default. This is the reset rule in one place."""
    return ["claude", "-p", "--model", MODEL, "--tools", "", "--no-session-persistence",
            "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
            "--system-prompt", SYSTEM, "--output-format", "json"]


def claude_md(start):
    """Every CLAUDE.md or CLAUDE.local.md in `start` or a folder above it. The reset rule wants none."""
    found, d = [], os.path.abspath(start)
    while True:
        found += [os.path.join(d, name) for name in ("CLAUDE.md", "CLAUDE.local.md") if os.path.exists(os.path.join(d, name))]
        if os.path.dirname(d) == d: return found
        d = os.path.dirname(d)


def reset_record(cwd):
    """What a trial's manifest says about the reset rule: the flags every call used, and what was checked."""
    return dict(command=[("<system prompt>" if a == SYSTEM else a) for a in claude_cmd()],
                system_prompt_sha256=hashlib.sha256(SYSTEM.encode()).hexdigest(),
                calls="each call is a new process; nothing is carried from one call to the next",
                directory="made new for this trial, with its own git repository",
                claude_md_found=sorted(set(claude_md(cwd) + claude_md(ROOT))))


SPEND = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


def spend_of(j, into):
    """Add one reply's cost and token counts (from the service's own JSON) to the running record `into`."""
    into["calls"] += 1
    into["cost_usd"] = round(into["cost_usd"] + float(j.get("total_cost_usd") or 0), 6)
    usage = j.get("usage") or {}
    for k in SPEND: into[k] += int(usage.get(k) or 0)
    basis = {m.get("costBasis") for m in (j.get("modelUsage") or {}).values() if isinstance(m, dict)} - {None}
    if basis: into["cost_basis"] = "+".join(sorted(basis | set(filter(None, [into.get("cost_basis")]))))
    return into


def claude(prompt, cwd):
    """One step's reply. Returns (reply text, [model names the service reported], spend), where spend is what
    the service said the step cost: calls answered (more than 1 after a retry), cost_usd, and tokens in and
    out. Recorded for the report; never used in a score or a line count."""
    spend = dict(calls=0, cost_usd=0.0, cost_basis=None, **{k: 0 for k in SPEND})
    cmd = claude_cmd()
    err = "empty reply"
    for attempt in range(3):
        with LOCK:
            if CALLS["cap"] is not None and CALLS["made"] >= CALLS["cap"]:
                raise ClaudeDown(f"call cap of {CALLS['cap']} reached")
            CALLS["made"] += 1
        try:
            r = sh(cmd, cwd, timeout=TIMEOUT_LLM, inp=prompt)
            reply, models = r.stdout, []
            try:
                j = json.loads(r.stdout)
                reply = j.get("result") or ""
                models = sorted(j.get("modelUsage") or {})
                spend_of(j, spend)
            except (ValueError, AttributeError, TypeError):
                pass
            if r.returncode == 0 and "```" in reply: return reply, models, spend
            err = (r.stderr or reply)[-400:] or "empty reply"
        except subprocess.TimeoutExpired:
            err = "timeout"
        time.sleep(5 * (attempt + 1))
    raise ClaudeDown(err.replace("\n", " "))      # never record a stub step


def code_of(reply):
    """The script in a reply: its last code block. The system prompt asks for exactly one; when a reply holds
    more, the later one is the model correcting itself, so it is the one saved and run (PREREG decision 5)."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, re.S)
    return (blocks[-1] if blocks else reply).rstrip() + "\n"


def run_script(trial_dir, fname, domain, skill, trial, step, env=None, front=()):
    """Run one saved script the way every treatment's script is run: in a
    scratch directory holding only the trial's Python files and the prepared
    data.csv, as `python <file> data.csv [row numbers]`. `front` holds any
    arguments that go before the csv (the hand-written ladder takes the skill
    name there). Returns (ran, output, key, seconds, scratch directory)."""
    run = tempfile.mkdtemp(prefix="shrink-run-")
    for f in os.listdir(trial_dir):
        if f.endswith(".py"): shutil.copy(os.path.join(trial_dir, f), run)
    key = score.prepare(domain, skill, trial, step, run)
    cmd = [sys.executable, fname, *front, "data.csv", *map(str, key["args"])]
    full = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **(env or {}))
    t0 = time.time()
    try:
        r = sh(cmd, run, timeout=TIMEOUT_RUN, env=full)
        ran, out = r.returncode == 0, r.stdout + r.stderr
    except subprocess.TimeoutExpired as te:
        partial = te.stdout.decode(errors="replace") if isinstance(te.stdout, bytes) else (te.stdout or "")
        ran, out = False, partial + "\ntimeout"
    return ran, out, key, time.time() - t0, run


def label_check(run, fname, key, out):
    """choose: does the script read goal values for more rows than it reports?
    Run it again on the same file (is it repeatable?), then on a copy where
    every row it did not report has '?' for its goals. If its picks change,
    it used goals it did not report. A flag for a human to read, not a score."""
    res = score.result(out) or {}
    lab, picks = res.get("labelled"), res.get("picks")
    if not isinstance(lab, list) or not isinstance(picks, list): return "no check: no labelled or picks list"
    cmd = [sys.executable, fname, "data.csv", *map(str, key["args"])]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    def picks_of(cwd):
        try:
            r = sh(cmd, cwd, timeout=TIMEOUT_RUN, env=env)
        except subprocess.TimeoutExpired:
            return None
        return (score.result(r.stdout + r.stderr) or {}).get("picks")
    if picks_of(run) != picks: return "no check: the script's picks change from run to run"
    header, rows = score.read(os.path.join(run, "data.csv"))
    keep = {int(x) for x in lab if isinstance(x, (int, float)) or str(x).isdigit()}
    for i, r in enumerate(rows):
        if i not in keep:
            for g in score.goal_ix(header): r[g] = "?"
    masked = tempfile.mkdtemp(prefix="shrink-mask-")
    try:
        for f in os.listdir(run):
            if f.endswith(".py"): shutil.copy(os.path.join(run, f), masked)
        score.write(os.path.join(masked, "data.csv"), header, rows)
        return "ok" if picks_of(masked) == picks else "FLAG: picks change when unreported goals are hidden"
    finally:
        rmtree(masked, strict=False)


# ------------------------------------------------------------------ reproducibility

def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def versions():
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "scikit-learn"):
        try: out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError: out[pkg] = None
    return out


def preflight():
    """Reasons not to start a run; empty when all is well."""
    bad = []
    dirty = sh(["git", "status", "--porcelain", "--untracked-files=no"], ROOT).stdout.strip()
    if dirty: bad.append("tracked files have uncommitted changes:\n" + dirty)
    sums = re.findall(r"^\s*([0-9a-f]{64})\s+(\S+)\s*$", open(os.path.join(ROOT, "README.md")).read(), re.M)
    if not sums: bad.append("README.md lists no data checksums")
    for want, rel in sums:
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path) or sha(path) != want: bad.append(f"checksum of {rel} does not match README.md")
    have = versions()
    for line in open(os.path.join(ROOT, "requirements.txt")):
        m = re.match(r"\s*([A-Za-z0-9_.-]+)==(\S+)", line)
        if m and have.get(m.group(1)) != m.group(2):
            bad.append(f"{m.group(1)} is {have.get(m.group(1))}, requirements.txt pins {m.group(2)}")
    if MODEL != "claude-sonnet-5-5": bad.append(f"model is {MODEL}, not the pinned claude-sonnet-5-5")
    bad += [f"{f} exists; the reset rule forbids it" for f in claude_md(ROOT)]
    if not os.path.exists(EZR): bad.append("harness/ezr.py is missing")
    for dom in DOMAINS:
        try: asks(dom)
        except (OSError, ValueError) as e: bad.append(str(e))
    return bad


def manifest(domain, treat, n, label, reported, cwd=None):
    v = versions()
    return dict(domain=domain, treatment=treat, trial=n, label=label or None,
                model_requested=MODEL, models_reported=sorted(reported),
                harness_commit=sh(["git", "rev-parse", "HEAD"], ROOT).stdout.strip(),
                claude_cli=sh(["claude", "--version"], ROOT).stdout.strip(),
                python=v["python"], numpy=v["numpy"], scikit_learn=v["scikit-learn"],
                machine=platform.node(), platform=platform.platform(),
                date=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                switches=dict(oneshot=ONESHOT, budget=score.BUDGET, test_share=score.TEST_SHARE, planted=score.N_PLANTED),
                data_sha256=sha(os.path.join(ROOT, score.DATA[domain])),
                ezr_sha256=sha(EZR) if TREATMENTS[treat]["background"] == "ezr" else None,
                reset=reset_record(cwd or ROOT))


# ------------------------------------------------------------------ one trial

def trial(domain, treat, n, base, label=""):
    cwd = os.path.join(base, domain, treat, f"trial{n:02d}")
    if os.path.exists(os.path.join(cwd, "done.json")):
        return json.load(open(os.path.join(cwd, "done.json")))
    if STOP.is_set(): return []
    rmtree(cwd)                                  # an unfinished trial is redone from scratch
    os.makedirs(cwd)
    if TREATMENTS[treat]["background"] == "ezr":
        shutil.copy(EZR, os.path.join(cwd, "ezr.py"))
    sh(["git", "init", "-q"], cwd); sh(["git", "config", "user.email", "harness@local"], cwd)
    sh(["git", "config", "user.name", "harness"], cwd)
    sh(["git", "config", "commit.gpgsign", "false"], cwd)   # a global tag.gpgsign=true makes
    sh(["git", "config", "tag.gpgsign", "false"], cwd)      # a bare `git tag` fail: no message
    sh(["git", "add", "-A"], cwd); sh(["git", "commit", "-q", "--allow-empty", "-m", "step0: background"], cwd)
    sh(["git", "tag", "step0"], cwd)
    rows, prior, reported = [], [], set()
    for step, skill in enumerate(SKILLS):
        fname = f"ask{step + 1}.py"
        p = prompt_for(domain, treat, step, prior, cwd)
        t0 = time.time()
        try:
            reply, models, spend = claude(p, cwd)
        except ClaudeDown as err:
            STOP.set()  # leave this trial without done.json so the next run redoes it from scratch
            print(f"{domain} {treat} trial{n:02d} ask{step + 1}: no reply ({err}); ending the run", flush=True)
            return []
        secs_llm = time.time() - t0
        reported.update(models)
        if models and not any(m.startswith(MODEL) for m in models):
            STOP.set()
            print(f"{domain} {treat} trial{n:02d}: the service reported {models}, not {MODEL}; ending the run", flush=True)
            return []
        write_text(os.path.join(cwd, f"{fname}.prompt.txt"), p)
        write_text(os.path.join(cwd, f"{fname}.reply.txt"), reply)
        code = code_of(reply)
        write_text(os.path.join(cwd, fname), code)
        ran, out, key, secs_run, run = run_script(cwd, fname, domain, skill, n, step + 1)
        write_text(os.path.join(cwd, f"{fname}.out.txt"), out[-20000:])
        sc = score.score(domain, skill, out, key)
        flags = checks.static(code, TREATMENTS[treat]["background"], prior)
        labels = label_check(run, fname, key, out) if skill == "choose" and sc["valid"] else None
        rmtree(run, strict=False)
        sh(["git", "add", fname], cwd); sh(["git", "commit", "-qm", f"step{step + 1} ask{step + 1}"], cwd)
        sh(["git", "tag", f"step{step + 1}"], cwd)
        numstat = sh(["git", "diff", "--numstat", f"step{step}", f"step{step + 1}", "--", "*.py"], cwd).stdout
        added = sum(int(l.split()[0]) for l in numstat.splitlines() if l.split() and l.split()[0].isdigit())
        rows.append(dict(domain=domain, treat=treat, trial=n, step=step + 1, skill=skill, lines=added,
                         ran=ran, valid=sc["valid"], quality=sc["quality"], score_note=sc["note"],
                         row_errors=sc.get("row_errors"), mean_errors=sc.get("mean_errors"),
                         row_mre=sc.get("row_mre"), mean_mre=sc.get("mean_mre"),
                         flags=flags, label_check=labels, args=key["args"], prepared_sha256=key["sha256"],
                         script_sha256=hashlib.sha256(code.encode()).hexdigest(),
                         secs_run=round(secs_run, 2), secs_llm=round(secs_llm, 1), chars=len(reply), llm=spend,
                         imports_prior=any(re.search(rf"\bask{i + 1}\b", code) for i in range(step)),
                         imports_ezr=bool(re.search(r"\bezr\b", code))))
        prior.append(fname)
        print(f"{domain} {treat} trial{n:02d} ask{step + 1}: {'ran' if ran else 'FAILED'}, "
              f"{'valid RESULT' if sc['valid'] else 'no valid RESULT'}", flush=True)
    json.dump(manifest(domain, treat, n, label, reported, cwd), open(os.path.join(cwd, "manifest.json"), "w"), indent=1)
    json.dump(rows, open(os.path.join(cwd, "done.json"), "w"), indent=1)
    # Keep the trial's own git history (tags step0..step10) as one bundle file and
    # drop the nested .git, so the parent repo can commit the generated files.
    sh(["git", "bundle", "create", "history.bundle", "--all"], cwd)
    rmtree(os.path.join(cwd, ".git"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--domain", default="smells", help="smells, deeparch, xomo, a comma list, or all")
    ap.add_argument("--treatment", default="all", help="T1..T6, a comma list, or all")
    ap.add_argument("--trials", type=int, default=3); ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--label", default="", help="e.g. shakedown: output goes to <label>/ and <label>/trials.jsonl, "
                    "never to trials/ or results/")
    ap.add_argument("--max-calls", type=int, default=None, help="stop before making more than this many claude -p calls")
    ap.add_argument("--oneshot", action="store_true", default=ONESHOT, help="the one-shot arms T8-T10 (not defined yet)")
    a = ap.parse_args()
    if a.oneshot:
        sys.exit("the one-shot arms T8-T10 are a switch that is off and not yet defined; ask Greg")
    bad = preflight()
    if bad:
        sys.exit("preflight failed; nothing was run:\n- " + "\n- ".join(bad))
    domains = list(DOMAINS) if a.domain == "all" else a.domain.split(",")
    treats = list(TREATMENTS) if a.treatment == "all" else a.treatment.split(",")
    CALLS["cap"] = a.max_calls
    if a.label:
        base, out = os.path.join(ROOT, a.label), os.path.join(ROOT, a.label, "trials.jsonl")
    else:
        base, out = os.path.join(ROOT, "trials"), os.path.join(ROOT, "results", "trials.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    jobs = [(dmn, t, n) for dmn in domains for t in treats for n in range(1, a.trials + 1)]
    with ThreadPoolExecutor(a.jobs) as pool:
        for rows in pool.map(lambda j: trial(*j, base, a.label), jobs):
            with open(out, "a") as f:
                for r in rows: f.write(json.dumps(r) + "\n")
    seen, keep = set(), []                             # de-duplicate (reruns append)
    for line in (open(out) if os.path.exists(out) else []):
        r = json.loads(line); k = (r["domain"], r["treat"], r["trial"], r["step"])
        if k not in seen: seen.add(k); keep.append(line)
    open(out, "w").writelines(keep)
    rows = [json.loads(l) for l in keep]
    print(f"{len({(r['domain'], r['treat'], r['trial']) for r in rows})} trials, {len(rows)} steps, "
          f"{sum(not r['ran'] for r in rows)} failed, {sum(not r['valid'] for r in rows)} without a valid RESULT; "
          f"{CALLS['made']} claude -p calls made in this run")
    if STOP.is_set():
        sys.exit("run ended early; rerun the same command to finish the unfinished trials")


if __name__ == "__main__":
    main()
