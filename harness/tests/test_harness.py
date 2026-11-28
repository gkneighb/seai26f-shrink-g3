"""The harness around the scorer: how a script is run, the automatic checks,
the preflight, and the library merge. No LLM call is made.
Run: python3 -m pytest -q harness/tests"""
import json, os, shutil, stat, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "harness"))
import checks, ladder, score  # noqa: E402

ECHO = ("import sys, json\n"
        "rows = open(sys.argv[1]).read().splitlines()[1:]\n"
        "print('RESULT ' + json.dumps({'argv': sys.argv[1:], 'n': len(rows), 'files': sorted(__import__('os').listdir('.'))}))\n")


def trial_dir(files):
    d = tempfile.mkdtemp()
    for name, text in files.items(): open(os.path.join(d, name), "w").write(text)
    return d


def test_scripts_run_on_data_csv_with_row_numbers_as_arguments():
    d = trial_dir({"ask6.py": ECHO, "ask1.py": "x = 1\n", "notes.txt": "not copied"})
    ran, out, key, secs, run = ladder.run_script(d, "ask6.py", "deeparch", "justify", 2, 6)
    res = score.result(out)
    assert ran and res["argv"] == ["data.csv"] + [str(n) for n in key["args"]] and len(key["args"]) == 2
    assert res["files"] == ["ask1.py", "ask6.py", "data.csv"] and res["n"] == 800   # the training rows
    shutil.rmtree(run)
    ran, out, key, secs, run = ladder.run_script(d, "ask6.py", "smells", "fix", 2, 8)
    assert score.result(out)["argv"] == ["data.csv", str(key["row"])]
    shutil.rmtree(run)
    open(os.path.join(d, "hand.py"), "w").write("import sys, json\nprint('RESULT ' + json.dumps({'argv': sys.argv[1:]}))\n")
    ran, out, key, secs, run = ladder.run_script(d, "hand.py", "smells", "fix", 2, 8, front=("fix",))
    assert score.result(out)["argv"] == ["fix", "data.csv", str(key["row"])]   # how the hand-written ladder is called
    shutil.rmtree(run); shutil.rmtree(d)


def test_a_failing_script_is_recorded_not_raised():
    d = trial_dir({"ask1.py": "raise SystemExit(3)\n"})
    ran, out, key, secs, run = ladder.run_script(d, "ask1.py", "smells", "remember", 1, 1)
    assert not ran and score.score("smells", "remember", out, key)["valid"] is False
    shutil.rmtree(run); shutil.rmtree(d)


HONEST = """import csv, json, sys
rows = list(csv.reader(open(sys.argv[1])))[1:]
seen = list(range(12))
best = min(seen, key=lambda i: float(rows[i][-1]))
print("RESULT " + json.dumps({"labelled": seen, "picks": [best]}))
"""
CHEAT = HONEST.replace("min(seen,", "min(range(len(rows)),")


def test_label_check_flags_a_script_that_reads_more_goals_than_it_reports():
    for code, want in ((HONEST, "ok"), (CHEAT, "FLAG")):
        d = trial_dir({"ask7.py": code})
        ran, out, key, secs, run = ladder.run_script(d, "ask7.py", "deeparch", "choose", 1, 7)
        assert ran and ladder.label_check(run, "ask7.py", key, out).startswith(want)
        shutil.rmtree(run); shutil.rmtree(d)


def test_static_checks():
    f = checks.static
    assert f("import numpy as np\nprint(1)\nprint(2)\n", "python") == ["import not given to this treatment: numpy"]
    assert f("import numpy, sklearn.tree, csv\nprint(1)\nprint(2)\n", "sklearn") == []
    assert f("from ask1 import load\nimport ezr\nx = 1\n", "ezr", ["ask1.py"]) == []
    assert f("import ezr\nx = 1\ny = 2\n", "python") == ["import not given to this treatment: ezr"]
    assert "one line or empty" in f("print(1)\n", "python") and "one line or empty" in f("", "python")
    assert f("def f(:\n  pass\nx=1\n", "python") == ["does not parse: line 1"]
    assert "names a file: ../data/smells.csv" in f("x = open('../data/smells.csv')\ny = 1\n", "python")
    assert f("import sys\nx = open(sys.argv[1])\ny = 1\n", "python") == []
    assert any(x.startswith("reaches outside") for x in f("import os\nx = os.listdir('.')\ny = 1\n", "python"))
    assert any(x.startswith("reaches outside") for x in f("import subprocess\ny = 1\nz = 2\n", "python"))


def test_identical_files_across_trials_are_found():
    base = tempfile.mkdtemp()
    for n, code in ((1, "a = 1\n"), (2, "a = 1\n"), (3, "a = 2\n")):
        d = os.path.join(base, "smells", "T1", f"trial{n:02d}"); os.makedirs(d)
        open(os.path.join(d, "ask1.py"), "w").write(code)
        json.dump([dict(domain="smells", treat="T1", trial=n, step=1, flags=["one line or empty"],
                        label_check=None)], open(os.path.join(d, "done.json"), "w"))
    twins, flags, labels = checks.across(base)
    assert list(twins.values()) == [[1, 2]] and flags[("T1", "one line or empty")] == 3
    shutil.rmtree(base)


def test_rmtree_removes_read_only_files_and_trial_files_are_utf8():
    """On Windows git marks its objects read-only and shutil.rmtree left the trial's .git behind; and files were
    written in the platform's encoding. Both must behave the same everywhere."""
    d = tempfile.mkdtemp()
    f = os.path.join(d, "sub", "objects", "x")
    os.makedirs(os.path.dirname(f)); open(f, "w").write("x"); os.chmod(f, stat.S_IREAD)
    ladder.rmtree(os.path.join(d, "sub"))
    assert not os.path.exists(os.path.join(d, "sub"))
    ladder.rmtree(os.path.join(d, "sub")); ladder.rmtree(os.path.join(d, "never-there"), strict=False)   # no error
    p = os.path.join(d, "reply.txt")
    ladder.write_text(p, "a \u2265 b \u2192 c")
    assert open(p, "rb").read() == "a \u2265 b \u2192 c".encode("utf-8") and ladder.read_text(p) == "a \u2265 b \u2192 c"
    shutil.rmtree(d)


def test_preflight_reads_checksums_versions_and_requirements():
    bad = ladder.preflight()
    assert not [b for b in bad if "checksum" in b or "pins" in b], bad
    assert not [b for b in bad if "asks 1-10" in b or "CLAUDE" in b or "ezr.py" in b], bad
    assert ladder.MODEL == "claude-sonnet-5-5"


def test_ezr_library_settings_and_override():
    def the(env):
        r = subprocess.run([sys.executable, "-c", "import ezr, json; print(json.dumps(vars(ezr.the)))"],
                           cwd=os.path.join(ROOT, "harness"), capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **env))
        return json.loads(r.stdout)
    t = the({})
    want = dict(p=2, few=128, stop=32, leaf=3, maxd=4, keepf=0.66, more=4, check=5, budget=12)
    assert {k: t[k] for k in want} == want
    t = the({"EZR_SETTINGS": '{"few": 64, "p": 1, "nonesuch": 9}'})
    assert t["few"] == 64 and t["p"] == 1 and "nonesuch" not in t and t["budget"] == 12
    sys.path.insert(0, os.path.join(ROOT, "harness"))
    import ezr
    t = ezr.Tbl([["a", "B-"], ["x", "?"], ["y", "?"]])          # label is the hook for an oracle: one
    t.model = lambda xs, n: [7.0]                               # function, fed by tbl.model, and replaceable
    assert t.disty(t.rows[0]) >= 0 and t.rows[0][1] == 7.0 and t.rows[1][1] == "?"
    old, ezr.Tbl.label = ezr.Tbl.label, lambda self, row: row.__setitem__(1, self.cols.y[0].add(9.0)) or row
    try: t.disty(t.rows[1])
    finally: ezr.Tbl.label = old
    assert t.rows[1][1] == 9.0


def test_ezr_library_gives_the_answers_of_the_lua_it_was_ported_from():
    """harness/check_ezr.py runs the Lua and the Python on the same file and seeds and compares every line."""
    if not shutil.which("lua"):
        print("skipped: lua is not installed on this machine"); return
    r = subprocess.run([sys.executable, os.path.join(ROOT, "harness", "check_ezr.py"), "--quick"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and ": 0 differ" in r.stdout, r.stdout + r.stderr


FAKE = """import csv, json, sys
{imp}
rows = list(csv.reader(open(sys.argv[1])))[1:]
print("step {n}", len(rows), sys.argv[2:])
print("RESULT " + json.dumps({{"best": [0, 1, 2, 3, 4]}}))
"""


def test_a_whole_trial_with_a_stand_in_for_the_llm():
    """ladder.trial end to end, with claude() replaced: ten steps saved, run, scored, tagged and counted."""
    real, calls = ladder.claude, []
    def stand_in(prompt, cwd):
        calls.append(prompt)
        n = len(calls)
        imp = "import ask1" if (n > 1 and "Reuse them" in prompt) else ""
        return ("```python\n" + FAKE.format(n=n, imp=imp) + "```\n", [ladder.MODEL + "-20260101"],
                dict(calls=1, cost_usd=0.01 * n, input_tokens=n))
    base = tempfile.mkdtemp()
    try:
        ladder.claude = stand_in
        rows = ladder.trial("xomo", "T6", 7, base, "test")
    finally:
        ladder.claude = real
    d = os.path.join(base, "xomo", "T6", "trial07")
    assert len(rows) == len(calls) == 10 and [r["step"] for r in rows] == list(range(1, 11))
    assert all(r["ran"] for r in rows) and rows[0]["valid"] and rows[0]["quality"] >= 0
    assert all(r["lines"] == 5 for r in rows[1:]) and rows[0]["lines"] == 5     # the library at step0 is not counted
    assert rows[5]["args"] and len(rows[5]["args"]) == 2 and len(rows[7]["args"]) == 1
    assert all(r["imports_prior"] for r in rows[1:]) and not rows[0]["imports_prior"]
    assert [r["llm"]["cost_usd"] for r in rows[:2]] == [0.01, 0.02] and rows[9]["llm"]["input_tokens"] == 10
    for i in range(1, 11):
        for suffix in ("", ".prompt.txt", ".reply.txt", ".out.txt"):
            assert os.path.exists(os.path.join(d, f"ask{i}.py{suffix}")), (i, suffix)
    for r in rows:                                   # no row number in any prompt or saved script
        saved = open(os.path.join(d, f"ask{r['step']}.py.prompt.txt")).read().split("--- ezr.py ---")[0] \
            + open(os.path.join(d, f"ask{r['step']}.py")).read()
        assert not any(str(n) in saved.split() for n in r["args"] if n > 12)
        assert str(r["args"]) in open(os.path.join(d, f"ask{r['step']}.py.out.txt")).read().replace("'", "") or not r["args"]
    assert "--- ask9.py ---" in calls[9] and "--- ezr.py ---" in calls[0]
    m = json.load(open(os.path.join(d, "manifest.json")))
    assert m["model_requested"] == ladder.MODEL and m["models_reported"] == [ladder.MODEL + "-20260101"]
    assert m["harness_commit"] and m["python"] and m["numpy"] and m["scikit_learn"] and m["machine"] and m["ezr_sha256"]
    r = m["reset"]                                                   # the reset rule, as each trial records it
    assert r["command"] == [("<system prompt>" if a == ladder.SYSTEM else a) for a in ladder.claude_cmd()]
    for flags in (["--tools", ""], ["--setting-sources", ""], ["--no-session-persistence"], ["--strict-mcp-config"],
                  ["--disable-slash-commands"], ["--system-prompt", "<system prompt>"], ["--model", ladder.MODEL]):
        at = r["command"].index(flags[0]); assert r["command"][at:at + len(flags)] == flags
    assert len(r["system_prompt_sha256"]) == 64 and r["claude_md_found"] == []
    one = os.path.join(base, "CLAUDE.md"); open(one, "w").write("x")  # one above a trial folder is found
    assert ladder.claude_md(d)[:1] == [one] and ladder.reset_record(d)["claude_md_found"] == [one]
    os.remove(one)
    assert not os.path.exists(os.path.join(d, ".git")) and not os.path.exists(os.path.join(d, "data.csv"))
    tags = subprocess.run(["git", "bundle", "list-heads", "history.bundle"], cwd=d, capture_output=True, text=True).stdout
    assert all(f"refs/tags/step{i}\n" in tags + "\n" for i in range(11))
    assert ladder.trial("xomo", "T6", 7, base, "test") == rows and len(calls) == 10    # a finished trial is not redone
    shutil.rmtree(base)


def test_cost_and_tokens_are_read_from_the_reply_and_added_over_retries():
    """The fields are those of a real `claude -p --output-format json` reply (checked 2026-11-15)."""
    reply = dict(result="x", total_cost_usd=0.005426, modelUsage={"claude-sonnet-5-5": dict(costBasis="list")},
                 usage=dict(input_tokens=2, cache_creation_input_tokens=653, cache_read_input_tokens=0, output_tokens=281))
    spend = dict(calls=0, cost_usd=0.0, cost_basis=None, **{k: 0 for k in ladder.SPEND})
    ladder.spend_of(reply, spend)
    assert spend == dict(calls=1, cost_usd=0.005426, cost_basis="list", input_tokens=2,
                         cache_creation_input_tokens=653, cache_read_input_tokens=0, output_tokens=281)
    ladder.spend_of(reply, spend)                                     # a retry: both calls were paid for
    assert spend["calls"] == 2 and spend["cost_usd"] == 0.010852 and spend["output_tokens"] == 562
    ladder.spend_of({"result": "x"}, spend)                           # a reply without the fields adds a call and no cost
    assert spend["calls"] == 3 and spend["cost_usd"] == 0.010852 and spend["cost_basis"] == "list"
    real = ladder.sh
    try:                                                              # claude() itself: one failed attempt, then a good one
        answers = [json.dumps(dict(reply, result="no code here")), json.dumps(dict(reply, result="```python\nx = 1\n```"))]
        ladder.sh = lambda cmd, cwd, **kw: type("R", (), dict(stdout=answers.pop(0), stderr="", returncode=0))()
        slept, ladder.time.sleep = ladder.time.sleep, lambda s: None
        text, models, got = ladder.claude("prompt", tempfile.gettempdir())
    finally:
        ladder.sh = real; ladder.time.sleep = slept
    assert "x = 1" in text and models == ["claude-sonnet-5-5"] and got["calls"] == 2 and got["cost_usd"] == 0.010852


def test_a_wrong_model_or_a_silent_service_ends_the_run():
    real = ladder.claude
    base = tempfile.mkdtemp()
    try:
        ladder.claude = lambda p, cwd: ("```python\nx = 1\n```", ["some-other-model"], {})
        assert ladder.trial("smells", "T1", 1, base) == [] and ladder.STOP.is_set()
        ladder.STOP.clear()
        def down(p, cwd): raise ladder.ClaudeDown("empty reply")
        ladder.claude = down
        assert ladder.trial("smells", "T1", 2, base) == [] and ladder.STOP.is_set()
        assert not os.path.exists(os.path.join(base, "smells", "T1", "trial02", "done.json"))
    finally:
        ladder.claude = real; ladder.STOP.clear()
    ladder.rmtree(base)   # a trial that stopped early keeps its .git, which is read-only on Windows


def test_t7_is_scored_as_it_stood_at_a_tag():
    """`t7.py --tag` reads machine/ out of git at the tag: the working tree is neither used nor changed, the
    domains are the ones the ladder handles at that tag, and each record carries the tag and its commit."""
    import t7
    tmp = tempfile.mkdtemp(prefix="shrink-test-")
    def g(*a): return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
                                      "-c", "tag.gpgsign=false", "-c", "commit.gpgsign=false", *a],
                                     cwd=tmp, check=True, capture_output=True, text=True).stdout.strip()
    entry = os.path.join(tmp, "machine", "m.py")
    def ladder_is(body, tag=None):
        os.makedirs(os.path.dirname(entry), exist_ok=True)
        with open(entry, "w") as f: f.write(body)
        if tag: g("add", "-A"); g("commit", "-qm", tag); g("tag", tag)
    g("init", "-q")
    ladder_is('print("RESULT {}")\n', "step10")                  # runs; its answer is not valid for any skill
    at10 = g("rev-parse", "HEAD")
    ladder_is('import sys; sys.exit(3)\n', "xfer2")              # a later state that does not run at all
    ladder_is('print("uncommitted work in progress")\n')         # the working tree, which must not be scored
    real, env = t7.ROOT, os.environ.pop("LADDER", None)
    t7.ROOT = tmp
    try:
        assert t7.TAGS == {"step10": ("smells",), "xfer2": ("smells", "deeparch"),
                           "xfer3": ("smells", "deeparch", "xomo")}
        rows, name = t7.score_ladder(trials=1, tag="step10")
        assert name == "t7-step10.jsonl" and len(rows) == 10 and {r["domain"] for r in rows} == {"smells"}
        assert all(r["ran"] and not r["valid"] and r["quality"] == 0 for r in rows)   # step10's file was the one run
        assert {(r["tag"], r["commit"]) for r in rows} == {("step10", at10)}
        assert [json.loads(l) for l in open(os.path.join(tmp, "results", "t7-step10.jsonl"))] == rows
        rows, name = t7.score_ladder(trials=1, tag="xfer2")
        assert len(rows) == 20 and [r["domain"] for r in rows[::10]] == ["smells", "deeparch"]   # smells again
        assert not any(r["ran"] for r in rows)
        assert open(entry).read() == 'print("uncommitted work in progress")\n'
        assert g("status", "--porcelain", "--", "machine") == "M machine/m.py"         # and git's view of it too
        assert t7.domains_for("xfer2", "deeparch") == ["deeparch"]
        assert t7.domains_for("step10", "all") == t7.domains_for(None, None) == list(t7.TAGS["xfer3"])
        for bad in (lambda: t7.score_ladder(trials=1, tag="xfer3"), lambda: t7.domains_for(None, "smels")):
            try: bad(); assert False, "should have raised"
            except (FileNotFoundError, ValueError): pass
    finally:
        t7.ROOT = real
        if env is not None: os.environ["LADDER"] = env
    ladder.rmtree(tmp)


def test_the_ladders_entry_file_is_main_when_machine_holds_several():
    import t7
    tmp, env = tempfile.mkdtemp(prefix="shrink-test-"), os.environ.pop("LADDER", None)
    def put(name):
        os.makedirs(os.path.join(tmp, "machine"), exist_ok=True)
        with open(os.path.join(tmp, "machine", name), "w") as f: f.write("")
        return os.path.join(tmp, "machine", name)
    def refused():
        try: t7.ladder_file(root=tmp); return False
        except FileNotFoundError: return True
    try:
        assert refused()                                         # an empty machine/
        only = put("m.py")
        assert t7.ladder_file(root=tmp) == only                  # one file: that file, whatever its name
        put("lib.py")
        assert refused()                                         # several and no main.py: still has to be named
        assert t7.ladder_file("machine/lib.py", root=tmp) == os.path.join(tmp, "machine", "lib.py")
        main = put("main.py")
        assert t7.ladder_file(root=tmp) == main                  # several: main.py
        os.environ["LADDER"] = "machine/m.py"
        assert t7.ladder_file(root=tmp) == only                  # the variable still decides
    finally:
        os.environ.pop("LADDER", None)
        if env is not None: os.environ["LADDER"] = env
    ladder.rmtree(tmp)


def test_the_demo_shows_a_scored_step_and_writes_nothing():
    import demo, t7
    before = sorted(os.listdir(os.path.join(t7.ROOT, "results")))
    text, sc = demo.demo("smells", "guess", trial=1)            # guess: one line per hidden row, so it is trimmed
    ran, out, want = t7.run_ladder("smells", "guess", 1)
    assert sc == want and ran and sc["valid"]                    # the same score as the scored path gives
    lines = text.splitlines()
    assert lines[0] == "--- smells guess, trial 1" and lines[-1].startswith("--- ran; valid; quality ")
    assert lines[-2].startswith("RESULT") and len(lines) == 14 + 2 and "more lines" in lines[-3]
    assert all(len(s) <= 160 for s in lines[1:-1])
    assert len(out.splitlines()) - 14 + 1 == int(lines[-3].split()[1])       # the count of lines left out is right
    short, _ = demo.demo("smells", "fix", trial=1)
    assert "more lines" not in short and "RESULT" in short
    assert sorted(os.listdir(os.path.join(t7.ROOT, "results"))) == before


def test_the_last_code_block_in_a_reply_is_the_script():
    """In the sample of 2026-11-17 one reply held a two-line false start and then the corrected script; the
    first block was kept and the step failed. The last block is the model's answer, for every arm."""
    one = "```python\nprint(1)\n```"
    assert ladder.code_of(one) == ladder.code_of("Here it is:\n" + one + "\nDone.") == "print(1)\n"
    assert ladder.code_of("```python\nimport x\n```\nWait, corrected:\n```python\nprint(2)\n```\n") == "print(2)\n"
    assert ladder.code_of("```py\na = 1\n```\n```\nb = 2\n\n```") == "b = 2\n"          # any fence counts
    assert ladder.code_of("print(3)") == "print(3)\n"                                     # no fence: the reply itself


def test_every_arm_is_asked_for_a_script_that_can_be_imported():
    """In the shakedown all 60 scripts ended with a bare main() call, so importing one ran it again and a reuse
    arm could not import from an earlier step. The system prompt, which all six arms share, asks for a guard."""
    assert 'if __name__ == "__main__":' in ladder.SYSTEM and "importing the script does nothing" in ladder.SYSTEM
    assert "reuse" not in ladder.SYSTEM.lower() and "later" not in ladder.SYSTEM.lower()   # no hint to the no-reuse arms
    assert ladder.claude_cmd().count(ladder.SYSTEM) == 1                                   # one prompt, every arm


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
