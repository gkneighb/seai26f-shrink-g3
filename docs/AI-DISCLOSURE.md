# AI disclosure

What an LLM wrote, what we wrote, and which of its errors we caught. Kept
current as the project runs; the report's disclosure section is drawn from
this file.

## Provenance

| Part | Written by | Status |
|---|---|---|
| `machine/` (the hand-written ladder, treatment T7, tags `step1`–`step10`) | Greg Neighbors, by hand | not started; no LLM writes or edits anything in this folder |
| `docs/requirements.md` | drafted by an LLM (Claude) from the data | reviewed by Taylor Brown for #8 on 2026-11-15, with an LLM (Claude Code) checking the asks, glossary and figures against the data; Greg Neighbors reviews the change; approved by the lecturer by email on 2026-11-08, see `docs/approval.md` (#9) |
| `PREREG.md` | outline by an LLM (Claude Code); hypotheses copied verbatim from the assignment; in section 9, the "Quality at each tag" paragraph was drafted by an LLM (Claude Code, Nov 16) from a decision by Greg | outline only; Greg and Taylor write the final wording and the win conditions |
| `GOALPOSTS.md`, this file | LLM (Claude Code) wrote the headers and this table | entries are added by whoever makes the change |
| `harness/ladder.py`, `harness/score.py`, `harness/checks.py`, `harness/aggregate.py`, `harness/reexec.py`, `harness/t7.py`, `harness/check_ezr.py`, `harness/ezr-lua/trace.lua`, `harness/ezr-lua/trace.py` | LLM (Claude Code, Nov 13), ported from the earlier repo's instrument (also LLM-written, Nov 11) under `BUILD-INSTRUCTIONS.md` | instrument code: it measures the experiment and is not part of any treatment |
| `harness/stats.py` | LLM port, line for line, of the course's `same` in `ezr.lua` | instrument code |
| `harness/ezr-lua/ezr.lua`, `harness/ezr-lua/ezr-lib.lua`, `harness/ezr-lua/auto93.csv` | Tim Menzies, for the course (MIT licence); copied byte for byte | the original library and its sample data; reference only, not used by any trial |
| `harness/ezr-lua/ezr-verbose.lua` | a long-hand rewrite of `ezr.lua` by Taylor Brown, written by hand; an LLM (Claude, in the claude.ai chat) suggested the long-hand names and wrote or polished the comments | what the first `harness/ezr.py` (Nov 15) was ported from; `harness/check_ezr.py` still runs against it |
| `harness/ezr.py` | LLM (Claude Code, Nov 17): a straight port of `ezr.lua` to Python, one function at a time; `budget` set to 12. It replaced an LLM port of `ezr-verbose.lua` (Nov 15) | the library given to T5 and T6. Checked by `harness/check_ezr.py`, which runs the Lua and the Python on the same data and seeds: 40 runs, about 6,600 lines, none differing except where Lua's own dictionary order is undefined |
| `harness/tests/`, `tests/` | LLM (Claude Code) | tests of the instrument, and behaviour-only tests of the ladder |
| `harness/README.md`, `requirements.txt`, `.gitignore` | LLM (Claude Code) | tooling |
| `data/make_samples.py`, the Data section of `README.md` | LLM-drafted, run and committed by Greg | tooling |
| `trials/**` (once the run exists) | the six LLM treatments T1–T6, through `claude -p` | the experiment's subject matter; never edited by hand |


## LLM errors caught

Add one line per error as it is found, with the date, where it was, and how
it was caught. (The assignment: "zero caught errors reads as zero checking.")

1. 2026-11-13, earlier instrument, `score.py` `pick_quality`: a row's rank
   was its position in a sorted list, so rows tied for best scored
   unevenly (in smells, 100 rows tie for best). Caught in review of the
   build instructions against the data; replaced by a tie-aware rank.
2. 2026-11-13, build instructions, revision 2: the harness was to name the
   rows for justify and fix in the prompt's output note. A generated script
   would then hold the best-ranked row's number, and the reuse arms (T2,
   T4, T6) would read it out of that file when writing choose and race,
   while the no-reuse arms could not. Caught in review of the instructions,
   before any code was written. Row numbers now reach a script only as
   command-line arguments; none is in a prompt or a saved script, and
   `harness/tests` checks this.
3. 2026-11-13, `harness/score.py`, spot in smells: the harness planted five
   rows built by taking each input from a different real row. Every value
   in such a row is ordinary, so the rows were not strange; the real data
   holds more extreme methods. Caught by the shakedown: all six scripts
   scored 0, and none of four standard outlier measures ranked a planted
   row in the top 5 of 450. A planted row is now a copy of a real row with
   8 inputs set far above the column's largest value, and `harness/tests`
   checks that two plain measures find all five. The six saved scripts,
   re-run on the new files with no new LLM call, score 0.0 to 1.0 (mean
   0.6); the other 54 steps reproduce their scores.
4. 2026-11-13, `docs/requirements.md`, xomo notes: said `AAX` and `PRX` are
   ignored, but the data header, `harness/README.md` and `harness/tests`
   show that `BX` is ignored too. Caught in the #8 review by checking the
   doc against the data file. Corrected, with each column's correlation to
   the four outcomes.
5. 2026-11-17, `harness/ezr.py`, the straight port of `ezr.lua` (written by
   an LLM): the port copied the Lua's naming, where `NUM`, `SYM` and `TBL`
   are the classes and `Num`, `Sym` and `Tbl` are functions that build
   them. In Python the natural test `isinstance(c, Num)` then raises an
   error, because `Num` is a function. The port's checker did not catch
   this: it compares output with the Lua, line for line, and all 6,578
   lines matched. Caught by reading a failed step in the three-domain
   sample (deeparch, T5, flow), whose script made exactly that test. The
   sample was a labelled pretest, not a trial, so no trial data is
   affected. Fixed 2026-11-18, before `step0`: each pair is now one Python
   class named `Num`, `Sym`, `Tbl` and so on, with the upper-case names
   kept as other names for the same classes. The new file gives the same
   output as the old one and as the Lua. While checking the fix, a second
   gap in the checker was found and closed: it compared only the leaf
   sizes of the cluster tree, so a port that built the two halves in the
   wrong order would have passed; it now compares the two poles of every
   split.
