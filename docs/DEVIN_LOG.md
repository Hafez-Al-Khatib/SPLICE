# Devin Engineering Log

## 2026-12-02 — T3 stopped: rejected-token routing prerequisites missing

The approved Step 0 baseline, `main` at `c743ec5230fe9dab08c962a9af275130e65571fc`, does not contain `profiling/draft_confidence.py` or `profiling/spec_sim.py`. It also lacks `profiling/stage1_analysis.py`, where the measured variant would be exposed. I checked the commit tree with `git ls-tree -r --name-only main` and stopped before downloading either Qwen checkpoint or starting a trace. No code, model data, or results were added.

Resume once the prerequisite scripts are available on the agreed baseline. The cloud baseline had 26 passing tests, not the 39 expected by the brief; its CPU-only Python 3.13 synthetic dry run passed. No cloud timings are SPLICE hardware results.
