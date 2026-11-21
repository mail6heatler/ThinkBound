---
name: log-progress
description: Record ThinkBound progress everywhere at once — lab journal entry, journal "now" status, checklist ticks, and PROGRESS.md. Use after finishing a step, getting a number, making a decision, hitting a problem, or when the user says "log this" / "update the pages".
---

# Log progress

Claude makes these updates; the user never edits the pages. But the user must approve first: propose in one or two lines what will be logged and where, wait for a yes, then do it.

Journal: https://claude.ai/artifact/9XUoPmAXTzh7wBFYR5oGZo
Checklist: https://claude.ai/artifact/775tnmLvaWBw6WtRfU6P1H

## Steps

1. **Is it a result?** If it carries experimental numbers, run the `trust-check` skill first. If a check fails, log it as a `problem`, not a `finding`.
2. **Journal entry**: `ArtifactData` `set` on collection `entries`, new doc id `eYYYYMMDD<letter>` (next unused letter for that date):
   `{date: "YYYY-MM-DD", type: progress|finding|decision|problem|idea, stage: <0-10>, title, body, nums, createdAt: <ms epoch>}`
   - `title`: one line, plain words. `body`: what happened, what it means, what's next.
   - `nums`: the numbers with run id, e.g. `run dev-003 · risk 1.6% @ ε=2% · tokens −41%`. Empty if none.
3. **Now status**: `get` `meta/now`, then `update` it with `if_version`: `stage`, `focus`, `next[]`, `blockers[]`, `updated`.
4. **Checklist**: for each item now done, `update` `items/<id>` with `{done: true, doneAt: "YYYY-MM-DD"}` (read it first for `if_version`). Add a `note` when useful (run id, link). If work revealed a missing item, `set` a new one in the right `sec` with the next `ord`.
   Use `batch` when touching more than two documents.
5. **PROGRESS.md**: update "Last updated", "Where we are now", checklist counts (`list` items, count core/stretch done), and put the new entry at the top of "Recent journal entries" (keep the last 8).
6. **Experiment log**: if a run happened, add/finish its row in `notes/experiment-log.md`.
7. **Explainer**: if a subphase finished, mark it done in the Timeline tab data (`PH` in `ThinkBound.html`); if the method or headline results changed, update the Paper/Problem tabs. Republish with `url` = https://claude.ai/artifact/DGwq8Xg9rEVqKvLjBNYH1n.
8. Tell the user in one or two lines what was logged.

Stages: 0 Setup, 1 Reading, 2 Pilot, 3 Full collection, 4 Probe + calibration, 5 Baselines, 6 Serving benchmark, 7 Shift test, 8 Writing, 9 Submission, 10 Release.
Checklist sections: setup, lit, data, collect, method, base, serve, robust, valid, paper, submit, release.
