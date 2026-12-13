---
name: log-progress
description: Record ThinkBound progress everywhere at once — task board card, PROGRESS.md, the experiment log, and the explainer's Timeline. Use after finishing a step, getting a number, making a decision, hitting a problem, or when the user says "log this" / "update the pages".
---

# Log progress

Claude makes these updates; the user never edits the pages. But the user must approve first: propose in one or two lines what will be logged and where, wait for a yes, then do it.

| Where | Link | How to write it |
| --- | --- | --- |
| Task board | https://claude.ai/artifact/KjQhWA6aJNwejC7HkfVDRS | slug `97b056bd-8f13-44ff-b113-d0e11875d7d9`, collection `tasks`, via `db_list` / `db_query` then `db_write` |
| Blackbox explainer | https://claude.ai/artifact/DGwq8Xg9rEVqKvLjBNYH1n | local source `ThinkBound.html`, republish with `url` set to that link |
| PROGRESS.md, `notes/experiment-log.md` | — | local files |

The lab journal and the publication checklist were removed from the account (confirmed 29 Nov and 13 Dec 2026). Never write to them, and never recreate them: the task board replaces both.

## Steps

1. **Is it a result?** If it carries experimental numbers, run the `trust-check` skill first. If a check fails, log it as a `problem`, not a `finding`.
2. **Task board.** Read the card before writing it — `db_query` on `tasks` with `where {code: "1.1"}`, or `db_list` for the whole board. Ids are `t-<code with dots as dashes>`: task 1.1 → `t-1-1`, R.1 → `t-R-1`.
   - Every op on a card that already exists needs `ifVersion` from that read, and the whole call is refused if the card changed meanwhile. Send one `db_write` at a time; after a call with many ops wait 2 seconds.
   - **Tick steps**: `steps` is an array of `{sid, t, done}`, so a `merge` must carry the whole array with the `done` flags set. Leave `nextStep` alone here: it is the next unused `sid` (always one past the last step), not a pointer to the next unfinished step.
   - **Move the card**: `col` is `todo` → `doing` → `done`. When it moves to `doing` or `done`, set `order2` to that moment in ms epoch (cards in `todo` have no `order2`; `order` is the fixed board order and never changes). When it is finished also set `doneAt`, an ISO-8601 UTC timestamp.
   - **Notes**: put what happened in `notes`, with the run id and config for every number. Add to what is there rather than replacing it — `db_str_replace` on the `notes` field appends without resending the card.
   - **A new step** the work revealed: append `{sid: <current nextStep>, t: "...", done: false}` and raise `nextStep` by one.
3. **PROGRESS.md**: update "Last updated", "Where we are now" (stage, focus, next up, blockers), the task-board count in "Checklist progress" (count the cards with `col == "done"` out of 43), and put the new row at the top of "Recent entries" — `| YYYY-MM-DD | Progress/Finding/Decision/Problem/Idea | one line |` — keeping the last 8.
4. **Experiment log**: if a run happened, add or finish its row in `notes/experiment-log.md` (date, run id, config, model, n questions, what changed, result, notes). Never delete a row; mark a failed run as failed with the reason.
5. **Explainer**: if a subphase finished, update its status in the `PH` timeline data in `ThinkBound.html`, where each subphase is `[code, title, 'done'|'now'|'todo', note]`; if the method, the novelty position or the headline numbers changed, update the Paper, Problem and Reading tabs too. Republish with `url` = the explainer link above.
6. Tell the user in one or two lines what was logged.

Board phases: P0 Setup, R Reading & related work (right after P0), P1 Pilot, P2 Collection, P3 Probe + calibration, P4 Baselines, P5 Serving benchmark, P6 Shift test, P7 Writing, P8 Submission + release. Gates G1–G7 sit in the explainer's Timeline tab.
