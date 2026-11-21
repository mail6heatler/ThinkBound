# Experiment log

One entry per run. Never delete entries; mark failed runs as failed and say why.

| Date | Run id | Config | Model | n questions | What changed | Result (risk / tokens / acc) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| YYYY-MM-DD | dev-001 | configs/default.yaml | R1-Distill-1.5B | 200 (pilot) | first collect | | check answer parsing on 20 samples by hand |

## Checklist before trusting a result

- [ ] Answer parser checked by hand on at least 50 random checkpoints
- [ ] No question appears in two of train / calib / test (dedupe by normalised text)
- [ ] Policy grid order fixed on train only, never on calib or test
- [ ] Realised risk reported over 20+ random splits, not one
- [ ] Token cost includes read-out branches and verifier/probe cost
- [ ] Seeds, model revision and vLLM version written in the run folder
