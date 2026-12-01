# Class 3 submission and demo checklist

## Integration review

Development branch: feat/rl-class3 in the fork Yabu920/FastAPI-Documentation-QandA.
Original base: cdd2cdd. Submit the continuation to AntnheD/FastAPI-Documentation-QandA
using a pull request that preserves the existing commits and review history.
Do not copy the entire project again or recreate commits under other people's names.

Proposed team review assignments (not a claim of completed contributions):

| Reviewer | Real work to complete |
|---|---|
| Member 1 | Verify original /ask, retrieval depth and pipeline regression tests; fix genuine issues if found. |
| Member 2 | Inspect LinUCB equations, selected-arm updates, checkpoint restoration and seed reproducibility. |
| Member 3 | Check dataset split integrity and reward rules; manually review predictions 1–10 in the existing template. |
| Member 4 | Reproduce evaluation and mitigation, inspect plots and review predictions 11–20. |
| Member 5 | Verify adaptive API/UI, write the demo narration and review reproduction instructions. |

Each member should record what they actually did in their own review or commit.
If code changes are needed, create a branch from the integrated development
branch and open a PR. Record actual names, test commands, results and changes
in the final README, and disclose AI assistance according to course rules.
An unchanged AI-generated module should not be presented as independently
authored by a member.

## Final checks

- Run python -m pytest -m "not slow" in the prepared lightweight environment.
- Validate the 64 questions with python -m docqa check-questions.
- Inspect recorded reward tables, two summaries, learning curve, comparison
  plot, checkpoints and seed logs. Keep original outputs unchanged.
- Try an answerable question in ordinary mode, then the same question in
  original adaptive mode, and an insufficient-evidence question.
- Load the evaluation results in the web UI. Open the mitigation summary
  and the comparison in docs/class3-results.md separately.
- Complete the manual-review CSV and record the actual team contributions.
- Merge reviewed changes into the original team repository, confirm the
  submitted branch and repository link, and submit the 8–10 minute video.

## Suggested 9-minute video

| Time | Content |
|---|---|
| 0:00–0:45 | Problem: Class 2 grounded Q&A and the Class 3 adaptive decision. |
| 0:45–2:00 | Architecture, four actions, observable context, LinUCB equations and reward. |
| 2:00–3:30 | Live ordinary Q&A, citation/debug view, and original adaptive behavior. |
| 3:30–5:00 | Dataset splits, measured outcomes, five seeds, replay and frozen test protocol. |
| 5:00–6:30 | Learning curve, baseline results and 100% false abstention failure. |
| 6:30–7:45 | Validation-only penalty experiment, coverage improvement and accuracy trade-off. |
| 7:45–9:00 | Concrete failure (test-03 or CORS), limitations, actual team work and reproducibility. |

Do not claim the learner beats the best fixed policy or that a Transformer
was evaluated for these results. Clearly distinguish the original held-out
experiment from the exploratory validation-only mitigation.

## Context experiment demo update

Use the Policy dropdown instead of the earlier checkbox. Show ordinary
Class 2 mode, original LinUCB failure and experimental scaled context only
as a validation-based research demonstration. Run the context experiment
before serving to export the checkpoint, and use the separate comparison
button. Discuss the low proxy accuracy and negative reward; never describe
the experimental policy as having improved held-out performance.

## Final verification and evidence preservation

The recorded local test run at `2629baa` passed 78 tests with one deprecation warning. Confirm all three dashboard buttons, including Compare answer quality experiments. Show the original held-out comparison, the validation-only mitigation and context results, and the quality comparison (28.36% proxy accuracy, 45.71% coverage, reward -0.5575). Keep the original failure and negative results visible. The last quality experiment is not a deployed answering policy. Do not regenerate reports into their committed paths during demo setup; use `verify-class3.ps1 -Serve` or `-Reproduce` for a separate audit. The script change itself still needs a local smoke check.
