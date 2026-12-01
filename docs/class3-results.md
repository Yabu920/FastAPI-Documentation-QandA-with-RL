# Class 3 — Recorded results and limitations

## Problem and method

This extends the existing FastAPI documentation Q&A with a contextual bandit
choosing generation evidence depth (1, 3 or 5 ranked passages) or abstention.
The shared BM25 top-five retrieval is performed before the decision, so the
experiment does not claim to reduce retrieval search work. LinUCB uses question
length, top score, score gap, number of available passages and an intercept.
Only chosen actions receive feedback during shuffled development replay.

The committed dataset has 14 development questions (8 answerable, 6 insufficient
evidence), 14 validation (12/2), and 36 test (31/5), with original validation
and test labels preserved. Each of the 64 questions has four measured action
outcomes (256 rows expected). Five seeds replay 20 development epochs (280
decisions per seed) and freeze the policy before evaluation. Replaying fixed
outcomes is not five independent generator runs. Test questions were previously
used for Class 2 evaluation, so the test is held out from Class 3 training but
is not a fresh external benchmark.

Reward is +1 for proxy-correct answers, -2 for incorrect answers, 0 for
abstention, minus 0.0001 times estimated prompt/output token units.
The proxy requires complete keyword coverage, fully relevant citations and
supported sentences. These are not human correctness labels or actual billed
tokens. No external model API, new model training or simulated answers are used
in the measured run; the generator is extractive, not a Transformer.

## Original experiment (held-out test)

Evidence commit: 7ccfa66. See [summary](../reports/rl/summary.json),
[learning curve](../reports/rl/learning-curve.png),
[comparison plot](../reports/rl/held-out-comparison.png),
[reward table](../reports/rl/reward-table.json) and [decisions](../reports/rl/decisions.csv).

| Policy | Mean reward ± sample SD | Coverage | False abstention | Correct abstention |
|---|---:|---:|---:|---:|
| LinUCB | 0.000 ± 0.000 | 0.0% | 100.0% | 100.0% |
| Random | -1.023 ± 0.098 | 73.9% | 27.7% | 16.0% |
| Cheapest retrieval (k=1) | -1.091 ± 0.000 | 94.4% | 6.5% | 0.0% |
| Best fixed (dev) | 0.000 ± 0.000 | 0.0% | 100.0% | 100.0% |
| Always abstain | 0.000 ± 0.000 | 0.0% | 100.0% | 100.0% |

All five trained policies selected abstention for every test question (180/180).
Correct abstention is misleading alone: the system also declined every answerable
request. Development mean rewards for k=1,3,5 were -1.109, -1.440 and -1.484;
all were below abstain's zero reward. Checkpoint counts show abstention was
selected 274–277 times out of 280 development rounds per seed. The objective
incentivizes silence when answer quality is weak.

## Separate validation-only mitigation

Evidence commit: b357761. See [summary](../reports/rl-mitigation/summary.json)
and [seed results](../reports/rl-mitigation/seed-results.csv).
The alternative subtracts 2 for abstaining on an answerable labelled request,
including abstentions caused by the grounding gates. It is an exploratory
follow-up to the observed failure, not a replacement for the assignment reward.
No test outcomes enter this experiment; the deployed original checkpoint is unchanged.

| Validation metric | Original LinUCB | Alternative LinUCB |
|---|---:|---:|
| Original objective mean reward | 0.000 | -1.557 |
| Alternative objective mean reward | -1.714 | -1.557 |
| Coverage | 0.0% | 100.0% |
| Proxy accuracy among answered | N/A | 17.14% |
| False abstention | 100.0% | 0.0% |
| Correct abstention | 100.0% | 0.0% |
| Estimated token units / request | 0.0 | 715.2 |

Under the alternative objective, LinUCB (-1.557 ± 0.153) did not outperform
random (-1.541 ± 0.307) or best fixed k=1 (-1.389 ± 0.000). Coverage improved
but the policy answered every insufficient-evidence question. Do not report
the alternative as a successful or safer policy. Further work should improve
answer generation, assess reward proxy validity and use more representative
development questions before choosing a policy; a new independent test set
would be needed for a fresh confirmation.

## Concrete prediction inspection (AI-assisted, not human annotation)

The following examples are from the stored [manual-review template](../reports/rl/manual-review.csv)
and the original question labels. They illustrate issues, not a representative
accuracy estimate. Human review columns remain blank until team members actually
check the answers against the documentation.

- test-01, k=1: required query parameter. The answer says not to declare a
  default value; this matches the labelled answer point and relevant citation.
- test-02, k=3: path parameter containing slashes. The answer discusses OpenAPI
  limitations, but omits the labelled solution, the Starlette :path converter.
  It is insufficient despite having a related citation.
- test-03, k=1: query parameter named item-query. The retrieved answer instead
  describes Last-Event-ID headers, omitting the required Query alias. It is
  grounded in unrelated documentation and fails to answer the actual question.
- test-01, k=5: the answer still describes not declaring a default, but its
  selected source differs from the labelled source. The proxy marks it false;
  this suggests a possible overly strict source-label check, not proven
  semantic incorrectness. A human reviewer should verify the citation.

The live demo also showed the original adaptive policy abstaining on the
in-scope CORS middleware question. That illustrates the observed all-abstain
failure; ordinary Class 2 mode remains available.

## Reproducibility and scope

Follow [setup](class3-rl.md), preserve recorded evidence and rerun experiments
into a separate output directory when auditing. Numerical rewards should be
reproducible with the same corpus, configuration, package environment and seed
schedule; measured wall-clock timings may differ. This report is based on the
committed Windows experiment files, not an independently executed cloud run.
Latest test count must be recorded by the team after running pytest.


## Follow-up: context saturation and exploration

Development diagnostics (56 recorded rows, 14 questions) show that the raw
top BM25 scores range from 9.9549 to 35.9278, but their tanh-transformed feature
is effectively 1 for every question. Each retrieval depth produces only
3 proxy-correct answers out of 14 requests (3 of 8 answerable questions).
The mean reward is negative for every retrieval arm. For example, dev-01
retrieves documentation on optional query parameter *models*, rather than the
intended individual query parameter. High sentence support alone does not
establish that an answer addresses the question.

A new exploratory experiment uses log scores, a relative top-two score gap,
log question length and log score per word, standardized using development
questions only. It also compares a four-epoch balanced exploration schedule:
each of the four arms is tried once for each development request, followed
by ordinary LinUCB updates for the remaining 16 epochs. Total rounds, original
reward and five seeds are unchanged. The stored top-five ranking supplies
observable features; labels are used only for feedback and evaluation.
Three variants isolate scaling and the additional warmup effect.

Run from the repository root:

```powershell
.\.venv-rl\Scripts\python.exe -m docqa.rl_context_experiment
```

Reports are saved separately to reports/rl-context. Only dev/validation rows
are used; original held-out results and deployed checkpoint remain unchanged.
No improvement on unseen questions is claimed before the new results are
reviewed. This does not change the underlying generator or fix its errors.


### Recorded context experiment

Evidence commit: 19b0b2e. [Validation comparison](../reports/rl-context/summary.json).
Five seeds, 14 validation questions, original reward, no test reuse.

| Variant | Mean reward ± SD | Coverage | Mean per-seed proxy accuracy | False abstention | Correct abstention |
|---|---:|---:|---:|---:|---:|
| Original | 0.000 ± 0.000 | 0% | N/A | 100% | 100% |
| Scaled context | -0.593 ± 0.169 | 38.57% | 15.71% | 55% | 100% |
| Scaled + balanced | -0.529 ± 0.121 | 30% | 6.67% | 65% | 100% |

Scaled context selected 1/3/5/0 passages 2/20/5/43 times across 70
validation decisions. It reduced false abstention without losing correct
abstention on the two insufficient-evidence validation questions. It did
not improve original reward, and proxy accuracy remains poor. Balanced
warmup improved exploration, but not coverage relative to scaling alone.

Windows verification at this evidence commit: 74 tests passed, 1 warning.
Class 2 UI correctly answered three inspected questions (required query
parameter, multiple query values, ge=1 validation) with citations.
Original adaptive mode declined in-scope requests as expected from its
learned failure. These are specific observed cases, not a population estimate.

The UI now offers an explicitly experimental scaled-context seed-0 frozen
policy (selected to illustrate coverage, not because it maximized reward).
Rerun the context experiment to export its checkpoint and configuration.
The original policy, reports and ordinary Q&A mode are preserved. No new
held-out performance or reliable answer quality is claimed. This mode
is not the default. The additional API requires a new regression run.


## Evidence-aware retrieval and generation follow-up

The previous experiments modify the learner but cannot repair irrelevant extractive answers. This isolated experiment recollects development and validation outcomes with normalized BM25, inverse-document-frequency weighted content coverage and heading coverage. Verbatim sentences are ranked by question relevance, specificity, heading relevance and passage rank, with a redundancy penalty. No labels or expected answers enter generation. The original grounding gates, reward, four actions, scaled-context LinUCB, five seeds and baselines are retained. The new pipeline is not deployed.

Run: `python -m docqa.rl_quality_experiment`. Outputs are stored separately in reports/rl-quality. Fixed-arm diagnostics separate answer quality from policy choice. The hindsight oracle is only a diagnostic upper bound on available action rewards, not a usable baseline or learned policy. This exploratory validation set has already been inspected; no independent held-out gain is claimed. No results are claimed before execution.


### Recorded quality experiment

Evidence commit b0eab9f; [summary](../reports/rl-quality/summary.json).
Windows verification before dashboard extension: 77 passed, 1 warning, 8.27 s.

| Validation metric | Original RAG | Evidence-aware RAG |
|---|---:|---:|
| Mean reward ± SD | -0.5932 ± 0.1691 | -0.5575 ± 0.1972 |
| Coverage | 38.57% | 45.71% |
| Mean per-seed proxy accuracy among answered | 15.71% | 28.36% |
| False abstention | 55% | 46.67% |
| Correct abstention | 100% | 100% |
| Mean estimated tokens/request | 360.31 | 289.63 |

Both pipelines used scaled-context LinUCB, 14 validation questions and five
seeds. Evidence-aware LinUCB selected 1/3/5/0 passages 21/6/6/37 times.
It outscored random (-1.1443) and cheapest retrieval (-1.0333) but not
best fixed or always abstain (0). Fixed k=1 proxy-correct counts rose
from 3/14 to 4/14 on both development and validation, while validation
k=5 fell from 2/14 to 1/14. Both hindsight oracles found a correct answer
on only 5/14 validation questions. Correct abstention was measured on
two insufficient-evidence questions repeated across seeds.
No independent test or statistical significance claim is warranted.
The read-only quality dashboard displays these results; existing live
answering modes are unchanged. Run final regression tests after updating.

### Final local verification

The user-reported Windows terminal run at commit `2629baa` showed 78 tests passed, one Starlette TestClient deprecation warning, and a duration of 10.56 seconds, followed by successful Uvicorn startup at 127.0.0.1:8000. The quality dashboard browser rendering and subsequent team review remain to be checked. This does not establish reliable adaptive answer quality or independently verified CI results.
