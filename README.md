# FastAPI Documentation Q&A

A full-stack application for asking questions about FastAPI documentation.
Answers are generated from retrieved documentation passages and cite the
sections they come from; when the documentation does not support an answer,
the system abstains instead of guessing.

##  Tech Stack
- **Frontend:** static HTML/JavaScript page (`client/index.html`), served by the backend
- **Backend:** FastAPI / Python (`server/app.py`)
- **Q&A pipeline:** `src/docqa/` — BM25, dense (sentence-transformers) and hybrid
  retrieval, Hugging Face Transformer or extractive answer generation, and
  sentence-level grounding with citations

##  Project Structure
```
client/              Demo web page (calls POST /ask)
server/app.py        FastAPI app: /health, /ask, serves client/
src/docqa/
  corpus.py          Chunk model and JSONL loader
  preprocess.py      Markdown docs -> chunks.jsonl
  retrieval/         BM25, dense, hybrid retrievers
  generation/        Prompting, generators, grounding/abstention
  pipeline.py        Question -> retrieval -> generation -> grounded answer
  config.py          JSON configuration with command-line overrides
  errors.py          Error types used by the CLI and the API
  cli.py             `python -m docqa <command>`
  questions.py, metrics.py, evaluate_*.py   Evaluation
configs/             default.json (dense + flan-t5-base), final.json (hybrid + Qwen2.5-0.5B)
data/processed/      Preprocessed documentation chunks
data/evaluation/     64 labelled evaluation questions (14 dev / 14 val / 36 test)
tests/               Unit and integration tests
```

##  How to Run

### 1. Install
Python 3.10+ is required. A CPU is enough.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cpu torch   # optional: smaller CPU-only torch
pip install -e ".[server,test]"
```

### 2. Ask a question from the command line
```bash
python -m docqa ask "How do I make a query parameter optional?"
```
The default configuration downloads two small models from Hugging Face on
first use. For a quick run with no downloads, use BM25 retrieval and the
extractive generator:

```bash
python -m docqa ask "How do I make a query parameter optional?" \
  --set retrieval.method=bm25 --set generation.generator=extractive \
  --set generation.min_retrieval_score=0
```
Add `--debug` to see the retrieved passages and sentence support, or `--json`
for the full record.

### 3. Run the web app
```bash
uvicorn server.app:app --port 8000
```
Open http://127.0.0.1:8000/ for the demo page, or call the API directly:

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How do I make a query parameter optional?"}'
```
The server reads its configuration from `DOCQA_CONFIG` (default
`configs/default.json`). To use the tuned final configuration:
`DOCQA_CONFIG=configs/final.json uvicorn server.app:app --port 8000`.

### 4. Other commands
```bash
python -m docqa info                         # resolved configuration and corpus status
python -m docqa check-questions              # validate the evaluation set against the corpus
python -m docqa eval-retrieval --split val --methods bm25,dense
python -m docqa eval-answers --split test --config configs/final.json --tag test_final
```

##  Testing
```bash
python -m pytest
ruff check . && ruff format --check .
```
The tests need no model downloads; `tests/test_api_integration.py` runs the
full API -> pipeline -> retrieval -> generation path on the committed corpus.

##  Contributors
<<<<<<< Updated upstream
- [AntnheD](https://github.com/AntnheD) (Antnhe Debebe ATE/3036/14)
- [Yabu920](https://github.com/Yabu920) (Yeabsra Abera ATE/1291/14)
- [Rekik Alemayehu](https://github.com/rekikalemayehu) (Rekik Alemayehu ATE/2752/14)
- [tesamuel130](https://github.com/tesamuel130) (Samuel Tesfaye ATE/0561/14) 
- [ruthbiniam](https://github.com/ruthbiniam) (Ruth Biniam ATE/0179/14)
=======
- [AntnheD](https://github.com/AntnheD) (Antnhe Debebe)
- [Yabu920](https://github.com/Yabu920) (Yeabsra Abera)
- [Rekik Alemayehu](https://github.com/rekikalemayehu) (Rekik Alemayehu)
- [tesamuel130](https://github.com/tesamuel130) (Samuel Tesfaye) 
- [ruthbiniam](https://github.com/ruthbiniam) (Ruth Biniam)

## Class 3 — Adaptive retrieval and abstention

This branch extends the original RAG project with a contextual LinUCB learner,
four actions, labelled offline feedback, and an integrated adaptive Q&A mode.
See [Class 3 design and reproduction instructions](docs/class3-rl.md).
The offline demo does not require Docker, a GPU, or an external API key.
Results are generated from actual BM25/extractive predictions and labelled
correctness proxies. Do not describe them as Transformer or human-evaluated
performance. Run the experiment before using the adaptive UI.


### Recorded Class 3 results

The original five-seed experiment used the committed FastAPI corpus, BM25 and
extractive generation. LinUCB reached mean held-out reward 0.000 but abstained
on all 180 decisions; random scored -1.023 ± 0.098 and k=1 scored -1.091.
The validation-only false-abstention penalty experiment increased LinUCB
coverage from 0% to 100%, but proxy accuracy was only 17.14% and correct
abstention fell to 0%. Neither policy is a reliable adaptive Q&A system.

See [experiment analysis and limitations](docs/class3-results.md),
[original summary](reports/rl/summary.json),
[mitigation summary](reports/rl-mitigation/summary.json) and
[demo and team review guide](docs/class3-submission.md).
The original frozen policy remains available in the UI to demonstrate the
observed failure; use ordinary Class 2 mode for grounded Q&A.

### Context experiment demo

The validation-only scaled-context experiment achieved 38.57% coverage,
55% false abstention, 100% correct abstention and 15.71% mean per-seed
proxy accuracy. Original reward was -0.593 ± 0.169 versus 0 for always
abstaining. This illustrates a trade-off, not a reliable policy.

Run `python -m docqa.rl_context_experiment` after the original evaluation
to export the experimental checkpoint. The web UI offers ordinary Q&A,
original LinUCB and explicitly experimental scaled-context mode, plus
a separate validation comparison. Ordinary Q&A is the default.

### Final quality experiment and verified demo

Evidence-aware retrieval/extraction increased validation proxy accuracy (mean per seed among answered) from 15.71% to 28.36%, coverage from 38.57% to 45.71%, and reward from -0.5932 to -0.5575. Correct abstention remained 100% on two insufficient-evidence validation questions. Mean estimated token units declined from 360.31 to 289.63. Neither variant beats always-abstain on reward. The improved RAG remains an offline experiment, not a deployed live policy. See [quality report](reports/rl-quality/summary.json) and [full results](docs/class3-results.md).

Windows verification at commit `2629baa`: **78 passed, 1 warning, 10.56 seconds** (`pytest -m "not slow"`), followed by successful offline server startup. The warning was a Starlette TestClient deprecation. This is a reported local test run, not a new CI run.

For the submission branch, use PowerShell from the repository root:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./scripts/verify-class3.ps1 -Serve
```

The script uses the existing lightweight environment (or installs it if absent), checks tests and questions, then serves the committed demo artifacts without overwriting them. To reproduce all four experiments separately, add `-Reproduce` (with or without `-Serve`). New reports and a dependency snapshot are written under ignored `reports/reproductions/`; the recorded evidence and manual review are preserved. The server still uses the committed reports. See the [submission checklist](docs/class3-submission.md).
>>>>>>> Stashed changes
## Final Integration and Verification

The Class 3 reinforcement learning extension was integrated into the original Class 2 FastAPI Documentation Q&A project.

### Final Verification

- 78 automated non-slow tests passed.
- 64 evaluation questions validated.
- All three Q&A policies functionally verified.
- All three evaluation dashboards verified.
- Recorded experiment results and negative findings preserved.

### Contribution Areas

- Pipeline and retrieval integration.
- Contextual LinUCB and adaptive action selection.
- Reward mitigation and dataset validation.
- Evaluation and evidence-aware RAG experiments.
- API, frontend, documentation, and final integration.

The Class 3 implementation was integrated from the existing development repository, with module integration, testing, and code-quality fixes performed during the submission workflow.

### Limitations

The system uses offline reward replay and labelled proxy correctness. Experimental improvements were measured on the validation dataset. Answer accuracy remains limited, and no live reinforcement learning occurs during the demonstration.