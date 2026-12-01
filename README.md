# Spend Classifier

A Streamlit app with Anthropic Claude and an OpenAI function-calling integration that uses LLMs to classify procurement purchase-order lines into spend categories, with a human review queue for low-confidence predictions.

---

## Quick product preview

![Spend Classifier results dashboard showing accuracy and confidence-based review](results-dashboard.webp)

*Actual Streamlit interface displaying saved Claude Haiku benchmark results on 74 synthetic purchase-order lines. The 75% confidence threshold routes 12 lines to human review.*

## Multi-provider extension

Select Claude Haiku, Claude Sonnet, or GPT-4.1 mini in the model selector. Both providers use the same classification instructions, six-category output contract, local validation, and review workflow. The OpenAI adapter requests a single named function with strict JSON Schema and disables parallel calls and SDK retries.

```mermaid
flowchart LR
    P["Purchase-order line"] --> S{"Provider selection"}
    S --> C["Claude tool calling"]
    S --> O["OpenAI strict function calling"]
    C --> V["Shared output validation"]
    O --> V
    V --> R["Confidence-based review and scoring"]
```

**Evidence status (December 1, 2026):** Six offline tests passed on Python 3.14.8; the owner verified the Streamlit interface, reproduced a live response parsing issue, retested the corrected adapter successfully, and completed a live 74-line OpenAI benchmark with zero API errors. Existing Claude results are historical and unchanged. GitHub Copilot and Azure AI Foundry usage are not claimed.

To run a paid OpenAI comparative benchmark locally, set `OPENAI_API_KEY` in your private environment, optionally set `OPENAI_INPUT_PRICE_PER_M` and `OPENAI_OUTPUT_PRICE_PER_M` to current model prices, then run `python run_batch.py --model openai`. This sends 74 synthetic lines to OpenAI; review current prices and your account budget first. The reused dataset is a comparative benchmark, not a fresh held-out evaluation. Confidence is model-reported and not calibrated across providers. Errors are reported separately from accuracy among successful responses.

Run offline adapter tests with `python -m unittest discover -s tests -v`. Tests mock API responses; live compatibility was separately checked by the owner. A regression test covers the observed response containing a complete function call with a `stop` finish reason; refusals, truncated responses, unexpected calls and invalid arguments remain rejected.

---

## Why

Categorizing PO lines is one of the most repetitive tasks in procurement. Analysts spend hours manually assigning spend categories to hundreds or thousands of lines so the business can answer basic questions like "how much did we spend on logistics last quarter?" This app automates that classification and routes low-confidence lines to a human review queue, combining speed with a lightweight quality-control step.

---

## What it does

- **Classify tab** — upload a CSV of PO lines (or use the built-in sample), choose a model, and run batch classification. Each line gets a category, a confidence score, a one-sentence reason, and token/latency metadata. Results download as CSV. A "Load saved results" button lets you demo without calling the API.
- **Review Queue tab** — set a confidence threshold (default 75%). Lines below it are queued for human review: approve the AI's category or override it from a dropdown. Decisions feed into the accuracy calculation.
- **Results tab** — accuracy of the AI alone and after human review, broken down above and below the threshold, a confusion matrix, and a side-by-side model comparison from saved batch runs.

**Six spend categories:** Direct Materials · MRO · Logistics & Freight · IT & Software · Professional Services · Facilities

---

## How it works

1. Each PO line (supplier, description, amount) is sent to the selected provider API with a system prompt containing the category definitions and tie-breaker rules.
2. The model responds by calling a structured tool (`record_classification`) that enforces a valid category, a 0–1 confidence score, and a one-sentence reason — no text parsing needed.
3. Lines above the confidence threshold are auto-accepted; lines below go to the review queue.
4. Final categories (AI or human-corrected) are scored against an answer key.

---

## Project structure

```
spend-classifier/
├── app.py              # Streamlit UI (Classify, Review Queue, Results tabs)
├── classifier.py       # provider dispatch and shared validation
├── openai_provider.py  # strict OpenAI function calling adapter
├── tests/              # offline provider and regression tests
├── run_batch.py        # Batch runner: classifies all lines, scores accuracy, saves CSV
├── config.py           # Model IDs and pricing constants, loads .env
├── data/
│   ├── sample_po_lines.csv   # 74 synthetic PO lines
│   ├── answer_key.csv        # Correct categories for scoring
│   └── categories.md         # Category definitions and tie-breaker rules
└── results/            # Saved batch-run CSVs from run_batch.py (committed)
```

---

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=your_key_here
# Optional alternative provider:
OPENAI_API_KEY=your_openai_key_here
```

---

## Run the app

```bash
streamlit run app.py
```

## Run the batch scorer

```bash
python run_batch.py --model haiku    # or --model sonnet / --model openai
```

The batch scorer will not overwrite a saved results file if more than 10% of rows errored (for example during an API outage); pass `--force` to override. It exits with code 1 when a run fails.

## Deploying publicly

Live classification spends the API credits of whoever owns the key, so for a public demo:

- `SPEND_CLASSIFIER_DISABLE_LIVE=1` turns off the "Run classification" button, leaving the saved-results demo.
- `SPEND_CLASSIFIER_MAX_ROWS=100` (the default) caps the rows accepted from an uploaded CSV.
- Keep API credentials private; configure provider-side spending controls. Public demos should keep live calls disabled.

---

## Results

Scored on this test set: 74 synthetic PO lines, confidence threshold 75%. These figures come from the saved batch runs in `results/`, not from a live run in the app.

| Metric | Claude Haiku | Claude Sonnet | OpenAI GPT-4.1 mini |
|---|---:|---:|---:|
| Accuracy | 98.6% (73/74) | 98.6% (73/74) | 95.9% (71/74) |
| Historical estimated cost | $0.0169 | $0.3140 | Not configured |
| Average seconds / line | 1.68 | 2.23 | 1.213 |
| Lines sent to review (<75% confidence) | 12 | 15 | 5 |

OpenAI run: `gpt-4.1-mini-2025-04-14`, December 1, 2026, 46,213 input tokens, 2,925 output tokens, 0 API errors. [Saved OpenAI results](results/gpt-4.1-mini-2025-04-14.csv). Actual billed cost was not measured; token pricing can be configured locally.

**Error analysis:** OpenAI missed PO-1020 (floor marking tape, Facilities instead of MRO), PO-1067 (vague IT supplier charge, Professional Services instead of IT & Software), and PO-1074 (ambiguous electrical components, Direct Materials instead of MRO). Only PO-1067 fell below the 75% review threshold. Two wrong predictions had 90% model-reported confidence; 2 of 69 auto-accepted predictions were wrong. Confidence is not calibrated probability and lower review volume alone is not proof of better quality.

The historical Claude runs each missed one different ambiguous line (Haiku PO-1074; Sonnet PO-1050). Haiku caught its error in its review queue. Retain Haiku as the default on this small benchmark: higher observed accuracy than OpenAI, its sole error flagged for review, and lower historical estimated cost than Sonnet. OpenAI was fastest in this run. No prompt tuning was performed against the OpenAI errors.

**Limitations:** one OpenAI batch compared with historical Claude runs, not a controlled simultaneous experiment; the same small synthetic answer key was reused, not an independent held-out set. Latency and prices can change. No production outcomes, confidence calibration, or statistical superiority are established. 

---

## How this was built

Originally built with [Claude Code](https://claude.ai/code) as a personal demo project. The OpenAI extension was implemented with ChatGPT-assisted repository editing; the owner performed local testing, live diagnosis and retesting, and committed the measured benchmark results. Firsthand Copilot and Azure AI Foundry use remain separate exercises. The PO lines and answer key are fully synthetic — not real company data.

The app was developed iteratively: project scaffolding, then the classifier with structured tool use, then the batch runner, then each tab of the UI, with the prompt and model tested against the answer key at each step.
