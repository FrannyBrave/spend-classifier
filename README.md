# Spend Classifier

A Streamlit app with Anthropic Claude and an OpenAI function-calling integration that uses LLMs to classify procurement purchase-order lines into spend categories, with a human review queue for low-confidence predictions.

---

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

**Evidence status:** OpenAI integration code and mocked-response tests are included. No live OpenAI benchmark has been run or claimed. Existing Claude results are historical, unchanged. GitHub Copilot and Azure AI Foundry usage are not claimed.

To run a paid OpenAI comparative benchmark locally, set `OPENAI_API_KEY` in your private environment, optionally set `OPENAI_INPUT_PRICE_PER_M` and `OPENAI_OUTPUT_PRICE_PER_M` to current model prices, then run `python run_batch.py --model openai`. This sends 74 synthetic lines to OpenAI; review current prices and your account budget first. The reused dataset is a comparative benchmark, not a fresh held-out evaluation. Confidence is model-reported and not calibrated across providers. Errors are reported separately from accuracy among successful responses.

Run offline adapter tests with `python -m unittest discover -s tests -v`. Tests mock API responses; they do not prove live service compatibility.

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
├── classifier.py       # classify_line() — single API call, structured output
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
python run_batch.py --model haiku    # or --model sonnet
```

The batch scorer will not overwrite a saved results file if more than 10% of rows errored (for example during an API outage); pass `--force` to override. It exits with code 1 when a run fails.

## Deploying publicly

Live classification spends the API credits of whoever owns the key, so for a public demo:

- `SPEND_CLASSIFIER_DISABLE_LIVE=1` turns off the "Run classification" button, leaving the saved-results demo.
- `SPEND_CLASSIFIER_MAX_ROWS=100` (the default) caps the rows accepted from an uploaded CSV.
- Set a monthly spend limit on the key in the Anthropic Console.

---

## Results

Scored on this test set: 74 synthetic PO lines, confidence threshold 75%. These figures come from the saved batch runs in `results/`, not from a live run in the app.

|                       | Haiku            | Sonnet           |
|-----------------------|------------------|------------------|
| Accuracy              | 98.6% (73/74)    | 98.6% (73/74)    |
| Total cost            | $0.0169          | $0.3140          |
| Avg sec / line        | 1.68 s           | 2.23 s           |
| Lines sent to review  | 12               | 15               |

Both models missed one line each, and the misses were different lines: PO-1074 for Haiku and PO-1050 for Sonnet. The answer key flags both as ambiguous. On the Haiku run, all 62 lines above the threshold were correct, and its one error fell within the 12 flagged for review. The confidence score was a useful signal here: a reviewer needed to look at only 12 lines rather than all 74.

Haiku delivers the same accuracy at about 18 times lower cost and somewhat lower latency. For a task like spend classification, where the categories are well-defined and a review queue handles edge cases, Haiku is the practical choice.

---

## How this was built

Originally built with [Claude Code](https://claude.ai/code) as a personal demo project. The OpenAI extension was implemented with ChatGPT-assisted repository editing; firsthand Copilot use and live OpenAI benchmarking remain separate exercises. The PO lines and answer key are fully synthetic — not real company data.

The app was developed iteratively: project scaffolding, then the classifier with structured tool use, then the batch runner, then each tab of the UI, with the prompt and model tested against the answer key at each step.
