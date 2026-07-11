# track1-agent

**Track 1: General-Purpose AI Agent** — AMD Developer Hackathon

A batch-mode Docker container that reads a set of tasks spanning 8 capability
categories (factual knowledge, math reasoning, sentiment classification,
summarization, NER, code debugging, logical reasoning, code generation),
answers each one via Fireworks AI, and writes the results back out.

**Scoring is ascending by raw total token count (input + output, across every
Fireworks call) among submissions that clear an accuracy gate — not a dollar
cost metric.** Which model tier answers a task barely matters for score
directly; output length is almost the entire lever under our control. The
two things that actually move the token count are (1) how many output tokens
each call is allowed, and (2) a short per-category instruction nudging the
model away from padding its answer — both live in `app/prompt_shaping.py` and
are the first place to tune if you're not competitive on the leaderboard.

This is **not** a web service. Per the Participant Guide, the harness runs
the container once per evaluation: it mounts `/input/tasks.json`, expects
`/output/results.json` before the process exits, and reads `FIREWORKS_API_KEY`
/ `FIREWORKS_BASE_URL` / `ALLOWED_MODELS` from the environment.

## How routing works

```mermaid
flowchart TD
    A["/input/tasks.json"] --> B[For each task]
    B --> C{seen this exact<br/>prompt this run?}
    C -->|yes| D[Reuse cached answer<br/>0 additional tokens]
    C -->|no| E["classifier.py<br/>detect category + complexity"]
    E --> F["model_selector.py<br/>resolve tier -> concrete ALLOWED_MODELS id"]
    F --> P["prompt_shaping.py<br/>append short conciseness instruction,<br/>set category-specific max_tokens"]
    P --> G["fireworks_client.py<br/>POST FIREWORKS_BASE_URL/chat/completions"]
    G -->|success| H[Record answer + tokens]
    G -->|fails after retries| I[One fallback attempt on<br/>the largest tier]
    I -->|success| H
    I -->|fails| J[Empty-string answer<br/>task_id still included]
    D --> K["/output/results.json"]
    H --> K
    J --> K
```

1. **Category detection** (`classifier.py`) — deterministic keyword/regex
   matching against the 8 categories from the guide.
2. **Complexity scoring** (`classifier.py`) — length, reasoning-keyword
   density, and sentence/question structure, 0-1.
3. **Tier resolution**: each category has a baseline tier (e.g. sentiment
   classification defaults to `small`, logical reasoning defaults to
   `large`). High complexity can escalate a task one tier up; it never
   downgrades below the category baseline.
4. **Model catalog** (`model_selector.py`) — `ALLOWED_MODELS` ids aren't
   known until launch day, so tiers are resolved by parsing the `<N>b`
   parameter-count convention from the ids themselves (e.g. `gemma-3-4b-it`
   -> 2, `llama-70b-instruct` -> 70) and ranking ascending. If fewer than two
   distinct sizes can be inferred, it falls back to trusting `ALLOWED_MODELS`'s
   given order as the ascending cost/capability convention.
5. **Prompt shaping** (`prompt_shaping.py`) — this is the main lever for the
   token-count leaderboard. Every category gets a short, tailored instruction
   appended to the prompt (e.g. sentiment classification: *"State the label,
   then a one-sentence justification only."*) and a category-specific
   `max_tokens` cap. Budgets are not uniformly slashed: sentiment
   classification explicitly requires justifying the label per the guide, and
   math/logical reasoning keep more headroom since cutting reasoning tokens
   too aggressively risks failing the accuracy gate entirely — which scores
   zero and is far worse than a few extra tokens. Naturally short-answer
   categories (sentiment, NER) get the tightest budgets; code and reasoning
   categories get the most room.

## Harness contract compliance

| Requirement | How this satisfies it |
|---|---|
| Read `/input/tasks.json`, write `/output/results.json`, exit 0/non-zero | `app/main.py` — atomic write (temp file + rename) so a crash never leaves a malformed file |
| All calls through `FIREWORKS_BASE_URL`, only `ALLOWED_MODELS` ids | `fireworks_client.py` never targets any other URL; `model_selector.py` only ever resolves to ids parsed from `ALLOWED_MODELS` |
| Read key/URL/models from environment, not hardcoded | `config.py` — all three are required fields with no default, so a missing one fails fast rather than silently using a wrong value |
| Max 10 min total, <30s per task | `PER_TASK_TIMEOUT_SECONDS` (default 28s) enforced via `asyncio.wait_for`; `TOTAL_RUNTIME_BUDGET_SECONDS` (default 560s) checked before starting each task — once exhausted, remaining tasks get an immediate empty-answer fallback instead of attempting a call, guaranteeing every `task_id` still gets a results.json entry within the limit |
| `results.json` must be valid JSON; malformed scores zero | Every code path that can exit (success, partial failure, total failure) writes a well-formed JSON array — see `main()`'s exception handling |
| Do not hardcode or cache answers across unseen variants | Caching is scoped to a single process run only (`cache.py`) — created fresh at startup, discarded on exit, so it can only dedupe an exact-duplicate prompt *within the same batch*, never memorize across evaluation runs |
| `linux/amd64` manifest required | See build command below |
| Image ≤ 10GB | No local model weights are bundled (unlike an earlier local+remote design we scrapped once this guide clarified all inference must go through Fireworks) — this image is just Python + a few pure-Python deps, well under the limit |

## Setup

### 1. Local development environment

```bash
cp .env.example .env
# fill in a real FIREWORKS_API_KEY and, once published, real ALLOWED_MODELS ids
```

The harness injects real values at evaluation time — `.env` is for local
testing only and must not be baked into the submitted image (`.dockerignore`
already excludes it).

### 2. Run locally without Docker

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt

mkdir -p sample_input sample_output
cat > sample_input/tasks.json << 'EOF'
[
  {"task_id": "t1", "prompt": "What is the capital of France?"},
  {"task_id": "t2", "prompt": "Calculate 15% of 240."}
]
EOF

python -m app.main
cat sample_output/results.json
```

### 3. Build the image (must be linux/amd64)

```bash
docker buildx build --platform linux/amd64 --tag track1-agent:latest --push .
```

On Intel/AMD hosts or standard GitHub Actions runners, a normal `docker build`
already produces `linux/amd64` and no flag is needed — but `buildx` with the
explicit platform flag is required if you're building on Apple Silicon.

### 4. Run the container the way the harness will

```bash
docker run --rm \
  -e FIREWORKS_API_KEY=your_key \
  -e FIREWORKS_BASE_URL=https://api.fireworks.ai/inference/v1 \
  -e ALLOWED_MODELS=accounts/fireworks/models/minimax-m3,accounts/fireworks/models/kimi-k2p7-code,accounts/fireworks/models/gemma-4-31b-it,accounts/fireworks/models/gemma-4-26b-a4b-it,accounts/fireworks/models/gemma-4-31b-it-nvfp4 \
  -v "$(pwd)/sample_input:/input:ro" \
  -v "$(pwd)/sample_output:/output" \
  track1-agent:latest
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

All Fireworks calls are mocked with `respx` — no real API key or network
access is needed to run the suite.

## Design decisions worth knowing about

- **Fallback on failure, never a missing task_id.** If a task's chosen model
  fails (even after retries), one fallback attempt is made on the largest
  available tier before giving up. If that also fails, the task still gets a
  `results.json` entry with an empty-string answer rather than being omitted
  — the guide only specifies malformed JSON scores zero, so a present-but-empty
  answer seems safer than a missing task_id of unspecified consequence.
- **Strict input parsing.** `tasks.json` is validated as a whole; a
  structurally invalid file is treated as fatal (exit 1, empty `[]` written)
  rather than trying to salvage individual entries. A well-formed harness
  shouldn't produce a broken file, so this trades a little leniency for
  simplicity and a loud, honest failure if something upstream is wrong.
- **Bounded concurrency, not fully sequential.** `MAX_CONCURRENCY` (default 5)
  processes tasks in parallel — with a 30s-per-task ceiling and a 10-minute
  total budget, a purely sequential loop couldn't reliably get through more
  than ~20 tasks; concurrency is what makes the time budget realistic for
  larger batches.
- **Model catalog ranking is a heuristic, not certainty.** Until real
  `ALLOWED_MODELS` ids are published, size-inference from naming convention
  is the only signal available. Once real ids are known, spot-check
  `ModelCatalog.ranked_models` / `size_inference_used` against them and adjust
  `model_selector.py` if the naming convention doesn't hold.