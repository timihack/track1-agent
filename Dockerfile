# --- Build stage: install dependencies into a venv ---
FROM python:3.11-slim AS builder

WORKDIR /build

RUN python -m venv /venv
ENV PATH="/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# --- Runtime stage: slim image with just the venv + app code ---
FROM python:3.11-slim AS runtime

RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

COPY --from=builder /venv /venv
ENV PATH="/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY app ./app

USER appuser

# Batch job, not a server: reads /input/tasks.json, writes /output/results.json,
# then exits. FIREWORKS_API_KEY / FIREWORKS_BASE_URL / ALLOWED_MODELS are
# injected by the evaluation harness at runtime -- never baked in here.
ENTRYPOINT ["python", "-m", "app.main"]