FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/

ENTRYPOINT ["python", "-m", "commercial_bi.pipeline"]
CMD ["--output-dir", "/app/outputs", "--days", "540", "--horizon", "30"]
