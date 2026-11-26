FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr poppler-utils fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

ENV MREX_PROVIDER=rule-based
EXPOSE 8000
ENTRYPOINT ["mrex"]
CMD ["--help"]
# API instead of CLI:
#   docker run -p 8000:8000 --entrypoint uvicorn mrex mrex.api:app --host 0.0.0.0
