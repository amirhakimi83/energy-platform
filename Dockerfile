FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

# Optional package mirror, for networks where PyPI is slow or blocked. Compose takes it
# from PIP_INDEX_URL in .env; plain docker build takes --build-arg PIP_INDEX_URL=...
ARG PIP_INDEX_URL
COPY requirements.txt .
RUN pip install --no-cache-dir ${PIP_INDEX_URL:+--index-url "$PIP_INDEX_URL"} -r requirements.txt
# Build matplotlib's font cache once here instead of on every container start.
RUN python -c "import matplotlib.font_manager"

COPY energy_platform ./energy_platform

EXPOSE 8000
CMD ["python", "-m", "energy_platform", "serve"]
