FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ORT_THREADS=3
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY metrology/__init__.py metrology/assets.py ./metrology/
ARG FETCH_MODELS=1
RUN if [ "$FETCH_MODELS" = 1 ]; then python -m metrology.assets; fi
COPY metrology/ ./metrology/
COPY samples/ ./samples/
COPY tools/check_points.html ./tools/
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "metrology.api:app", "--host", "0.0.0.0", "--port", "8000"]
