FROM python:3.12-slim

WORKDIR /app

# System deps for scientific packages (lightgbm/catboost need libgomp)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/reports

ENV PORT=5000
EXPOSE 5000

# Model artifacts under models/ must be present (baked into image here, or
# mounted as a volume) — training is an offline step, not run at container start.
CMD ["gunicorn", "-c", "gunicorn.conf.py", "wsgi:app"]
