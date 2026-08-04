FROM python:3.12-slim

WORKDIR /app

# System dependencies
# libgomp1 is required by LightGBM / CatBoost
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Upgrade Python build tooling
RUN pip install --no-cache-dir --upgrade \
    pip \
    setuptools \
    wheel

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Reports directory
RUN mkdir -p /app/reports

ENV PORT=5000
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

EXPOSE 5000

# Gunicorn
CMD ["gunicorn", "-c", "gunicorn.conf.py", "wsgi:app"]
