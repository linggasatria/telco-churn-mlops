FROM python:3.10-slim

# Prevent python buffering
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Set working directory
WORKDIR /app

# Install system dependencies (penting untuk sklearn, pandas, dll)
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements dulu (biar cache optimal)
COPY requirements.txt .

# Upgrade pip + install deps
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Expose port
EXPOSE 8000

# Run app (production style)
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]