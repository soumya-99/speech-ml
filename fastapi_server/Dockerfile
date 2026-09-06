# Stage 1: Build dependencies in Alpine
FROM python:3.10-slim

# Install build dependencies and system libs needed for wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libffi-dev \
    libssl-dev \
    libprotobuf-dev \
    protobuf-compiler \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Install tritonclient first explicitly to get proper wheel resolution for gRPC
RUN pip install --no-cache-dir 'tritonclient[grpc]>=2.34.0'

# Then install remaining requirements
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY app /app/app

ENV PYTHONUNBUFFERED=1

EXPOSE 8000

# Run FastAPI server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
