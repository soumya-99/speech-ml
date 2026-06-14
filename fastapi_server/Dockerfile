# Stage 1: Build dependencies in Alpine
FROM python:3.10-alpine AS builder

# Install build dependencies for C-extensions (needed for numpy, etc. if wheels are compiled)
RUN apk add --no-cache \
    gcc \
    musl-dev \
    g++ \
    make \
    linux-headers \
    libffi-dev

WORKDIR /app

COPY requirements.txt .

# Install dependencies to a user-local path to easily copy them in multi-stage
RUN pip install --no-cache-dir --user -r requirements.txt


# Stage 2: Final lightweight runner
FROM python:3.10-alpine

WORKDIR /app

# Copy installed dependencies from builder stage
COPY --from=builder /root/.local /root/.local

# Copy application files
COPY app /app/app

# Ensure user-local binaries are on PATH
ENV PATH=/root/.local/bin:$PATH
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

# Run FastAPI server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
