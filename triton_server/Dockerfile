# Stage 1: Export and Quantize Whisper Model
FROM python:3.10-slim AS model-exporter

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy exporter script and requirements
COPY scripts/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scripts/export_whisper.py .

# Run export and quantization
# We export openai/whisper-tiny as default for rapid load and testing
RUN python export_whisper.py \
    --model_id "openai/whisper-tiny" \
    --out_dir "/whisper_onnx" \
    --quant_dir "/whisper_onnx_quantized"


# Stage 2: Serve quantized model on Triton
FROM nvcr.io/nvidia/tritonserver:23.10-py3

# Install system dependencies for Triton Python backend
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy Triton python requirements and install them
WORKDIR /opt/tritonserver

COPY triton_server/requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Create model repository
RUN mkdir -p /models/whisper/1

# Copy Triton model configuration and python backend orchestrator
COPY triton_server/model_repository/whisper/config.pbtxt /models/whisper/config.pbtxt
COPY triton_server/model_repository/whisper/1/model.py /models/whisper/1/model.py

# Copy the pre-quantized ONNX models from Stage 1
COPY --from=model-exporter /whisper_onnx_quantized /models/whisper/1/whisper_onnx_quantized

# Expose Triton ports (8000: HTTP, 8001: gRPC, 8002: Metrics)
EXPOSE 8000 8001 8002

# Start Triton Inference Server
CMD ["tritonserver", "--model-repository=/models", "--log-verbose=1"]
