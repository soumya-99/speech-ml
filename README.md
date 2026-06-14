# Real-Time Audio Transcription & Analytics Pipeline

A production-grade, low-latency AI speech-to-text pipeline that processes streaming audio over WebSockets and performs live transcription and performance analytics.

This project is built using a modern AI engineering stack designed for high performance, portability, scalability, and robust monitoring.

---

## 🏗️ Architecture Design

```mermaid
graph TD
    Client[Web Client / Microphone] -- "Audio Stream (WebSocket)" --> FastAPI[FastAPI Ingestion Server]
    FastAPI -- "Batched Audio (gRPC)" --> Triton[Triton Inference Server]
    subgraph Triton Server
        PythonBackend[Python BLS Backend] --> EncoderONNX[Whisper Encoder ONNX INT8]
        PythonBackend --> DecoderONNX[Whisper Decoder ONNX INT8]
    end
    Triton -- "Transcript" --> FastAPI
    FastAPI -- "Live Text & Stats (WebSocket)" --> Client

    Prometheus[Prometheus Scraper] -- Pulls Metrics --> Triton
    Prometheus -- Pulls Metrics --> FastAPI
    Grafana[Grafana Dashboard] -- Queries --> Prometheus
    K8s_HPA[K8s HPA] -- Queries Metrics --> Prometheus
```

### Key Architectural Features:
- **Client-Side Resampling**: Microphone audio is captured and resampled to **16kHz float32 PCM** directly in the browser using the Web Audio API. This offloads the CPU overhead of audio decoding (ffmpeg/opus) from the backend server.
- **Dynamic Batching on Triton**: Multiple concurrent client connections stream audio to the FastAPI server, which calls Triton via gRPC. Triton queues and batches incoming requests, executing the deep learning model on GPU/CPU in parallel batches.
- **INT8 Quantization**: The Whisper model weights (Encoder, Decoder, and Decoder KV Cache) are exported to ONNX format and dynamically quantized to INT8 using Hugging Face Optimum. This reduces size by **~4x** and achieves sub-100ms inference times.
- **GPU Metrics-Based Autoscaling**: A Kubernetes Horizontal Pod Autoscaler (HPA) automatically scales the Triton deployment based on live GPU utilization using custom metrics fetched from Prometheus (via Prometheus Adapter).

---

## 📂 Project Structure

```text
speech-ml/
├── fastapi_server/
│   ├── app/
│   │   ├── main.py            # FastAPI WebSocket & HTTP Server
│   │   ├── triton_client.py   # Async Triton gRPC client
│   │   └── templates/
│   │       └── index.html     # Interactive Frontend UI with canvas visualizer
│   ├── Dockerfile
│   └── requirements.txt
├── triton_server/
│   ├── model_repository/
│   │   └── whisper/
│   │       ├── config.pbtxt   # Triton Model Configuration (Dynamic Batching config)
│   │       └── 1/
│   │           └── model.py   # Triton Python Backend orchestrating ONNX models
│   ├── Dockerfile
│   └── requirements.txt
├── scripts/
│   ├── export_whisper.py      # ONNX Exporter and INT8 Quantizer
│   ├── test_client.py         # Mock WebSocket audio streaming test script
│   └── requirements.txt
├── k8s/
│   ├── fastapi-deploy.yaml    # FastAPI deployment & service
│   ├── triton-deploy.yaml     # Triton deployment with GPU allocations
│   ├── prometheus-adapter.yaml# Prometheus Custom Metrics Adapter (GPU metrics)
│   └── hpa.yaml               # HPA configuration scaling on GPU utilization
├── monitoring/
│   ├── prometheus.yml         # Prometheus scraping configuration
│   └── grafana_dashboard.json # Grafana monitoring dashboard configuration
└── docker-compose.yml         # Local orchestration file
```

---

## ⚡ Model Optimization & Quantization

The Whisper model (`openai/whisper-tiny` by default) is compiled and optimized for high-performance serving through:
1. **ONNX Export**: Converting the model from PyTorch to standard ONNX representations for both the Transformer Encoder and autoregressive Decoder (supporting KV caches).
2. **Dynamic INT8 Quantization**: Quantizing weights from float32 to INT8, significantly reducing memory bandwidth requirements and accelerating execution.

To run the model export manually:
```bash
pip install -r scripts/requirements.txt
python scripts/export_whisper.py --model_id openai/whisper-tiny --quant_dir triton_server/model_repository/whisper/1/whisper_onnx_quantized
```

---

## 🚀 Quickstart: Local Orchestration

You can run the entire pipeline locally using Docker Compose (requires NVIDIA Container Toolkit for GPU acceleration, though it will fall back to CPU if unavailable).

1. **Build & Run**:
   ```bash
   docker-compose up --build
   ```
2. **Access the Web Interface**:
   Open [http://localhost:8080](http://localhost:8080) in your browser. Grant microphone access, click **Start Streaming**, and start speaking.
3. **Verify Metrics Endpoint**:
   Check Prometheus metrics exported by FastAPI at [http://localhost:8080/metrics](http://localhost:8080/metrics).

---

## ⚓ Kubernetes Deployment & Autoscaling

To deploy this in production on a Kubernetes cluster:

1. **Deploy Ingestion and Inference Nodes**:
   ```bash
   kubectl apply -f k8s/triton-deploy.yaml
   kubectl apply -f k8s/fastapi-deploy.yaml
   ```
2. **Deploy Prometheus and custom metrics adapter**:
   Ensure Prometheus is running in your cluster. Apply the custom metrics adapter configuration:
   ```bash
   kubectl apply -f k8s/prometheus-adapter.yaml
   ```
3. **Enable GPU HPA**:
   ```bash
   kubectl apply -f k8s/hpa.yaml
   ```
   This HPA will continuously monitor Triton GPU utilization (`gpu_utilization`) and scale the deployment from 1 to 5 replicas.

---

## 📊 Monitoring & Telemetry

Prometheus is configured to scrape:
- **FastAPI application metrics** on port `8000` (e.g., active WebSocket connections, request counts, API latency).
- **Triton engine metrics** on port `8002` (e.g., dynamic batch sizes, request queue delay, compute time, GPU utilization).

Import `monitoring/grafana_dashboard.json` into Grafana to get a dashboard with the following metrics:
- **Active WebSocket Connections**
- **Inference Latency (Avg)**
- **GPU Duty Cycle / Memory Utilization**
- **Throughput (Requests/sec & Words/sec)**
- **Triton Queue Delay vs. Compute Time**
