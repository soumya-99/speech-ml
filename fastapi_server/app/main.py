import os
import time
import asyncio
import numpy as np
import jinja2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

from app.triton_client import TritonClient

# Initialize FastAPI App
app = FastAPI(
    title="Real-Time Audio Transcription & Analytics Pipeline",
    description="FastAPI WebSocket server ingestion with Triton Inference Server backend",
    version="1.0.0"
)

# Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup HTML templates
templates_dir = os.path.join(os.path.dirname(__file__), "templates")
jinja_env = jinja2.Environment(
    loader=jinja2.FileSystemLoader(templates_dir),
    autoescape=jinja2.select_autoescape(['html', 'xml'])
)

# Initialize Triton Client
TRITON_URL = os.getenv("TRITON_URL", "localhost:8001")
triton_client = TritonClient(url=TRITON_URL)

# Prometheus Metrics definition
ACTIVE_CONNECTIONS = Gauge(
    "fastapi_active_websocket_connections",
    "Number of active WebSocket connections for live audio streaming"
)
REQUEST_COUNT = Counter(
    "fastapi_transcription_requests_total",
    "Total number of transcription requests sent to Triton"
)
WORDS_TRANSCRIBED = Counter(
    "fastapi_words_transcribed_total",
    "Total number of words transcribed by the pipeline"
)
INFERENCE_LATENCY = Histogram(
    "fastapi_inference_latency_seconds",
    "Time spent waiting for Triton inference",
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
)

# Sample rate expected by Whisper
SAMPLE_RATE = 16000
# We trigger inference every 1 second of new audio (16000 float32 samples)
INFERENCE_INTERVAL_SAMPLES = 16000 
# Max buffer length (30 seconds of audio) before rolling over
MAX_BUFFER_SAMPLES = SAMPLE_RATE * 30

@app.get("/", response_class=HTMLResponse)
async def get_index(request: Request):
    """
    Renders the live audio transcription Web UI.
    """
    template = jinja_env.get_template("index.html")
    return HTMLResponse(template.render(request=request))

@app.get("/metrics")
def get_metrics():
    """
    Prometheus metrics scraping endpoint.
    """
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.websocket("/api/v1/stream")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time audio streaming.
    Receives raw float32 PCM audio chunks from client, buffers, 
    and sends to Triton for transcription.
    """
    await websocket.accept()
    ACTIVE_CONNECTIONS.inc()
    
    # Audio buffer to collect float32 PCM samples
    audio_buffer = np.array([], dtype=np.float32)
    # Track samples processed since last inference
    samples_since_last_inference = 0
    
    print("New client connected to streaming API.")
    
    try:
        while True:
            # Expect binary messages containing raw PCM float32 data
            data = await websocket.receive_bytes()
            
            # Convert bytes to numpy float32 array
            chunk = np.frombuffer(data, dtype=np.float32)
            if len(chunk) == 0:
                continue
                
            # Append to buffer
            audio_buffer = np.concatenate((audio_buffer, chunk))
            samples_since_last_inference += len(chunk)
            
            # Trigger Triton inference when we accumulate enough new samples
            if samples_since_last_inference >= INFERENCE_INTERVAL_SAMPLES:
                # Limit buffer size to Whisper's max window (30s)
                if len(audio_buffer) > MAX_BUFFER_SAMPLES:
                    # Clear early buffer to create a rolling window
                    # Keep the last 10 seconds for context
                    overlap_samples = SAMPLE_RATE * 10
                    audio_buffer = audio_buffer[-overlap_samples:]
                
                # Perform non-blocking Triton inference
                start_time = time.time()
                try:
                    REQUEST_COUNT.inc()
                    transcript = await triton_client.transcribe(audio_buffer)
                    latency = time.time() - start_time
                    INFERENCE_LATENCY.observe(latency)
                    
                    # Log analytics
                    words = len(transcript.split())
                    WORDS_TRANSCRIBED.inc(words)
                    
                    # Send transcript and performance statistics back to client
                    await websocket.send_json({
                        "transcript": transcript,
                        "latency_ms": round(latency * 1000, 2),
                        "audio_duration_seconds": round(len(audio_buffer) / SAMPLE_RATE, 2),
                        "throughput_wps": round(words / latency, 2) if latency > 0 else 0
                    })
                except Exception as e:
                    print(f"Error during audio processing: {e}")
                    await websocket.send_json({
                        "error": f"Inference engine error: {str(e)}"
                    })
                
                # Reset chunk counter
                samples_since_last_inference = 0
                
    except WebSocketDisconnect:
        print("Client disconnected.")
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        ACTIVE_CONNECTIONS.dec()
        try:
            await websocket.close()
        except Exception:
            pass
