import asyncio
import numpy as np
import websockets
import json
import argparse
import sys

async def stream_audio(uri, duration, sample_rate, chunk_size):
    print(f"Connecting to WebSocket at {uri}...")
    try:
        async with websockets.connect(uri) as websocket:
            print("Connected successfully! Generating synthetic audio...")
            
            # Generate a synthetic 440Hz sine wave (representing 16kHz audio)
            t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
            audio_signal = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
            
            # Convert audio to bytes
            audio_bytes = audio_signal.tobytes()
            chunk_bytes_size = chunk_size * 4 # float32 is 4 bytes
            
            print(f"Streaming {duration}s of audio ({len(audio_signal)} samples) in chunks of {chunk_size}...")
            
            # Start background task to receive transcripts
            async def receive_transcripts():
                try:
                    async for message in websocket:
                        response = json.loads(message)
                        if "error" in response:
                            print(f"\n[Error from Server] {response['error']}", file=sys.stderr)
                        else:
                            print(f"\n[Live Transcript] {response['transcript']}")
                            print(f"  Latency: {response['latency_ms']}ms")
                            print(f"  Throughput: {response['throughput_wps']} Words/sec")
                            print(f"  Audio Processed: {response['audio_duration_seconds']}s")
                except websockets.exceptions.ConnectionClosed:
                    print("\nConnection closed by server.")
                except Exception as e:
                    print(f"\nError receiving: {e}", file=sys.stderr)

            receiver_task = asyncio.create_task(receive_transcripts())

            # Stream chunks
            for i in range(0, len(audio_bytes), chunk_bytes_size):
                chunk = audio_bytes[i:i + chunk_bytes_size]
                await websocket.send(chunk)
                # Sleep to simulate real-time recording stream
                await asyncio.sleep(chunk_size / sample_rate)
            
            print("Finished streaming audio. Waiting a moment for final transcripts...")
            await asyncio.sleep(2.0)
            
            # Close the websocket cleanly
            await websocket.close()
            await receiver_task

    except Exception as e:
        print(f"Failed to connect or stream: {e}", file=sys.stderr)

def main():
    parser = argparse.ArgumentParser(description="Mock WebSocket client for streaming audio transcription")
    parser.add_argument("--host", type=str, default="localhost", help="FastAPI host")
    parser.add_argument("--port", type=int, default=8000, help="FastAPI port")
    parser.add_argument("--duration", type=float, default=5.0, help="Duration of synthetic audio in seconds")
    parser.add_argument("--chunk_size", type=int, default=4096, help="Chunk size in samples")
    args = parser.parse_args()

    uri = f"ws://{args.host}:{args.port}/api/v1/stream"
    asyncio.run(stream_audio(uri, args.duration, 16000, args.chunk_size))

if __name__ == "__main__":
    main()
