import numpy as np
import tritonclient.grpc.aio as grpcclient
from tritonclient.core import InferenceServerException

class TritonClient:
    def __init__(self, url: str = "localhost:8001"):
        self.url = url
        self.client = None

    async def connect(self):
        if not self.client:
            self.client = grpcclient.InferenceServerClient(url=self.url)

    async def close(self):
        if self.client:
            await self.client.close()
            self.client = None

    async def transcribe(self, audio_data: np.ndarray) -> str:
        """
        Send raw float32 audio data to Triton Inference Server.
        """
        await self.connect()
        
        # Format the input tensor: shape [1, L] where L is the audio length
        audio_data = audio_data.astype(np.float32)
        if len(audio_data.shape) == 1:
            audio_data = np.expand_dims(audio_data, axis=0)
            
        inputs = [
            grpcclient.InferInput("AUDIO_SIGNAL", audio_data.shape, "FP32")
        ]
        inputs[0].set_data_from_numpy(audio_data)
        
        outputs = [
            grpcclient.InferRequestedOutput("TRANSCRIPT")
        ]
        
        try:
            response = await self.client.infer(
                model_name="whisper",
                inputs=inputs,
                outputs=outputs,
                timeout=15.0
            )
            # Retrieve output transcript
            # Triton returns byte string arrays for string objects
            result = response.as_numpy("TRANSCRIPT")
            if result is not None and len(result) > 0:
                # Depending on Triton, it might return a string array or a single string
                val = result[0]
                if isinstance(val, bytes):
                    return val.decode('utf-8')
                return str(val)
            return ""
        except InferenceServerException as e:
            print(f"Triton Client Inference Exception: {e}")
            raise e
