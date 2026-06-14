import os
import json
import numpy as np
import triton_python_backend_utils as pb_utils
from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
from transformers import AutoProcessor

class TritonPythonModel:
    def initialize(self, args):
        """
        Initialize the model.
        args: dict containing model_name, model_version, model_repository_path, etc.
        """
        # Parse model configurations
        self.model_config = json.loads(args['model_config'])
        
        # Get path to model repository and build the path to our quantized ONNX model
        model_repository_path = args['model_repository_path']
        model_version = args['model_version']
        
        # Look for model_dir parameter in config.pbtxt
        parameters = self.model_config.get('parameters', {})
        model_dir_name = parameters.get('model_dir', {}).get('string_value', 'whisper_onnx_quantized')
        
        # Path to the quantized ONNX model folder
        self.model_dir = os.path.join(model_repository_path, model_version, model_dir_name)
        
        print(f"Initializing Whisper model from path: {self.model_dir}")
        
        # Load the processor (Mel spectrogram extractor + tokenizer)
        self.processor = AutoProcessor.from_pretrained(self.model_dir)
        
        # Load the ORT Whisper model
        # Select provider based on availability
        import onnxruntime as ort
        available_providers = ort.get_available_providers()
        print(f"Available ONNX Runtime providers: {available_providers}")
        
        if "CUDAExecutionProvider" in available_providers:
            provider = "CUDAExecutionProvider"
            print("Using CUDAExecutionProvider for Whisper ONNX Inference")
        else:
            provider = "CPUExecutionProvider"
            print("Using CPUExecutionProvider for Whisper ONNX Inference")
            
        self.model = ORTModelForSpeechSeq2Seq.from_pretrained(
            self.model_dir,
            provider=provider
        )
        
        # Configure output tensor type
        output0_config = pb_utils.get_output_config_by_name(self.model_config, "TRANSCRIPT")
        self.output0_dtype = pb_utils.triton_string_to_numpy_type(output0_config['data_type'])
        print("Whisper model initialization complete.")

    def execute(self, requests):
        """
        Execute inference on a batch of requests.
        requests: list of pb_utils.InferenceRequest
        """
        responses = []
        audio_signals = []
        valid_requests = []
        
        # Process inputs from each request
        for request in requests:
            # Get input tensor
            input_tensor = pb_utils.get_input_tensor_by_name(request, "AUDIO_SIGNAL")
            if input_tensor is None:
                err_msg = "Input tensor 'AUDIO_SIGNAL' not found in request"
                responses.append(pb_utils.InferenceResponse(
                    output_tensors=[], 
                    error=pb_utils.TritonModelError(err_msg)
                ))
                continue
            
            # The input shape is [-1] (variable length audio array, float32)
            audio_data = input_tensor.as_numpy()
            
            # Remove batch dimension if present (e.g. shape [1, L] -> [L])
            if len(audio_data.shape) > 1:
                audio_data = np.squeeze(audio_data)
                
            audio_signals.append(audio_data)
            valid_requests.append(request)
            
        if not audio_signals:
            return responses

        try:
            # Process raw audio signals to Mel features using Hugging Face processor
            inputs = self.processor(
                audio_signals, 
                sampling_rate=16000, 
                return_tensors="pt"
            )
            
            # Get input features (Mel Spectrograms)
            input_features = inputs.input_features
            
            # Generate transcriptions (seq2seq decoding)
            generated_ids = self.model.generate(
                inputs=input_features,
                max_length=448
            )
            
            # Decode token IDs to text
            transcripts = self.processor.batch_decode(
                generated_ids, 
                skip_special_tokens=True
            )
            
            # Construct response for each request
            for i, transcript in enumerate(transcripts):
                out_tensor = pb_utils.Tensor(
                    "TRANSCRIPT", 
                    np.array([transcript], dtype=object)
                )
                
                responses.insert(
                    requests.index(valid_requests[i]),
                    pb_utils.InferenceResponse(output_tensors=[out_tensor])
                )
                
        except Exception as e:
            err_msg = f"Error during model execution: {str(e)}"
            print(err_msg)
            # Return error responses for all requests
            responses = [
                pb_utils.InferenceResponse(
                    output_tensors=[], 
                    error=pb_utils.TritonModelError(err_msg)
                ) for _ in requests
            ]
                
        return responses

    def finalize(self):
        """
        Clean up resources when model is unloaded.
        """
        print("Finalizing Whisper model...")
        del self.model
        del self.processor
