import os
import argparse
from optimum.onnxruntime import ORTModelForSpeechSeq2Seq, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoProcessor

def main():
    parser = argparse.ArgumentParser(description="Export and Quantize Whisper model to ONNX INT8")
    parser.add_argument("--model_id", type=str, default="openai/whisper-tiny", help="Hugging Face model ID")
    parser.add_argument("--out_dir", type=str, default="whisper_onnx", help="Directory to save ONNX model")
    parser.add_argument("--quant_dir", type=str, default="whisper_onnx_quantized", help="Directory to save quantized model")
    args = parser.parse_args()

    print(f"Loading and exporting model {args.model_id} to ONNX...")
    # Load processor
    processor = AutoProcessor.from_pretrained(args.model_id)
    processor.save_pretrained(args.out_dir)
    processor.save_pretrained(args.quant_dir)

    # Export model to ONNX
    model = ORTModelForSpeechSeq2Seq.from_pretrained(args.model_id, export=True)
    model.save_pretrained(args.out_dir)
    print(f"Model successfully exported to ONNX in {args.out_dir}")

    print("Starting INT8 dynamic quantization...")
    # Define quantization configurations
    quantizer = ORTQuantizer.from_pretrained(args.out_dir)
    
    # We will use dynamic quantization (standard for transformers)
    # is_static=False means dynamic quantization
    q_config = AutoQuantizationConfig.arm64(is_static=False, per_channel=True)
    
    # Run quantization on all models (encoder, decoder, decoder_with_past)
    quantizer.quantize(
        save_dir=args.quant_dir,
        quantization_config=q_config
    )
    print(f"Quantized model saved successfully to {args.quant_dir}")

if __name__ == "__main__":
    main()
