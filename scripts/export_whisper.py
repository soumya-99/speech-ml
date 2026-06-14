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
    import glob
    
    # We will use dynamic quantization (standard for transformers)
    # is_static=False means dynamic quantization
    q_config = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=True)
    
    # Find all exported ONNX files (encoder, decoder, decoder_with_past)
    onnx_files = glob.glob(os.path.join(args.out_dir, "*.onnx"))
    print(f"Found {len(onnx_files)} ONNX files to quantize.")
    
    # Run quantization on each model individually
    for onnx_path in onnx_files:
        model_file = os.path.basename(onnx_path)
        print(f"Quantizing {model_file}...")
        quantizer = ORTQuantizer.from_pretrained(args.out_dir, file_name=model_file)
        quantizer.quantize(
            save_dir=args.quant_dir,
            quantization_config=q_config
        )
        # Rename the output from [name]_quantized.onnx back to [name].onnx
        quantized_name = model_file.replace(".onnx", "_quantized.onnx")
        src_path = os.path.join(args.quant_dir, quantized_name)
        dest_path = os.path.join(args.quant_dir, model_file)
        if os.path.exists(src_path):
            if os.path.exists(dest_path):
                os.remove(dest_path)
            os.rename(src_path, dest_path)
            print(f"Renamed {quantized_name} to {model_file}")
    print(f"All quantized models saved successfully to {args.quant_dir}")

if __name__ == "__main__":
    main()
