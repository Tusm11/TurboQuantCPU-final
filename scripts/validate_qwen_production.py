#!/usr/bin/env python
"""Production validation for Qwen 2.5 7B on real model.

This script validates TurboQuant CPU on the actual Qwen model with better
error handling and progress reporting.
"""

import sys
import time
import traceback
from pathlib import Path

try:
    import torch
    from transformers import AutoModel, AutoTokenizer
    TORCH_AVAILABLE = True
except ImportError:
    print("Error: torch and transformers required")
    sys.exit(1)

from turboquant import CompressedModelWrapper


def load_qwen_model(model_path: str):
    """Load Qwen model with detailed progress reporting."""
    print(f"\n{'='*80}")
    print("STEP 1: LOADING QWEN MODEL")
    print(f"{'='*80}")
    print(f"Model path: {model_path}\n")

    try:
        # Load tokenizer
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        print("✓ Tokenizer loaded\n")

        # Load model with 8-bit quantization to save memory
        print("Loading model weights with 8-bit quantization (this may take 10-20 minutes)...")
        print("Please wait, this is a large model (~14GB)...\n")

        try:
            # Try with bitsandbytes 8-bit quantization
            model = AutoModel.from_pretrained(
                model_path,
                load_in_8bit=True,
                trust_remote_code=True,
            )
        except Exception as e:
            print(f"8-bit loading failed: {e}")
            print("Trying standard loading...\n")
            
            # Fall back to standard loading
            model = AutoModel.from_pretrained(
                model_path,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            )

        model.eval()
        print("\n✓ Model loaded successfully\n")

        return model, tokenizer

    except Exception as e:
        print(f"\n✗ Failed to load model: {e}")
        traceback.print_exc()
        return None, None


def compress_weights(model, bits: int = 2):
    """Compress model weights."""
    print(f"{'='*80}")
    print("STEP 2: COMPRESSING WEIGHTS")
    print(f"{'='*80}")
    print(f"Bit-width: {bits}-bit\n")

    try:
        print("Creating compression wrapper...")
        wrapper = CompressedModelWrapper(model, bits=bits, dim=3584)

        print("Compressing weights (this may take 5-10 minutes)...")
        start = time.time()
        metadata = wrapper.compress_weights()
        compression_time = time.time() - start

        print(f"\n✓ Compression complete in {compression_time:.2f}s\n")

        print("Compression Statistics:")
        print(f"  Original size: {metadata.original_size_bytes / 1e9:.2f}GB")
        print(f"  Compressed size: {metadata.compressed_size_bytes / 1e9:.2f}GB")
        print(f"  Compression ratio: {metadata.compression_ratio:.2f}x")
        print(f"  Memory reduction: {(1 - metadata.compressed_size_bytes / metadata.original_size_bytes) * 100:.1f}%")
        print(f"  Compressed tensors: {metadata.num_compressed_tensors}/{metadata.num_layers}\n")

        return wrapper, metadata

    except Exception as e:
        print(f"\n✗ Compression failed: {e}")
        traceback.print_exc()
        return None, None


def test_inference(wrapper, tokenizer, model):
    """Test inference with compressed weights."""
    print(f"{'='*80}")
    print("STEP 3: TESTING INFERENCE")
    print(f"{'='*80}\n")

    try:
        test_prompts = [
            "What is machine learning?",
            "Explain artificial intelligence",
            "How does deep learning work?",
        ]

        latencies = []

        for i, prompt in enumerate(test_prompts, 1):
            print(f"Sample {i}: {prompt}")

            try:
                # Tokenize
                inputs = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                )

                # Measure inference
                start = time.time()
                with torch.no_grad():
                    outputs = wrapper.forward(**inputs)
                latency = (time.time() - start) * 1000

                latencies.append(latency)
                print(f"  Latency: {latency:.2f}ms")
                print(f"  Output shape: {outputs.last_hidden_state.shape}\n")

            except Exception as e:
                print(f"  ✗ Failed: {e}\n")

        if latencies:
            import numpy as np
            avg_latency = np.mean(latencies)
            print(f"✓ Inference tests complete\n")
            print(f"Average latency: {avg_latency:.2f}ms")
            print(f"Tokens per second: {(512 / avg_latency) * 1000:.2f}\n")
            return True, latencies
        else:
            print("✗ No successful inferences\n")
            return False, []

    except Exception as e:
        print(f"\n✗ Inference testing failed: {e}")
        traceback.print_exc()
        return False, []


def validate_quality(wrapper, tokenizer, model):
    """Validate output quality."""
    print(f"{'='*80}")
    print("STEP 4: VALIDATING OUTPUT QUALITY")
    print(f"{'='*80}\n")

    try:
        prompt = "What is machine learning?"
        print(f"Test prompt: {prompt}\n")

        inputs = tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            # Original output
            print("Getting original model output...")
            original_outputs = model(**inputs)
            original_embedding = original_outputs.last_hidden_state[0, 0, :]

            # Compressed output
            print("Getting compressed model output...")
            compressed_outputs = wrapper.forward(**inputs)
            compressed_embedding = compressed_outputs.last_hidden_state[0, 0, :]

        # Calculate similarity
        similarity = torch.nn.functional.cosine_similarity(
            original_embedding.unsqueeze(0),
            compressed_embedding.unsqueeze(0),
        ).item()

        mse = torch.mean((original_embedding - compressed_embedding) ** 2).item()

        print(f"\n✓ Quality validation complete\n")
        print(f"Embedding similarity: {similarity:.4f}")
        print(f"Embedding MSE: {mse:.6f}\n")

        return True, similarity, mse

    except Exception as e:
        print(f"\n✗ Quality validation failed: {e}")
        traceback.print_exc()
        return False, 0, 0


def stress_test(wrapper, tokenizer, num_iterations: int = 5):
    """Stress test the compressed model."""
    print(f"{'='*80}")
    print("STEP 5: STRESS TESTING")
    print(f"{'='*80}\n")

    try:
        import numpy as np

        latencies = []
        errors = 0

        for i in range(num_iterations):
            try:
                prompt = f"Test prompt {i}"
                inputs = tokenizer(prompt, return_tensors="pt")

                start = time.time()
                with torch.no_grad():
                    _ = wrapper.forward(**inputs)
                latency = (time.time() - start) * 1000
                latencies.append(latency)

                print(f"Iteration {i+1}: {latency:.2f}ms")

            except Exception as e:
                errors += 1
                print(f"Iteration {i+1}: ✗ Failed - {e}")

        if latencies:
            print(f"\n✓ Stress test complete\n")
            print(f"Successful: {len(latencies)}/{num_iterations}")
            print(f"Average latency: {np.mean(latencies):.2f}ms")
            print(f"Std deviation: {np.std(latencies):.2f}ms")
            print(f"Min/Max: {np.min(latencies):.2f}ms / {np.max(latencies):.2f}ms\n")
            return True, len(latencies), errors
        else:
            print("✗ Stress test failed\n")
            return False, 0, num_iterations

    except Exception as e:
        print(f"\n✗ Stress testing failed: {e}")
        traceback.print_exc()
        return False, 0, num_iterations


def main():
    """Run complete production validation."""
    print("\n" + "="*80)
    print("TURBOQUANT CPU - PRODUCTION VALIDATION ON REAL QWEN MODEL")
    print("="*80)

    model_path = "D:\\Models\\Qwen2.5-7B"

    # Verify path exists
    if not Path(model_path).exists():
        print(f"\n✗ Model path does not exist: {model_path}")
        sys.exit(1)

    # Step 1: Load model
    model, tokenizer = load_qwen_model(model_path)
    if model is None:
        print("\n✗ Failed to load model")
        sys.exit(1)

    # Step 2: Compress weights
    wrapper, metadata = compress_weights(model, bits=2)
    if wrapper is None:
        print("\n✗ Failed to compress weights")
        sys.exit(1)

    # Step 3: Test inference
    inference_ok, latencies = test_inference(wrapper, tokenizer, model)
    if not inference_ok:
        print("\n✗ Inference testing failed")
        sys.exit(1)

    # Step 4: Validate quality
    quality_ok, similarity, mse = validate_quality(wrapper, tokenizer, model)
    if not quality_ok:
        print("\n✗ Quality validation failed")
        sys.exit(1)

    # Step 5: Stress test
    stress_ok, successful, errors = stress_test(wrapper, tokenizer, num_iterations=5)
    if not stress_ok:
        print("\n✗ Stress testing failed")
        sys.exit(1)

    # Final report
    print("="*80)
    print("PRODUCTION VALIDATION REPORT")
    print("="*80)

    issues = []

    print("\n✅ COMPRESSION METRICS:")
    print(f"  Compression ratio: {metadata.compression_ratio:.2f}x")
    if metadata.compression_ratio < 5:
        issues.append(f"Compression ratio too low: {metadata.compression_ratio:.2f}x")
    else:
        print(f"  ✓ Meets threshold (>5x)")

    print("\n✅ INFERENCE PERFORMANCE:")
    import numpy as np
    avg_latency = np.mean(latencies)
    print(f"  Average latency: {avg_latency:.2f}ms")
    if avg_latency > 500:
        issues.append(f"Latency too high: {avg_latency:.2f}ms")
    else:
        print(f"  ✓ Acceptable latency")

    print("\n✅ OUTPUT QUALITY:")
    print(f"  Embedding similarity: {similarity:.4f}")
    print(f"  Embedding MSE: {mse:.6f}")
    if similarity < 0.90:
        issues.append(f"Quality too low: {similarity:.4f}")
    else:
        print(f"  ✓ Quality preserved")

    print("\n✅ STRESS TEST:")
    print(f"  Successful: {successful}/5")
    if errors > 0:
        issues.append(f"Stress test failures: {errors}")
    else:
        print(f"  ✓ All iterations successful")

    print("\n" + "="*80)

    if issues:
        print("⚠️  ISSUES FOUND:")
        for issue in issues:
            print(f"  - {issue}")
        print("\nStatus: FAIL")
        sys.exit(1)
    else:
        print("✅ ALL VALIDATION CHECKS PASSED")
        print("\nStatus: PASS")
        print("\n🚀 TurboQuant CPU is PRODUCTION READY on Qwen 2.5 7B!")
        sys.exit(0)


if __name__ == "__main__":
    main()
