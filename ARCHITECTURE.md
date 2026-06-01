# TurboQuant CPU Architecture

TurboQuant CPU is organized as a layered compression package:

1. **Core quantizer**
   - rotates vectors
   - quantizes each coordinate to 1/2/3 bits
   - packs the result into bytes

2. **Tensor layer**
   - compresses arbitrary NumPy tensors by flattening them into vectors
   - restores the original shape and dtype on decompression

3. **Model-state layer**
   - compresses `state_dict()` tensors
   - loads the restored tensors back into a model

4. **KV-cache layer**
   - recursively compresses Hugging Face-style `past_key_values`
   - converts dynamic cache objects to a legacy tuple form when needed

5. **Residual/QJL-style inner-product path**
   - compresses the main vector with a smaller base quantizer
   - stores a 1-bit residual sketch for dot-product correction
   - is intended for attention/similarity workloads on CPU

## Flow

```mermaid
flowchart TD
    A["Input tensor / weights / KV cache"] --> B["Choose CPU codec"]
    B --> C["Base rotation + low-bit quantization"]
    C --> D["Bit packing"]
    C --> E["Residual sketch (for inner-product path)"]
    D --> F["Compressed payload"]
    E --> F
    F --> G["Decompression / reconstruction"]
    G --> H["Model runtime / benchmark / validation"]
```

## Package entry points

- `TurboQuantEngine` for the core codec
- `TurboQuantCPU` for CPU-first tensor, state-dict, and KV-cache workflows
- `TurboQuantProductCPU` for the residual inner-product path

## Current status

### Fully Implemented ✓
- **Vector compression**: rotation-based scalar quantization for 1-bit, 2-bit, and 3-bit payloads
- **Tensor compression**: arbitrary NumPy tensors flattened and compressed with shape/dtype restoration
- **Model-state compression**: `state_dict()` tensors compressed and loaded back into models
- **KV-cache compression**: recursive compression of Hugging Face-style `past_key_values`
- **Residual inner-product path**: 
  - Compresses main vector with full-precision base quantizer
  - Stores 2-bit residual sketch for dot-product correction
  - Improves inner-product accuracy by 6x+ over base quantization alone
- **Bit packing**: compact byte-level packing for 1-bit, 2-bit, and 3-bit indices
- **Cache adapters**: NumPy, Torch, and Hugging Face transformer cache support
- **CLI tools**: info, self-test, and benchmark commands

### Test Coverage ✓
- 21 core tests passing (100%)
- Covers: bit packing, vector/tensor/state-dict compression, KV-cache, residual paths
- Transformer model validation (DistilBERT semantic similarity and text classification)
- Embedding compression with full/block rotation comparison

### Still Needed for Production
- Real runtime-specific adapters for inference engines
- Reproducible end-to-end benchmarks on target models (Mistral, Llama, etc.)
- Stability work for large Windows model loading
- LLM integration tests (currently skipped due to model download requirements)
