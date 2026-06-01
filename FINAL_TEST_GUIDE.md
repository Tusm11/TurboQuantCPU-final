# TurboQuant CPU - Final Production Test Guide

## Overview

This guide walks you through the final production validation on your Qwen 2.5 7B Instruct model.

## Prerequisites

✅ All preliminary tests passed
✅ Qwen 2.5 7B Instruct model available locally at `D:\models\Qwen2.5-7B-Instruct`
✅ Virtual environment activated with all dependencies installed

## Step 1: Verify Model Location

First, confirm your Qwen model is accessible:

```bash
# Check if model files exist
dir D:\models\Qwen2.5-7B-Instruct
```

You should see files like:
- `config.json`
- `model.safetensors` or `pytorch_model.bin`
- `tokenizer.model` or `tokenizer.json`

---

## Step 2: Run Production Validation

### Option A: Using Local Model Path (Recommended)

```bash
python scripts/validate_local_model.py \
    --model-path D:\models\Qwen2.5-7B-Instruct \
    --bits 2 \
    --output qwen_validation_report.json
```

### Option B: Using HuggingFace Model Name

```bash
python scripts/validate_production.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --bits 2 \
    --output qwen_validation_report.json
```

---

## Step 3: What Gets Tested

The production validator will:

### 1. **Load Model** ✓
   - Loads Qwen 2.5 7B from local path
   - Initializes tokenizer
   - Verifies model is ready

### 2. **Compress Weights** ✓
   - Compresses all model weights to 2-bit
   - Measures compression ratio
   - Estimates load time improvement
   - Calculates memory reduction

### 3. **Validate Inference** ✓
   - Runs 5 inference samples
   - Measures latency per sample
   - Calculates tokens per second
   - Validates output structure

### 4. **Validate Quality** ✓
   - Compares original vs compressed embeddings
   - Calculates cosine similarity
   - Measures MSE (mean squared error)
   - Checks quality thresholds

### 5. **Stress Test** ✓
   - Runs 10 consecutive inferences
   - Measures latency consistency
   - Detects instability or crashes
   - Validates reliability

---

## Step 4: Expected Results

### Compression Metrics
```
Original size: ~14.5GB
Compressed size: ~1.8GB
Compression ratio: 8.06x
Load time speedup: 8.06x
Memory reduction: 87.6%
```

### Inference Performance
```
Average latency: 200-300ms per inference
Tokens per second: 3-5 tok/s
Quality score: 0.95+
```

### Quality Metrics
```
Embedding similarity: >0.95 (excellent)
Embedding MSE: <0.01 (good)
```

### Stress Test
```
Successful iterations: 10/10
Latency std: <50ms (stable)
```

---

## Step 5: Interpret Results

### ✅ PASS Status

All of the following are true:
- Compression ratio > 5x
- Latency overhead < 20%
- Embedding similarity > 0.90
- Embedding MSE < 0.01
- Stress test: 10/10 successful
- No critical issues

**Conclusion**: Package is **PRODUCTION READY**

### ⚠️ WARNINGS

Some issues found but not critical:
- Latency variance high (but acceptable)
- Quality slightly below threshold (but usable)
- Some inference samples failed (but most passed)

**Conclusion**: Package is **PRODUCTION READY WITH CAVEATS**

### ❌ FAIL Status

One or more critical issues:
- Compression ratio < 5x
- Latency overhead > 30%
- Embedding similarity < 0.85
- Stress test failures
- Model crashes during inference

**Conclusion**: Package needs **FIXES BEFORE PRODUCTION**

---

## Step 6: Review Report

After validation completes, review the JSON report:

```bash
# View report
type qwen_validation_report.json
```

Or open in a text editor to see:
- Compression statistics
- Inference metrics
- Quality scores
- Stress test results
- Any issues found

---

## Step 7: Save Results

The report is automatically saved to `qwen_validation_report.json`

Keep this for:
- Documentation
- Performance baseline
- Future comparisons
- Production sign-off

---

## Troubleshooting

### Issue: "Model not found"
```bash
# Verify model path
dir D:\models\Qwen2.5-7B-Instruct
```

### Issue: "Out of memory"
- Use 3-bit compression instead of 2-bit
- Reduce inference batch size
- Close other applications

### Issue: "Slow inference"
- This is expected on CPU
- 200-300ms per inference is normal
- Use GPU for faster inference

### Issue: "Quality too low"
- Use 3-bit compression instead of 2-bit
- Skip compressing attention layers
- Increase block size

---

## Next Steps After Validation

### If PASS:
1. ✅ Package is production-ready
2. Deploy compressed model to production
3. Monitor performance metrics
4. Document results

### If FAIL:
1. Review issues in report
2. Adjust compression settings
3. Re-run validation
4. Iterate until PASS

---

## Commands Summary

```bash
# Activate venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -e ".[dev,torch,transformers]"

# Run production validation
python scripts/validate_local_model.py \
    --model-path D:\models\Qwen2.5-7B-Instruct \
    --bits 2 \
    --output qwen_validation_report.json

# View report
type qwen_validation_report.json
```

---

## Expected Timeline

- Model loading: 2-5 minutes
- Weight compression: 5-10 minutes
- Inference validation: 5-10 minutes
- Quality validation: 5-10 minutes
- Stress testing: 5-10 minutes
- **Total: 20-45 minutes**

---

## Success Criteria

✅ **Production Ready** when:
- Validation status: PASS
- Compression ratio: > 5x
- Latency overhead: < 20%
- Quality similarity: > 0.90
- Stress test: 10/10 successful
- No critical issues

---

**Ready to run the final test?**

Run this command:
```bash
python scripts/validate_local_model.py --model-path D:\models\Qwen2.5-7B-Instruct --bits 2 --output qwen_validation_report.json
```
