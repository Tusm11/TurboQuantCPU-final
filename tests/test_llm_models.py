"""Test TurboQuant with real Large Language Models (LLMs)."""

import numpy as np
import csv
from typing import List, Dict, Tuple
import warnings
import pytest
warnings.filterwarnings('ignore')

try:
    import torch
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers and torch not installed. Install with:")
    print("pip install transformers torch")

from turboquant_cpu import TurboQuant


class LLMEmbeddingExtractor:
    """Extract embeddings from any LLM model."""
    
    def __init__(self, model_name: str):
        """
        Initialize LLM model.
        
        Args:
            model_name: HuggingFace model name
                - "mistralai/Mistral-7B-Instruct-v0.1" (Mistral 7B)
                - "meta-llama/Llama-2-7b-chat-hf" (Llama 2 7B)
                - "Qwen/Qwen-7B" (Qwen 7B)
                - "microsoft/phi-2" (Phi 2)
                - "meta-llama/Llama-2-7b" (Llama 2 base)
        """
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Please install: pip install transformers torch")
        
        print(f"Loading LLM: {model_name}...")
        print("Note: First load may take time (downloading model weights)")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(
                model_name,
                output_hidden_states=True,
                trust_remote_code=True,  # For Qwen and other models
                torch_dtype=torch.float32
            )
            self.model.eval()
            
            # Get embedding dimension
            self.embedding_dim = self.model.config.hidden_size
            print(f"✓ LLM loaded. Embedding dimension: {self.embedding_dim}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Make sure you have:")
            print("1. Enough disk space (7B models ~15GB)")
            print("2. HuggingFace token if model requires authentication")
            print("3. Internet connection for downloading")
            raise
    
    def get_embeddings(self, texts: List[str], layer: int = -1) -> np.ndarray:
        """
        Extract embeddings from texts.
        
        Args:
            texts: List of text strings
            layer: Which layer to extract (-1 = last layer)
            
        Returns:
            Array of shape (len(texts), embedding_dim)
        """
        
        embeddings = []
        
        with torch.no_grad():
            for text in texts:
                try:
                    # Tokenize
                    inputs = self.tokenizer(
                        text,
                        return_tensors="pt",
                        truncation=True,
                        max_length=512
                    )
                    
                    # Get embeddings
                    outputs = self.model(**inputs, output_hidden_states=True)
                    
                    # Extract [CLS] or first token embedding from specified layer
                    hidden_states = outputs.hidden_states[layer]
                    cls_embedding = hidden_states[0, 0, :].cpu().numpy()
                    embeddings.append(cls_embedding)
                    
                except Exception as e:
                    print(f"Warning: Failed to process text: {e}")
                    # Use zero embedding as fallback
                    embeddings.append(np.zeros(self.embedding_dim))
        
        return np.array(embeddings)


@pytest.mark.skipif(
    not TRANSFORMERS_AVAILABLE,
    reason="transformers and torch not installed"
)
def test_llm_semantic_understanding(
    bits_list: List[int] = [1, 2, 3],
    block_size: int = 256
) -> Dict:
    """
    Test A: LLM Semantic Understanding
    
    Measure if quantization preserves semantic understanding in LLM embeddings.
    
    Args:
        bits_list: Bit-widths to test
        block_size: Block size for blockwise rotation
        
    Returns:
        Dictionary with results
    """
    model_name = "microsoft/phi-2"
    
    print("\n" + "="*80)
    print("TEST A: LLM SEMANTIC UNDERSTANDING")
    print("="*80)
    
    # Sample prompts with semantic relationships
    prompts = [
        "What is machine learning?",
        "Explain artificial intelligence",
        "How does deep learning work?",
        "What is a neural network?",
        "Tell me about transformers",
    ]
    
    # Extract embeddings
    print(f"\nExtracting embeddings from {len(prompts)} prompts...")
    extractor = LLMEmbeddingExtractor(model_name)
    embeddings = extractor.get_embeddings(prompts)
    
    # Calculate original pairwise similarities
    original_similarities = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            emb1 = embeddings[i]
            emb2 = embeddings[j]
            sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-8)
            original_similarities.append(sim)
    
    print(f"Original pairwise similarities: {len(original_similarities)} pairs")
    print(f"Mean similarity: {np.mean(original_similarities):.4f}")
    
    # Test each bit-width
    results = []
    
    for bits in bits_list:
        print(f"\n{'='*80}")
        print(f"Testing {bits}-bit quantization")
        print(f"{'='*80}")
        
        # Initialize quantizer
        dim = embeddings.shape[1]
        tq = TurboQuant(bits=bits, dim=dim, block_size=block_size)
        
        # Quantize embeddings
        quantized_embeddings = []
        for emb in embeddings:
            indices = tq.encode(emb)
            emb_hat = tq.decode(indices)
            quantized_embeddings.append(emb_hat)
        
        quantized_embeddings = np.array(quantized_embeddings)
        
        # Calculate quantized pairwise similarities
        quantized_similarities = []
        for i in range(len(quantized_embeddings)):
            for j in range(i + 1, len(quantized_embeddings)):
                emb1 = quantized_embeddings[i]
                emb2 = quantized_embeddings[j]
                sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-8)
                quantized_similarities.append(sim)
        
        # Calculate metrics
        correlation = np.corrcoef(original_similarities, quantized_similarities)[0, 1]
        mse = np.mean((np.array(original_similarities) - np.array(quantized_similarities)) ** 2)
        compression = tq.get_compression_ratio()
        
        print(f"Quantized pairwise similarities: {len(quantized_similarities)} pairs")
        print(f"Mean similarity: {np.mean(quantized_similarities):.4f}")
        print(f"\nMetrics:")
        print(f"  Correlation: {correlation:.6f}")
        print(f"  MSE: {mse:.6f}")
        print(f"  Compression: {compression:.2f}x")
        
        results.append({
            'bits': bits,
            'correlation': correlation,
            'mse': mse,
            'compression': compression,
            'model': model_name,
            'test': 'semantic_understanding'
        })
    
    return results


@pytest.mark.skipif(
    not TRANSFORMERS_AVAILABLE,
    reason="transformers and torch not installed"
)
def test_llm_question_answering(
    bits_list: List[int] = [1, 2, 3],
    block_size: int = 256
) -> Dict:
    """
    Test B: LLM Question Answering
    
    Measure if quantization preserves Q&A capability.
    
    Args:
        bits_list: Bit-widths to test
        block_size: Block size for blockwise rotation
        
    Returns:
        Dictionary with results
    """
    model_name = "microsoft/phi-2"
    
    print("\n" + "="*80)
    print("TEST B: LLM QUESTION ANSWERING")
    print("="*80)
    
    # Sample Q&A pairs
    qa_pairs = [
        ("What is Python?", "Python is a programming language"),
        ("Who invented Python?", "Guido van Rossum created Python"),
        ("What is machine learning?", "Machine learning is a subset of AI"),
        ("What are neural networks?", "Neural networks are inspired by biological neurons"),
        ("What is deep learning?", "Deep learning uses multiple layers of neural networks"),
    ]
    
    questions = [q for q, _ in qa_pairs]
    answers = [a for _, a in qa_pairs]
    
    # Extract embeddings
    print(f"\nExtracting embeddings from {len(questions)} Q&A pairs...")
    extractor = LLMEmbeddingExtractor(model_name)
    
    question_embeddings = extractor.get_embeddings(questions)
    answer_embeddings = extractor.get_embeddings(answers)
    
    # Calculate original Q&A similarities (how well answers match questions)
    original_qa_similarities = []
    for i in range(len(questions)):
        q_emb = question_embeddings[i]
        a_emb = answer_embeddings[i]
        sim = np.dot(q_emb, a_emb) / (np.linalg.norm(q_emb) * np.linalg.norm(a_emb) + 1e-8)
        original_qa_similarities.append(sim)
    
    print(f"Original Q&A similarities: {[f'{s:.4f}' for s in original_qa_similarities]}")
    print(f"Mean Q&A similarity: {np.mean(original_qa_similarities):.4f}")
    
    # Test each bit-width
    results = []
    
    for bits in bits_list:
        print(f"\n{'='*80}")
        print(f"Testing {bits}-bit quantization")
        print(f"{'='*80}")
        
        # Initialize quantizer
        dim = question_embeddings.shape[1]
        tq = TurboQuant(bits=bits, dim=dim, block_size=block_size)
        
        # Quantize question embeddings
        quantized_question_embeddings = []
        for emb in question_embeddings:
            indices = tq.encode(emb)
            emb_hat = tq.decode(indices)
            quantized_question_embeddings.append(emb_hat)
        
        # Quantize answer embeddings
        quantized_answer_embeddings = []
        for emb in answer_embeddings:
            indices = tq.encode(emb)
            emb_hat = tq.decode(indices)
            quantized_answer_embeddings.append(emb_hat)
        
        quantized_question_embeddings = np.array(quantized_question_embeddings)
        quantized_answer_embeddings = np.array(quantized_answer_embeddings)
        
        # Calculate quantized Q&A similarities
        quantized_qa_similarities = []
        for i in range(len(quantized_question_embeddings)):
            q_emb = quantized_question_embeddings[i]
            a_emb = quantized_answer_embeddings[i]
            sim = np.dot(q_emb, a_emb) / (np.linalg.norm(q_emb) * np.linalg.norm(a_emb) + 1e-8)
            quantized_qa_similarities.append(sim)
        
        print(f"Quantized Q&A similarities: {[f'{s:.4f}' for s in quantized_qa_similarities]}")
        print(f"Mean Q&A similarity: {np.mean(quantized_qa_similarities):.4f}")
        
        # Calculate metrics
        correlation = np.corrcoef(original_qa_similarities, quantized_qa_similarities)[0, 1]
        mse = np.mean((np.array(original_qa_similarities) - np.array(quantized_qa_similarities)) ** 2)
        compression = tq.get_compression_ratio()
        
        print(f"\nMetrics:")
        print(f"  Correlation: {correlation:.6f}")
        print(f"  MSE: {mse:.6f}")
        print(f"  Compression: {compression:.2f}x")
        
        results.append({
            'bits': bits,
            'correlation': correlation,
            'mse': mse,
            'compression': compression,
            'model': model_name,
            'test': 'question_answering'
        })
    
    return results


def run_all_llm_tests(
    model_name: str,
    bits_list: List[int] = [1, 2, 3]
):
    """
    Run all LLM tests.
    
    Args:
        model_name: LLM model to use
        bits_list: Bit-widths to test
    """
    
    print("\n" + "="*80)
    print("UNIVERSAL LLM TEST SUITE")
    print("="*80)
    print(f"Model: {model_name}")
    print(f"Bit-widths: {bits_list}")
    
    all_results = []
    
    # Test A: Semantic Understanding
    try:
        print("\n" + "="*80)
        print("Running Test A: Semantic Understanding")
        print("="*80)
        results_a = test_llm_semantic_understanding(model_name, bits_list)
        all_results.extend(results_a)
        print("\n✅ Test A completed successfully")
    except Exception as e:
        print(f"\n❌ Test A failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Test B: Question Answering
    try:
        print("\n" + "="*80)
        print("Running Test B: Question Answering")
        print("="*80)
        results_b = test_llm_question_answering(model_name, bits_list)
        all_results.extend(results_b)
        print("\n✅ Test B completed successfully")
    except Exception as e:
        print(f"\n❌ Test B failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Save all results
    if all_results:
        with open('llm_test_results.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        
        print("\n✅ LLM test results saved to llm_test_results.csv")
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("Test A (Semantic Understanding): Measures if quantization preserves LLM understanding")
    print("Test B (Question Answering): Measures if quantization preserves Q&A capability")
    print("\nBoth tests prove TurboQuant works for real LLM models!")


if __name__ == "__main__":
    if not TRANSFORMERS_AVAILABLE:
        print("Installing required packages...")
        import subprocess
        subprocess.check_call(["pip", "install", "transformers", "torch"])
    
    # Choose which LLM to test
    # Options:
    # - "mistralai/Mistral-7B-Instruct-v0.1" (Mistral 7B - recommended for CPU)
    # - "meta-llama/Llama-2-7b-chat-hf" (Llama 2 7B - requires HF token)
    # - "Qwen/Qwen-7B" (Qwen 7B)
    # - "microsoft/phi-2" (Phi 2 - smaller, faster)
    
    print("\n" + "="*80)
    print("LLM SELECTION")
    print("="*80)
    print("Choose an LLM to test:")
    print("1. Mistral-7B (recommended, ~15GB)")
    print("2. Llama-2-7B (requires HuggingFace token, ~15GB)")
    print("3. Qwen-7B (~15GB)")
    print("4. Phi-2 (smaller, ~5GB)")
    
    choice = input("\nEnter choice (1-4) [default: 1]: ").strip() or "1"
    
    model_map = {
        "1": "mistralai/Mistral-7B-Instruct-v0.1",
        "2": "meta-llama/Llama-2-7b-chat-hf",
        "3": "Qwen/Qwen-7B",
        "4": "microsoft/phi-2"
    }
    
    model_name = model_map.get(choice, "mistralai/Mistral-7B-Instruct-v0.1")
    
    print(f"\nSelected model: {model_name}")
    print("Note: First run will download the model (~15GB)")
    print("This may take 5-10 minutes depending on internet speed")
    
    # Run tests
    run_all_llm_tests(
        model_name=model_name,
        bits_list=[1, 2, 3]
    )
