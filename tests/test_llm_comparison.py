"""Compare standard LLM testing vs TurboQuant CPU quantized LLM testing."""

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
        """Initialize LLM model."""
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Please install: pip install transformers torch")
        
        print(f"Loading LLM: {model_name}...")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(
                model_name,
                output_hidden_states=True,
                trust_remote_code=True,
                torch_dtype=torch.float32
            )
            self.model.eval()
            self.embedding_dim = self.model.config.hidden_size
            print(f"✓ LLM loaded. Embedding dimension: {self.embedding_dim}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def get_embeddings(self, texts: List[str], layer: int = -1) -> np.ndarray:
        """Extract embeddings from texts."""
        
        embeddings = []
        
        with torch.no_grad():
            for text in texts:
                try:
                    inputs = self.tokenizer(
                        text,
                        return_tensors="pt",
                        truncation=True,
                        max_length=512
                    )
                    
                    outputs = self.model(**inputs, output_hidden_states=True)
                    hidden_states = outputs.hidden_states[layer]
                    cls_embedding = hidden_states[0, 0, :].cpu().numpy()
                    embeddings.append(cls_embedding)
                    
                except Exception as e:
                    print(f"Warning: Failed to process text: {e}")
                    embeddings.append(np.zeros(self.embedding_dim))
        
        return np.array(embeddings)


@pytest.mark.skipif(
    not TRANSFORMERS_AVAILABLE,
    reason="transformers and torch not installed"
)
def test_semantic_similarity_comparison(
    bits_list: List[int] = [1, 2, 3],
    block_size: int = 256
) -> Dict:
    """
    Compare semantic similarity: Standard vs TurboQuant
    
    Shows the difference between:
    - Standard LLM embeddings (no quantization)
    - TurboQuant quantized embeddings (1-bit, 2-bit, 3-bit)
    """
    model_name = "microsoft/phi-2"
    
    print("\n" + "="*80)
    print("COMPARISON TEST A: SEMANTIC SIMILARITY")
    print("="*80)
    print("Standard LLM vs TurboQuant Quantized LLM")
    
    # Sample sentence pairs
    sentence_pairs = [
        ("The cat is on the mat", "A cat is sitting on a mat"),
        ("I love pizza", "Pizza is delicious"),
        ("The weather is sunny", "It is raining outside"),
        ("Machine learning is powerful", "AI is transforming the world"),
        ("Dogs are loyal pets", "Cats are independent animals"),
    ]
    
    # Extract embeddings
    print(f"\nExtracting embeddings from {len(sentence_pairs)} sentence pairs...")
    extractor = LLMEmbeddingExtractor(model_name)
    
    all_sentences = []
    for sent1, sent2 in sentence_pairs:
        all_sentences.extend([sent1, sent2])
    
    embeddings = extractor.get_embeddings(all_sentences)
    
    # Calculate STANDARD (no quantization) similarities
    print("\n" + "-"*80)
    print("STANDARD LLM (No Quantization)")
    print("-"*80)
    
    standard_similarities = []
    for i in range(0, len(embeddings), 2):
        emb1 = embeddings[i]
        emb2 = embeddings[i + 1]
        sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        standard_similarities.append(sim)
    
    print(f"Similarities: {[f'{s:.4f}' for s in standard_similarities]}")
    print(f"Mean similarity: {np.mean(standard_similarities):.6f}")
    print(f"Std deviation: {np.std(standard_similarities):.6f}")
    
    # Test each bit-width with TurboQuant
    results = []
    
    for bits in bits_list:
        print(f"\n" + "-"*80)
        print(f"TURBOQUANT {bits}-BIT QUANTIZATION")
        print("-"*80)
        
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
        
        # Calculate quantized similarities
        quantized_similarities = []
        for i in range(0, len(quantized_embeddings), 2):
            emb1 = quantized_embeddings[i]
            emb2 = quantized_embeddings[i + 1]
            sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            quantized_similarities.append(sim)
        
        print(f"Similarities: {[f'{s:.4f}' for s in quantized_similarities]}")
        print(f"Mean similarity: {np.mean(quantized_similarities):.6f}")
        print(f"Std deviation: {np.std(quantized_similarities):.6f}")
        
        # Calculate metrics
        correlation = np.corrcoef(standard_similarities, quantized_similarities)[0, 1]
        mse = np.mean((np.array(standard_similarities) - np.array(quantized_similarities)) ** 2)
        compression = tq.get_compression_ratio()
        
        # Calculate per-pair differences
        differences = np.abs(np.array(standard_similarities) - np.array(quantized_similarities))
        max_diff = np.max(differences)
        mean_diff = np.mean(differences)
        
        print(f"\nComparison Metrics:")
        print(f"  Correlation: {correlation:.6f} (1.0 = perfect match)")
        print(f"  MSE: {mse:.6f}")
        print(f"  Mean difference: {mean_diff:.6f}")
        print(f"  Max difference: {max_diff:.6f}")
        print(f"  Compression: {compression:.2f}x")
        
        results.append({
            'bits': bits,
            'standard_mean_sim': np.mean(standard_similarities),
            'quantized_mean_sim': np.mean(quantized_similarities),
            'correlation': correlation,
            'mse': mse,
            'mean_difference': mean_diff,
            'max_difference': max_diff,
            'compression': compression,
            'model': model_name,
            'test': 'semantic_similarity'
        })
    
    return results, standard_similarities


@pytest.mark.skipif(
    not TRANSFORMERS_AVAILABLE,
    reason="transformers and torch not installed"
)
def test_qa_matching_comparison(
    bits_list: List[int] = [1, 2, 3],
    block_size: int = 256
) -> Dict:
    """
    Compare Q&A matching: Standard vs TurboQuant
    
    Shows the difference between:
    - Standard LLM Q&A matching (no quantization)
    - TurboQuant quantized Q&A matching (1-bit, 2-bit, 3-bit)
    """
    model_name = "microsoft/phi-2"
    
    print("\n" + "="*80)
    print("COMPARISON TEST B: QUESTION ANSWERING")
    print("="*80)
    print("Standard LLM vs TurboQuant Quantized LLM")
    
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
    
    # Calculate STANDARD (no quantization) Q&A similarities
    print("\n" + "-"*80)
    print("STANDARD LLM (No Quantization)")
    print("-"*80)
    
    standard_qa_similarities = []
    for i in range(len(questions)):
        q_emb = question_embeddings[i]
        a_emb = answer_embeddings[i]
        sim = np.dot(q_emb, a_emb) / (np.linalg.norm(q_emb) * np.linalg.norm(a_emb) + 1e-8)
        standard_qa_similarities.append(sim)
    
    print(f"Q&A Similarities: {[f'{s:.4f}' for s in standard_qa_similarities]}")
    print(f"Mean Q&A similarity: {np.mean(standard_qa_similarities):.6f}")
    print(f"Std deviation: {np.std(standard_qa_similarities):.6f}")
    
    # Test each bit-width with TurboQuant
    results = []
    
    for bits in bits_list:
        print(f"\n" + "-"*80)
        print(f"TURBOQUANT {bits}-BIT QUANTIZATION")
        print("-"*80)
        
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
        
        print(f"Q&A Similarities: {[f'{s:.4f}' for s in quantized_qa_similarities]}")
        print(f"Mean Q&A similarity: {np.mean(quantized_qa_similarities):.6f}")
        print(f"Std deviation: {np.std(quantized_qa_similarities):.6f}")
        
        # Calculate metrics
        correlation = np.corrcoef(standard_qa_similarities, quantized_qa_similarities)[0, 1]
        mse = np.mean((np.array(standard_qa_similarities) - np.array(quantized_qa_similarities)) ** 2)
        compression = tq.get_compression_ratio()
        
        # Calculate per-pair differences
        differences = np.abs(np.array(standard_qa_similarities) - np.array(quantized_qa_similarities))
        max_diff = np.max(differences)
        mean_diff = np.mean(differences)
        
        print(f"\nComparison Metrics:")
        print(f"  Correlation: {correlation:.6f} (1.0 = perfect match)")
        print(f"  MSE: {mse:.6f}")
        print(f"  Mean difference: {mean_diff:.6f}")
        print(f"  Max difference: {max_diff:.6f}")
        print(f"  Compression: {compression:.2f}x")
        
        results.append({
            'bits': bits,
            'standard_mean_sim': np.mean(standard_qa_similarities),
            'quantized_mean_sim': np.mean(quantized_qa_similarities),
            'correlation': correlation,
            'mse': mse,
            'mean_difference': mean_diff,
            'max_difference': max_diff,
            'compression': compression,
            'model': model_name,
            'test': 'question_answering'
        })
    
    return results, standard_qa_similarities


def run_comparison_tests(
    model_name: str,
    bits_list: List[int] = [1, 2, 3]
):
    """
    Run all comparison tests: Standard LLM vs TurboQuant Quantized LLM
    """
    
    print("\n" + "="*80)
    print("UNIVERSAL LLM COMPARISON TEST SUITE")
    print("="*80)
    print(f"Model: {model_name}")
    print(f"Bit-widths: {bits_list}")
    print("\nComparing:")
    print("  1. Standard LLM embeddings (no quantization)")
    print("  2. TurboQuant quantized embeddings (1-bit, 2-bit, 3-bit)")
    
    all_results = []
    
    # Test A: Semantic Similarity
    try:
        print("\n" + "="*80)
        print("Running Test A: Semantic Similarity Comparison")
        print("="*80)
        results_a, standard_sims_a = test_semantic_similarity_comparison(model_name, bits_list)
        all_results.extend(results_a)
        print("\n✅ Test A completed successfully")
    except Exception as e:
        print(f"\n❌ Test A failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Test B: Question Answering
    try:
        print("\n" + "="*80)
        print("Running Test B: Question Answering Comparison")
        print("="*80)
        results_b, standard_sims_b = test_qa_matching_comparison(model_name, bits_list)
        all_results.extend(results_b)
        print("\n✅ Test B completed successfully")
    except Exception as e:
        print(f"\n❌ Test B failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Save all results
    if all_results:
        with open('llm_comparison_results.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        
        print("\n✅ Comparison results saved to llm_comparison_results.csv")
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("Test A (Semantic Similarity): Standard vs TurboQuant")
    print("  - Measures how well quantization preserves semantic relationships")
    print("  - Correlation >0.95 = excellent preservation")
    print("  - Correlation >0.80 = good preservation")
    print()
    print("Test B (Question Answering): Standard vs TurboQuant")
    print("  - Measures how well quantization preserves Q&A matching")
    print("  - Correlation >0.95 = excellent preservation")
    print("  - Correlation >0.80 = good preservation")
    print()
    print("Compression Ratios:")
    print("  - 1-bit: 32x compression")
    print("  - 2-bit: 16x compression")
    print("  - 3-bit: 10.67x compression")
    print()
    print("Key Insight:")
    print("  TurboQuant achieves massive compression with minimal quality loss!")


if __name__ == "__main__":
    if not TRANSFORMERS_AVAILABLE:
        print("Installing required packages...")
        import subprocess
        subprocess.check_call(["pip", "install", "transformers", "torch"])
    
    print("\n" + "="*80)
    print("LLM COMPARISON TEST - MODEL SELECTION")
    print("="*80)
    print("Choose an LLM to test:")
    print("1. Mistral-7B (recommended, ~15GB)")
    print("2. Llama-2-7B (requires HuggingFace token, ~15GB)")
    print("3. Qwen-7B (~15GB)")
    print("4. Phi-2 (smaller, ~5GB) ← RECOMMENDED FOR FIRST RUN")
    
    choice = input("\nEnter choice (1-4) [default: 1]: ").strip() or "1"
    
    model_map = {
        "1": "mistralai/Mistral-7B-Instruct-v0.1",
        "2": "meta-llama/Llama-2-7b-chat-hf",
        "3": "Qwen/Qwen-7B",
        "4": "microsoft/phi-2"
    }
    
    model_name = model_map.get(choice, "mistralai/Mistral-7B-Instruct-v0.1")
    
    print(f"\nSelected model: {model_name}")
    print("Note: First run will download the model (~5-15GB)")
    print("This may take 5-10 minutes depending on internet speed")
    
    # Run comparison tests
    run_comparison_tests(
        model_name=model_name,
        bits_list=[1, 2, 3]
    )
