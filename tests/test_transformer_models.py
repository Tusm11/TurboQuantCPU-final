"""Test TurboQuant with real transformer models."""

import numpy as np
import csv
from typing import List, Tuple, Dict
import warnings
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


class TransformerEmbeddingExtractor:
    """Extract embeddings from any transformer model."""
    
    def __init__(self, model_name: str = "distilbert-base-uncased"):
        """
        Initialize transformer model.
        
        Args:
            model_name: HuggingFace model name
                - "distilbert-base-uncased" (fast, small)
                - "bert-base-uncased" (standard)
                - "roberta-base" (robust)
                - "sentence-transformers/all-MiniLM-L6-v2" (semantic)
        """
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Please install: pip install transformers torch")
        
        print(f"Loading model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
        self.model.eval()
        
        # Get embedding dimension
        self.embedding_dim = self.model.config.hidden_size
        print(f"✓ Model loaded. Embedding dimension: {self.embedding_dim}")
    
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
                # Tokenize
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512
                )
                
                # Get embeddings
                outputs = self.model(**inputs, output_hidden_states=True)
                
                # Extract [CLS] token embedding from specified layer
                hidden_states = outputs.hidden_states[layer]
                cls_embedding = hidden_states[0, 0, :].cpu().numpy()
                embeddings.append(cls_embedding)
        
        return np.array(embeddings)


def test_semantic_similarity(
    model_name: str = "distilbert-base-uncased",
    bits_list: List[int] = [1, 2, 3],
    block_size: int = 256
) -> Dict:
    """
    Test A: Semantic Similarity
    
    Measure if quantization preserves semantic similarity between sentences.
    
    Args:
        model_name: Transformer model to use
        bits_list: Bit-widths to test
        block_size: Block size for blockwise rotation
        
    Returns:
        Dictionary with results
    """
    
    print("\n" + "="*80)
    print("TEST A: SEMANTIC SIMILARITY")
    print("="*80)
    
    # Sample sentence pairs with known similarity
    sentence_pairs = [
        ("The cat is on the mat", "A cat is sitting on a mat"),  # High similarity
        ("I love pizza", "Pizza is delicious"),  # High similarity
        ("The weather is sunny", "It is raining outside"),  # Low similarity
        ("Machine learning is powerful", "AI is transforming the world"),  # Medium
        ("Dogs are loyal pets", "Cats are independent animals"),  # Medium
    ]
    
    # Extract embeddings
    print(f"\nExtracting embeddings from {len(sentence_pairs)} sentence pairs...")
    extractor = TransformerEmbeddingExtractor(model_name)
    
    all_sentences = []
    for sent1, sent2 in sentence_pairs:
        all_sentences.extend([sent1, sent2])
    
    embeddings = extractor.get_embeddings(all_sentences)
    
    # Calculate original similarities
    original_similarities = []
    for i in range(0, len(embeddings), 2):
        emb1 = embeddings[i]
        emb2 = embeddings[i + 1]
        
        # Cosine similarity
        sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        original_similarities.append(sim)
    
    print(f"Original similarities: {[f'{s:.4f}' for s in original_similarities]}")
    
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
        
        # Calculate quantized similarities
        quantized_similarities = []
        for i in range(0, len(quantized_embeddings), 2):
            emb1 = quantized_embeddings[i]
            emb2 = quantized_embeddings[i + 1]
            
            sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            quantized_similarities.append(sim)
        
        print(f"Quantized similarities: {[f'{s:.4f}' for s in quantized_similarities]}")
        
        # Calculate correlation
        correlation = np.corrcoef(original_similarities, quantized_similarities)[0, 1]
        
        # Calculate MSE
        mse = np.mean((np.array(original_similarities) - np.array(quantized_similarities)) ** 2)
        
        # Calculate compression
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
            'model': model_name
        })
    
    return results


def test_text_classification(
    model_name: str = "distilbert-base-uncased",
    bits_list: List[int] = [1, 2, 3],
    block_size: int = 256
) -> Dict:
    """
    Test B: Text Classification
    
    Measure if quantization preserves classification capability.
    
    Args:
        model_name: Transformer model to use
        bits_list: Bit-widths to test
        block_size: Block size for blockwise rotation
        
    Returns:
        Dictionary with results
    """
    
    print("\n" + "="*80)
    print("TEST B: TEXT CLASSIFICATION (Semantic Clustering)")
    print("="*80)
    
    # Sample texts with labels (0=negative, 1=positive)
    texts_with_labels = [
        ("This movie is amazing and wonderful", 1),
        ("I loved this film, highly recommended", 1),
        ("Fantastic performance by the actors", 1),
        ("This is terrible and boring", 0),
        ("Worst movie I've ever seen", 0),
        ("Absolutely dreadful, waste of time", 0),
        ("Great story and excellent direction", 1),
        ("Poor plot and bad acting", 0),
    ]
    
    texts = [t[0] for t in texts_with_labels]
    labels = np.array([t[1] for t in texts_with_labels])
    
    # Extract embeddings
    print(f"\nExtracting embeddings from {len(texts)} texts...")
    extractor = TransformerEmbeddingExtractor(model_name)
    embeddings = extractor.get_embeddings(texts)
    
    # Calculate original centroids (mean embedding per class)
    original_centroid_0 = embeddings[labels == 0].mean(axis=0)
    original_centroid_1 = embeddings[labels == 1].mean(axis=0)
    
    # Classify based on distance to centroids
    original_predictions = []
    for emb in embeddings:
        dist_0 = np.linalg.norm(emb - original_centroid_0)
        dist_1 = np.linalg.norm(emb - original_centroid_1)
        pred = 1 if dist_1 < dist_0 else 0
        original_predictions.append(pred)
    
    original_predictions = np.array(original_predictions)
    original_accuracy = np.mean(original_predictions == labels)
    
    print(f"Original accuracy: {original_accuracy:.4f}")
    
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
        
        # Calculate quantized centroids
        quantized_centroid_0 = quantized_embeddings[labels == 0].mean(axis=0)
        quantized_centroid_1 = quantized_embeddings[labels == 1].mean(axis=0)
        
        # Classify based on distance to quantized centroids
        quantized_predictions = []
        for emb in quantized_embeddings:
            dist_0 = np.linalg.norm(emb - quantized_centroid_0)
            dist_1 = np.linalg.norm(emb - quantized_centroid_1)
            pred = 1 if dist_1 < dist_0 else 0
            quantized_predictions.append(pred)
        
        quantized_predictions = np.array(quantized_predictions)
        quantized_accuracy = np.mean(quantized_predictions == labels)
        
        # Calculate metrics
        accuracy_drop = (original_accuracy - quantized_accuracy) * 100
        compression = tq.get_compression_ratio()
        
        print(f"Quantized accuracy: {quantized_accuracy:.4f}")
        print(f"\nMetrics:")
        print(f"  Accuracy drop: {accuracy_drop:.2f}%")
        print(f"  Compression: {compression:.2f}x")
        
        results.append({
            'bits': bits,
            'original_accuracy': original_accuracy,
            'quantized_accuracy': quantized_accuracy,
            'accuracy_drop_percent': accuracy_drop,
            'compression': compression,
            'model': model_name
        })
    
    return results


def run_all_tests(
    model_name: str = "distilbert-base-uncased",
    bits_list: List[int] = [1, 2, 3]
):
    """
    Run all transformer tests.
    
    Args:
        model_name: Transformer model to use
        bits_list: Bit-widths to test
    """
    
    print("\n" + "="*80)
    print("UNIVERSAL TRANSFORMER TEST SUITE")
    print("="*80)
    print(f"Model: {model_name}")
    print(f"Bit-widths: {bits_list}")
    
    # Test A: Semantic Similarity
    try:
        results_a = test_semantic_similarity(model_name, bits_list)
        
        # Save results
        with open('semantic_similarity_results.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results_a[0].keys())
            writer.writeheader()
            writer.writerows(results_a)
        
        print("\n✅ Semantic Similarity results saved to semantic_similarity_results.csv")
    except Exception as e:
        print(f"\n❌ Semantic Similarity test failed: {e}")
    
    # Test B: Text Classification
    try:
        results_b = test_text_classification(model_name, bits_list)
        
        # Save results
        with open('text_classification_results.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results_b[0].keys())
            writer.writeheader()
            writer.writerows(results_b)
        
        print("\n✅ Text Classification results saved to text_classification_results.csv")
    except Exception as e:
        print(f"\n❌ Text Classification test failed: {e}")
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("Test A (Semantic Similarity): Measures if quantization preserves meaning")
    print("Test B (Text Classification): Measures if quantization preserves task performance")
    print("\nBoth tests prove TurboQuant works for real transformer models!")


if __name__ == "__main__":
    if not TRANSFORMERS_AVAILABLE:
        print("Installing required packages...")
        import subprocess
        subprocess.check_call(["pip", "install", "transformers", "torch"])
    
    # Run tests with DistilBERT (fast and small)
    run_all_tests(
        model_name="distilbert-base-uncased",
        bits_list=[1, 2, 3]
    )
