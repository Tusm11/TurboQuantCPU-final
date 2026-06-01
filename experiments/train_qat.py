import torch
import torch.nn as nn
import torch.optim as optim
import time
import os
import sys

# Ensure we can import turboquant_cpu from the parent directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from turboquant_cpu.torch_quantizer import wrap_model_for_training

# Optimized for CPU Benchmarking
torch.set_num_threads(1) 

class ResearchModel(nn.Module):
    """A deeper model to test CPU throughput and quantization fidelity."""
    def __init__(self, in_dim=128, hidden_dim=512, out_dim=10):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.layers(x)

def run_benchmark(model, loader, name, epochs=3):
    print(f"\n>>> Starting Benchmark: {name}")
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    epoch_times = []
    
    for epoch in range(epochs):
        model.train()
        start_time = time.time()
        total_loss = 0
        
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        duration = time.time() - start_time
        epoch_times.append(duration)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(loader):.4f} | Time: {duration:.2f}s")
        
    avg_time = sum(epoch_times) / len(epoch_times)
    return avg_time

def main():
    device = "cpu"
    torch.manual_seed(42)
    
    # Configuration - Tuned for a 30-second benchmark
    IN_DIM = 128
    HIDDEN_DIM = 1024 
    NUM_SAMPLES = 4000
    BATCH_SIZE = 64
    EPOCHS = 3
    
    print(f"--- TurboQuant CPU Training Worthiness Test ---")
    print(f"Config: Hidden={HIDDEN_DIM}, Samples={NUM_SAMPLES}, Batch={BATCH_SIZE}")

    # Prepare Synthetic Data
    X = torch.randn(NUM_SAMPLES, IN_DIM)
    y = torch.randint(0, 10, (NUM_SAMPLES,))
    dataset = torch.utils.data.TensorDataset(X, y)
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # TEST 1: Standard FP32 Training
    model_fp32 = ResearchModel(in_dim=IN_DIM, hidden_dim=HIDDEN_DIM).to(device)
    fp32_time = run_benchmark(model_fp32, loader, "Standard FP32 Baseline")

    # TEST 2: TurboQuant 2-bit Training
    model_turbo = ResearchModel(in_dim=IN_DIM, hidden_dim=HIDDEN_DIM).to(device)
    wrap_model_for_training(model_turbo, bits=2, block_size=1024)
    turbo_time = run_benchmark(model_turbo, loader, "TurboQuant 2-bit (QAT)")

    # FINAL REPORT
    print("\n" + "="*50)
    print("FINAL PERFORMANCE REPORT")
    print("="*50)
    print(f"Baseline (FP32) Epoch:      {fp32_time:.4f}s")
    print(f"TurboQuant (2-bit) Epoch:   {turbo_time:.4f}s")
    
    diff = ((turbo_time - fp32_time) / fp32_time) * 100
    
    if turbo_time < fp32_time:
        print(f"RESULT: TurboQuant is {abs(diff):.2f}% FASTER on your CPU!")
    else:
        print(f"RESULT: TurboQuant is {diff:.2f}% SLOWER.")
        print("\nNote: The slowdown is due to the 'Simulated Quantization' overhead in PyTorch.")
        print("To get a speedup, we would need to implement a custom C++ GEMM kernel.")
    print("="*50)

if __name__ == "__main__":
    main()