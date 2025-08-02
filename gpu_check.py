#!/usr/bin/env python3

import torch
import sys

def check_pytorch_gpu():
    """Check PyTorch GPU functionality"""
    
    print("=" * 50)
    print("PyTorch GPU Check")
    print("=" * 50)
    
    # Basic PyTorch info
    print(f"PyTorch version: {torch.__version__}")
    print(f"Python version: {sys.version}")
    
    # CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    
    if cuda_available:
        print(f"CUDA version: {torch.version.cuda}")
        print(f"cuDNN version: {torch.backends.cudnn.version()}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        
        # List all GPUs
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
        
        # Current GPU
        current_device = torch.cuda.current_device()
        print(f"Current GPU: {current_device}")
        
        # Test tensor operations
        print("\nTesting GPU operations...")
        try:
            # Create tensors on GPU
            x = torch.randn(1000, 1000).cuda()
            y = torch.randn(1000, 1000).cuda()
            
            # Perform operation
            z = torch.mm(x, y)
            
            print("✓ Matrix multiplication on GPU successful")
            print(f"Result tensor shape: {z.shape}")
            print(f"Result tensor device: {z.device}")
            
            # Test moving between CPU and GPU
            z_cpu = z.cpu()
            z_gpu = z_cpu.cuda()
            print("✓ CPU ↔ GPU transfer successful")
            
        except Exception as e:
            print(f"✗ GPU operation failed: {e}")
    else:
        print("No CUDA-capable GPU detected or CUDA not installed properly")
        
        # Check if MPS (Apple Silicon) is available
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            print("MPS (Apple Silicon) is available")
        else:
            print("No alternative GPU acceleration detected")
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    check_pytorch_gpu()
