#!/usr/bin/env python3
"""Run the cross-platform S2 benchmark for Apple MLX or NVIDIA CUDA models.

This stable entry point names the shared benchmark harness. The original
``benchmark_cuda_quantized.py`` module remains available for existing scripts.
"""

from benchmark_cuda_quantized import main


if __name__ == "__main__":
    main()
