# FastKMeans: A Simple yet Fast Triton-based K-Means Kernel

FastKMeans is an efficient K-Means implementation built on [Triton](https://github.com/triton-lang/triton), designed for large-scale, high-dimensional clustering workloads common in large language models (LLMs). Key features:
- **Fast**: Delivers 35-123x speedups over existing GPU-based K-Means implementations (FAISS-GPU, cuVS, PyTorch), clustering 100K data in just ~6 ms on a single A100 GPU.
- **Lightweight**: Only ~200 lines of core code, making it easy to read, modify, and extend for custom needs by both humans and AI coding agents (e.g., segmented clustering algorithm in [RetroInfer](https://github.com/microsoft/RetrievalAttention/blob/main/cache_hub/kmeans.py)).
- **Native fp16/bf16 & batched support**: Operates directly on half-precision tensors with built-in batching, well-suited for modern AI workloads.


## :dart: Installation

Requirements:
- `Python 3.8` or higher
- `PyTorch 2.0` or higher with CUDA support
- `Triton 2.0` or higher

```bash
# clone this repo and run the following command
pip install .
```

## :zap: API

We provide a simple API to use. The main function is `k_means`, which takes the input data and K-Means parameters, and returns the final centroids, clusters, and cluster sizes.

Input parameters:
- `data`: fp16/bf16/fp32 Tensor of shape [batch_size, num_tokens, dim], input data to be clustered.
- `num_centroids`: Number of centroids.
- `num_iters`: Number of K-Means iterations, default is 10.
- `init_method`: Method to initialize centroids, either "uniform" or "random", default is "uniform".
- `metric`: Distance metric to use, either "ip" for inner product or "l2" for L2 distance, default is "ip".

Return values:
- `centroids`: fp16/bf16/fp32 Tensor of shape [batch_size, num_centroids, dim] containing the final centroids.
- `clusters`: int32 Tensor of shape [batch_size, num_centroids, max_cluster_size] containing the indices of data points in each cluster, padded to the maximum cluster size with 0.
- `cluster_size`: int32 Tensor of shape [batch_size, num_centroids] containing the size of each cluster.

Example usage:
```python
import torch
from fast_kmeans import k_means

data = torch.randn((4, 10000, 128), dtype=torch.float16, device="cuda")  # [batch_size, num_points, dim]
centroids, clusters, cluster_size = k_means(data, num_centroids=256, num_iters=10, init_method="uniform", metric="ip")
# centroids: [4, 256, 128], clusters: [4, 256, max_cluster_size], cluster_size: [4, 256]
```

## :bar_chart: Benchmark

We benchmarked FastKMeans against several K-Means implementations, including [sklearn](https://github.com/scikit-learn/scikit-learn), [FAISS](https://github.com/facebookresearch/faiss) (CPU and GPU), [PyTorch](https://github.com/pytorch/pytorch), and [cuVS](https://github.com/rapidsai/cuvs). The experiments were conducted on 2 × 117K data points with 128 dimensions, clustered into 2048 centroids with 10 iterations. We report the K-Means training time, the speedup relative to FastKMeans, and the search recall (Recall@100 with nprobe=50) to measure clustering quality. All GPU-based methods were run on a single A100 GPU.

| Method | Time (ms) | Speedup | Recall@100 |
|---|---|---|---|
| sklearn | 145961.51 | 12848x | **0.9422** |
| FAISS-cpu | 43107.71 | 3794x | 0.9302 |
| FAISS-gpu | 764.51 | 67x | 0.9304 |
| PyTorch | 394.68 | 35x | 0.9152 |
| cuVS | 1396.64 | 123x | 0.9268 |
| FastKMeans | **11.36** | **1x** | 0.9211 |

FastKMeans achieves **35-123x** faster than traditional GPU-based implementations, and over **12000x** faster than sklearn, while maintaining competitive clustering quality.

One can find the benchmark script in the [test](./test) directory, and run the benchmark with the following command:
```bash
cd test
pip install -r requirements.txt
python -u test.py
```

## :bulb: Reference

If you find this project helpful, please cite our paper:

```bibtex
@misc{chen2025retroinfervectorstorageapproachscalable,
    title={RetroInfer: A Vector-Storage Approach for Scalable Long-Context LLM Inference}, 
    author={Yaoqi Chen and Jinkai Zhang and Baotong Lu and Qianxi Zhang and Chengruidong Zhang and Jingjia Luo and Di Liu and Huiqiang Jiang and Qi Chen and Jing Liu and Bailu Ding and Xiao Yan and Jiawei Jiang and Chen Chen and Mingxing Zhang and Yuqing Yang and Fan Yang and Mao Yang},
    year={2025},
    eprint={2505.02922},
    archivePrefix={arXiv},
    primaryClass={cs.LG},
    url={https://arxiv.org/abs/2505.02922}, 
}
```

## :clipboard: Contributing

Contributions are welcome! If you have any suggestions, improvements, or bug fixes, please feel free to open an issue or submit a pull request.