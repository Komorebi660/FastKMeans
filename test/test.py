import os

# Set parallelism env
os.environ["OMP_NUM_THREADS"] = str(os.cpu_count())
os.environ["MKL_NUM_THREADS"] = str(os.cpu_count())
os.environ["OPENBLAS_NUM_THREADS"] = str(os.cpu_count())
os.environ["NUMEXPR_NUM_THREADS"] = str(os.cpu_count())

import time
import numpy as np
import torch
import torch.nn.functional as F
from fast_kmeans import k_means
from sklearn.cluster import KMeans
import faiss
faiss.omp_set_num_threads(os.cpu_count())
import cupy as cp

# Auto-add RAPIDS shared library paths so cuvs can be imported without manual LD_LIBRARY_PATH
try:
    import glob, site, ctypes
    _site = site.getsitepackages()[0]
    _nvjitlink = os.path.join(_site, "nvidia", "nvjitlink", "lib", "libnvJitLink.so.12")
    if os.path.exists(_nvjitlink):
        ctypes.CDLL(_nvjitlink, mode=ctypes.RTLD_GLOBAL)
    _lib_dirs = sorted(glob.glob(os.path.join(_site, "*", "lib64")))
    _lib_dirs = [d for d in _lib_dirs if any(f.endswith(".so") for f in os.listdir(d))]
    if _lib_dirs:
        os.environ["LD_LIBRARY_PATH"] = ":".join(_lib_dirs) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        _to_load = [os.path.join(d, f) for d in _lib_dirs for f in sorted(os.listdir(d)) if f.endswith(".so")]
        for _ in range(len(_to_load)):
            remaining = []
            for p in _to_load:
                try:
                    ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    remaining.append(p)
            if not remaining:
                break
            _to_load = remaining
except Exception:
    pass

from cuvs.cluster.kmeans import KMeansParams, fit, predict



def labels_to_index(labels, num_centroids, device="cuda"):
    """Convert [B, N] labels to (clusters [B, K, max_cs], cluster_size [B, K])."""
    B, N = labels.shape
    labels = labels.long().to(device)
    all_cl, all_s = [], []
    for b in range(B):
        cs = torch.zeros(num_centroids, dtype=torch.int32, device=device)
        for c in range(num_centroids):
            cs[c] = (labels[b] == c).sum().item()
        max_cs = cs.max().item()
        cl = torch.zeros(num_centroids, max_cs, dtype=torch.int32, device=device)
        off = torch.zeros(num_centroids, dtype=torch.int32, device=device)
        for i in range(N):
            c = labels[b, i].item()
            cl[c, off[c]] = i
            off[c] += 1
        all_cl.append(cl)
        all_s.append(cs)
    max_cs = max(c.shape[1] for c in all_cl)
    padded = [F.pad(c.float(), (0, max_cs - c.shape[1])).int() if c.shape[1] < max_cs else c for c in all_cl]
    return torch.stack(padded), torch.stack(all_s)



# ---------------------------------------------------------------------------
# KMeans wrappers
# ---------------------------------------------------------------------------

def run_sklearn_kmeans(data_np, num_centroids, num_iters, metric="ip"):
    """Scikit-learn KMeans. Returns (centroids_np [B,K,D], labels_np [B,N]) as numpy."""
    B, N, D = data_np.shape
    if metric == "ip":
        norms = np.linalg.norm(data_np, axis=-1, keepdims=True).clip(min=1e-12)
        data_np = data_np / norms
    all_c, all_l = [], []
    for b in range(B):
        km = KMeans(n_clusters=num_centroids, max_iter=num_iters, n_init=1, algorithm="lloyd")
        labels = km.fit_predict(data_np[b])
        all_c.append(km.cluster_centers_.astype(np.float32))
        all_l.append(labels)
    return np.stack(all_c), np.stack(all_l)


def run_faiss_kmeans(data_np, num_centroids, num_iters, gpu=False, metric="ip"):
    """Faiss KMeans. Returns (centroids_np [B,K,D], labels_np [B,N]) as numpy."""
    B, N, D = data_np.shape
    spherical = (metric == "ip")
    all_c, all_l = [], []
    for b in range(B):
        km = faiss.Kmeans(D, num_centroids, niter=num_iters, verbose=False, gpu=gpu, spherical=spherical)
        km.train(data_np[b])
        _, labels = km.index.search(data_np[b], 1)
        all_c.append(km.centroids)
        all_l.append(labels.squeeze(-1))
    return np.stack(all_c), np.stack(all_l)


def run_torch_kmeans(data_gpu, num_centroids, num_iters, metric="ip"):
    """PyTorch KMeans. Returns (centroids [B,K,D], labels [B,N]) on GPU."""
    B, N, D = data_gpu.shape
    device = data_gpu.device
    # uniform initialization
    idx = torch.arange(num_centroids, device=device) * (N // num_centroids) + N // num_centroids // 2
    idx = idx.clamp(0, N - 1).long()
    centroids = data_gpu[:, idx, :].float()
    for _ in range(num_iters):
        if metric == "ip":
            dists = torch.bmm(data_gpu.float(), centroids.transpose(1, 2))
            labels = dists.argmax(dim=-1)
        else:
            dists = torch.cdist(data_gpu.float(), centroids)
            labels = dists.argmin(dim=-1)
        one_hot = torch.zeros(B, N, num_centroids, device=device, dtype=torch.float32)
        one_hot.scatter_(2, labels.unsqueeze(-1), 1)
        counts = one_hot.sum(dim=1).clamp(min=1)
        centroids = torch.bmm(one_hot.transpose(1, 2), data_gpu.float()) / counts.unsqueeze(-1)
        if metric == "ip":
            centroids = F.normalize(centroids, dim=-1)
    if metric == "ip":
        labels = torch.bmm(data_gpu.float(), centroids.transpose(1, 2)).argmax(dim=-1)
    else:
        labels = torch.cdist(data_gpu.float(), centroids).argmin(dim=-1)
    return centroids, labels


def run_cuvs_kmeans(data_gpu, num_centroids, num_iters, metric="ip"):
    """cuVS KMeans. Returns (centroids [B,K,D], labels [B,N]) on GPU."""
    B, N, D = data_gpu.shape
    device = data_gpu.device
    X_gpu = F.normalize(data_gpu, dim=-1) if metric == "ip" else data_gpu
    all_c, all_l = [], []
    for b in range(B):
        X_cp = cp.from_dlpack(X_gpu[b].contiguous())
        params = KMeansParams(n_clusters=num_centroids, max_iter=num_iters, metric="sqeuclidean")
        centroids_cp, _, _ = fit(params, X_cp)
        labels_cp, _ = predict(params, X_cp, centroids_cp)
        c_t = torch.as_tensor(cp.asarray(centroids_cp), device=device).float()
        l_t = torch.as_tensor(cp.asarray(labels_cp), device=device).reshape(N)
        del params, centroids_cp, labels_cp, X_cp
        all_c.append(c_t)
        all_l.append(l_t)
    return torch.stack(all_c), torch.stack(all_l)


def run_fast_kmeans(data_gpu, num_centroids, num_iters, metric="ip"):
    return k_means(data_gpu, num_centroids=num_centroids, num_iters=num_iters, metric=metric)



# ---------------------------------------------------------------------------
# Timing & Search
# ---------------------------------------------------------------------------

def benchmark(fn, warmup=1, repeat=3):
    """Run fn() with warmup, then time `repeat` runs. Returns min time in ms."""
    for _ in range(warmup):
        fn()
        torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    return min(times)


def compute_recall(gt_indices, pred_indices):
    """Average recall: gt_indices [B,Q,k], pred_indices [B,Q,k] -> float."""
    B, Q, k = gt_indices.shape
    matches = (gt_indices.sort(dim=-1).values.unsqueeze(-1) ==
               pred_indices.sort(dim=-1).values.unsqueeze(-2)).any(dim=-1).sum(dim=-1)
    return (matches.float() / k).mean().item()


def cluster_search_topk(data, centroids, clusters, cluster_size, query, k, nprobe, metric="ip"):
    """IVF-style search (batched): returns [B, Q, k]."""
    B, Q, D = query.shape
    max_cs = clusters.shape[2]
    num_cand = nprobe * max_cs

    # Select nearest centroids to each query
    if metric == "ip":
        q_c_scores = torch.bmm(query, centroids.transpose(1, 2))
        _, top_centroid_ids = q_c_scores.topk(nprobe, dim=-1)
    else:
        q_c_dists = torch.cdist(query, centroids)
        _, top_centroid_ids = q_c_dists.topk(nprobe, dim=-1, largest=False)

    top_flat = top_centroid_ids.reshape(B, Q * nprobe).long()
    sel_sizes = torch.gather(cluster_size, 1, top_flat).reshape(B, Q, nprobe)
    sel_clusters = torch.gather(
        clusters, 1, top_flat.unsqueeze(-1).expand(-1, -1, max_cs)
    ).reshape(B, Q, nprobe, max_cs)

    pos = torch.arange(max_cs, device=query.device)
    valid_mask = (pos < sel_sizes.unsqueeze(-1)).reshape(B, Q, num_cand)
    sel_clusters = sel_clusters.reshape(B, Q, num_cand).clamp(0, data.shape[1] - 1)

    results = torch.empty((B, Q, k), dtype=torch.long, device=query.device)
    for b in range(B):
        cand_idx = sel_clusters[b]
        candidates = data[b][cand_idx.reshape(-1)].reshape(Q, num_cand, D)
        if metric == "ip":
            scores = torch.bmm(query[b].unsqueeze(1), candidates.transpose(1, 2)).squeeze(1)
            scores.masked_fill_(~valid_mask[b], float('-inf'))
            _, topk_local = scores.topk(k, dim=-1)
        else:
            dists = torch.cdist(query[b].unsqueeze(1), candidates).squeeze(1)
            dists.masked_fill_(~valid_mask[b], float('inf'))
            _, topk_local = dists.topk(k, dim=-1, largest=False)
        results[b] = torch.gather(cand_idx, 1, topk_local)
    return results



if __name__ == "__main__":
    device = "cuda"
    metric = "l2"
    num_centroids = 2048
    num_iters = 10
    topk = 100
    nprobe = 50

    data = torch.load("data.pt", map_location=device)
    query = torch.load("query.pt", map_location=device)
    B, N, D = data.shape
    print(f"Data shape: {data.shape}, Query shape: {query.shape}")
    print(f"num_centroids={num_centroids}, num_iters={num_iters}, metric={metric}\n")

    # Prepare data variants
    data_np = data.float().cpu().numpy()    # fp32 numpy (faiss, sklearn)
    data_f = data.float()                   # fp32 GPU (cuvs-kmeans)
    data_h = data.half()                    # fp16 GPU (torch-kmeans, fast-kmeans)

    # Methods dict
    methods = {
        "sklearn":      lambda: run_sklearn_kmeans(data_np, num_centroids, num_iters, metric=metric),
        "faiss-cpu":    lambda: run_faiss_kmeans(data_np, num_centroids, num_iters, gpu=False, metric=metric),
        "faiss-gpu":    lambda: run_faiss_kmeans(data_np, num_centroids, num_iters, gpu=True, metric=metric),
        "torch-kmeans": lambda: run_torch_kmeans(data_h, num_centroids, num_iters, metric=metric),
        "cuvs-kmeans":  lambda: run_cuvs_kmeans(data_f, num_centroids, num_iters, metric=metric),
        "fast-kmeans":  lambda: run_fast_kmeans(data_h, num_centroids, num_iters, metric=metric),
    }

    # Ground truth
    query_f = query.float()
    if metric == "ip":
        gt_indices = (query_f @ data_f.transpose(1, 2)).topk(topk, dim=-1).indices
    else:
        gt_indices = torch.cdist(query_f, data_f).topk(topk, dim=-1, largest=False).indices

    # ===================== Part 1: Timing =====================
    print("=" * 60)
    print("Part 1: K-Means Timing")
    print("=" * 60)
    for name, fn in methods.items():
        try:
            t = benchmark(fn, warmup=1, repeat=3)
            print(f"  {name:15s}: {t:10.2f} ms")
        except Exception as e:
            print(f"  {name:15s}:  FAILED ({e})")

    # ===================== Part 2: Recall =====================
    print()
    print("=" * 60)
    print(f"Part 2: Search Recall (nprobe={nprobe})")
    print("=" * 60)
    for name, fn in methods.items():
        try:
            result = fn()
            if name == "fast-kmeans":
                centroids, clusters, cluster_size = result
            else:
                centroids, labels = result
                # Move to GPU if numpy (CPU methods)
                if isinstance(centroids, np.ndarray):
                    centroids = torch.from_numpy(centroids).to(device)
                    labels = torch.from_numpy(labels).to(device)
                clusters, cluster_size = labels_to_index(labels, num_centroids, device)
            
            pred = cluster_search_topk(
                data_f, centroids.float(), clusters, cluster_size,
                query_f, topk, nprobe, metric
            )
            recall = compute_recall(gt_indices, pred)
            print(f"  {name:15s}: Recall@{topk} = {recall:.4f}")
        
        except Exception as e:
            print(f"  {name:15s}: FAILED ({e})")