"""In-Context Pretraining (ICP) Context Packer (CAD-Llama Sec 3.4 & Appendix E.3).

Algorithm (following Shi et al. [50] and CAD-Llama Sec 3.4):
1. Encode each CAD model D_j using a pretrained CLIP model on its rendered image I_j -> E(I_j).
2. Compute pairwise cosine similarities s(D_i, D_j) = cos(E(D_i), E(D_j)).
3. Build a CAD document similarity graph (top-k nearest neighbors per node) and traverse it
   greedily so consecutive documents are visually & structurally similar.
4. Pack documents along the traversal into fixed-size contexts (2048 tokens for SPCC pretraining),
   separated by the special token `<|end_of_text|>`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np


def extract_clip_embeddings(
    image_paths: Sequence[Path],
    model_name: str = "ViT-B-32",
    pretrained: str = "openai",
    batch_size: int = 64,
    device: Optional[str] = None,
) -> np.ndarray:
    """Extract L2-normalized CLIP image embeddings E(I_j) of shape (N, D)."""
    import open_clip
    import torch
    from PIL import Image

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    model = model.to(dev).eval()

    embs: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            imgs = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in batch_paths]).to(dev)
            feats = model.encode_image(imgs)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            embs.append(feats.cpu().numpy().astype(np.float32))
    return np.concatenate(embs, axis=0) if embs else np.zeros((0, 512), dtype=np.float32)


def traverse_similarity_graph(
    embeddings: np.ndarray,
    top_k: int = 32,
) -> List[int]:
    """Greedy maximum-similarity traversal over the CAD document graph (Sec 3.4)."""
    n = len(embeddings)
    if n == 0:
        return []
    if n == 1:
        return [0]

    # Ensure L2 normalized
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    emb = embeddings / np.clip(norms, 1e-8, None)

    # Precompute top-k neighbors (exact for moderate N; chunked for large N)
    k = min(top_k, n - 1)
    neighbors: List[np.ndarray] = []
    chunk = 1024
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        sim = emb[start:end] @ emb.T  # (B, N)
        for local_i in range(end - start):
            global_i = start + local_i
            sim[local_i, global_i] = -2.0  # exclude self
            if k < n - 1:
                idx = np.argpartition(sim[local_i], -k)[-k:]
                idx = idx[np.argsort(sim[local_i, idx])[::-1]]
            else:
                idx = np.argsort(sim[local_i])[::-1]
            neighbors.append(idx)

    visited = np.zeros(n, dtype=bool)
    order: List[int] = []
    unvisited_ptr = 0

    def _next_unvisited() -> int:
        nonlocal unvisited_ptr
        while unvisited_ptr < n and visited[unvisited_ptr]:
            unvisited_ptr += 1
        return unvisited_ptr

    curr = 0
    while len(order) < n:
        visited[curr] = True
        order.append(curr)
        if len(order) == n:
            break
        nxt = -1
        for cand in neighbors[curr]:
            if not visited[cand]:
                nxt = int(cand)
                break
        if nxt == -1:
            nxt = _next_unvisited()
        curr = nxt

    return order


def build_icp_contexts(
    documents: Sequence[str],
    embeddings: np.ndarray,
    token_len_fn: Callable[[str], int],
    max_seq_length: int = 2048,
    eos_token: str = "<|end_of_text|>",
    top_k: int = 32,
) -> List[Dict[str, object]]:
    """Pack SPCC documents into similarity-ordered ICP pretraining contexts (Sec 3.4).

    Returns a list of dicts: `{"text": packed_str, "doc_indices": [...], "est_tokens": int}`.
    """
    if len(documents) != len(embeddings):
        raise ValueError(
            f"documents ({len(documents)}) and embeddings ({len(embeddings)}) must have equal length."
        )
    if len(documents) == 0:
        return []

    order = traverse_similarity_graph(embeddings, top_k=top_k)
    eos_len = max(1, token_len_fn(eos_token))

    contexts: List[Dict[str, object]] = []
    cur_docs: List[str] = []
    cur_indices: List[int] = []
    cur_len = 0

    for doc_idx in order:
        doc = documents[doc_idx].strip()
        d_len = token_len_fn(doc) + eos_len
        if cur_docs and cur_len + d_len > max_seq_length:
            contexts.append(
                {
                    "text": f"\n{eos_token}\n".join(cur_docs) + f"\n{eos_token}",
                    "doc_indices": list(cur_indices),
                    "est_tokens": cur_len,
                }
            )
            cur_docs = []
            cur_indices = []
            cur_len = 0
        cur_docs.append(doc)
        cur_indices.append(doc_idx)
        cur_len += d_len

    if cur_docs:
        contexts.append(
            {
                "text": f"\n{eos_token}\n".join(cur_docs) + f"\n{eos_token}",
                "doc_indices": list(cur_indices),
                "est_tokens": cur_len,
            }
        )
    return contexts
