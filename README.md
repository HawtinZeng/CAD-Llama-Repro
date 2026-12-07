# CAD-Llama Reproduction (CVPR 2025)

A complete, modular reproduction of **"CAD-Llama: Leveraging Large Language Models for Computer-Aided Design Parametric 3D Model Generation"** ([arXiv:2505.04481](https://arxiv.org/abs/2505.04481)).

Designed to run seamlessly on **Google Colab (T4 / L4 / A100)** as well as **Linux multi-GPU servers (e.g., GCP 4×A100)**, with full CPU unit tests for local verification.

## Architecture & Paper Mapping

| Module | Path | Paper Reference |
| :--- | :--- | :--- |
| DeepCAD types, quantization & recentering | `cad_llama/spcc/cad_types.py` | Appendix C |
| Component grouping & CAD Code formatter | `cad_llama/spcc/formatter.py` | Sec. 3.3, Appendix C & D.1 |
| SPCC / CAD Code parser & validator | `cad_llama/spcc/parser.py` | Sec. 3.3, 4.1 |
| SPCC corpus builder (`D_tilde`, `D_dot`) | `cad_llama/spcc/spcc_builder.py` | Sec. 3.3 |
| PythonOCC + fallback 2D/3D renderer | `cad_llama/annotation/renderer.py` | Sec. 3.2, Appendix D.2 |
| Two-stage prompts & 5-level 2-shot selector | `cad_llama/annotation/prompts.py` | Sec. 3.2, Appendix D.3 & E.1 |
| VLM hierarchical annotator (GPT-4o / OpenAI-compat / mock) | `cad_llama/annotation/annotator.py` | Sec. 3.2, Appendix D |
| DeepCAD loader & deduplication | `cad_llama/data/dedup.py` | Sec. 4.1 |
| CLIP-based In-Context Pretraining (ICP) packer | `cad_llama/data/icp_packer.py` | Sec. 3.4, Appendix E.3 |
| Multitask instructional dataset builder (48K) | `cad_llama/data/multitask_builder.py` | Sec. 3.3, Table 2 |
| Stage 1: SPCC-Adaptive Pretraining | `cad_llama/training/pretrain_icp.py` | Sec. 3.4, 4.1 |
| Stage 2: CAD-centric Instruction Tuning (LoRA) | `cad_llama/training/train_instruct.py` | Sec. 3.4, 4.1 |
| Multi-task inference (incl. `addition*`, `deletion*`) | `cad_llama/training/inference.py` | Sec. 3.3, 4.2–4.4 |
| Evaluation metrics (COV, MMD, JSD, MCD, ACC_T, BLEU, ROUGE, EM) | `cad_llama/eval/metrics.py` | Sec. 4.1, Tables 3–6 |
| Google Colab end-to-end notebook | `notebooks/CAD_Llama_Colab.ipynb` | — |

## Quick Start

### 1. Local Verification (CPU, zero API cost)
```bash
pip install numpy scipy pyyaml
python -m unittest discover -s tests -v
```

### 2. Google Colab (Recommended for Single GPU)
Upload this folder to Google Drive and open `notebooks/CAD_Llama_Colab.ipynb` in Google Colab (select A100 or L4 runtime).
- On **A100 80GB**: run Stage 1 with full fine-tuning or LoRA, and Stage 2 with LoRA (`r=256, alpha=128`).
- On **L4 24GB / T4 16GB**: pass `--use_qlora` to both `pretrain_icp.py` and `train_instruct.py`.

### 3. Multi-GPU Linux / GCP (Paper Full Scale: 4×A100)
```bash
# Stage 1: SPCC-Adaptive Pretraining (ctx=2048, lr=2e-5, full fine-tuning)
deepspeed --num_gpus=4 -m cad_llama.training.pretrain_icp \
  --config configs/pretrain_icp.yaml \
  --deepspeed configs/ds_zero3.json

# Stage 2: CAD-Centric Instruction Tuning (ctx=4096, lr=2e-5, LoRA r=256 alpha=128)
deepspeed --num_gpus=4 -m cad_llama.training.train_instruct \
  --config configs/instruct_lora.yaml \
  --deepspeed configs/ds_zero2.json
```
