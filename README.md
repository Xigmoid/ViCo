# ViCo

**ViCo: Visual-oriented Coding with Self-Reflection for Chart Replication** — *Findings of EMNLP 2026*

[![EMNLP 2026](https://img.shields.io/badge/EMNLP-2026%20Findings-0f766e)](https://aclanthology.org/events/emnlp-2026/)
[![Paper](https://img.shields.io/badge/Paper-ACL%20Anthology-9f1d20)](https://aclanthology.org/2026.findings-emnlp.1926/)
[![HuggingFace](https://img.shields.io/badge/-HuggingFace-FDEE21?style=for-the-badge&logo=HuggingFace&logoColor=black)](https://huggingface.co/datasets/Jax-dan/ViCo-Images)
[![Trajectories](https://img.shields.io/badge/Trajectories-Pay4Begger%2Fvico--trajectory-624aff)](https://www.modelscope.cn/datasets/Pay4Begger/vico-trajectory)

![ViCo overview: visual coding with self-reflection](docs/teaser.png)

## Overview

**ViCo** formulates academic chart replication as a multi-turn **reflection–coding** decision process: given a reference scientific figure, a vision-language agent iteratively synthesizes executable `matplotlib` code, inspects the rendered output against the reference, diagnoses visual or execution discrepancies, and refines the code. The reproduction pipeline consists of three sequential stages: **(1) Data Acquisition**, **(2) Warm-up Training (Trajectory Synthesis + SFT)**, and **(3) Reinforcement Learning (GRPO)**.

> **Open-Source Release Note**: Due to commercial restrictions, the publicly released datasets and training pipelines in this repository are **open-source community alternatives** rather than the proprietary internal data and training code used in the paper. Specifically, the original chart corpus is replaced by `Jax-dan/ViCo-Images`, the warm-up trajectories are synthesized with GLM-family models (5,000+ trajectories on ModelScope) rather than the paper's internal MCTS rollouts, and Stage-2 RL uses standard **GRPO** with the custom Hierarchical Heterogeneous Layout Graph (HHLG) reward and counterfactual credit assignment omitted.

| Stage | Paper (Internal) | Open-Source Release | Resources & Entry Points |
| :--- | :--- | :--- | :--- |
| **1. Data Acquisition** | 60K internal scientific charts | 4,031 high-complexity charts & scripts | [Jax-dan/ViCo-Images](https://huggingface.co/datasets/Jax-dan/ViCo-Images) |
| **2. Warm-up Training** | MCTS self-supervised trajectories + SFT | 5,000+ GLM-synthesized trajectories (5,333 total) + `ms-swift` SFT | [Pay4Begger/vico-trajectory](https://www.modelscope.cn/datasets/Pay4Begger/vico-trajectory) · `vico/sft/` · `scripts/run_sft.sh` |
| **3. Reinforcement Learning** | 10K unlabeled charts + counterfactual multi-step PPO + HHLG reward | Unlabeled charts + **standard GRPO** (custom reward omitted) | `scripts/run_grpo.sh` · [Xigmoid/agentic-verl](https://github.com/Xigmoid/agentic-verl) |

## Installation

Requires **Python ≥ 3.9**.

```bash
git clone https://github.com/Xigmoid/ViCo.git
cd ViCo

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

To reproduce trajectory synthesis locally, ensure standard scientific plotting libraries (`matplotlib`, `numpy`, `pandas`, `seaborn`, `scipy`) are installed in the active Python environment for sandboxed execution.

---

## 1. Data Acquisition

**HuggingFace Dataset**: <https://huggingface.co/datasets/Jax-dan/ViCo-Images>

`ViCo-Images` comprises **4,031 high-complexity scientific chart replication instances** (complexity $\ge 7$, visual fidelity $\ge 8$), containing reference figures (`images/<image_uid>.png`), self-contained executable `matplotlib` scripts (`codes/<image_uid>.py`), and structured metadata (`samples.csv`, `layout_groups.json`).

```bash
# Download the dataset and generate trajectory-synthesis task manifests (data/tasks/vico_train.json)
python -m vico.data.prepare_tasks --download --output data/tasks/vico_train.json

# Optional: subsample or filter by complexity and print dataset statistics
python -m vico.data.prepare_tasks --download --limit 100 --min-complexity 8 --stats

# Alternatively, download the raw dataset directory directly (also used in Stage-3 RL)
python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('Jax-dan/ViCo-Images', repo_type='dataset', local_dir='data/vico-train')"
```

A single self-contained example is bundled in `examples/sample/` (reference figure, script, and `tasks.json`) for quick end-to-end verification.

---

## 2. Warm-up Training (Trajectory Synthesis + SFT)

Stage-1 warm-up consists of two steps: acquiring multi-turn reflection trajectories (either by downloading our pre-synthesized corpus or by reproducing synthesis locally) and fine-tuning the vision-language backbone with **`ms-swift`**.

### 2.1 Obtaining Warm-up Trajectories (Choose One)

#### Option A (Recommended): Download Pre-Synthesized Trajectories from ModelScope

**ModelScope Dataset**: <https://www.modelscope.cn/datasets/Pay4Begger/vico-trajectory>

We release **5,333** multi-turn coder–verifier reflection trajectories synthesized using GLM-family and multimodal models (**4,067** high-quality trajectories with `status == "finished"` and `approved == True`), organized as line-aligned `metadata.jsonl`, `train.jsonl`, and `images/`:

```bash
modelscope download --dataset Pay4Begger/vico-trajectory metadata.jsonl --local_dir ./vico
modelscope download --dataset Pay4Begger/vico-trajectory train.jsonl --local_dir ./vico
modelscope download --dataset Pay4Begger/vico-trajectory --include 'images/*' --local_dir ./vico
```

#### Option B: Reproduce Trajectory Synthesis Locally

Run the coder–verifier loop (`vico/coding/` and `vico/sft/`) to iteratively synthesize, execute, visually inspect, and refine chart scripts:

1. **Configure an OpenAI-compatible multimodal endpoint** in `config.json` (or copy `config.local.json.example` to `config.local.json`; environment variables `LLM_MODEL`, `LLM_BASE_URL`, and `LLM_API_KEY` take precedence, and an optional `verifier` block can specify a separate verifier model):

```json
{
  "llm": {
    "model": "Qwen3-VL-8B-Instruct",
    "model_server": "http://127.0.0.1:8000/v1",
    "api_key": "${LLM_API_KEY}",
    "generate_cfg": { "temperature": 0.7, "max_tokens": 8192, "extra_body": { "enable_thinking": true } }
  },
  "agent": { "max_rounds": 5, "exec_timeout": 120 }
}
```

2. **Run trajectory synthesis** (resumable by default; use `--retry-failed` to retry failed tasks and `--shard-index/--shard-count` for multi-worker sharding):

```bash
# Quick check on the bundled sample
python -m vico.sft.synthesize --tasks-dir examples/sample --source tasks --output-dir outputs/sample_synthesis

# Full batch synthesis
bash scripts/run_synthesis.sh --source vico_train --workers 4
```

3. **Export to the standard trajectory layout** (`metadata.jsonl` + `train.jsonl`, matching the ModelScope schema):

```bash
python -m vico.sft.convert \
  --input-dir outputs/synthesis \
  --output-dir outputs/sft_dataset \
  --reasoning keep --only-approved --link-images
```

### 2.2 Supervised Fine-Tuning with `ms-swift`

Whether using Option A (`./vico`) or Option B (`outputs/sft_dataset`), convert the trajectories to `ms-swift` multimodal JSONL and launch SFT:

```bash
# 1) Install ms-swift and DeepSpeed
pip install ms-swift deepspeed

# 2) Filter (status=finished & approved=True), drop missing-image rows and trailing verifier turns,
#    and format <image> / <think> tokens for ms-swift
python -m vico.sft.prepare_sft \
  --input-dir ./vico \
  --output data/sft/swift_train.jsonl \
  --reasoning think

# 3) Launch full-parameter SFT (default: 8 GPUs, DeepSpeed ZeRO-3, frozen ViT, unfrozen aligner & LLM)
MODEL_PATH=Qwen/Qwen3-VL-8B-Instruct \
DATASET_PATH=data/sft/swift_train.jsonl \
OUTPUT_DIR=outputs/vico_sft \
bash scripts/run_sft.sh

# Optional: 4-GPU LoRA fine-tuning (any trailing arguments are forwarded to swift sft)
TRAIN_TYPE=lora NPROC_PER_NODE=4 bash scripts/run_sft.sh --lora_rank 16 --lora_alpha 32
```

---

## 3. Reinforcement Learning (GRPO)

Due to commercial restrictions, the open-source Stage-2 RL pipeline employs standard **GRPO** without the paper's counterfactual credit assignment or custom HHLG reward. Because RL relies solely on **unlabeled reference chart images** (reusing `data/vico-train` from Section 1 or any external scientific figures), no separate RL dataset is packaged in this repository.

```bash
# 1) Install RL dependencies in a GPU environment with verl, vLLM, PyTorch, and Ray
pip install -r requirements.txt -r requirements-rl.txt

# 2) Build verl-compatible parquet splits from unlabeled reference charts
python -m vico.rl.prepare_data \
  --dataset-dir data/vico-train \
  --out-dir data/rl \
  --val-ratio 0.2 --seed 0

# 3) Launch multi-turn GRPO training from the Stage-1 SFT checkpoint (extra Hydra overrides supported)
export MODEL_PATH=outputs/vico_sft/<checkpoint>
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash scripts/run_grpo.sh
```

> For complete architectural details, reward formulations, and advanced training configurations of our multi-turn visual-coding RL framework, please refer to [**Xigmoid/agentic-verl**](https://github.com/Xigmoid/agentic-verl).

---

## Citation

If you find this repository or our datasets useful in your research, please cite our EMNLP 2026 Findings paper:

```bibtex
@inproceedings{duan-etal-2026-vico,
    title = "{V}i{C}o: Towards Visual-oriented Coding with Self-Reflection for Chart Replication",
    author = "Duan, Jiaxin  and
      Jiao, Dian  and
      Zhao, Shuai",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2026",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-emnlp.1926/",
    doi = "10.18653/2026.findings-emnlp.1926",
    pages = "41043--41071",
    ISBN = "979-8-89176-462-0"
}
```

## Acknowledgements & License

- Trajectory synthesis builds upon [Qwen-MultiAgent](https://github.com/Xigmoid/Qwen-MultiAgent); the open-source RL implementation is maintained in [Agentic-Verl](https://github.com/Xigmoid/agentic-verl) on top of [verl](https://github.com/volcengine/verl). We thank [Qwen-Agent](https://github.com/QwenLM/Qwen-Agent), HuggingFace, and ModelScope for infrastructure and dataset hosting.
- Released under the **Apache-2.0** license. See [`LICENSE`](LICENSE) for details.
