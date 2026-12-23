# ViCo

**ViCo: Visual-oriented Coding with Self-Reflection for Chart Replication** — Findings of EMNLP 2026

[![EMNLP 2026](https://img.shields.io/badge/EMNLP-2026%20Findings-0f766e)](https://aclanthology.org/events/emnlp-2026/)
[![Paper](https://img.shields.io/badge/Paper-ACL%20Anthology-9f1d20)](https://aclanthology.org/2026.findings-emnlp.1926/)
[![Dataset](https://img.shields.io/badge/Dataset-Jax--dan%2Fvico--train-ffcc4d)](https://huggingface.co/datasets/Jax-dan/vico-train)
[![Trajectories](https://img.shields.io/badge/Trajectories-Pay4Begger%2Fvico--trajectory-624aff)](https://www.modelscope.cn/datasets/Pay4Begger/vico-trajectory)

![ViCo overview: visual coding with self-reflection](docs/teaser.png)

ViCo reformulates chart replication as a multi-turn **coder–verifier self-reflection** process: the agent looks at a reference chart, writes matplotlib code, observes the rendered output, reflects on the visual/execution gaps, and revises the code iteratively. Training has two stages: **Stage-1 self-supervised warm-up (SSFT)** on reflection trajectories, followed by **Stage-2 multi-step RL (MSRL)** with hierarchical credit assignment.

![ViCo data and training pipeline](docs/pipeline.png)

> 本仓库提供 **数据集**、**SFT 轨迹生成** 与 **RL 训练（verl GRPO）** 代码；RL 细节见 [RL 训练](#rl-训练) 与 [`rl/README.md`](rl/README.md)。

---

## 目录

- [简介](#简介)
- [仓库结构](#仓库结构)
- [安装](#安装)
- [数据集：VICO-Train](#数据集vico-train)
- [SFT 轨迹生成](#sft-轨迹生成)
- [已发布的 SFT 轨迹数据](#已发布的-sft-轨迹数据)
- [RL 训练](#rl-训练)
- [引用](#引用)
- [致谢与许可](#致谢与许可)

---

## 简介

- **研究问题**：图表复现要求模型同时具备编程能力与视觉感知能力，并能在多轮迭代中真正"听从"自己的反思意见；直接用 RL 优化多轮反思轨迹又面临奖励稀疏与信用分配难题。
- **ViCo 框架**：
  - 将图表复现建模为多轮 **POMDP**，智能体交替执行 **reflection（反思 $r_t$）** 与 **coding（编码 $a_t$）**；
  - **Stage-1（Self-Supervised Warm-up / SSFT）**：用 coder–verifier 循环合成高质量反思轨迹做行为克隆，让模型学会"先反思、后编码"。本仓库的数据与 SFT 轨迹生成即对应这一阶段；
  - **Stage-2（Multi-step RL / MSRL）**：用反事实基线做步级优势估计，缓解奖励稀疏；本仓库在 `vico/rl/` 提供基于 verl 自定义 AgentLoop 的 GRPO 多轮 RL 实现；
  - 配套一致性评测指标（风格 / 几何 / 语义）与两阶段训练策略。论文在 RealChart2Code 等基准上验证了基于 Qwen3-VL-8B 的 ViCo 接近带反思的闭源模型。

---

## 仓库结构

```
ViCo/
├── README.md
├── LICENSE                              Apache-2.0
├── requirements.txt / requirements-rl.txt
├── pyproject.toml
├── config.json                          LLM 端点配置模板（无密钥）
├── config.local.json.example            密钥配置模板
├── docs/
│   ├── teaser.png                       论文 teaser 图（Overview of visual coding with self-reflection）
│   ├── pipeline.html                    流水线图（HTML 源文件）
│   └── pipeline.png                     流水线图（README 中展示的渲染图）
├── examples/sample/                     单条样例样本（来自 Jax-dan/vico-train）
│   ├── images/I00000929.png             参考图表
│   ├── codes/I00000929.py               对应的 matplotlib 复现代码
│   └── tasks.json                       可直接运行的合成任务文件
├── vico/
│   ├── config.py                        配置加载（config.local 合并、${ENV} 展开）
│   ├── coding/                          ViCo coder–verifier 编码器（Stage-1 核心）
│   │   ├── prompts.py                   coder / verifier / 任务系统提示词
│   │   ├── environment.py               沙箱：编译检查 + 子进程执行 + 渲染图收集
│   │   └── harness.py                   CoderVerifierHarness + OpenAI 兼容 ChatClient
│   ├── data/
│   │   ├── vico_train.py                VICO-Train（HF）加载 / 统计 / 任务构建
│   │   └── prepare_tasks.py             下载数据集并生成合成任务 JSON（CLI）
│   ├── sft/
│   │   ├── synthesize.py                可恢复 / 子进程隔离 / 分片的轨迹合成 runner
│   │   └── convert.py                   合成记录 → metadata.jsonl + train.jsonl（CLI）
│   └── rl/                              Stage-2 RL（verl AgentLoop + GRPO）
│       ├── agent_loop.py                ViCoAgentLoop（注册名 vico_agent，需 verl）
│       ├── agent_loop.yaml              AgentLoop 注册配置
│       ├── code_env.py                  异步沙箱执行 + 渲染图收集
│       ├── reward.py                    视觉相似度奖励（DINOv2/CLIP + SSIM + ink guard）
│       ├── llm_judge.py                 可选验证阶段 LLM Judge（仅观测）
│       ├── config.py                    VICO_* 运行时配置
│       ├── prompts.py                   ReAct 系统提示词 / 代码提取
│       ├── prepare_data.py              VICO-Train → verl parquet（CLI）
│       ├── eval.py                      OpenAI 兼容端点评测（CLI）
│       └── tests/test_agent_loop.py     ViCoAgentLoop 离线测试（需 verl/torch）
├── scripts/
│   ├── run_synthesis.sh                 轨迹合成入口
│   └── run_grpo.sh                      RL GRPO 训练入口
├── rl/README.md                         RL 训练详细说明
└── tests/                               离线单元测试
```

---

## 安装

需要 **Python ≥ 3.9**。

```bash
git clone https://github.com/Xigmoid/ViCo.git
cd ViCo

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 可选：以可编辑包安装（`python -m vico...` 在仓库根目录也可直接运行）
pip install -e .
```

运行合成的环境需要能执行 matplotlib 绘图代码（`matplotlib`、`numpy`、`pandas` 等按需安装；代码在沙箱子进程中用当前 Python 解释器执行）。若要让 verifier 查看渲染图与参考图，请配置**支持视觉输入的 OpenAI 兼容端点**。

RL 训练另需 GPU 环境（verl、vLLM、PyTorch 等）与 `requirements-rl.txt`，详见 [RL 训练](#rl-训练)。

---

## 数据集：VICO-Train

🤗 **HuggingFace**: <https://huggingface.co/datasets/Jax-dan/vico-train>

VICO-Train 收录 **4,031 个高复杂度论文图表复现样本**：每个样本是一张参考图表（来自科学论文的原始图）与一段 **可直接运行的 matplotlib 程序** 及其**已验证的渲染图**，由 agentic coding 流水线从原始论文图表端到端生成（复杂度 ≥ 7 且视觉保真度 ≥ 8）。

**文件结构**

```
vico-train/
├── images/<image_uid>.png     # 4,031 张渲染图（代码生成的复现结果）
├── codes/<image_uid>.py       # 4,031 段 matplotlib 程序（自包含、可执行）
├── samples.csv                # 每样本元数据：image_uid, complexity, aesthetics, visual,
│                              #   code_lines, reason, vlm_type, source_dataset, paper_id,
│                              #   image_filename, layout
├── layout_groups.json         # image_uid -> layout 映射
└── README.md                  # 数据集卡片
```

**统计（来自数据集卡片）**

| 字段 | 均值 | 中位数 | 最大 |
| --- | ---: | ---: | ---: |
| Code lines | 153.9 | 125 | 2,857 |
| Complexity (1–10) | 7.56 | 7 | 10 |
| Aesthetics (1–10) | 7.89 | 8 | 9 |
| Visual fidelity (1–10) | 8.51 | 9 | 10 |

图表类型：line 1,845 · heatmap 670 · scatter 654 · bar 422 · combo 121 · box 77 · histogram 64 · area 40 · pie 35 · radar 29 · other 99；布局：single 2,478 · pair_1x2 283 · grid_2x2 273 · grid_many 222 · grid_1x3 168 · gridspec 158 等。

**下载与准备合成任务**

```bash
# 方式一：通过本仓库脚本下载 HF 数据集并生成任务文件
python -m vico.data.prepare_tasks --download --output data/tasks/vico_train.json
# 只取前 100 条 / 按难度过滤 / 打印统计
python -m vico.data.prepare_tasks --download --limit 100 --min-complexity 8 --stats

# 方式二：直接用 huggingface_hub / CLI 下载到指定目录
python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('Jax-dan/vico-train', repo_type='dataset', local_dir='data/vico-train')"
```

生成的任务文件（`data/tasks/vico_train.json`）是合成流水线的输入，每条任务形如：

```json
{
  "id": "I00000929",
  "query": "请完整复现参考图片中的绘图：仔细观察图表类型、数据点/曲线的走势与取值、坐标轴范围与刻度、标题、图例、颜色、线型、标注等所有细节，用 matplotlib（Agg 后端）编写并保存为与参考图高度一致的一张图片。",
  "image": "/abs/path/data/vico-train/images/I00000929.png",
  "image_ref": "images/I00000929.png"
}
```

**Python 中使用数据集**

```python
from vico.data.vico_train import load_samples, dataset_stats, build_tasks

samples = load_samples('data/vico-train')        # 解析 samples.csv，附带 image_path / code_path
stats = dataset_stats(samples)                    # 样本数、缺失图片、图表类型分布、均值
tasks = build_tasks(samples, min_complexity=7)    # 转为轨迹合成任务
```

仓库自带一条样例样本 `examples/sample/`（`images/I00000929.png`、`codes/I00000929.py`、`tasks.json`），可直接用来跑通整个流程。

---

## SFT 轨迹生成

对应论文 Stage-1 **Self-Supervised Warm-up（SSFT）**：让 coder 与 verifier 循环交互，合成"编码 → 执行 → 审查 → 反思重写"的多轮轨迹。实现参考了 [Qwen-MultiAgent](https://github.com/Xigmoid/Qwen-MultiAgent) 的 VisualCoding 轨迹合成流水线，并在本仓库内提供独立实现（只需 `openai` 兼容端点，不依赖额外 Agent 框架）。

**Coder–Verifier 循环**

```
receive task (参考图 + 任务描述)
  -> N x [ coder (thinking + coding)             # 输出完整可运行的 matplotlib 代码
          -> environment executes the code       # 编译检查 + 子进程执行 + 收集渲染图
          -> verifier compares render vs. reference
          -> verifier feedback becomes a user message in the coder's conversation ]
```

- **coder**：第一轮根据参考图从零写代码；之后根据 verifier 的反馈（逐轮以 user 消息注入）反思并重写代码。系统提示词见 `vico/coding/prompts.py`。
- **verifier**：同时看到参考图、本轮渲染图、执行观察（stdout / 报错 / 生成文件）与 coder 代码，给出具体、可执行的修改建议；若已高度一致则首行输出 `APPROVED`。
- **停止条件**：verifier 在成功执行后 `APPROVED`、coder 不再输出代码块（直接给最终答案）、或达到 `max_rounds`。
- **环境**：`CodeEnvironment` 每轮将代码写入运行目录并以子进程执行（默认单轮超时 120 s），收集本轮新生成的图片作为渲染结果；执行失败会把报错拼进 verifier 反馈。

**配置**

编辑 `config.json`（或复制 `config.local.json.example` 为 `config.local.json` 填密钥）：

```json
{
  "llm": {
    "model": "Qwen3-VL-8B-Instruct",
    "model_server": "http://127.0.0.1:8000/v1",
    "api_key": "${LLM_API_KEY}",
    "generate_cfg": {
      "temperature": 0.7,
      "max_tokens": 8192,
      "max_retries": 8,
      "extra_body": { "enable_thinking": true }
    }
  },
  "agent": { "max_rounds": 5, "exec_timeout": 120 }
}
```

- `llm` 为 coder 模型；可选的 `verifier` 段可单独配置 verifier 模型，缺省时复用 `llm`。
- 环境变量优先：`LLM_MODEL`、`LLM_BASE_URL`、`LLM_API_KEY`；`VICO_CONFIG` 或 `--config PATH` 可指定其他配置文件。
- 模型需支持 **图像输入**（verifier 与 coder 都要看参考图/渲染图），端点需兼容 OpenAI Chat Completions；`reasoning_content` 字段会被保留进轨迹。

**运行轨迹合成**

```bash
# 1) 准备任务（全量或先小规模验证）
python -m vico.data.prepare_tasks --download --output data/tasks/vico_train.json --limit 50

# 2) 合成轨迹（可恢复：已 finished 的任务自动跳过）
bash scripts/run_synthesis.sh --source vico_train --workers 4
# 等价于：
python -m vico.sft.synthesize \
  --tasks-dir data/tasks --source vico_train \
  --output-dir outputs/synthesis --workers 4 \
  --timeout-seconds 1800 --max-rounds 5 --exec-timeout 120

# 先用仓库自带样例跑一条
python -m vico.sft.synthesize --tasks-dir examples/sample --source tasks --output-dir outputs/sample_synthesis
```

主要参数：

| 参数 | 说明 |
| --- | --- |
| `--tasks-dir` | 任务目录（默认 `data/tasks`，每个 `<source>.json` 一个任务集） |
| `--source NAME` | 只跑某个任务集（可重复）；默认跑目录下全部 |
| `--output-dir` | 输出目录（默认 `outputs/synthesis`） |
| `--limit N` | 每个来源只跑前 N 条（0 = 全部） |
| `--timeout-seconds N` | 单任务超时（父进程强制结束子进程，默认 1800） |
| `--max-rounds N` | coder–verifier 最大轮数（默认 5；任务对象里的 `rounds` 可覆盖） |
| `--exec-timeout N` | 每轮代码执行超时秒数（默认 120） |
| `--workers N` | 并发任务子进程数（默认 1） |
| `--retry-failed` | 重跑此前 `failed` / `timeout` 的任务 |
| `--shard-index / --shard-count` | 多个 runner 共享输出文件时的哈希分片 |
| `--config PATH` | 指定配置文件 |

**输出**

| 路径 | 说明 |
| --- | --- |
| `outputs/synthesis/<source>.jsonl` | 每行一条任务记录（追加写，可断点续跑） |
| `outputs/synthesis/summary.json` | 各来源状态计数与总耗时 |
| `outputs/synthesis/workspace/<source>/<task_id>/<run_id>/` | 运行产物：`record.json`（coder 对话）、`verifier_log.json`（每轮 verifier 输入/输出、`approved`、执行观察）、`vico_round_N.py`（每轮代码）、渲染图片/输出文件 |

合成记录字段：`id / source / index / image / image_path / query / status(finished|failed|timeout) / annotator / approved / rounds_used / approved_round / started_at / finished_at / duration_seconds / final_answer / tool_summary{code_rounds,exec_successes,exec_failures,generated_files} / artifacts_dir / messages / verifier_log / error`。

**转换为 SFT 轨迹数据集**

`vico/sft/convert.py` 把合成记录写成与已发布轨迹数据**完全相同的布局**（`metadata.jsonl` 与 `train.jsonl` 行序对齐）：

```bash
python -m vico.sft.convert \
  --input-dir outputs/synthesis \
  --output-dir outputs/sft_dataset \
  --reasoning keep --only-approved --link-images
```

- `metadata.jsonl`：`image / status / annotator / approved / rounds_used` 五个标量字段
- `train.jsonl`：`image / annotator / status / approved / rounds_used / messages`
  - 第一条 `user` 消息为 `[{"type":"image_url","image_url":{"url":"images/<id>.png"}}, {"type":"text","text":"..."}]`
  - 后续 `user` 为 verifier 反馈字符串，`assistant` 为反思 + 代码（`--reasoning keep` 时保留 `reasoning_content`）
  - 默认保留末尾 verifier 反馈（与已发布数据一致）；加 `--drop-trailing-feedback` 可让每条样本以 `assistant` 结尾
- 常用参数：`--reasoning keep|strip|inline`、`--only-approved`、`--include-failed`、`--drop-trailing-feedback`、`--allow-invalid`、`--max-samples N`、`--link-images`（把参考图软链到 `<output-dir>/images/`）
- 转换时会把本地绝对路径与 API key 脱敏；`summary.json` 记录统计与跳过/无效原因。

---

## 已发布的 SFT 轨迹数据

🎯 **ModelScope**: <https://www.modelscope.cn/datasets/Pay4Begger/vico-trajectory>

本仓库的轨迹合成流水线对应已发布的数据集 **ViCo Trajectory**（Stage-1 SSFT 训练数据），共 **5,333 条** coder–verifier 反思轨迹（生成模型 `minimax-m3.1-flash` 2,942 条、`glm5.3-flash` 2,391 条；`status=finished` 4,925、`failed` 406、`timeout` 2；`approved=true` 4,067）。

```
vico-trajectory/
├── README.md
├── metadata.jsonl          # 5,333 行，仅元数据（image / status / annotator / approved / rounds_used）
├── train.jsonl             # 5,333 行，完整轨迹（含 messages），与 metadata.jsonl 行序对齐
└── images/                 # 5,331 张参考图表（缺 2 张，见数据集 README）
```

下载命令：

```bash
modelscope download --dataset Pay4Begger/vico-trajectory metadata.jsonl --local_dir ./vico
modelscope download --dataset Pay4Begger/vico-trajectory train.jsonl --local_dir ./vico
modelscope download --dataset Pay4Begger/vico-trajectory --include 'images/*' --local_dir ./vico
```

按行对齐读取 / 过滤训练样本：

```python
import json

with open('metadata.jsonl', encoding='utf-8') as fm, open('train.jsonl', encoding='utf-8') as ft:
    for meta_line, train_line in zip(fm, ft):
        meta = json.loads(meta_line)
        rec = json.loads(train_line)
        assert meta['image'] == rec['image']
        if meta['status'] == 'finished' and meta['approved'] is True:
            ...  # 推荐用于 SFT 的 4,067 条
```

`train.jsonl` 每条包含 `image / annotator / status / approved / rounds_used / messages`；消息格式与本仓库 `vico.sft.convert` 的输出一致（system → 多模态 user[参考图+任务] → assistant → verifier user → assistant → …）。轨迹形式与论文 $\tau=(a_0,(r_1,a_1),\dots,(r_K,a_K))$ 的对应关系：第 1 条 assistant 为初始代码 $a_0$；后续每条 user 为第 $t$ 轮环境反馈；紧随其后的 assistant 为 $(r_t,a_t)$（分析段 / `reasoning_content` 为 $r_t$，代码块为 $a_t$）。

> 数据使用建议：SFT 时过滤 `status == "finished" and approved is True`；`images/` 中缺失的 2 张参考图对应的轨迹请跳过（详见数据集 README）。

---

## RL 训练

对应论文 Stage-2 的多轮 RL。本仓库提供一个基于 [verl](https://github.com/volcengine/verl) 自定义 `AgentLoop`（注册名 `vico_agent`）的 **GRPO** 实现，代码在 `vico/rl/`，移植自 [agentic-verl](https://github.com/Xigmoid/agentic-verl/tree/main/v2code) 的 `v2code` 子项目；更详细的说明见 [`rl/README.md`](rl/README.md)。

> 说明：该实现使用 GRPO 的组内归一化优势，奖励由格式分与防作弊视觉相似度组成；论文中进一步讨论的反事实基线 / 分层 Shapley 信用分配未包含在此实现中。

**训练闭环（单策略，无独立 verifier LLM）**

```
[system]    ReAct coder prompt
[user]      参考图 + 复现指令                              (来自 VICO-Train 的 parquet 行)
[assistant] thinking + python 代码块                      (response_mask = 1，参与训练)
[user]      执行结果 stdout/stderr [+ 回渲图] + 当前相似度  (response_mask = 0)
...         直到模型输出不含代码块的最终答案 / 达到最大轮数 / token 预算
```

- `ViCoAgentLoop`（`vico/rl/agent_loop.py`）把每轮生成的代码交给 `CodeEnvironment`（`vico/rl/code_env.py`）：每条轨迹独立工作目录、`MPLBACKEND=Agg`、单轮执行超时 60 s、优先收集 `output.png`（并保存 `render_round_N.png` 快照）。
- 环境反馈（stdout / 报错 / 当前相似度 / 可选回渲图）作为下一条 user 消息回注；assistant token 的 `response_mask = 1`，环境 observation token 的 `response_mask = 0`，只对模型生成部分计算策略梯度。
- `reward_score` 直接写入轨迹，由 GRPO 做组内归一化，无需独立 Critic / Reward Model。

**奖励（格式分 + 防作弊视觉相似度）**

```
reward    = FORMAT_SCORE * format_valid + SIM_SCORE * sim (+ EXEC_PENALTY * failed_rounds)
sim       = (SIM_EMB_W * emb' + SIM_SSIM_W * ssim) * ink_guard
emb'      = clip((cosine - EMB_FLOOR) / (1 - EMB_FLOOR), 0, 1)
ink_guard = min(1, ink(render) / ink(ref))
```

默认 `FORMAT_SCORE = 0.2`、`SIM_SCORE = 0.8`、`SIM_EMB_W = SIM_SSIM_W = 0.5`、`EMB_FLOOR = 0.69`、`INK_GUARD = 1.0`。`emb` 默认使用 `facebook/dinov2-base`（设 `VICO_SIM_BACKEND=clip` 可切换 CLIP）；`ssim` 为纯 `cv2`/`numpy` 实现；`ink` 为未裁剪画面中非近白像素占比，用于把空白 / 近似空白渲染的相似度压到 0。若整条轨迹从未成功渲染，奖励为 0。

**依赖**

RL 训练需要 GPU 环境与以下组件（核心依赖 + `requirements-rl.txt`）：

- 支持多模态模型与 `verl.experimental.agent_loop` 的 **verl**（含 `verl.trainer.main_ppo`）、**vLLM**、PyTorch、Ray（安装方式见 [verl 文档](https://github.com/volcengine/verl)）；
- `pip install -r requirements.txt -r requirements-rl.txt`（matplotlib、numpy、Pillow、opencv-python、transformers、pandas/pyarrow、omegaconf、httpx 等）；
- 相似度模型权重（默认 `facebook/dinov2-base`）需提前缓存到本地（代码以 `local_files_only=True` 加载）。

**1. 准备 RL 数据（VICO-Train → verl parquet）**

`vico/rl/prepare_data.py` 复用 VICO-Train 的参考图与 `samples.csv`，按 `--val-ratio` 划分训练 / 验证集，并把图片缩放复制到 `<out-dir>/images/`：

```bash
python -m vico.rl.prepare_data \
  --dataset-dir data/vico-train \
  --out-dir data/rl \
  --val-ratio 0.2 --seed 0
# 如尚未下载数据集可加 --download；也可用 --limit / --min-complexity / --max-complexity 过滤
```

输出 `data/rl/vico_train.parquet` 与 `data/rl/vico_val.parquet`，每行包含 `data_source="vico"`、`agent_name="vico_agent"`、`prompt`（参考图 + 复现指令）、`reward_model` 与 `extra_info`（`ref_image` / `task` / `index` / `task_id` / `image_uid` / `chart_type` / `complexity` / `layout`）。RL rollout 直接以 VICO-Train 的参考图作为输入。

**2. 启动 GRPO 训练**

```bash
export MODEL_PATH=/path/to/Qwen3.5-4B
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash scripts/run_grpo.sh
# 追加 hydra 参数可覆盖脚本默认值，例如：
# bash scripts/run_grpo.sh trainer.total_training_steps=300 actor_rollout_ref.rollout.n=8
```

`scripts/run_grpo.sh` 默认：`train_batch_size=32`、`rollout.n=8`、`+algorithm.filter_groups.enable=True`（按 `score` 动态采样过滤）、`prompt/response_length=16384`、`max_model_len=32768`、`enable_prefix_caching=False`、`lr=5e-7`、`kl_loss_coef=0.01`、`total_training_steps=150`、`multi_turn.max_assistant_turns=3`，并把 `actor_rollout_ref.rollout.agent.default_agent_loop=vico_agent` 指向 `vico/rl/agent_loop.yaml`（`_target_: vico.rl.agent_loop.ViCoAgentLoop`）。

**运行时环境变量**（`vico/rl/config.py`）

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `VICO_MAX_TURNS` | `4`（脚本设为 `3`） | 最大交互轮数；`rollout.multi_turn.max_assistant_turns` 优先 |
| `VICO_PER_TURN_MAX_TOKENS` / `VICO_EXEC_TIMEOUT` | `2048` / `60` | 单轮生成 token 上限与代码执行超时（秒） |
| `VICO_WORKDIR_ROOT` | `./outputs/rl_workspaces` | 每条轨迹隔离的工作目录根路径 |
| `VICO_FEEDBACK_IMAGE` / `VICO_SHOW_SIM_IN_OBS` | `1` / `1` | 是否回传渲染图与当前相似度至 observation |
| `VICO_FORMAT_SCORE` / `VICO_SIM_SCORE` | `0.2` / `0.8` | 格式分与视觉相似度分权重 |
| `VICO_SIM_EMB_W` / `VICO_SIM_SSIM_W` / `VICO_INK_GUARD` | `0.5` / `0.5` / `1.0` | 嵌入、SSIM 混合权重与 ink guard 开关 |
| `VICO_SIM_BACKEND` / `VICO_SIM_MODEL_PATH` / `VICO_EMB_FLOOR` | `dinov2` / `facebook/dinov2-base` / `0.69` | 相似度模型后端、路径与余弦下限（换 `clip` 需同步调整） |
| `VICO_SIM_DEVICE` | `cpu` | 相似度模型推理设备（默认不占训练卡） |
| `VICO_MAX_IMAGE_PIXELS` / `VICO_MAX_IMAGE_ASPECT` | `1400000` / `24` | 视觉 token 像素预算与最大长宽比裁剪上限 |
| `VICO_EXEC_PENALTY` | `0.0` | 每轮执行失败（非超时）的奖励惩罚，最多计 3 次 |
| `VICO_JUDGE_ENABLE` / `VICO_JUDGE_BASE_URL` / `VICO_JUDGE_MODEL` | `0` / `http://127.0.0.1:8777/v1` / `qwen3-vl-32b` | 可选验证阶段外部 LLM Judge（仅观测，不影响奖励） |

**3. 可选：验证阶段 LLM Judge**

设置 `VICO_JUDGE_ENABLE=1` 并指向一个 OpenAI 兼容的多模态推理服务（如运行 `qwen3-vl-32b` 的 vLLM 实例），会对验证集的渲染图与参考图做严格 JSON 评审（`blank` / `wrong_chart_type` / `major_missing`）；结果按 step 追加到 `VICO_JUDGE_LOG_DIR`（默认 `./outputs/rl_val_judge/step{N}.jsonl`），严重样本会把参考图与渲染图复制到同目录作为证据。**评审结论不参与奖励计算。**

**4. 评测**

先在本地起一个 OpenAI 兼容的推理服务（vLLM 等），然后用 `vico/rl/eval.py` 在验证集上跑真实 `vico_agent` 循环（贪心解码、默认 3 轮）：

```bash
python -m vico.rl.eval \
  --parquet data/rl/vico_val.parquet \
  --rows 0 1 2 \
  --model /path/to/model \
  --base-url http://127.0.0.1:8999/v1
```

评测会把参考图与最终渲染图保存到 `outputs/rl_eval/`，指标（reward / sim / emb / ssim / rounds 等）写入 `outputs/rl_eval_results.json`。

**离线测试**

`pytest tests -q` 覆盖 RL 的纯 Python 部分（prompt 解析、相似度重标定、沙箱执行、数据构建、judge 解析）；完整 `ViCoAgentLoop` 测试需在带 verl / torch / 多模态模型的 RL 环境中运行：

```bash
python vico/rl/tests/test_agent_loop.py
```

---

## 引用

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

---

## 致谢与许可

- 轨迹合成流水线参考了 [Qwen-MultiAgent](https://github.com/Xigmoid/Qwen-MultiAgent) 中的 VisualCoding 轨迹合成流水线；RL 训练基于 [verl](https://github.com/volcengine/verl) 的 AgentLoop 机制，并移植自 [agentic-verl](https://github.com/Xigmoid/agentic-verl) 的 `v2code` 子项目；感谢 [Qwen-Agent](https://github.com/QwenLM/Qwen-Agent)、HuggingFace 与 ModelScope 提供的基础设施与数据托管。
- 本项目以 **Apache-2.0** 许可发布，见 [`LICENSE`](LICENSE)。
