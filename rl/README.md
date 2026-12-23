# RL 训练 · ViCo Stage-2

ViCo 的 Stage-2 多轮 RL 实现：基于 [verl](https://github.com/volcengine/verl) 自定义 `AgentLoop`（注册名 `vico_agent`）的多模态图表复现 GRPO 训练。代码位于 [`vico/rl/`](../vico/rl)，移植自 [agentic-verl](https://github.com/Xigmoid/agentic-verl/tree/main/v2code) 的 `v2code` 子项目并适配到 VICO-Train 与 ViCo 的 `vico_*` 命名。

> 该实现使用 GRPO 的组内归一化优势，奖励为格式分 + 防作弊视觉相似度；论文中进一步讨论的反事实基线 / 分层 Shapley 信用分配未包含在此实现中。

## 基本思路

- **“写代码 → 执行 → 看图 → 修改”闭环**：给定 VICO-Train 的参考图表与复现指令，模型每轮输出完整 `matplotlib` Python 代码块（`response_mask = 1`）。`ViCoAgentLoop` 为每条轨迹分配独立工作目录执行脚本，把 stdout/stderr 报错、当前相似度及可选回渲图以 user turn 回注上下文（`response_mask = 0`），驱动多轮迭代修复；模型输出不含代码块的最终答案时结束。
- **防作弊视觉相似度奖励**：

  ```text
  reward    = FORMAT_SCORE × format_valid + SIM_SCORE × sim (+ EXEC_PENALTY × failed_rounds)
  sim       = (SIM_EMB_W × emb' + SIM_SSIM_W × ssim) × ink_guard
  emb'      = clip((cosine − EMB_FLOOR) / (1 − EMB_FLOOR), 0, 1)
  ink_guard = min(1, ink(render) / ink(ref))
  ```

  默认 `FORMAT_SCORE = 0.2`、`SIM_SCORE = 0.8`、`SIM_EMB_W = SIM_SSIM_W = 0.5`。`emb'` 为去白边后 DINOv2（或 CLIP）特征余弦按 `EMB_FLOOR = 0.69` 重标定至 `[0, 1]`；`ssim` 为纯 `cv2`/`numpy` 实现；`ink_guard = min(1, ink(render) / ink(ref))`（`ink` 为非白像素占比）把空白渲染的相似度直接压零，防止靠白底刷 SSIM。
- **一轮的奖励取最后一轮**：若最后一轮代码执行失败，则回退到最近一次成功渲染的结果；若整条轨迹从未成功渲染，奖励为 0。
- **可选验证阶段 LLM Judge**：支持接入外部 OpenAI 兼容多模态推理服务，在验证集上仅作观测记录（不修改训练奖励），用于尽早发现空白 / 错图类型等 reward hacking 现象。

## 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `vico/rl/agent_loop.py` | `ViCoAgentLoop`（`@register("vico_agent")`）：多轮 rollout、token mask 记账、奖励计算 |
| `vico/rl/code_env.py` | 异步沙箱执行（独立工作目录、`MPLBACKEND=Agg`、超时终止进程组、渲染图收集） |
| `vico/rl/reward.py` | DINOv2/CLIP 嵌入 + SSIM + ink guard 相似度 |
| `vico/rl/prompts.py` | ReAct 系统提示词、`output.png` 约定、代码块提取、观察模板 |
| `vico/rl/config.py` | `VICO_*` 环境变量配置（Ray worker 可继承） |
| `vico/rl/llm_judge.py` | 验证阶段可选 LLM Judge |
| `vico/rl/prepare_data.py` | VICO-Train → verl parquet 训练 / 验证集构建 |
| `vico/rl/eval.py` | 基于 OpenAI 兼容端点的验证集评测 |
| `vico/rl/agent_loop.yaml` | verl `agent_loop_config_path` 注册文件 |
| `vico/rl/tests/test_agent_loop.py` | 使用脚本化假 LLM 的离线 AgentLoop 测试 |
| `scripts/run_grpo.sh` | GRPO 启动脚本（Hydra 配置） |

## 依赖与数据准备

除支持多模态模型的 `verl`（需包含 `verl.experimental.agent_loop` 与 `verl.trainer.main_ppo`）+ `vLLM` / PyTorch / Ray 环境外，在仓库根目录安装：

```bash
pip install -r requirements.txt -r requirements-rl.txt
```

`vico/rl/prepare_data.py` 从 VICO-Train 构建 parquet（参考图会被缩放到 `--max-pixels` 像素预算内并复制到 `<out-dir>/images/`）：

```bash
python -m vico.rl.prepare_data \
  --dataset-dir data/vico-train \
  --out-dir data/rl \
  --val-ratio 0.2 \
  --max-pixels 1400000
```

- 数据集尚未下载时可加 `--download`（`huggingface_hub`），或用 `python -m vico.data.prepare_tasks --download` 先下载。
- `--limit` / `--min-complexity` / `--max-complexity` 可按需筛选；`--seed` 控制划分。
- 输出 `data/rl/vico_train.parquet` 与 `data/rl/vico_val.parquet`。每行包含 `data_source="vico"`、`agent_name="vico_agent"`、`prompt`（参考图绝对路径 + 复现指令）、`reward_model` 与 `extra_info`（`ref_image`、`task`、`index`、`task_id`、`image_uid`、`chart_type`、`complexity`、`layout`）。

## 配置说明

- **AgentLoop 注册**：`vico/rl/agent_loop.yaml` 将 `vico_agent` 映射至 `vico.rl.agent_loop.ViCoAgentLoop`。
- **训练超参**：`scripts/run_grpo.sh` 默认 `train_batch_size=32`、`rollout.n=8`、启用 `+algorithm.filter_groups.enable=True`（按 `score` 动态采样过滤）、`prompt/response_length=16384`、`max_model_len=32768`、`enable_prefix_caching=False`、`lr=5e-7`、`kl_loss_coef=0.01`、`total_training_steps=150`。

运行时环境变量（`vico/rl/config.py`）：

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `VICO_MAX_TURNS` | `4`（脚本设为 `3`） | 最大交互轮数；`multi_turn.max_assistant_turns` 优先 |
| `VICO_PER_TURN_MAX_TOKENS` / `VICO_EXEC_TIMEOUT` | `2048` / `60` | 单轮生成 token 上限与代码执行超时（秒） |
| `VICO_WORKDIR_ROOT` | `./outputs/rl_workspaces` | 每条轨迹隔离的工作目录根路径 |
| `VICO_PYTHON_BIN` | `sys.executable` | 执行生成代码的 Python 解释器 |
| `VICO_MAX_OBS_CHARS` | `3000` | observation 文本截断长度 |
| `VICO_FEEDBACK_IMAGE` / `VICO_SHOW_SIM_IN_OBS` | `1` / `1` | 是否回传渲染图与当前相似度至 observation |
| `VICO_FORMAT_SCORE` / `VICO_SIM_SCORE` | `0.2` / `0.8` | 格式分与视觉相似度分权重 |
| `VICO_SIM_EMB_W` / `VICO_SIM_SSIM_W` / `VICO_INK_GUARD` | `0.5` / `0.5` / `1.0` | 嵌入、SSIM 混合权重与 ink guard 开关 |
| `VICO_SIM_BACKEND` / `VICO_SIM_MODEL_PATH` / `VICO_EMB_FLOOR` | `dinov2` / `facebook/dinov2-base` / `0.69` | 相似度模型后端、路径与余弦下限（换 `clip` 需同步调整） |
| `VICO_SIM_DEVICE` | `cpu` | 相似度模型推理设备（默认不占训练卡） |
| `VICO_MAX_IMAGE_PIXELS` / `VICO_MAX_IMAGE_ASPECT` | `1400000` / `24` | 视觉 token 像素预算与最大长宽比裁剪上限 |
| `VICO_EXEC_PENALTY` | `0.0` | 每轮执行失败（非超时）的奖励惩罚，最多计 3 次 |
| `VICO_JUDGE_ENABLE` / `VICO_JUDGE_BASE_URL` / `VICO_JUDGE_MODEL` | `0` / `http://127.0.0.1:8777/v1` / `qwen3-vl-32b` | 可选验证阶段外部 LLM Judge 配置 |
| `VICO_JUDGE_API_KEY` / `VICO_JUDGE_TIMEOUT` / `VICO_JUDGE_CONCURRENCY` | `EMPTY` / `180` / `32` | Judge 端点鉴权、超时（秒）与并发 |
| `VICO_JUDGE_VAL_ONLY` / `VICO_JUDGE_LOG_DIR` | `1` / `./outputs/rl_val_judge` | 仅在验证阶段调用；Judge 记录目录 |

## 启动训练、评测与测试

```bash
# 启动 GRPO 训练（在仓库根目录）
export MODEL_PATH=/path/to/Qwen3.5-4B
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash scripts/run_grpo.sh

# 可选：开启验证阶段 LLM Judge（需单独启动一个 OpenAI 兼容多模态服务）
VICO_JUDGE_ENABLE=1 VICO_JUDGE_BASE_URL=http://127.0.0.1:8777/v1 bash scripts/run_grpo.sh

# 评测：先启动 OpenAI 兼容推理服务，再传入 --base-url
python -m vico.rl.eval \
  --parquet data/rl/vico_val.parquet \
  --rows 0 1 2 \
  --model /path/to/model \
  --base-url http://127.0.0.1:8999/v1

# 离线单元测试（仓库根目录；不依赖 GPU，覆盖 RL 非 verl 部分）
python -m pytest tests -q

# 完整 AgentLoop 离线测试（需 verl + torch + 多模态模型与相似度模型）
python vico/rl/tests/test_agent_loop.py
```

评测脚本会把参考图与最终渲染图保存到 `outputs/rl_eval/`，逐样本指标写入 `outputs/rl_eval_results.json`。训练产物（工作目录、checkpoint、日志、Judge 记录）默认落在 `outputs/` 下（已被 `.gitignore` 忽略）。
