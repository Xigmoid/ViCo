"""Runtime configuration for the ViCo RL AgentLoop (env-var driven).

Environment variables are read once at import time so Ray workers inherit them.
Every name uses the ``VICO_`` prefix; see the RL section of the README for the
full table.
"""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
# episode / rollout
# ---------------------------------------------------------------------------
# max episodes turns (each turn = one LLM generation + one code execution)
MAX_TURNS = int(os.environ.get("VICO_MAX_TURNS", "4"))

# per-turn generation budget: a full matplotlib program + brief reasoning
PER_TURN_MAX_TOKENS = int(os.environ.get("VICO_PER_TURN_MAX_TOKENS", "2048"))

# execution timeout per round (seconds)
EXEC_TIMEOUT = int(os.environ.get("VICO_EXEC_TIMEOUT", "60"))

# root directory for per-episode workspaces (code files + rendered images)
WORKDIR_ROOT = os.environ.get("VICO_WORKDIR_ROOT", "./outputs/rl_workspaces")

# python interpreter used to execute generated code (defaults to the training
# env's python, i.e. matplotlib/numpy are available)
PYTHON_BIN = os.environ.get("VICO_PYTHON_BIN", sys.executable)

# observation text is truncated to this many chars
MAX_OBS_CHARS = int(os.environ.get("VICO_MAX_OBS_CHARS", "3000"))

# feed the rendered image back into the conversation as a user-turn image so
# the policy can visually self-review ("react" with vision feedback).
#   "0" -> text-only observations (cheapest, mm alignment only covers the
#          reference image)
#   "1" -> attach the latest render to every execution observation
FEEDBACK_IMAGE = os.environ.get("VICO_FEEDBACK_IMAGE", "1") == "1"

# include the running visual similarity in the observation text
SHOW_SIM_IN_OBS = os.environ.get("VICO_SHOW_SIM_IN_OBS", "1") == "1"

# ---------------------------------------------------------------------------
# reward:  reward = FORMAT_SCORE * format + SIM_SCORE * sim + EXEC_PENALTY * failures
# where sim = SIM_EMB_W * emb' + SIM_SSIM_W * ssim  (see reward.py)
# ---------------------------------------------------------------------------
# fraction of LLM turns that produced a parseable ```python``` block (clean
# final-answer turns are excluded from the denominator)
FORMAT_SCORE = float(os.environ.get("VICO_FORMAT_SCORE", "0.2"))

# total weight of the visual similarity term (reproduction quality)
SIM_SCORE = float(os.environ.get("VICO_SIM_SCORE", "0.8"))

# similarity mixture: 0.5/0.5 after v2.  An earlier 0.3 emb / 0.7 ssim mix was
# hacked: the policy converged to near-blank renders that farm high SSIM off
# the white background while ignoring the reference content entirely.
# The embedding weight is kept at 0.5 so semantics cannot be bypassed by
# background tricks.
SIM_EMB_W = float(os.environ.get("VICO_SIM_EMB_W", "0.5"))
SIM_SSIM_W = float(os.environ.get("VICO_SIM_SSIM_W", "0.5"))

# ink guard against the blank-render SSIM hack: sim is scaled by
# min(1, ink(render)/ink(ref)) where ink = fraction of non-near-white
# pixels after autocrop.  A near-blank render has ink ~= 0 -> sim ~= 0
# regardless of SSIM; a faithful render (ink >= ref ink) is untouched.
INK_GUARD = float(os.environ.get("VICO_INK_GUARD", "1.0"))  # 0 disables

# ---------------------------------------------------------------------------
# val-time LLM judge (observability ONLY -- its verdict never touches the
# reward).  A Qwen VL model served via vLLM reviews each val render against
# its reference; blank / wrong-content renders are flagged and logged with
# image evidence under JUDGE_LOG_DIR.
# ---------------------------------------------------------------------------
JUDGE_ENABLE = os.environ.get("VICO_JUDGE_ENABLE", "0") == "1"
JUDGE_BASE_URL = os.environ.get("VICO_JUDGE_BASE_URL", "http://127.0.0.1:8777/v1")
JUDGE_MODEL = os.environ.get("VICO_JUDGE_MODEL", "qwen3-vl-32b")
JUDGE_API_KEY = os.environ.get("VICO_JUDGE_API_KEY", "EMPTY")
JUDGE_TIMEOUT = float(os.environ.get("VICO_JUDGE_TIMEOUT", "180"))
JUDGE_CONCURRENCY = int(os.environ.get("VICO_JUDGE_CONCURRENCY", "32"))
JUDGE_VAL_ONLY = os.environ.get("VICO_JUDGE_VAL_ONLY", "1") == "1"
JUDGE_LOG_DIR = os.environ.get("VICO_JUDGE_LOG_DIR", "./outputs/rl_val_judge")

# embedding backend: "dinov2" (default, structure-sensitive) or "clip"
SIM_BACKEND = os.environ.get("VICO_SIM_BACKEND", "dinov2")
SIM_MODEL_PATH = os.environ.get(
    "VICO_SIM_MODEL_PATH",
    "facebook/dinov2-base" if SIM_BACKEND == "dinov2" else "openai/clip-vit-base-patch32",
)

# raw cosine sims for unrelated images sit around the floor (calibrate on the
# actual pool); that level maps to 0
EMB_FLOOR = float(os.environ.get("VICO_EMB_FLOOR", "0.69"))

# device for the embedding backend ("cpu" keeps it off the training GPUs)
SIM_DEVICE = os.environ.get("VICO_SIM_DEVICE", "cpu")

# per failed (non-timeout) execution round, capped at 3 applications
EXEC_PENALTY = float(os.environ.get("VICO_EXEC_PENALTY", "0.0"))
