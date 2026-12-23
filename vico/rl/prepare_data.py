#!/usr/bin/env python
"""Build verl-ready train/val parquet files from VICO-Train for Stage-2 RL.

Each row is one chart-replication task for the ``vico_agent`` AgentLoop:

    prompt      : [user] [{'image': 'file://<ref>.png'}, {'text': instruction}]
    extra_info  : {'ref_image', 'task', 'index', 'task_id', 'image_uid',
                   'chart_type', 'complexity', 'layout'}
    data_source : 'vico'
    agent_name  : 'vico_agent'
    reward_model: {'style': 'rule'}   (reward is computed inside the loop)

Reference images are copied (and downscaled to ``max_pixels``) into
``<out-dir>/images/`` so the verl rollout workers only ever touch local files.

Examples::

    python -m vico.rl.prepare_data --dataset-dir data/vico-train --out-dir data/rl
    python -m vico.rl.prepare_data --download --limit 200 --val-ratio 0.2
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vico.data.vico_train import (  # noqa: E402
    DEFAULT_DATASET_DIR,
    HF_REPO_ID,
    build_tasks,
    download_vico_train,
    load_samples,
)
from vico.rl.prompts import RL_TASK_PROMPT  # noqa: E402

DEFAULT_OUT_DIR = ROOT / "data" / "rl"
DEFAULT_MAX_PIXELS = 1400000
COLUMNS = ["data_source", "prompt", "ability", "reward_model", "extra_info", "agent_name"]


def _materialize(src: Path, dst: Path, max_pixels: int) -> bool:
    """Copy ``src`` to ``dst`` as RGB PNG, aspect-preserving downscale to <= max_pixels."""
    try:
        from PIL import Image

        with Image.open(src) as im:
            rgb = im.convert("RGB")
        w, h = rgb.size
        if w * h > max_pixels:
            scale = (max_pixels / (w * h)) ** 0.5
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
        dst.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dst)
        return True
    except Exception as ex:  # noqa: BLE001 - unreadable image -> skip sample
        print(f"[vico-rl] skip unreadable image {src}: {ex}", file=sys.stderr)
        return False


def split_tasks(tasks: List[Dict[str, Any]], val_ratio: float = 0.2,
                seed: int = 0) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic train/val split (val_ratio=0 keeps everything in train)."""
    if not tasks:
        return [], []
    order = list(tasks)
    random.Random(seed).shuffle(order)
    if val_ratio <= 0 or len(order) < 2:
        return order, []
    n_val = max(1, int(round(len(order) * val_ratio)))
    n_val = min(n_val, len(order) - 1)
    return order[n_val:], order[:n_val]


def _make_row(ref_png: Path, instruction: str, index: int, task: Dict[str, Any],
              sample: Dict[str, Any]) -> Dict[str, Any]:
    uid = str(task.get("id") or sample.get("image_uid") or f"task_{index:04d}")
    return {
        "data_source": "vico",
        "prompt": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{ref_png}"},
                    {"type": "text", "text": instruction},
                ],
            }
        ],
        "ability": "chart_replication",
        "reward_model": {"style": "rule", "ground_truth": {"ref_image": str(ref_png)}},
        "extra_info": {
            "ref_image": str(ref_png),
            "task": instruction,
            "index": index,
            "task_id": uid,
            "image_uid": uid,
            "chart_type": sample.get("vlm_type", ""),
            "complexity": sample.get("complexity"),
            "layout": sample.get("layout", ""),
        },
        "agent_name": "vico_agent",
    }


def _build_split_rows(tasks: List[Dict[str, Any]], samples_by_uid: Dict[str, Dict[str, Any]],
                      out_dir: Path, split: str, max_pixels: int, instruction: str,
                      workers: int = 1) -> List[Dict[str, Any]]:
    img_dir = out_dir / "images"

    def job(item: Tuple[int, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        _idx, task = item
        uid = str(task["id"])
        # destination index is assigned after filtering; build with a stable
        # name derived from the task id to stay independent of skip order
        ref_png = img_dir / f"{split}_{uid}.png"
        if not _materialize(Path(task["image"]), ref_png, max_pixels):
            return None
        return _make_row(ref_png, instruction, _idx, task, samples_by_uid.get(uid, {}))

    items = list(enumerate(tasks))
    if workers > 1 and len(items) > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(job, items))
    else:
        results = [job(item) for item in items]

    rows: List[Dict[str, Any]] = []
    for row in results:
        if row is None:
            continue
        row["extra_info"]["index"] = len(rows)
        rows.append(row)
    return rows


def prepare_rl_data(dataset_dir: Optional[Path] = None, out_dir: Optional[Path] = None,
                    val_ratio: float = 0.2, seed: int = 0, limit: int = 0,
                    min_complexity: Optional[float] = None,
                    max_complexity: Optional[float] = None,
                    max_pixels: int = DEFAULT_MAX_PIXELS,
                    task_prompt: str = RL_TASK_PROMPT,
                    workers: Optional[int] = None) -> Dict[str, Any]:
    """Build ``vico_train.parquet`` / ``vico_val.parquet`` and return a summary."""
    import pandas as pd

    dataset_dir = Path(dataset_dir) if dataset_dir else DEFAULT_DATASET_DIR
    out_dir = Path(out_dir) if out_dir else DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = workers if workers is not None else min(8, os.cpu_count() or 1)

    samples = load_samples(dataset_dir)
    samples_by_uid = {s["image_uid"]: s for s in samples}
    tasks = build_tasks(samples, task_prompt=task_prompt, limit=limit,
                        min_complexity=min_complexity, max_complexity=max_complexity)
    train_tasks, val_tasks = split_tasks(tasks, val_ratio=val_ratio, seed=seed)

    train_rows = _build_split_rows(train_tasks, samples_by_uid, out_dir, "train",
                                   max_pixels, task_prompt, workers)
    val_rows = _build_split_rows(val_tasks, samples_by_uid, out_dir, "val",
                                 max_pixels, task_prompt, workers)

    train_path = out_dir / "vico_train.parquet"
    val_path = out_dir / "vico_val.parquet"
    pd.DataFrame(train_rows, columns=COLUMNS).to_parquet(train_path, index=False)
    pd.DataFrame(val_rows, columns=COLUMNS).to_parquet(val_path, index=False)

    summary = {
        "samples": len(samples),
        "tasks": len(tasks),
        "train": len(train_rows),
        "val": len(val_rows),
        "skipped_images": len(tasks) - len(train_rows) - len(val_rows),
        "train_parquet": str(train_path),
        "val_parquet": str(val_path),
        "image_dir": str(out_dir / "images"),
    }
    return summary


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build VICO-Train RL parquet files for verl.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR),
                        help="Local directory of Jax-dan/ViCo-Images (samples.csv + images/).")
    parser.add_argument("--download", action="store_true",
                        help="Download VICO-Train from HuggingFace first (requires huggingface_hub).")
    parser.add_argument("--repo-id", default=HF_REPO_ID, help="HuggingFace dataset repo id.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                        help="Output directory for parquet files and materialized images.")
    parser.add_argument("--val-ratio", type=float, default=0.2,
                        help="Fraction of tasks used for validation (default 0.2).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the split.")
    parser.add_argument("--limit", type=int, default=0, help="Only keep the first N tasks (0 = all).")
    parser.add_argument("--min-complexity", type=float, default=None,
                        help="Only keep samples with complexity >= this value.")
    parser.add_argument("--max-complexity", type=float, default=None,
                        help="Only keep samples with complexity <= this value.")
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS,
                        help="Downscale stored reference images to w*h <= this value.")
    parser.add_argument("--task-prompt", default=RL_TASK_PROMPT,
                        help="Instruction text paired with each reference image.")
    parser.add_argument("--workers", type=int, default=None,
                        help="Parallel image materialization workers (default: min(8, cpus)).")
    args = parser.parse_args(argv)

    dataset_dir = Path(args.dataset_dir)
    if args.download:
        print(f"Downloading {args.repo_id} -> {dataset_dir} ...", flush=True)
        download_vico_train(dataset_dir, repo_id=args.repo_id)

    summary = prepare_rl_data(
        dataset_dir=dataset_dir,
        out_dir=Path(args.out_dir),
        val_ratio=args.val_ratio,
        seed=args.seed,
        limit=args.limit,
        min_complexity=args.min_complexity,
        max_complexity=args.max_complexity,
        max_pixels=args.max_pixels,
        task_prompt=args.task_prompt,
        workers=args.workers,
    )
    print(f"[vico-rl] samples={summary['samples']} tasks={summary['tasks']} "
          f"train={summary['train']} val={summary['val']} skipped={summary['skipped_images']}")
    print(f"[vico-rl] train -> {summary['train_parquet']}")
    print(f"[vico-rl] val   -> {summary['val_parquet']}")


if __name__ == "__main__":
    main()
