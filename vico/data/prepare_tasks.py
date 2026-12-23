#!/usr/bin/env python
"""Download VICO-Train (optional) and build trajectory-synthesis task files.

Examples::

    python -m vico.data.prepare_tasks --download --limit 100
    python -m vico.data.prepare_tasks --dataset-dir data/vico-train \\
        --output data/tasks/vico_train.json --min-complexity 7
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vico.coding.prompts import VICO_TASK_PROMPT  # noqa: E402
from vico.data.vico_train import (  # noqa: E402
    DEFAULT_DATASET_DIR,
    DEFAULT_TASKS_PATH,
    HF_REPO_ID,
    build_tasks,
    dataset_stats,
    download_vico_train,
    load_samples,
    write_tasks,
)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Prepare trajectory-synthesis tasks from VICO-Train.')
    parser.add_argument('--dataset-dir', default=str(DEFAULT_DATASET_DIR),
                        help='Local directory of the HuggingFace dataset (images/, codes/, samples.csv).')
    parser.add_argument('--output', default=str(DEFAULT_TASKS_PATH),
                        help='Output task JSON file consumed by vico.sft.synthesize.')
    parser.add_argument('--download', action='store_true',
                        help='Download the dataset from HuggingFace first (requires huggingface_hub).')
    parser.add_argument('--repo-id', default=HF_REPO_ID, help='HuggingFace dataset repo id.')
    parser.add_argument('--limit', type=int, default=0, help='Only keep the first N tasks (0 = all).')
    parser.add_argument('--min-complexity', type=float, default=None,
                        help='Only keep samples with complexity >= this value.')
    parser.add_argument('--max-complexity', type=float, default=None,
                        help='Only keep samples with complexity <= this value.')
    parser.add_argument('--task-prompt', default=VICO_TASK_PROMPT,
                        help='Instruction text sent with each reference image.')
    parser.add_argument('--relative-image-paths', action='store_true',
                        help='Store image paths relative to the output task file directory.')
    parser.add_argument('--stats', action='store_true', help='Print dataset statistics as JSON.')
    args = parser.parse_args(argv)

    dataset_dir = Path(args.dataset_dir)
    if args.download:
        print(f'Downloading {args.repo_id} -> {dataset_dir} ...', flush=True)
        download_vico_train(dataset_dir, repo_id=args.repo_id)

    samples = load_samples(dataset_dir)
    stats = dataset_stats(samples)
    tasks = build_tasks(samples,
                        task_prompt=args.task_prompt,
                        limit=args.limit,
                        min_complexity=args.min_complexity,
                        max_complexity=args.max_complexity)
    output = write_tasks(tasks, args.output, relative_image_paths=args.relative_image_paths)

    print(f'Dataset: {len(samples)} samples, {stats["missing_images"]} missing images')
    print(f'Tasks written: {len(tasks)} -> {output}')
    if args.stats:
        print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
