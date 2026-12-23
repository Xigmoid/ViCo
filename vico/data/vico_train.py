"""Loader and task builder for the ViCo-Images dataset (HuggingFace ``Jax-dan/ViCo-Images``).

Dataset layout::

    vico-train/
    ├── images/<image_uid>.png     # verified rendered figures (matplotlib outputs)
    ├── codes/<image_uid>.py       # self-contained matplotlib programs
    ├── samples.csv                # per-sample metadata & GLM-5.3 scores
    └── layout_groups.json         # image_uid -> layout mapping

Each sample pairs a reference chart with a matplotlib program that reproduces it.
For ViCo Stage-1 trajectory synthesis, only the reference image is needed as input
(the model has to write its own code); ``codes/`` can be used for evaluation or as
an optional warm-start signal.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from vico.config import ROOT
from vico.coding.prompts import VICO_TASK_PROMPT

HF_REPO_ID = 'Jax-dan/ViCo-Images'
DEFAULT_DATASET_DIR = ROOT / 'data' / 'vico-train'
DEFAULT_TASKS_PATH = ROOT / 'data' / 'tasks' / 'vico_train.json'

_FLOAT_FIELDS = ('complexity', 'aesthetics', 'visual')
_INT_FIELDS = ('code_lines',)


def download_vico_train(local_dir: Optional[Union[str, Path]] = None,
                        repo_id: str = HF_REPO_ID) -> Path:
    """Download the VICO-Train dataset from HuggingFace into ``local_dir``."""
    from huggingface_hub import snapshot_download

    target = Path(local_dir) if local_dir else DEFAULT_DATASET_DIR
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, repo_type='dataset', local_dir=str(target))
    return target


def load_samples(dataset_dir: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    """Parse ``samples.csv`` and attach local image/code paths."""
    dataset_dir = Path(dataset_dir) if dataset_dir else DEFAULT_DATASET_DIR
    csv_path = dataset_dir / 'samples.csv'
    if not csv_path.is_file():
        raise FileNotFoundError(f'samples.csv not found in {dataset_dir}. Download the dataset first.')

    samples: List[Dict[str, Any]] = []
    with csv_path.open(encoding='utf-8-sig', newline='') as fin:
        for row in csv.DictReader(fin):
            uid = (row.get('image_uid') or '').strip()
            if not uid:
                continue
            record: Dict[str, Any] = {'image_uid': uid}
            for key, value in row.items():
                if key in ('image_uid',) or key is None:
                    continue
                record[key.strip()] = (value or '').strip() if isinstance(value, str) else value
            for field in _FLOAT_FIELDS:
                value = record.get(field)
                try:
                    record[field] = float(value) if value not in (None, '') else None
                except (TypeError, ValueError):
                    record[field] = None
            for field in _INT_FIELDS:
                value = record.get(field)
                try:
                    record[field] = int(float(value)) if value not in (None, '') else None
                except (TypeError, ValueError):
                    record[field] = None
            image_path = dataset_dir / 'images' / f'{uid}.png'
            code_path = dataset_dir / 'codes' / f'{uid}.py'
            record['image_path'] = str(image_path)
            record['code_path'] = str(code_path)
            record['has_image'] = image_path.is_file()
            record['has_code'] = code_path.is_file()
            samples.append(record)
    return samples


def dataset_stats(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute summary statistics comparable to the dataset card."""
    ids = {sample['image_uid'] for sample in samples}
    chart_types = Counter(sample.get('vlm_type', '') for sample in samples)
    layouts = Counter(sample.get('layout', '') for sample in samples)

    def _mean(field: str) -> Optional[float]:
        values = [sample[field] for sample in samples if isinstance(sample.get(field), (int, float))]
        return round(sum(values) / len(values), 2) if values else None

    return {
        'samples': len(samples),
        'unique_ids': len(ids),
        'missing_images': sum(1 for sample in samples if not sample.get('has_image')),
        'chart_types': dict(chart_types.most_common()),
        'layouts': dict(layouts.most_common()),
        'means': {
            'complexity': _mean('complexity'),
            'aesthetics': _mean('aesthetics'),
            'visual': _mean('visual'),
            'code_lines': _mean('code_lines'),
        },
    }


def build_tasks(samples: Iterable[Dict[str, Any]],
                task_prompt: str = VICO_TASK_PROMPT,
                limit: int = 0,
                min_complexity: Optional[float] = None,
                max_complexity: Optional[float] = None,
                skip_missing: bool = True) -> List[Dict[str, Any]]:
    """Convert dataset samples into trajectory-synthesis task objects.

    Each task is ``{"id", "query", "image", "image_ref"}``: ``image`` is the local
    path used while running the agent, ``image_ref`` is the relative reference
    written into the synthesized trajectory record (``images/<uid>.png``).
    """
    tasks: List[Dict[str, Any]] = []
    for sample in samples:
        complexity = sample.get('complexity')
        if min_complexity is not None and (complexity is None or complexity < min_complexity):
            continue
        if max_complexity is not None and (complexity is None or complexity > max_complexity):
            continue
        if skip_missing and not sample.get('has_image'):
            continue
        image_path = Path(sample['image_path'])
        if skip_missing and not image_path.is_file():
            continue
        uid = sample['image_uid']
        tasks.append({
            'id': uid,
            'query': task_prompt,
            'image': str(image_path.resolve()),
            'image_ref': f'images/{image_path.name}',
        })
        if limit and len(tasks) >= limit:
            break
    return tasks


def write_tasks(tasks: List[Dict[str, Any]], output_path: Union[str, Path],
                relative_image_paths: bool = False) -> Path:
    """Write task objects to ``output_path`` as a JSON array."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base = output_path.parent.resolve()
    written = []
    for task in tasks:
        item = dict(task)
        if relative_image_paths:
            item['image'] = os.path.relpath(Path(item['image']).resolve(), start=base)
        written.append(item)
    output_path.write_text(json.dumps(written, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return output_path


__all__ = [
    'DEFAULT_DATASET_DIR',
    'DEFAULT_TASKS_PATH',
    'HF_REPO_ID',
    'build_tasks',
    'dataset_stats',
    'download_vico_train',
    'load_samples',
    'write_tasks',
]
