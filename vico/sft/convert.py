#!/usr/bin/env python
"""Convert ViCo synthesis records into the released SFT trajectory dataset layout.

Writes two line-aligned JSONL files (same schema as the released
``Pay4Begger/vico-trajectory`` dataset):

- ``metadata.jsonl``: ``image / status / annotator / approved / rounds_used``
- ``train.jsonl``: ``image / annotator / status / approved / rounds_used / messages``

Messages use the OpenAI Messages format:

- ``system``: string (coder system prompt)
- first ``user``: list of content parts — ``image_url`` (relative path
  ``images/<id>.png``) followed by the task ``text``
- subsequent ``user``: string (verifier feedback / execution errors)
- ``assistant``: string (reflection + fenced Python code), optionally with
  ``reasoning_content``
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FINISHED_STATUS = 'finished'
DEFAULT_INPUT_DIR = ROOT / 'outputs' / 'synthesis'
DEFAULT_OUTPUT_DIR = ROOT / 'outputs' / 'sft_dataset'

_ABS_PATH_RE = re.compile(r'/(?:Users|home|root|private|var|tmp)/[^\s"\'\]\)>,]+')
_LOCAL_FILE_RE = re.compile(r'file:///(?:Users|home|root|private|var|tmp)/[^\s"\'\]\)>,]+')
_API_KEY_RE = re.compile(r'(?:ms-[0-9a-fA-F-]{20,}|sk-[A-Za-z0-9_-]{20,})')


def _basename(path: str) -> str:
    value = path[len('file://'):] if path.startswith('file://') else path
    try:
        return Path(value).name or value
    except Exception:
        return value


def _item_field(item: Any, key: str) -> Any:
    if isinstance(item, dict):
        return item.get(key)
    return getattr(item, key, None)


def _content_text(content: Any) -> str:
    """Extract text from a message content (string or multimodal content list)."""
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    parts = []
    for item in content:
        text = _item_field(item, 'text')
        if text:
            parts.append(str(text))
    return '\n'.join(parts)


def _sanitize_text(text: str) -> str:
    if not isinstance(text, str):
        return text
    text = _LOCAL_FILE_RE.sub('<LOCAL_FILE>', text)
    text = _ABS_PATH_RE.sub('<ABS_PATH>', text)
    return _API_KEY_RE.sub('<API_KEY>', text)


def _image_ref(record: Dict[str, Any]) -> str:
    ref = str(record.get('image') or '').strip()
    if ref:
        return ref.replace('\\', '/')
    image_path = str(record.get('image_path') or '').strip()
    return f'images/{_basename(image_path)}' if image_path else ''


def _normalize_messages(record: Dict[str, Any], reasoning: str = 'keep',
                        drop_trailing_feedback: bool = False) -> List[Dict[str, Any]]:
    raw_messages = record.get('messages') or []
    image_ref = _image_ref(record)
    messages: List[Dict[str, Any]] = []
    first_user_handled = False

    for msg in raw_messages:
        role = _item_field(msg, 'role')
        content = _item_field(msg, 'content')
        reasoning_content = _item_field(msg, 'reasoning_content')

        if role == 'system':
            messages.append({'role': 'system', 'content': _sanitize_text(_content_text(content))})
            continue

        if role == 'user':
            if not first_user_handled:
                first_user_handled = True
                text = _sanitize_text(_content_text(content)) or _sanitize_text(str(record.get('query') or ''))
                if image_ref and isinstance(content, list):
                    messages.append({
                        'role': 'user',
                        'content': [
                            {'type': 'image_url', 'image_url': {'url': image_ref}},
                            {'type': 'text', 'text': text},
                        ],
                    })
                else:
                    messages.append({'role': 'user', 'content': text})
            else:
                messages.append({'role': 'user', 'content': _sanitize_text(_content_text(content))})
            continue

        if role == 'assistant':
            text = _content_text(content)
            reasoning_text = _content_text(reasoning_content) if reasoning_content else ''
            if reasoning == 'inline' and reasoning_text:
                text = f'[THINK]\n{reasoning_text}\n\n{text}'.strip()
            item: Dict[str, Any] = {'role': 'assistant', 'content': _sanitize_text(text)}
            if reasoning == 'keep' and reasoning_text:
                item['reasoning_content'] = _sanitize_text(reasoning_text)
            messages.append(item)
            continue

    if drop_trailing_feedback:
        while messages and messages[-1]['role'] != 'assistant':
            messages.pop()
    return messages


def _validate_messages(messages: List[Dict[str, Any]]) -> List[str]:
    errors: List[str] = []
    if not messages:
        return ['no messages']
    roles = [msg.get('role') for msg in messages]
    if roles[0] != 'system':
        errors.append('first message is not system')
    if 'user' not in roles:
        errors.append('no user message')
    if 'assistant' not in roles:
        errors.append('no assistant message')
    if roles[-1] not in ('assistant', 'user'):
        errors.append(f'invalid last role: {roles[-1]}')
    for i, msg in enumerate(messages):
        role = msg.get('role')
        content = msg.get('content')
        if role not in ('system', 'user', 'assistant'):
            errors.append(f'invalid role at index {i}: {role}')
            continue
        if i == 0 and role == 'user':
            # first user may be a multimodal content list
            pass
        if isinstance(content, list):
            if not any(part.get('type') == 'image_url' for part in content if isinstance(part, dict)):
                errors.append(f'content list without image_url at index {i}')
            if not any(part.get('type') == 'text' and str(part.get('text', '')).strip()
                       for part in content if isinstance(part, dict)):
                errors.append(f'content list without text at index {i}')
        elif not isinstance(content, str) or not content.strip():
            errors.append(f'empty content at index {i}')
    return errors


def _to_train_row(record: Dict[str, Any], messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        'image': _image_ref(record),
        'annotator': str(record.get('annotator') or ''),
        'status': record.get('status'),
        'approved': record.get('approved'),
        'rounds_used': record.get('rounds_used'),
        'messages': messages,
    }


def _to_metadata_row(train_row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        'image': train_row['image'],
        'status': train_row['status'],
        'annotator': train_row['annotator'],
        'approved': train_row['approved'],
        'rounds_used': train_row['rounds_used'],
    }


def convert_records(records: Iterable[Dict[str, Any]],
                    reasoning: str = 'keep',
                    include_failed: bool = False,
                    only_approved: bool = False,
                    drop_trailing_feedback: bool = False,
                    allow_invalid: bool = False) -> Dict[str, Any]:
    """Convert synthesis records into aligned (metadata, train) sample pairs."""
    counts = Counter()
    samples: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    invalid: List[Dict[str, Any]] = []
    for record in records:
        counts['records'] += 1
        rid = record.get('id')
        source = str(record.get('source') or '')
        status = record.get('status')
        if status != FINISHED_STATUS and not include_failed:
            skipped.append({'id': rid, 'source': source, 'reason': f'status={status}'})
            continue
        if only_approved and record.get('approved') is not True:
            skipped.append({'id': rid, 'source': source, 'reason': f"approved={record.get('approved')}"})
            continue
        messages = _normalize_messages(record, reasoning, drop_trailing_feedback)
        if not messages:
            skipped.append({'id': rid, 'source': source, 'reason': 'no messages'})
            continue
        errors = _validate_messages(messages)
        if errors and not allow_invalid:
            invalid.append({'id': rid, 'source': source, 'errors': errors})
            continue
        train_row = _to_train_row(record, messages)
        sample: Dict[str, Any] = {
            'metadata': _to_metadata_row(train_row),
            'train': train_row,
            'image_path': str(record.get('image_path') or ''),
        }
        if errors:
            sample['validation_errors'] = errors
        samples.append(sample)
    return {
        'counts': {
            'records': counts['records'],
            'samples': len(samples),
            'skipped': len(skipped),
            'invalid': len(invalid),
        },
        'samples': samples,
        'skipped': skipped,
        'invalid': invalid,
    }


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8') as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + '\n')


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []
    with path.open(encoding='utf-8') as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _link_images(samples: List[Dict[str, Any]], output_dir: Path) -> int:
    images_dir = output_dir / 'images'
    images_dir.mkdir(parents=True, exist_ok=True)
    linked = 0
    for sample in samples:
        source = sample.get('image_path')
        ref = sample['metadata'].get('image') or ''
        if not source or not Path(source).is_file() or not ref:
            continue
        target = output_dir / ref
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            continue
        try:
            os.symlink(Path(source).resolve(), target)
            linked += 1
        except OSError:
            pass
    return linked


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description='Convert ViCo synthesis records into metadata.jsonl + train.jsonl (OpenAI Messages).')
    parser.add_argument('--input-dir', default=str(DEFAULT_INPUT_DIR))
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument('--reasoning', choices=['keep', 'strip', 'inline'], default='keep')
    parser.add_argument('--include-failed', action='store_true',
                        help='Include failed/timeout records as well (default: only status=finished).')
    parser.add_argument('--only-approved', action='store_true',
                        help='Keep only records whose verifier approved the final render.')
    parser.add_argument('--drop-trailing-feedback', action='store_true',
                        help='Drop trailing verifier feedback after the last assistant message.')
    parser.add_argument('--allow-invalid', action='store_true',
                        help='Export samples that fail structure validation.')
    parser.add_argument('--max-samples', type=int, default=0,
                        help='Only export the first N samples (0 = all).')
    parser.add_argument('--link-images', action='store_true',
                        help='Symlink reference images into <output-dir>/images/.')
    args = parser.parse_args(argv)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.exists():
        raise SystemExit(f'Input directory not found: {input_dir}')

    records: List[Dict[str, Any]] = []
    for path in sorted(input_dir.glob('*.jsonl')):
        for record in _read_jsonl(path):
            record.setdefault('source', path.stem)
            records.append(record)

    result = convert_records(records,
                             reasoning=args.reasoning,
                             include_failed=args.include_failed,
                             only_approved=args.only_approved,
                             drop_trailing_feedback=args.drop_trailing_feedback,
                             allow_invalid=args.allow_invalid)
    samples = result['samples']
    samples.sort(key=lambda item: (item['metadata'].get('image', ''), item['train'].get('image', '')))
    if args.max_samples:
        samples = samples[:args.max_samples]

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / 'metadata.jsonl', (sample['metadata'] for sample in samples))
    _write_jsonl(output_dir / 'train.jsonl', (sample['train'] for sample in samples))
    linked = _link_images(samples, output_dir) if args.link_images else 0
    summary = {
        'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'input_dir': str(input_dir),
        'output_dir': str(output_dir),
        'reasoning_policy': args.reasoning,
        'counts': {
            'records': result['counts']['records'],
            'samples': len(samples),
            'skipped': result['counts']['skipped'],
            'invalid': result['counts']['invalid'],
            'linked_images': linked,
        },
        'skipped': result['skipped'],
        'invalid': result['invalid'],
    }
    (output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                                             encoding='utf-8')
    print(f"Samples: {len(samples)}, records: {result['counts']['records']}, "
          f"skipped: {result['counts']['skipped']}, invalid: {result['counts']['invalid']}")
    print(f'Output: {output_dir}')
    print(f'  metadata.jsonl: {len(samples)} lines')
    print(f'  train.jsonl:    {len(samples)} lines')


if __name__ == '__main__':
    main()
