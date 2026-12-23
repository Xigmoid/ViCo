#!/usr/bin/env python
"""Prepare ViCo Warmup SFT data in ms-swift multimodal JSONL format.

Reads a trajectory directory containing ``train.jsonl`` and ``images/`` (such as
the downloaded ``Pay4Begger/vico-trajectory`` dataset or the output of
``python -m vico.sft.convert``), filters valid approved trajectories, verifies
that referenced images exist on disk, strips trailing verifier feedback so each
sample ends with an ``assistant`` turn, and writes ``ms-swift`` multimodal JSONL:

    {"messages": [{"role": "system", "content": "..."},
                  {"role": "user", "content": "<image>\\n..."},
                  {"role": "assistant", "content": "..."}],
     "images": ["/abs/path/to/images/xxx.png"]}
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _extract_user_content(content: Any) -> Tuple[str, List[str]]:
    """Return (plain_text, relative_image_refs) from a user message content."""
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return str(content or ''), []
    texts: List[str] = []
    images: List[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = part.get('type')
        if ptype == 'image_url':
            img_obj = part.get('image_url')
            url = img_obj.get('url') if isinstance(img_obj, dict) else img_obj
            if url:
                images.append(str(url))
        elif ptype == 'text':
            text = part.get('text')
            if text:
                texts.append(str(text))
    return '\n'.join(texts), images


def _format_assistant_content(msg: Dict[str, Any], reasoning: str) -> str:
    content = str(msg.get('content') or '').strip()
    reasoning_text = str(msg.get('reasoning_content') or '').strip()
    if reasoning == 'think' and reasoning_text and '<think>' not in content:
        return f'<think>\n{reasoning_text}\n</think>\n\n{content}'.strip()
    return content


def convert_sample_to_swift(
    record: Dict[str, Any],
    dataset_dir: Path,
    *,
    only_approved: bool = True,
    reasoning: str = 'think',
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Convert one trajectory record to ms-swift format, or return (None, reason)."""
    if record.get('status') != 'finished':
        return None, f"status={record.get('status')}"
    if only_approved and record.get('approved') is not True:
        return None, f"approved={record.get('approved')}"

    raw_messages = record.get('messages') or []
    if not raw_messages:
        return None, 'empty_messages'

    swift_messages: List[Dict[str, str]] = []
    image_paths: List[str] = []

    for msg in raw_messages:
        role = msg.get('role')
        if role == 'system':
            text = str(msg.get('content') or '').strip()
            if text:
                swift_messages.append({'role': 'system', 'content': text})
        elif role == 'user':
            text, refs = _extract_user_content(msg.get('content'))
            if refs:
                resolved: List[str] = []
                for ref in refs:
                    img_path = (dataset_dir / ref).resolve()
                    if not img_path.is_file():
                        return None, 'missing_image'
                    resolved.append(str(img_path))
                image_paths.extend(resolved)
                prefix = ''.join('<image>' for _ in resolved)
                text = f'{prefix}\n{text}'.strip() if text else prefix
            if not text.strip():
                return None, 'empty_user_turn'
            swift_messages.append({'role': 'user', 'content': text})
        elif role == 'assistant':
            text = _format_assistant_content(msg, reasoning=reasoning)
            if not text:
                return None, 'empty_assistant_turn'
            swift_messages.append({'role': 'assistant', 'content': text})

    # Ensure the conversation ends with an assistant turn for SFT
    while swift_messages and swift_messages[-1]['role'] != 'assistant':
        swift_messages.pop()

    roles = [m['role'] for m in swift_messages]
    if 'user' not in roles or 'assistant' not in roles:
        return None, 'incomplete_dialogue'

    # Fallback if top-level image exists but wasn't embedded in user content list
    if not image_paths and record.get('image'):
        fallback_path = (dataset_dir / str(record['image'])).resolve()
        if not fallback_path.is_file():
            return None, 'missing_image'
        image_paths.append(str(fallback_path))
        for m in swift_messages:
            if m['role'] == 'user':
                m['content'] = f"<image>\n{m['content']}".strip()
                break

    if not image_paths:
        return None, 'missing_image'

    return {'messages': swift_messages, 'images': image_paths}, None


def prepare_swift_dataset(
    input_dir: Path,
    output_path: Path,
    *,
    only_approved: bool = True,
    reasoning: str = 'think',
    limit: int = 0,
) -> Dict[str, Any]:
    train_jsonl = input_dir / 'train.jsonl'
    if not train_jsonl.is_file():
        raise FileNotFoundError(f'train.jsonl not found in {input_dir}')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    skip_reasons: Counter = Counter()

    with train_jsonl.open(encoding='utf-8') as fin, output_path.open('w', encoding='utf-8') as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            counts['total'] += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skip_reasons['invalid_json'] += 1
                continue

            sample, reason = convert_sample_to_swift(
                record,
                input_dir,
                only_approved=only_approved,
                reasoning=reasoning,
            )
            if sample is None:
                skip_reasons[reason or 'unknown'] += 1
                continue

            fout.write(json.dumps(sample, ensure_ascii=False) + '\n')
            counts['kept'] += 1
            if limit and counts['kept'] >= limit:
                break

    return {
        'total': counts['total'],
        'kept': counts['kept'],
        'skipped': sum(skip_reasons.values()),
        'skip_reasons': dict(skip_reasons),
        'output': str(output_path),
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description='Prepare ViCo Warmup SFT trajectories into ms-swift multimodal JSONL.'
    )
    parser.add_argument(
        '--input-dir',
        required=True,
        help='Directory containing train.jsonl and images/ (e.g. ./vico or outputs/sft_dataset).',
    )
    parser.add_argument(
        '--output',
        default='data/sft/swift_train.jsonl',
        help='Output ms-swift JSONL file path (default: data/sft/swift_train.jsonl).',
    )
    parser.add_argument(
        '--reasoning',
        choices=['think', 'strip'],
        default='think',
        help='Wrap reasoning_content in <think>...</think> (default) or drop it.',
    )
    parser.add_argument(
        '--include-unapproved',
        action='store_true',
        help='Include finished records even when approved is not True.',
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=0,
        help='Optional cap on number of exported samples (0 = all).',
    )
    args = parser.parse_args(argv)

    stats = prepare_swift_dataset(
        Path(args.input_dir),
        Path(args.output),
        only_approved=not args.include_unapproved,
        reasoning=args.reasoning,
        limit=args.limit,
    )
    print(
        f"Prepared ms-swift SFT dataset: kept={stats['kept']} / total={stats['total']} "
        f"(skipped={stats['skipped']}, reasons={stats['skip_reasons']})"
    )
    print(f"Output: {stats['output']}")


if __name__ == '__main__':
    main()
