import json
from pathlib import Path

from vico.sft.prepare_sft import prepare_swift_dataset


def _write_record(path: Path, records):
    with path.open('w', encoding='utf-8') as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')


def test_prepare_swift_dataset_filters_and_converts(tmp_path: Path):
    images_dir = tmp_path / 'images'
    images_dir.mkdir()
    img_ok = images_dir / 'ok.png'
    img_ok.write_bytes(b'fake-png')

    records = [
        {
            'image': 'images/ok.png',
            'status': 'finished',
            'approved': True,
            'messages': [
                {'role': 'system', 'content': 'You are a chart coder.'},
                {
                    'role': 'user',
                    'content': [
                        {'type': 'image_url', 'image_url': {'url': 'images/ok.png'}},
                        {'type': 'text', 'text': 'Replicate this chart.'},
                    ],
                },
                {
                    'role': 'assistant',
                    'reasoning_content': 'Inspect axes first.',
                    'content': '```python\nprint(1)\n```',
                },
                {'role': 'user', 'content': 'APPROVED'},
            ],
        },
        {
            'image': 'images/missing.png',
            'status': 'finished',
            'approved': True,
            'messages': [
                {'role': 'system', 'content': 'sys'},
                {
                    'role': 'user',
                    'content': [
                        {'type': 'image_url', 'image_url': {'url': 'images/missing.png'}},
                        {'type': 'text', 'text': 'Replicate.'},
                    ],
                },
                {'role': 'assistant', 'content': 'code'},
            ],
        },
        {
            'image': 'images/ok.png',
            'status': 'finished',
            'approved': False,
            'messages': [
                {'role': 'user', 'content': 'hi'},
                {'role': 'assistant', 'content': 'code'},
            ],
        },
        {
            'image': 'images/ok.png',
            'status': 'failed',
            'approved': False,
            'messages': [],
        },
    ]
    _write_record(tmp_path / 'train.jsonl', records)

    out_path = tmp_path / 'out' / 'swift_train.jsonl'
    stats = prepare_swift_dataset(tmp_path, out_path, only_approved=True, reasoning='think')

    assert stats['total'] == 4
    assert stats['kept'] == 1
    assert stats['skipped'] == 3
    assert stats['skip_reasons']['missing_image'] == 1
    assert stats['skip_reasons']['approved=False'] == 1
    assert stats['skip_reasons']['status=failed'] == 1

    rows = [json.loads(line) for line in out_path.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row['images'] == [str(img_ok.resolve())]
    assert [m['role'] for m in row['messages']] == ['system', 'user', 'assistant']
    assert row['messages'][1]['content'].startswith('<image>\nReplicate this chart.')
    assert '<think>\nInspect axes first.\n</think>' in row['messages'][2]['content']
