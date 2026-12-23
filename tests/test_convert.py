import json
from pathlib import Path

from vico.sft import convert


def _record(status='finished', approved=True, **overrides):
    record = {
        'id': 'I00000929',
        'source': 'vico_train',
        'index': 1,
        'image': 'images/I00000929.png',
        'image_path': '/Users/alice/vico-train/images/I00000929.png',
        'query': '请完整复现参考图片中的绘图',
        'status': status,
        'annotator': 'Qwen3-VL-8B-Instruct',
        'approved': approved,
        'rounds_used': 2,
        'messages': [
            {'role': 'system', 'content': 'system prompt'},
            {'role': 'user', 'content': [
                {'image': '/Users/alice/vico-train/images/I00000929.png'},
                {'text': '请完整复现参考图片中的绘图'},
            ]},
            {'role': 'assistant', 'content': '```python\nprint(1)\n```', 'reasoning_content': 'think'},
            {'role': 'user', 'content': 'fix labels'},
            {'role': 'assistant', 'content': '```python\nprint(2)\n```'},
            {'role': 'user', 'content': 'APPROVED\nlooks good'},
        ],
    }
    record.update(overrides)
    return record


def test_normalize_messages_matches_released_format():
    messages = convert._normalize_messages(_record(), reasoning='keep')

    assert messages[0] == {'role': 'system', 'content': 'system prompt'}
    assert messages[1] == {
        'role': 'user',
        'content': [
            {'type': 'image_url', 'image_url': {'url': 'images/I00000929.png'}},
            {'type': 'text', 'text': '请完整复现参考图片中的绘图'},
        ],
    }
    assert messages[2]['role'] == 'assistant'
    assert messages[2]['reasoning_content'] == 'think'
    # trailing verifier feedback is preserved by default (same as the released dataset)
    assert messages[-1] == {'role': 'user', 'content': 'APPROVED\nlooks good'}
    assert convert._validate_messages(messages) == []


def test_drop_trailing_feedback():
    messages = convert._normalize_messages(_record(), reasoning='keep', drop_trailing_feedback=True)
    assert messages[-1]['role'] == 'assistant'
    assert convert._validate_messages(messages) == []


def test_reasoning_policies():
    stripped = convert._normalize_messages(_record(), reasoning='strip')
    inlined = convert._normalize_messages(_record(), reasoning='inline')

    assert 'reasoning_content' not in stripped[2]
    assert 'reasoning_content' not in inlined[2]
    assert inlined[2]['content'].startswith('[THINK]\nthink')


def test_sanitizes_abs_paths_and_api_keys():
    record = _record()
    record['messages'][4]['content'] = ('see /Users/alice/project/secret.py and '
                                        'sk-1234567890abcdefghijklmnop')
    messages = convert._normalize_messages(record, reasoning='keep')
    content = messages[4]['content']
    assert '/Users/alice' not in content
    assert '<ABS_PATH>' in content and '<API_KEY>' in content


def test_convert_records_filtering_and_validation():
    records = [
        _record(),
        _record(status='timeout', approved=None, messages=[]),
        _record(approved=False),
    ]
    result = convert.convert_records(records)
    assert result['counts'] == {'records': 3, 'samples': 2, 'skipped': 1, 'invalid': 0}

    only_approved = convert.convert_records(records, only_approved=True)
    assert only_approved['counts']['samples'] == 1

    failed = convert.convert_records(records, include_failed=True, allow_invalid=True)
    assert failed['counts']['samples'] == 2  # timeout record has no messages -> skipped

    no_assistant = _record(messages=[{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'u'}])
    invalid = convert.convert_records([no_assistant])
    assert invalid['counts']['invalid'] == 1 and invalid['counts']['samples'] == 0


def test_cli_writes_aligned_metadata_and_train(tmp_path):
    input_dir = tmp_path / 'synthesis'
    output_dir = tmp_path / 'sft_dataset'
    input_dir.mkdir()
    records = [_record(), _record(status='failed', approved=None, messages=[])]
    records[1]['id'] = 'I00000930'
    (input_dir / 'vico_train.jsonl').write_text(
        '\n'.join(json.dumps(record, ensure_ascii=False) for record in records) + '\n',
        encoding='utf-8')

    convert.main(['--input-dir', str(input_dir), '--output-dir', str(output_dir), '--only-approved'])

    meta_lines = (output_dir / 'metadata.jsonl').read_text(encoding='utf-8').strip().splitlines()
    train_lines = (output_dir / 'train.jsonl').read_text(encoding='utf-8').strip().splitlines()
    assert len(meta_lines) == len(train_lines) == 1
    meta = json.loads(meta_lines[0])
    train = json.loads(train_lines[0])
    assert list(meta.keys()) == ['image', 'status', 'annotator', 'approved', 'rounds_used']
    assert list(train.keys()) == ['image', 'annotator', 'status', 'approved', 'rounds_used', 'messages']
    assert meta['image'] == train['image'] == 'images/I00000929.png'
    assert convert._validate_messages(train['messages']) == []
    summary = json.loads((output_dir / 'summary.json').read_text(encoding='utf-8'))
    assert summary['counts']['samples'] == 1
