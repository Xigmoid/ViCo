import json
from pathlib import Path

from vico.sft import synthesize


def test_load_tasks_supports_strings_objects_and_relative_images(tmp_path):
    tasks_dir = tmp_path / 'tasks'
    tasks_dir.mkdir()
    (tasks_dir / 'demo.json').write_text(json.dumps([
        'draw a sine curve',
        {'id': 'custom', 'query': 'reproduce figure', 'image': 'images/ref.png', 'rounds': 3},
    ]), encoding='utf-8')

    tasks = synthesize._load_tasks(tasks_dir, 'demo')

    assert len(tasks) == 2
    assert tasks[0]['id'].startswith('demo-000001-')
    assert tasks[0]['query'] == 'draw a sine curve'
    assert 'image' not in tasks[0]
    assert tasks[1]['id'] == 'custom'
    assert tasks[1]['image'] == str((tasks_dir / 'images' / 'ref.png').resolve())
    assert tasks[1]['image_ref'] == 'images/ref.png'
    assert tasks[1]['rounds'] == 3


def test_load_sample_task_file():
    root = Path(__file__).resolve().parents[1]
    tasks = synthesize._load_tasks(root / 'examples' / 'sample', 'tasks')
    assert len(tasks) == 1
    assert tasks[0]['id'] == 'I00000929'
    assert Path(tasks[0]['image']).is_file()
    assert tasks[0]['image_ref'] == 'images/I00000929.png'


def test_completed_ids_only_counts_finished(tmp_path):
    path = tmp_path / 'demo.jsonl'
    path.write_text('\n'.join(json.dumps({'id': qid, 'status': status}) for qid, status in [
        ('a', 'finished'), ('b', 'timeout'), ('c', 'failed'), ('d', 'finished'),
    ]) + '\n', encoding='utf-8')
    assert synthesize._completed_ids(path) == {'a', 'd'}


def test_run_task_collects_record_and_artifacts(tmp_path, monkeypatch):
    class FakeHarness:

        def __init__(self, **kwargs):
            self.work_dir = Path(kwargs['work_dir'])
            self.kwargs = kwargs
            self.last_run_dir = None

        def run(self, messages):
            run_dir = self.work_dir / '20260101_000000_abc123'
            run_dir.mkdir(parents=True, exist_ok=True)
            self.last_run_dir = run_dir
            record = [
                {'role': 'system', 'content': 'sys'},
                {'role': 'user', 'content': messages[0]['content']},
                {'role': 'assistant', 'content': '```python\nprint(1)\n```'},
                {'role': 'user', 'content': 'fix labels'},
                {'role': 'assistant', 'content': '```python\nprint(2)\n```'},
            ]
            (run_dir / 'record.json').write_text(json.dumps(record), encoding='utf-8')
            (run_dir / 'verifier_log.json').write_text(json.dumps([
                {'round': 1, 'approved': False, 'observation': {'success': True}},
                {'round': 2, 'approved': True, 'observation': {'success': True}},
            ]), encoding='utf-8')
            (run_dir / 'vico_round_1.py').write_text('print(1)', encoding='utf-8')
            (run_dir / 'vico_round_2.py').write_text('print(2)', encoding='utf-8')
            (run_dir / 'chart.png').write_bytes(b'png')
            yield []

    monkeypatch.setattr(synthesize, 'build_harness', lambda **kwargs: FakeHarness(**kwargs))
    task = {
        'id': 'I00000929',
        'source': 'demo',
        'index': 1,
        'query': 'reproduce the chart',
        'image': '/tmp/images/I00000929.png',
        'image_ref': 'images/I00000929.png',
    }
    record = synthesize._run_task(task, None, 0, 3, 60, tmp_path)

    assert record['status'] == 'finished'
    assert record['image'] == 'images/I00000929.png'
    assert record['rounds_used'] == 2
    assert record['approved'] is True
    assert record['approved_round'] == 2
    assert record['annotator'] == 'Qwen3-VL-8B-Instruct'
    assert record['final_answer'] == '```python\nprint(2)\n```'
    assert record['tool_summary'] == {
        'code_rounds': 2,
        'exec_successes': 2,
        'exec_failures': 0,
        'generated_files': ['chart.png'],
    }
    assert record['artifacts_dir'] == 'workspace/demo/I00000929/20260101_000000_abc123'
    assert record['messages'][0]['role'] == 'system'
    assert len(record['verifier_log']) == 2


def test_timeout_record_schema():
    task = {'id': 'x', 'source': 'demo', 'index': 1, 'query': 'q', 'image': '/tmp/images/x.png'}
    record = synthesize._timeout_record(task, 'start', 0.0, 10, 'task timed out', annotator='m')
    assert record['status'] == 'timeout'
    assert record['image'] == 'images/x.png'
    assert record['approved'] is None
    assert record['rounds_used'] == 0
    assert record['messages'] == [] and record['verifier_log'] == []
