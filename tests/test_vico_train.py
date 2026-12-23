import json

from vico.data.prepare_tasks import main as prepare_main
from vico.data.vico_train import (
    build_tasks,
    dataset_stats,
    load_samples,
    write_tasks,
)


def _make_fake_dataset(tmp_path):
    dataset = tmp_path / 'vico-train'
    (dataset / 'images').mkdir(parents=True)
    (dataset / 'codes').mkdir(parents=True)
    (dataset / 'images' / 'I00000001.png').write_bytes(b'png')
    (dataset / 'images' / 'I00000002.png').write_bytes(b'png')
    (dataset / 'codes' / 'I00000001.py').write_text('print(1)\n', encoding='utf-8')
    (dataset / 'codes' / 'I00000002.py').write_text('print(2)\n', encoding='utf-8')
    (dataset / 'samples.csv').write_text(
        '\ufeffimage_uid,complexity,aesthetics,visual,code_lines,reason,vlm_type,source_dataset,paper_id,image_filename,layout\n'
        'I00000001,8,7.5,9,120,"clean layout",line,xqh_paper_data,icml2025-0001,I00000001.jpg,single\n'
        'I00000002,6,8,8,80,"multi panel",bar,xqh_paper_data,neurips2024-0002,I00000002.jpg,grid_2x2\n',
        encoding='utf-8')
    return dataset


def test_load_samples_and_stats(tmp_path):
    dataset = _make_fake_dataset(tmp_path)
    samples = load_samples(dataset)

    assert [s['image_uid'] for s in samples] == ['I00000001', 'I00000002']
    assert samples[0]['complexity'] == 8.0 and samples[0]['code_lines'] == 120
    assert samples[0]['has_image'] is True and samples[0]['has_code'] is True
    assert samples[0]['image_path'].endswith('images/I00000001.png')
    stats = dataset_stats(samples)
    assert stats['samples'] == 2 and stats['missing_images'] == 0
    assert stats['chart_types'] == {'line': 1, 'bar': 1}
    assert stats['means']['complexity'] == 7.0


def test_build_tasks_filters_and_relative_write(tmp_path):
    dataset = _make_fake_dataset(tmp_path)
    samples = load_samples(dataset)

    tasks = build_tasks(samples, min_complexity=7)
    assert len(tasks) == 1
    assert tasks[0]['id'] == 'I00000001'
    assert tasks[0]['image_ref'] == 'images/I00000001.png'
    assert tasks[0]['query']
    assert len(build_tasks(samples, limit=1)) == 1

    out = write_tasks(build_tasks(samples), tmp_path / 'tasks' / 'vico_train.json',
                      relative_image_paths=True)
    written = json.loads(out.read_text(encoding='utf-8'))
    assert written[0]['image'] == '../vico-train/images/I00000001.png'


def test_prepare_tasks_cli(tmp_path):
    dataset = _make_fake_dataset(tmp_path)
    output = tmp_path / 'tasks' / 'vico_train.json'

    prepare_main(['--dataset-dir', str(dataset), '--output', str(output), '--limit', '1'])

    tasks = json.loads(output.read_text(encoding='utf-8'))
    assert len(tasks) == 1 and tasks[0]['id'] == 'I00000001'
