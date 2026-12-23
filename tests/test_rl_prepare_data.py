from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip('pandas')
pytest.importorskip('pyarrow')

from vico.rl.prepare_data import prepare_rl_data, split_tasks


def _make_dataset(tmp_path, n=5):
    dataset = tmp_path / 'vico-train'
    (dataset / 'images').mkdir(parents=True)
    (dataset / 'codes').mkdir(parents=True)
    rows = ['\ufeffimage_uid,complexity,aesthetics,visual,code_lines,reason,vlm_type,'
            'source_dataset,paper_id,image_filename,layout']
    for i in range(n):
        uid = f'I0000000{i}'
        Image.new('RGB', (40, 30), (i * 30 % 255, 80, 120)).save(dataset / 'images' / f'{uid}.png')
        (dataset / 'codes' / f'{uid}.py').write_text('print(1)\n', encoding='utf-8')
        layout = 'single' if i % 2 == 0 else 'grid_2x2'
        rows.append(f'{uid},{6 + i},7.5,9,120,"clean",line,xqh_paper_data,p{i},{uid}.jpg,{layout}')
    (dataset / 'samples.csv').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    return dataset


def test_split_tasks_deterministic_and_disjoint():
    tasks = [{'id': str(i)} for i in range(10)]
    train_a, val_a = split_tasks(tasks, val_ratio=0.2, seed=0)
    train_b, val_b = split_tasks(tasks, val_ratio=0.2, seed=0)
    assert [t['id'] for t in train_a] == [t['id'] for t in train_b]
    assert [t['id'] for t in val_a] == [t['id'] for t in val_b]
    assert len(train_a) == 8 and len(val_a) == 2
    assert not ({t['id'] for t in train_a} & {t['id'] for t in val_a})
    assert {t['id'] for t in train_a + val_a} == {str(i) for i in range(10)}

    train0, val0 = split_tasks(tasks, val_ratio=0.0, seed=0)
    assert len(train0) == 10 and val0 == []


def test_prepare_rl_data_builds_verl_parquet(tmp_path):
    dataset = _make_dataset(tmp_path)
    out_dir = tmp_path / 'rl'
    summary = prepare_rl_data(dataset_dir=dataset, out_dir=out_dir,
                              val_ratio=0.2, seed=0, max_pixels=1400000, workers=1)

    assert summary['samples'] == 5 and summary['tasks'] == 5
    assert summary['train'] == 4 and summary['val'] == 1
    assert summary['skipped_images'] == 0

    import pandas as pd

    train = pd.read_parquet(out_dir / 'vico_train.parquet')
    val = pd.read_parquet(out_dir / 'vico_val.parquet')
    assert len(train) == 4 and len(val) == 1
    assert list(train.columns) == ['data_source', 'prompt', 'ability', 'reward_model',
                                   'extra_info', 'agent_name']

    for df in (train, val):
        for _, row in df.iterrows():
            assert row['agent_name'] == 'vico_agent'
            assert row['data_source'] == 'vico'
            assert row['reward_model']['style'] == 'rule'
            prompt = list(row['prompt'])
            assert prompt[0]['role'] == 'user'
            content = list(prompt[0]['content'])
            assert content[0]['type'] == 'image'
            assert content[0]['image'].startswith('file://')
            ref = content[0]['image'].replace('file://', '')
            assert ref == row['extra_info']['ref_image']
            assert (out_dir / 'images') in Path(ref).parents
            assert Path(ref).is_file()
            assert content[1]['type'] == 'text' and 'output.png' in content[1]['text']
            assert row['extra_info']['task_id'] == row['extra_info']['image_uid']

    train_ids = {r['extra_info']['image_uid'] for _, r in train.iterrows()}
    val_ids = {r['extra_info']['image_uid'] for _, r in val.iterrows()}
    assert not (train_ids & val_ids)
    assert len(train_ids | val_ids) == 5
    assert [r['extra_info']['index'] for _, r in train.iterrows()] == [0, 1, 2, 3]


def test_prepare_rl_data_filters_and_skips_bad_image(tmp_path):
    dataset = _make_dataset(tmp_path, n=4)
    (dataset / 'images' / 'I00000003.png').write_bytes(b'not a png')

    summary = prepare_rl_data(dataset_dir=dataset, out_dir=tmp_path / 'rl',
                              val_ratio=0.0, min_complexity=7, workers=1)
    # complexity >= 7 keeps I00000001..I00000003; I00000003 is unreadable and skipped
    assert summary['tasks'] == 3
    assert summary['train'] == 2 and summary['val'] == 0
    assert summary['skipped_images'] == 1

    limited = prepare_rl_data(dataset_dir=dataset, out_dir=tmp_path / 'rl2',
                              val_ratio=0.0, limit=1, workers=1)
    assert limited['tasks'] == 1
