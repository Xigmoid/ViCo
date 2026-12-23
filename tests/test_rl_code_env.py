import asyncio

from vico.rl.code_env import CodeEnvironment

RENDER_CODE = (
    'from PIL import Image\n'
    'Image.new("RGB", (32, 32), "steelblue").save("output.png")\n'
    'print("rendered")\n'
)


def test_execute_collects_output_png_and_snapshot(tmp_path):
    env = CodeEnvironment(tmp_path / 'ws')
    result = asyncio.run(env.execute(RENDER_CODE, 1))

    assert result.success is True and result.phase == 'run'
    assert result.render_path is not None
    assert result.render_path.name == 'output.png'
    assert result.render_snapshot is not None and result.render_snapshot.name == 'render_round_1.png'
    assert 'rendered' in result.stdout
    assert 'output.png' in result.describe()
    assert (env.work_dir / 'code_round_1.py').is_file()


def test_compile_error_and_runtime_error(tmp_path):
    env = CodeEnvironment(tmp_path / 'ws')

    bad_syntax = asyncio.run(env.execute('def broken(:\n', 1))
    assert bad_syntax.success is False and bad_syntax.phase == 'compile'
    assert '编译失败' in bad_syntax.describe()

    bad_runtime = asyncio.run(env.execute('raise ValueError("boom")\n', 2))
    assert bad_runtime.success is False and bad_runtime.phase == 'run'
    assert bad_runtime.exit_code != 0
    assert 'boom' in bad_runtime.error
    assert '执行失败' in bad_runtime.describe()
