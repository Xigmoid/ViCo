from vico.rl.prompts import (
    RL_TASK_PROMPT,
    SYSTEM_PROMPT,
    extract_code,
    format_sim_line,
    strip_think,
)


def test_extract_code_last_block_and_truncated_fence():
    text = '先思考\n```python\nprint(1)\n```\n再改\n```python\nprint(2)\n```'
    assert extract_code(text) == 'print(2)'

    truncated = '分析\n```python\nimport matplotlib\nplt.plot([1, 2])'
    assert extract_code(truncated) == 'import matplotlib\nplt.plot([1, 2])'

    assert extract_code('没有代码块，只有最终答案。') == ''


def test_extract_code_strips_thinking_blocks():
    open_tag = '<' + 'think' + '>'
    close_tag = '</' + 'think' + '>'
    text = open_tag + 'reasoning' + close_tag + '\n```python\nprint("ok")\n```'
    assert strip_think(text).strip() == '```python\nprint("ok")\n```'
    assert extract_code(text) == 'print("ok")'

    think_only = open_tag + 'reasoning' + close_tag + '\n```python\nprint(3)\n```'
    assert extract_code(think_only) == 'print(3)'


def test_format_sim_line():
    assert format_sim_line(None) == ''
    assert '0.9000' in format_sim_line(0.9)
    line = format_sim_line({'sim': 0.75, 'emb_rescaled': 0.8, 'ssim': 0.7})
    assert '0.7500' in line and '0.800' in line and '0.700' in line


def test_prompts_require_output_png():
    assert 'output.png' in SYSTEM_PROMPT
    assert 'output.png' in RL_TASK_PROMPT
    assert 'matplotlib' in SYSTEM_PROMPT
