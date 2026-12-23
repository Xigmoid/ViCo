import copy
import json

from vico.coding.environment import CodeEnvironment, describe_observation
from vico.coding.harness import (
    CODER_SYSTEM_PROMPT,
    ChatClient,
    CoderVerifierHarness,
    _to_api_content,
    _to_api_message,
    build_user_content,
    content_text,
    extract_images,
    extract_python_code,
    is_approved,
)


def test_extract_python_code_picks_last_block():
    text = 'plan\n```python\nprint(1)\n```\nnotes\n```\nprint(2)\n```'
    assert extract_python_code(text) == 'print(2)'
    assert extract_python_code('no code here') == ''


def test_is_approved_checks_first_non_empty_line():
    assert is_approved('APPROVED')
    assert is_approved('**APPROVED** matches the reference.')
    assert is_approved('```\nAPPROVED\n```')
    assert not is_approved('Not approved yet: axis labels differ')
    assert not is_approved('')


def test_content_helpers():
    assert content_text(None) == ''
    assert content_text('hello') == 'hello'
    assert content_text([{'text': 'a'}, {'image': 'x.png'}, {'text': 'b'}]) == 'a\nb'
    messages = [
        {'role': 'user', 'content': [{'image': 'ref.png'}, {'text': 'reproduce'}]},
        {'role': 'user', 'content': 'plain'},
    ]
    assert extract_images(messages) == ['ref.png']
    assert build_user_content('q', None) == 'q'
    assert build_user_content('q', ['a.png']) == [{'image': 'a.png'}, {'text': 'q'}]


def test_api_content_converts_local_image_to_data_url(tmp_path):
    image = tmp_path / 'ref.png'
    image.write_bytes(b'fake-png-bytes')
    content = _to_api_content([{'image': str(image)}, {'text': 'reproduce'}])
    assert content[0]['type'] == 'image_url'
    assert content[0]['image_url']['url'].startswith('data:image/png;base64,')
    assert content[1] == {'type': 'text', 'text': 'reproduce'}
    passthrough = [{'type': 'image_url', 'image_url': {'url': 'images/x.png'}}]
    assert _to_api_content(passthrough) == passthrough
    message = _to_api_message({'role': 'assistant', 'content': 'hi', 'reasoning_content': 'x'})
    assert message == {'role': 'assistant', 'content': 'hi'}


def test_chat_client_builds_request(tmp_path):
    captured = {}

    class FakeCompletions:

        def create(self, **kwargs):
            captured.update(kwargs)

            class Msg:
                content = 'answer'
                reasoning_content = 'thought'
                model_extra = None

            class Choice:
                message = Msg()

            class Resp:
                choices = [Choice()]

            return Resp()

    client = ChatClient.__new__(ChatClient)
    client.model = 'test-model'
    client.extra_body = {'enable_thinking': True}
    client.generate_cfg = {'temperature': 0.5, 'max_tokens': 128}
    client._client = type('C', (), {'chat': type('Chat', (), {'completions': FakeCompletions()})()})()

    out = client.chat([{'role': 'user', 'content': 'hi'}], system_prompt='sys')

    assert out == {'role': 'assistant', 'content': 'answer', 'reasoning_content': 'thought'}
    assert captured['model'] == 'test-model'
    assert captured['messages'][0] == {'role': 'system', 'content': 'sys'}
    assert captured['temperature'] == 0.5 and captured['max_tokens'] == 128
    assert captured['extra_body'] == {'enable_thinking': True}


class FakeChat:

    def __init__(self, replies):
        self.replies = [dict(reply) for reply in replies]
        self.calls = []

    def chat(self, messages, system_prompt=None):
        self.calls.append({'messages': copy.deepcopy(messages), 'system_prompt': system_prompt})
        return self.replies.pop(0) if self.replies else {'role': 'assistant', 'content': 'done'}


class FailingChat:

    def chat(self, messages, system_prompt=None):
        raise RuntimeError('verifier endpoint down')


def _assistant(content, reasoning_content=None):
    message = {'role': 'assistant', 'content': content}
    if reasoning_content:
        message['reasoning_content'] = reasoning_content
    return message


def test_harness_approval_saves_records(tmp_path):
    coder = FakeChat([_assistant('```python\nprint("hello")\n```', 'think')])
    verifier = FakeChat([_assistant('APPROVED\nRender matches the reference.')])
    harness = CoderVerifierHarness(coder_llm=coder, verifier_llm=verifier, max_rounds=3, work_dir=tmp_path)

    chunks = list(harness.run(messages=[{'role': 'user', 'content': 'print hello'}]))

    assert chunks
    assert len(coder.calls) == 1 and len(verifier.calls) == 1
    run_dir = harness.last_run_dir
    record = json.loads((run_dir / 'record.json').read_text(encoding='utf-8'))
    assert record[0] == {'role': 'system', 'content': CODER_SYSTEM_PROMPT}
    assert record[1] == {'role': 'user', 'content': 'print hello'}
    assert any('APPROVED' in str(msg.get('content', '')) for msg in record)
    verifier_log = json.loads((run_dir / 'verifier_log.json').read_text(encoding='utf-8'))
    assert len(verifier_log) == 1
    assert verifier_log[0]['approved'] is True
    assert verifier_log[0]['round'] == 1
    assert (run_dir / 'vico_round_1.py').exists()


def test_harness_revision_loop_keeps_feedback(tmp_path):
    coder = FakeChat([
        _assistant('```python\nprint("v1")\n```'),
        _assistant('Task finished, the chart is saved as out.png.'),
    ])
    verifier = FakeChat([_assistant('- Axis labels are missing.\n- Fix the title.')])
    harness = CoderVerifierHarness(coder_llm=coder, verifier_llm=verifier, max_rounds=4, work_dir=tmp_path)

    list(harness.run(messages=[{'role': 'user', 'content': 'draw a chart'}]))

    assert len(coder.calls) == 2
    assert len(verifier.calls) == 1
    second_coder_messages = coder.calls[1]['messages']
    assert second_coder_messages[-1]['role'] == 'user'
    assert 'Axis labels are missing' in second_coder_messages[-1]['content']


def test_harness_falls_back_to_env_feedback_when_verifier_fails(tmp_path):
    coder = FakeChat([
        _assistant('```python\nprint("ok")\n```'),
        _assistant('finished'),
    ])
    harness = CoderVerifierHarness(coder_llm=coder, verifier_llm=FailingChat(), max_rounds=3, work_dir=tmp_path)

    list(harness.run(messages=[{'role': 'user', 'content': 'say ok'}]))

    assert len(coder.calls) == 2
    verifier_log = json.loads((harness.last_run_dir / 'verifier_log.json').read_text(encoding='utf-8'))
    assert verifier_log[0]['approved'] is False
    assert '环境观察' in verifier_log[0]['output']
    assert verifier_log[0]['observation']['success'] is True


def test_harness_passes_reference_images_to_verifier(tmp_path):
    coder = FakeChat([_assistant('```python\nprint(1)\n```')])
    verifier = FakeChat([_assistant('APPROVED')])
    harness = CoderVerifierHarness(coder_llm=coder, verifier_llm=verifier, max_rounds=1, work_dir=tmp_path)
    content = build_user_content('reproduce this figure', ['ref.png'])

    list(harness.run(messages=[{'role': 'user', 'content': content}]))

    verifier_content = verifier.calls[0]['messages'][0]['content']
    assert {'image': 'ref.png'} in verifier_content
    assert any('reproduce this figure' in str(item.get('text', '')) for item in verifier_content)


def test_environment_execution(tmp_path):
    env = CodeEnvironment(tmp_path)
    compile_failure = env.execute('def broken(:', 1)
    assert compile_failure['phase'] == 'compile' and not compile_failure['success']
    assert 'SyntaxError' in compile_failure['error']

    code = ("from pathlib import Path\n"
            "Path('out.png').write_bytes(b'fake-image')\n"
            "print('done')\n")
    result = env.execute(code, 1)
    assert result['success'] is True and result['exit_code'] == 0
    assert 'done' in result['stdout'] and 'out.png' in result['new_files']
    assert env.collect_images(result['started_at']) == [str(tmp_path / 'out.png')]
    assert '执行成功' in describe_observation(result)

    failure = env.execute("raise ValueError('bad input')", 2)
    assert failure['success'] is False and 'ValueError' in failure['error']

    timeout_env = CodeEnvironment(tmp_path, exec_timeout=1)
    timeout = timeout_env.execute('import time\ntime.sleep(5)\n', 3)
    assert timeout['phase'] == 'timeout' and timeout['success'] is False
