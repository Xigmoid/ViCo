from PIL import Image

from vico.rl.eval import _to_openai_messages


def test_to_openai_messages_inlines_pil_images_in_order():
    ref = Image.new('RGB', (8, 8), 'red')
    render = Image.new('RGB', (8, 8), 'blue')
    conversation = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'user', 'content': [
            {'type': 'image', 'image': 'file:///ref.png'},
            {'type': 'text', 'text': 'task'},
        ]},
        {'role': 'assistant', 'content': 'code'},
        {'role': 'user', 'content': [
            {'type': 'image', 'image': 'file:///render.png'},
            {'type': 'text', 'text': 'observation'},
        ]},
    ]

    messages = _to_openai_messages(conversation, [ref, render])

    assert messages[0] == {'role': 'system', 'content': 'sys'}
    first_img = messages[1]['content'][0]
    assert first_img['type'] == 'image_url'
    assert first_img['image_url']['url'].startswith('data:image/png;base64,')
    assert messages[1]['content'][1] == {'type': 'text', 'text': 'task'}
    assert messages[2] == {'role': 'assistant', 'content': 'code'}
    second_img = messages[3]['content'][0]
    assert second_img['image_url']['url'].startswith('data:image/png;base64,')
    assert second_img['image_url']['url'] != first_img['image_url']['url']
    assert messages[3]['content'][1] == {'type': 'text', 'text': 'observation'}


def test_to_openai_messages_falls_back_to_local_file(tmp_path):
    path = tmp_path / 'ref.png'
    Image.new('RGB', (8, 8), 'green').save(path)
    conversation = [
        {'role': 'user', 'content': [
            {'type': 'image', 'image': f'file://{path}'},
            {'type': 'text', 'text': 'task'},
        ]},
    ]
    messages = _to_openai_messages(conversation, None)
    assert messages[0]['content'][0]['image_url']['url'].startswith('data:image/png;base64,')
