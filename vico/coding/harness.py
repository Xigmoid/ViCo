"""ViCo coder-verifier harness (self-supervised reflection trajectory synthesis).

Flow:

    receive input (task text + reference image)
      -> N x [ coder (thinking + coding)          # writes/revises matplotlib code
              -> environment executes the code    # compile check + subprocess
              -> verifier compares render with the reference image
              -> verifier feedback becomes a user message in the coder's list ]

The loop stops when the verifier answers ``APPROVED`` on a successful execution,
when the coder replies without a code block, or when ``max_rounds`` is reached.

Artifacts per run (``<work_dir>/<timestamp>_<run_id>/``):

- ``record.json``: coder conversation (system / user / assistant)
- ``verifier_log.json``: every verifier input/output pair + execution observation
- ``vico_round_N.py``: code produced in each round
- rendered images / output files created by the code

Only an OpenAI-compatible chat-completions endpoint (with vision support for the
chart images) is required; no agent framework is needed.
"""

from __future__ import annotations

import base64
import copy
import json
import logging
import mimetypes
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

from .environment import DEFAULT_EXEC_TIMEOUT, CodeEnvironment, describe_observation
from .prompts import CODER_SYSTEM_PROMPT, VERIFIER_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

DEFAULT_MAX_ROUNDS = 5
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = ROOT / 'workspace' / 'vico'
CODE_PATTERN = re.compile(r'```(?:python|py)?\s*\n(.*?)```', re.DOTALL)


# ---------------------------------------------------------------------------
# content helpers
# ---------------------------------------------------------------------------


def _item_field(item: Any, key: str) -> Any:
    if isinstance(item, dict):
        return item.get(key)
    return getattr(item, key, None)


def content_text(content: Union[str, List[Any], None]) -> str:
    """Return the text parts of a message content (str or multimodal list)."""
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    parts = []
    for item in content:
        text = _item_field(item, 'text')
        if text:
            parts.append(str(text))
    return '\n'.join(parts)


def extract_images(messages: List[Dict[str, Any]]) -> List[str]:
    images = []
    for msg in messages:
        content = msg.get('content')
        if isinstance(content, list):
            for item in content:
                image = _item_field(item, 'image')
                if image:
                    images.append(str(image))
    return images


def extract_python_code(text: str) -> str:
    """Return the last fenced Python block, or an empty string."""
    blocks = [block.strip() for block in CODE_PATTERN.findall(text)]
    blocks = [block for block in blocks if block]
    return blocks[-1] if blocks else ''


def is_approved(text: str) -> bool:
    """Whether the verifier's first non-empty line says APPROVED."""
    for line in text.strip().splitlines():
        line = line.strip().strip('`*#_ ').upper()
        if line:
            return line.startswith('APPROVED')
    return False


def build_user_content(query: str, image_paths: Optional[List[str]] = None) -> Union[str, List[Dict[str, Any]]]:
    """Build the first user message content: reference image(s) followed by the query."""
    if not image_paths:
        return query
    content: List[Dict[str, Any]] = [{'image': path} for path in image_paths]
    content.append({'text': query})
    return content


# ---------------------------------------------------------------------------
# OpenAI-compatible chat client
# ---------------------------------------------------------------------------


def _image_to_url(image: str) -> str:
    value = str(image)
    if value.startswith(('http://', 'https://', 'data:')):
        return value
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f'Image not found: {path}')
    mime = mimetypes.guess_type(path.name)[0] or 'image/png'
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'data:{mime};base64,{encoded}'


def _to_api_content(content: Any) -> Any:
    if isinstance(content, str) or content is None:
        return content or ''
    parts: List[Dict[str, Any]] = []
    for item in content:
        if isinstance(item, dict) and item.get('type') in ('text', 'image_url', 'input_image'):
            parts.append(copy.deepcopy(item))
            continue
        text = _item_field(item, 'text')
        if text:
            parts.append({'type': 'text', 'text': str(text)})
            continue
        image = _item_field(item, 'image')
        if image:
            parts.append({'type': 'image_url', 'image_url': {'url': _image_to_url(str(image))}})
            continue
    return parts


def _to_api_message(message: Dict[str, Any]) -> Dict[str, Any]:
    return {'role': message['role'], 'content': _to_api_content(message.get('content', ''))}


class ChatClient:
    """Thin wrapper around the OpenAI chat-completions API.

    ``llm_cfg`` follows the repository config schema::

        {"model": "...", "model_server": "http://host:port/v1",
         "api_key": "...", "generate_cfg": {"temperature": 0.7, "max_tokens": 8192,
                                            "extra_body": {"enable_thinking": true}}}
    """

    def __init__(self, llm_cfg: Dict[str, Any]):
        from openai import OpenAI

        cfg = dict(llm_cfg or {})
        self.model = cfg.get('model') or ''
        generate_cfg = dict(cfg.get('generate_cfg') or {})
        self.extra_body = generate_cfg.pop('extra_body', None)
        max_retries = generate_cfg.pop('max_retries', None)
        self.generate_cfg = generate_cfg
        client_kwargs: Dict[str, Any] = {
            'base_url': cfg.get('model_server') or cfg.get('base_url'),
            'api_key': cfg.get('api_key') or 'EMPTY',
        }
        if max_retries is not None:
            client_kwargs['max_retries'] = int(max_retries)
        self._client = OpenAI(**client_kwargs)

    def chat(self, messages: List[Dict[str, Any]], system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Send one chat request and return the assistant message dict."""
        api_messages: List[Dict[str, Any]] = []
        if system_prompt:
            api_messages.append({'role': 'system', 'content': system_prompt})
        api_messages.extend(_to_api_message(msg) for msg in messages if msg.get('role') != 'system')

        kwargs: Dict[str, Any] = {'model': self.model, 'messages': api_messages}
        for key in ('temperature', 'top_p', 'max_tokens', 'presence_penalty',
                    'frequency_penalty', 'stop', 'seed'):
            value = self.generate_cfg.get(key)
            if value is not None:
                kwargs[key] = value
        if self.extra_body:
            kwargs['extra_body'] = self.extra_body

        response = self._client.chat.completions.create(**kwargs)
        choice = response.choices[0].message
        message: Dict[str, Any] = {'role': 'assistant', 'content': choice.content or ''}
        reasoning = getattr(choice, 'reasoning_content', None)
        if not reasoning:
            reasoning = (getattr(choice, 'model_extra', None) or {}).get('reasoning_content')
        if reasoning:
            message['reasoning_content'] = reasoning
        return message


# ---------------------------------------------------------------------------
# verifier input / fallback feedback
# ---------------------------------------------------------------------------


def build_env_feedback(result: Dict[str, Any]) -> Dict[str, Any]:
    """Fallback environment observation used when the verifier call fails."""
    if result['success']:
        return {
            'role': 'user',
            'content': (
                f"环境观察：\n{describe_observation(result)}\n\n"
                '请检查执行结果是否满足任务要求；如需优化，请先列出改进点，再给出完整新代码；'
                '如果任务已完成，请直接输出最终答案，不要再输出代码。'
            ),
        }
    return {
        'role': 'user',
        'content': (
            f"环境观察：\n{describe_observation(result)}\n\n"
            '请分析错误原因并提供修正后的完整代码。'
        ),
    }


def build_verifier_input(task: str, code: str, result: Dict[str, Any], reference_images: List[str],
                         render_images: List[str], round_idx: int,
                         max_rounds: int) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = []
    if reference_images:
        content.append({'text': '参考图片：'})
        content.extend({'image': path} for path in reference_images)
    else:
        content.append({'text': '参考图片：（无，本任务为文本任务）'})
    if render_images:
        content.append({'text': '代码渲染结果：'})
        content.extend({'image': path} for path in render_images)
    else:
        content.append({'text': '代码渲染结果：（本轮未生成图片文件）'})
    content.append({
        'text': f"""任务：{task}
当前轮次：{round_idx}/{max_rounds}

环境观察：
{describe_observation(result)}

coder 本轮代码：
```python
{code}
```

请审查：对比参考图片与渲染结果（若无参考图则按任务要求审查输出），指出具体差异并给出修改建议；若已满足要求，第一行输出 APPROVED。"""
    })
    return [{'role': 'user', 'content': content}]


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------


class CoderVerifierHarness:
    """Coder writes/revises code; verifier reviews the render and plays user from round 2."""

    def __init__(self,
                 coder_llm: Union[Dict[str, Any], Any],
                 verifier_llm: Optional[Union[Dict[str, Any], Any]] = None,
                 max_rounds: int = DEFAULT_MAX_ROUNDS,
                 work_dir: Union[str, Path] = DEFAULT_WORK_DIR,
                 exec_timeout: int = DEFAULT_EXEC_TIMEOUT,
                 coder_system_prompt: str = CODER_SYSTEM_PROMPT,
                 verifier_system_prompt: str = VERIFIER_SYSTEM_PROMPT):
        self.coder = coder_llm if hasattr(coder_llm, 'chat') else ChatClient(coder_llm)
        if verifier_llm is None:
            self.verifier = self.coder if hasattr(coder_llm, 'chat') else ChatClient(copy.deepcopy(coder_llm))
        else:
            self.verifier = verifier_llm if hasattr(verifier_llm, 'chat') else ChatClient(verifier_llm)
        self.max_rounds = max(1, int(max_rounds))
        self.work_dir_root = Path(work_dir)
        self.exec_timeout = exec_timeout
        self.coder_system_prompt = coder_system_prompt
        self.verifier_system_prompt = verifier_system_prompt
        self.last_run_dir: Optional[Path] = None

    def run(self, messages: List[Dict[str, Any]], **kwargs) -> Iterator[List[Dict[str, Any]]]:
        run_dir = self.work_dir_root / f'{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}'
        self.last_run_dir = run_dir
        environment = CodeEnvironment(run_dir, exec_timeout=self.exec_timeout)
        logger.info('[ViCo] work dir: %s', run_dir)

        coder_messages: List[Dict[str, Any]] = [copy.deepcopy(msg) for msg in messages]
        last_user = [msg for msg in coder_messages if msg.get('role') == 'user']
        task = content_text(last_user[-1].get('content')) if last_user else ''
        reference_images = extract_images(last_user[-1:])

        new_messages: List[Dict[str, Any]] = []
        verifier_log: List[Dict[str, Any]] = []
        try:
            for round_idx in range(1, self.max_rounds + 1):
                logger.info('[ViCo] round %d/%d: coder thinking + coding', round_idx, self.max_rounds)
                coder_out = self.coder.chat(coder_messages, system_prompt=self.coder_system_prompt)
                coder_messages.append(coder_out)
                new_messages.append(coder_out)
                yield new_messages

                code = extract_python_code(content_text(coder_out.get('content')))
                if not code:
                    logger.info('[ViCo] coder returned no code block; task finished')
                    break

                result = environment.execute(code, round_idx)
                logger.info('[ViCo] env observation: phase=%s success=%s duration=%ss',
                            result['phase'], result['success'], result['duration_seconds'])
                render_images = environment.collect_images(result['started_at']) if result['success'] else []

                logger.info('[ViCo] round %d/%d: verifier review', round_idx, self.max_rounds)
                verifier_input = build_verifier_input(task, code, result, reference_images, render_images,
                                                      round_idx, self.max_rounds)
                verifier_text = ''
                try:
                    verifier_msg = self.verifier.chat(verifier_input,
                                                      system_prompt=self.verifier_system_prompt)
                    verifier_text = content_text(verifier_msg.get('content')).strip()
                except Exception as ex:  # keep the loop alive if the verifier call fails
                    logger.warning('[ViCo] verifier failed: %s; falling back to env feedback', ex)
                    verifier_text = content_text(build_env_feedback(result).get('content'))

                approved = result['success'] and is_approved(verifier_text)
                verifier_log.append({
                    'round': round_idx,
                    'input': copy.deepcopy(verifier_input),
                    'output': verifier_text,
                    'approved': approved,
                    'observation': result,
                })

                feedback = verifier_text
                if not result['success']:
                    feedback += f"\n\n[环境观察] 本轮执行失败（{result['phase']}）：\n{result['error']}"
                feedback_msg: Dict[str, Any] = {'role': 'user', 'content': feedback}
                coder_messages.append(feedback_msg)
                new_messages.append(feedback_msg)
                yield new_messages
                if approved:
                    logger.info('[ViCo] verifier approved at round %d', round_idx)
                    break
        finally:
            self._save_record(run_dir, coder_messages, verifier_log)
            logger.info('[ViCo] record saved to %s', run_dir / 'record.json')

    def _save_record(self, run_dir: Path, coder_messages: List[Dict[str, Any]],
                     verifier_log: List[Dict[str, Any]]) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        record: List[Dict[str, Any]] = [{'role': 'system', 'content': self.coder_system_prompt}]
        record.extend(coder_messages)
        (run_dir / 'record.json').write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                             encoding='utf-8')
        (run_dir / 'verifier_log.json').write_text(json.dumps(verifier_log, ensure_ascii=False, indent=2),
                                                   encoding='utf-8')


def build_harness(config_path: Optional[str] = None,
                  max_rounds: Optional[int] = None,
                  work_dir: Optional[Union[str, Path]] = None,
                  exec_timeout: Optional[int] = None,
                  llm: Optional[Dict[str, Any]] = None,
                  verifier_llm: Optional[Dict[str, Any]] = None) -> CoderVerifierHarness:
    """Construct the harness from ``config.json`` (or explicit LLM configs)."""
    from vico.config import get_agent_config, get_llm_config, load_config

    config = load_config(config_path)
    agent_cfg = get_agent_config(config)
    coder_cfg = llm if llm is not None else get_llm_config(config, 'llm')
    verifier_cfg = verifier_llm
    if verifier_cfg is None and isinstance(config.get('verifier'), dict):
        verifier_cfg = get_llm_config(config, 'verifier')
    rounds = max_rounds if max_rounds is not None else agent_cfg.get('max_rounds', DEFAULT_MAX_ROUNDS)
    timeout = exec_timeout if exec_timeout is not None else agent_cfg.get('exec_timeout', DEFAULT_EXEC_TIMEOUT)
    return CoderVerifierHarness(
        coder_llm=coder_cfg,
        verifier_llm=verifier_cfg,
        max_rounds=int(rounds),
        work_dir=work_dir or DEFAULT_WORK_DIR,
        exec_timeout=int(timeout),
    )


__all__ = [
    'ChatClient',
    'CoderVerifierHarness',
    'DEFAULT_MAX_ROUNDS',
    'DEFAULT_WORK_DIR',
    'build_env_feedback',
    'build_harness',
    'build_user_content',
    'build_verifier_input',
    'content_text',
    'extract_images',
    'extract_python_code',
    'is_approved',
]
