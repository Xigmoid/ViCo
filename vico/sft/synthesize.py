#!/usr/bin/env python
"""Run the ViCo coder-verifier agent over task files and persist full trajectories.

Each task is one chart-replication problem (a reference image + instruction). The
coder-verifier loop runs to completion and the runner stores the full coder
conversation, verifier log and artifact directory in one JSONL record per task.

The runner is resumable: tasks whose record has ``status == "finished"`` are
skipped on the next invocation. Every task runs in a child process so a stuck
LLM call or code execution can be killed by the parent timeout.

Task file format (``<tasks-dir>/<source>.json``): a JSON array whose items are
either a query string or an object::

    [
      {"id": "I00000929",
       "query": "请完整复现参考图片中的绘图：...",
       "image": "/abs/path/images/I00000929.png",
       "image_ref": "images/I00000929.png"}
    ]

``vico.data.prepare_tasks`` builds such a file from the HuggingFace dataset
``Jax-dan/ViCo-Images``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vico.coding.environment import DEFAULT_EXEC_TIMEOUT  # noqa: E402
from vico.coding.harness import (  # noqa: E402
    DEFAULT_MAX_ROUNDS,
    build_harness,
    build_user_content,
    content_text,
)
from vico.config import load_config  # noqa: E402

DEFAULT_TASKS_DIR = ROOT / 'data' / 'tasks'
DEFAULT_OUTPUT_DIR = ROOT / 'outputs' / 'synthesis'
DEFAULT_TIMEOUT_SECONDS = 1800
SUCCESS_STATUSES = {'finished'}
RESERVED_ARTIFACTS = {'record.json', 'verifier_log.json'}

logger = logging.getLogger(__name__)


class TaskTimeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TaskTimeout('task timed out')


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def _task_id(source: str, index: int, query: str) -> str:
    digest = hashlib.sha256(query.encode('utf-8')).hexdigest()[:10]
    return f'{source}-{index:06d}-{digest}'


def _image_ref(task: Dict[str, Any]) -> str:
    ref = task.get('image_ref')
    if ref:
        return str(ref)
    image = task.get('image')
    if not image:
        return ''
    path = Path(str(image))
    if not path.is_absolute():
        return str(path).replace('\\', '/')
    return f'images/{path.name}'


def _load_tasks(tasks_dir: Path, source: str) -> List[Dict[str, Any]]:
    path = tasks_dir / f'{source}.json'
    if not path.exists():
        raise FileNotFoundError(path)
    raw = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f'Expected a non-empty JSON array of tasks: {path}')
    tasks: List[Dict[str, Any]] = []
    for i, item in enumerate(raw, 1):
        if isinstance(item, str):
            item = {'query': item}
        if not isinstance(item, dict) or not str(item.get('query', '')).strip():
            raise ValueError(f'Task #{i} in {path} must be a string or an object with a non-empty "query".')
        query = str(item['query']).strip()
        task: Dict[str, Any] = {
            'id': str(item.get('id') or _task_id(source, i, query)),
            'source': source,
            'index': i,
            'query': query,
        }
        image = item.get('image')
        if image:
            image_path = Path(str(image))
            if not image_path.is_absolute():
                image_path = (path.parent / image_path).resolve()
            task['image'] = str(image_path)
            task['image_ref'] = str(item.get('image_ref') or f'images/{image_path.name}')
        if item.get('rounds'):
            task['rounds'] = int(item['rounds'])
        tasks.append(task)
    return tasks


def _completed_ids(path: Path) -> set:
    completed = set()
    if not path.exists():
        return completed
    with path.open(encoding='utf-8') as fin:
        for line in fin:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get('status') in SUCCESS_STATUSES:
                completed.add(record.get('id'))
    return completed


def _annotator_name(config_path: Optional[str]) -> str:
    try:
        cfg = load_config(config_path)
        llm = cfg.get('llm')
        model = str(llm.get('model') or '') if isinstance(llm, dict) else ''
        return os.getenv('LLM_MODEL') or model
    except Exception:
        return os.getenv('LLM_MODEL') or ''


def _final_answer(record: List[Any]) -> str:
    for msg in reversed(record):
        role = msg.get('role') if isinstance(msg, dict) else getattr(msg, 'role', None)
        if role != 'assistant':
            continue
        content = msg.get('content') if isinstance(msg, dict) else getattr(msg, 'content', None)
        text = content_text(content).strip()
        if text:
            return text
    return ''


def _run_task(task: Dict[str, Any], config_path: Optional[str], timeout_seconds: int,
              max_rounds: int, exec_timeout: int, output_dir: Path) -> Dict[str, Any]:
    started_at = _now()
    started = time.time()
    status = 'failed'
    error = ''
    error_trace = ''
    coder_record: List[Any] = []
    verifier_log: List[Any] = []
    run_dir: Optional[Path] = None
    harness = None
    work_root = output_dir / 'workspace' / task['source'] / task['id']

    if timeout_seconds > 0 and hasattr(signal, 'SIGALRM'):
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout_seconds)
    try:
        harness = build_harness(
            config_path=config_path,
            max_rounds=task.get('rounds') or max_rounds,
            work_dir=work_root,
            exec_timeout=exec_timeout,
        )
        image_paths = [task['image']] if task.get('image') else None
        messages = [{'role': 'user', 'content': build_user_content(task['query'], image_paths)}]
        for _ in harness.run(messages=messages):
            pass
        status = 'finished'
    except TaskTimeout as ex:
        status = 'timeout'
        error = str(ex)
    except Exception as ex:
        status = 'failed'
        error = f'{type(ex).__name__}: {ex}'
        error_trace = traceback.format_exc()
    finally:
        if timeout_seconds > 0 and hasattr(signal, 'SIGALRM'):
            signal.alarm(0)

    candidates: List[Path] = []
    if harness is not None and getattr(harness, 'last_run_dir', None):
        candidates.append(Path(harness.last_run_dir))
    if work_root.exists():
        candidates.extend(sorted((p for p in work_root.iterdir() if p.is_dir()),
                                 key=lambda p: p.stat().st_mtime, reverse=True))
    for candidate in candidates:
        if (candidate / 'record.json').exists() or (candidate / 'verifier_log.json').exists():
            run_dir = candidate
            break
    if run_dir is None and candidates:
        run_dir = candidates[0]
    if run_dir is not None:
        record_path = run_dir / 'record.json'
        verifier_path = run_dir / 'verifier_log.json'
        if record_path.exists():
            try:
                coder_record = json.loads(record_path.read_text(encoding='utf-8'))
            except json.JSONDecodeError:
                coder_record = []
        if verifier_path.exists():
            try:
                verifier_log = json.loads(verifier_path.read_text(encoding='utf-8'))
            except json.JSONDecodeError:
                verifier_log = []

    if status == 'finished' and not coder_record:
        status = 'failed'
        error = error or 'empty trajectory (no record.json or messages)'

    final_answer = _final_answer(coder_record)
    rounds_used = len(verifier_log)
    approved_rounds = [int(item.get('round') or 0) for item in verifier_log if item.get('approved')]
    approved = bool(approved_rounds) if verifier_log else None
    exec_successes = sum(1 for item in verifier_log if (item.get('observation') or {}).get('success'))
    generated_files: List[str] = []
    if run_dir is not None and run_dir.exists():
        generated_files = sorted(
            p.name for p in run_dir.iterdir()
            if p.is_file() and p.name not in RESERVED_ARTIFACTS and not p.name.startswith('vico_round_')
        )

    record: Dict[str, Any] = {
        'id': task['id'],
        'source': task['source'],
        'index': task['index'],
        'image': _image_ref(task),
        'image_path': task.get('image', ''),
        'query': task['query'],
        'status': status,
        'annotator': _annotator_name(config_path),
        'approved': approved,
        'rounds_used': rounds_used,
        'approved_round': approved_rounds[0] if approved_rounds else None,
        'started_at': started_at,
        'finished_at': _now(),
        'duration_seconds': round(time.time() - started, 2),
        'final_answer': final_answer,
        'tool_summary': {
            'code_rounds': rounds_used,
            'exec_successes': exec_successes,
            'exec_failures': rounds_used - exec_successes,
            'generated_files': generated_files,
        },
        'artifacts_dir': str(run_dir.relative_to(output_dir)) if run_dir is not None else '',
        'messages': coder_record,
        'verifier_log': verifier_log,
        'error': error,
    }
    if error_trace:
        record['error_trace'] = error_trace
    return record


def _timeout_record(task: Dict[str, Any], started_at: str, started: float, timeout_seconds: int,
                    message: str = 'task timed out', annotator: str = '') -> Dict[str, Any]:
    return {
        'id': task['id'],
        'source': task['source'],
        'index': task['index'],
        'image': _image_ref(task),
        'image_path': task.get('image', ''),
        'query': task['query'],
        'status': 'timeout',
        'annotator': annotator,
        'approved': None,
        'rounds_used': 0,
        'approved_round': None,
        'started_at': started_at,
        'finished_at': _now(),
        'duration_seconds': round(time.time() - started, 2),
        'final_answer': '',
        'tool_summary': {'code_rounds': 0, 'exec_successes': 0, 'exec_failures': 0, 'generated_files': []},
        'artifacts_dir': '',
        'messages': [],
        'verifier_log': [],
        'error': message,
        'timeout_seconds': timeout_seconds,
    }


def _run_task_subprocess(task: Dict[str, Any], output_dir: Path, config_path: Optional[str],
                         timeout_seconds: int, max_rounds: int, exec_timeout: int) -> Dict[str, Any]:
    """Run one task in a child process so a blocked LLM call can be killed."""
    started_at = _now()
    started = time.time()
    annotator = _annotator_name(config_path)
    with tempfile.TemporaryDirectory(prefix='vico-task-', dir=output_dir) as tmp:
        tmp_dir = Path(tmp)
        input_path = tmp_dir / 'input.json'
        output_path = tmp_dir / 'output.json'
        input_path.write_text(json.dumps(task, ensure_ascii=False), encoding='utf-8')
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()), '--worker',
            '--worker-input', str(input_path),
            '--worker-output', str(output_path),
            '--output-dir', str(output_dir),
            '--timeout-seconds', '0',
            '--max-rounds', str(max_rounds),
            '--exec-timeout', str(exec_timeout),
        ]
        if config_path:
            cmd.extend(['--config', config_path])
        try:
            completed = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)
        except subprocess.TimeoutExpired as ex:
            stdout = (ex.stdout or '') if isinstance(ex.stdout, str) else ''
            stderr = (ex.stderr or '') if isinstance(ex.stderr, str) else ''
            detail = (stdout + '\n' + stderr).strip()
            return _timeout_record(task, started_at, started, timeout_seconds,
                                   f'task timed out after {timeout_seconds}s' +
                                   (f'\n{detail[-2000:]}' if detail else ''), annotator=annotator)
        if not output_path.exists():
            detail = (completed.stdout + '\n' + completed.stderr).strip()
            record = _timeout_record(task, started_at, started, timeout_seconds,
                                     f'worker exited without output (code {completed.returncode})',
                                     annotator=annotator)
            record['status'] = 'failed'
            record['error'] = (f'worker exited without output (code {completed.returncode})' +
                               (f'\n{detail[-2000:]}' if detail else ''))
            return record
        try:
            record = json.loads(output_path.read_text(encoding='utf-8'))
        except Exception as ex:
            record = _timeout_record(task, started_at, started, timeout_seconds,
                                     f'could not read worker output: {ex}', annotator=annotator)
            record['status'] = 'failed'
            return record
        record.setdefault('annotator', annotator)
        record['duration_seconds'] = round(time.time() - started, 2)
        return record


def _write_summary(output_dir: Path, records: List[Dict[str, Any]]) -> None:
    by_source = defaultdict(Counter)
    durations = defaultdict(float)
    for record in records:
        by_source[record['source']][record['status']] += 1
        durations[record['source']] += float(record.get('duration_seconds') or 0)
    summary = {
        'finished_at': _now(),
        'total': len(records),
        'sources': {source: dict(counts) for source, counts in by_source.items()},
        'duration_seconds': {source: round(value, 2) for source, value in durations.items()},
    }
    (output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                                             encoding='utf-8')


def run_synthesis(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Annotate chart-replication task sets with the ViCo agent.')
    parser.add_argument('--tasks-dir', default=str(DEFAULT_TASKS_DIR))
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument('--source', action='append', default=[],
                        help='Source JSON basename without .json; repeatable. Default: all files.')
    parser.add_argument('--limit', type=int, default=0,
                        help='Only run the first N tasks per source (0 means all).')
    parser.add_argument('--timeout-seconds', type=int, default=DEFAULT_TIMEOUT_SECONDS,
                        help='Per-task timeout in seconds, enforced by the parent process (default: 1800).')
    parser.add_argument('--retry-failed', action='store_true',
                        help='Retry tasks that previously ended in failed/timeout.')
    parser.add_argument('--max-rounds', type=int, default=DEFAULT_MAX_ROUNDS,
                        help=f'Max coder-verifier rounds per task (default: {DEFAULT_MAX_ROUNDS}).')
    parser.add_argument('--exec-timeout', type=int, default=DEFAULT_EXEC_TIMEOUT,
                        help=f'Per-round code execution timeout in seconds (default: {DEFAULT_EXEC_TIMEOUT}).')
    parser.add_argument('--config', default='', help='Path to a config JSON (default: config.json).')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of concurrent task worker processes.')
    parser.add_argument('--shard-index', type=int, default=0,
                        help='0-based index of this runner within a sharded fleet.')
    parser.add_argument('--shard-count', type=int, default=1,
                        help='Total number of runners sharing this output file; '
                             'each runner only processes its hash shard of pending tasks.')
    parser.add_argument('--log-level', default='INFO', help='Logging level (default: INFO).')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--worker-input', default='', help=argparse.SUPPRESS)
    parser.add_argument('--worker-output', default='', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO),
                        format='%(asctime)s - %(levelname)s - %(message)s')

    if args.worker:
        task = json.loads(Path(args.worker_input).read_text(encoding='utf-8'))
        record = _run_task(task, args.config or None, 0, args.max_rounds, args.exec_timeout,
                           Path(args.output_dir))
        Path(args.worker_output).write_text(json.dumps(record, ensure_ascii=False) + '\n', encoding='utf-8')
        return

    tasks_dir = Path(args.tasks_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = args.source or sorted(path.stem for path in tasks_dir.glob('*.json'))
    if not sources:
        raise SystemExit(f'No task JSON files found in {tasks_dir}')

    all_records: List[Dict[str, Any]] = []
    for source in sources:
        tasks = _load_tasks(tasks_dir, source)
        if args.limit:
            tasks = tasks[:args.limit]
        output_path = output_dir / f'{source}.jsonl'
        completed = set() if args.retry_failed else _completed_ids(output_path)
        pending = [task for task in tasks if task['id'] not in completed]
        print(f'[{source}] {len(tasks)} tasks, {len(completed)} completed, {len(pending)} pending', flush=True)
        if args.shard_count > 1:
            shard = [task for task in pending
                     if int(hashlib.md5(task['id'].encode('utf-8')).hexdigest(), 16) % args.shard_count
                     == args.shard_index]
            print(f'[{source}] shard {args.shard_index}/{args.shard_count}: {len(shard)} task(s)', flush=True)
            pending = shard
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = {
                executor.submit(_run_task_subprocess, task, output_dir, args.config or None,
                                args.timeout_seconds, args.max_rounds, args.exec_timeout): task
                for task in pending
            }
            for future in as_completed(futures):
                task = futures[future]
                try:
                    record = future.result()
                except Exception as ex:
                    record = _timeout_record(task, _now(), time.time(), args.timeout_seconds,
                                             f'parent worker failed: {type(ex).__name__}: {ex}')
                    record['status'] = 'failed'
                with output_path.open('a', encoding='utf-8') as fout:
                    fout.write(json.dumps(record, ensure_ascii=False) + '\n')
                print(f'[{source}] {task["id"]} {record["status"]} in {record["duration_seconds"]}s, '
                      f'rounds={record["rounds_used"]}, approved={record["approved"]}', flush=True)
                all_records.append(record)

    records = []
    for source in sources:
        path = output_dir / f'{source}.jsonl'
        if path.exists():
            with path.open(encoding='utf-8') as fin:
                for line in fin:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    _write_summary(output_dir, records)
    print(f'Trajectories saved to {output_dir}', flush=True)


def main(argv: Optional[List[str]] = None) -> None:
    run_synthesis(argv)


if __name__ == '__main__':
    main()
