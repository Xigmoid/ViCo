"""Sandboxed code-execution environment for the ViCo coder-verifier loop."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Union

DEFAULT_EXEC_TIMEOUT = 120
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp'}
MAX_OBS_CHARS = 3000


class CodeEnvironment:
    """Write generated code into a work directory, execute it, and report observations."""

    def __init__(self, work_dir: Union[str, Path], exec_timeout: int = DEFAULT_EXEC_TIMEOUT):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.exec_timeout = exec_timeout

    def execute(self, code: str, round_idx: int) -> Dict[str, Any]:
        code_file = self.work_dir / f'vico_round_{round_idx}.py'
        files_before = {path.name for path in self.work_dir.iterdir() if path.is_file()}
        code_file.write_text(code, encoding='utf-8')

        result: Dict[str, Any] = {
            'round': round_idx,
            'code_file': code_file.name,
            'phase': 'run',
            'success': False,
            'exit_code': None,
            'stdout': '',
            'error': '',
            'duration_seconds': 0.0,
            'new_files': [],
            'started_at': time.time(),
        }

        try:
            compile(code, str(code_file), 'exec')
        except (SyntaxError, ValueError) as ex:
            result['phase'] = 'compile'
            result['error'] = f'{type(ex).__name__}: {ex}'
            return result

        started = time.time()
        result['started_at'] = started
        try:
            completed = subprocess.run([sys.executable, str(code_file)],
                                       cwd=str(self.work_dir),
                                       capture_output=True,
                                       text=True,
                                       timeout=self.exec_timeout)
        except subprocess.TimeoutExpired as ex:
            result['phase'] = 'timeout'
            result['duration_seconds'] = round(time.time() - started, 2)
            result['error'] = f'执行超过 {self.exec_timeout}s 被终止'
            if isinstance(ex.stdout, str) and ex.stdout:
                result['stdout'] = ex.stdout[-MAX_OBS_CHARS:]
            return result

        result['duration_seconds'] = round(time.time() - started, 2)
        result['exit_code'] = completed.returncode
        result['stdout'] = (completed.stdout or '')[-MAX_OBS_CHARS:]
        if completed.returncode != 0:
            result['phase'] = 'run'
            result['error'] = (completed.stderr or 'unknown error')[-MAX_OBS_CHARS:]
            return result
        result['success'] = True
        result['new_files'] = sorted(
            {path.name for path in self.work_dir.iterdir() if path.is_file()} - files_before)
        return result

    def collect_images(self, since_ts: float) -> List[str]:
        """Return image files rendered in the work directory at/after ``since_ts``."""
        images = []
        for path in sorted(self.work_dir.iterdir(), key=lambda p: p.stat().st_mtime):
            if path.suffix.lower() in IMAGE_EXTS and path.stat().st_mtime >= since_ts:
                images.append(str(path))
        return images


def describe_observation(result: Dict[str, Any]) -> str:
    """Human-readable summary of one execution observation for the verifier prompt."""
    if result['phase'] == 'compile':
        return f"编译失败：\n{result['error']}"
    if result['phase'] == 'timeout':
        return f"执行超时：{result['error']}"
    if not result['success']:
        return f"执行失败（exit code {result['exit_code']}）：\n{result['error']}"
    files = ', '.join(result['new_files']) if result['new_files'] else '（无新生成文件）'
    return (f"执行成功（耗时 {result['duration_seconds']}s）\n"
            f"stdout：\n{result['stdout'] or '（无输出）'}\n"
            f"生成/更新的文件：{files}")
