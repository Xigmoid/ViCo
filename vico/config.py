"""Configuration loading for ViCo.

The default configuration lives in ``config.json`` at the repository root.
An optional ``config.local.json`` next to it is merged on top (secrets should go
there).  ``${ENV_VAR}`` references are expanded, and a few environment variables
override the ``llm`` section for deployment convenience:

- ``LLM_MODEL``
- ``LLM_BASE_URL``
- ``LLM_API_KEY``
- ``VICO_CONFIG`` (path to another config file)
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Union

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / 'config.json'
_ENV_PATTERN = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}')


class ConfigError(ValueError):
    """Raised when a configuration file is missing or invalid."""


def config_path(path: Optional[Union[str, Path]] = None) -> Path:
    if path:
        return Path(path).expanduser().resolve()
    env_path = os.getenv('VICO_CONFIG')
    if env_path:
        return Path(env_path).expanduser().resolve()
    return DEFAULT_CONFIG_PATH


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_env(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_expand_env(child) for child in value]
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda match: os.getenv(match.group(1), ''), value)
    return value


def load_config(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load ``config.json`` and merge ``config.local.json`` if present."""
    main_path = config_path(path)
    if not main_path.exists():
        raise ConfigError(f'Config file not found: {main_path}')
    try:
        config = json.loads(main_path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as ex:
        raise ConfigError(f'Invalid JSON in {main_path}: {ex}') from ex
    if not isinstance(config, dict):
        raise ConfigError(f'Config root must be a JSON object: {main_path}')

    local_path = main_path.with_name(f'{main_path.stem}.local{main_path.suffix}')
    if local_path.exists():
        try:
            local = json.loads(local_path.read_text(encoding='utf-8'))
        except json.JSONDecodeError as ex:
            raise ConfigError(f'Invalid JSON in {local_path}: {ex}') from ex
        if not isinstance(local, dict):
            raise ConfigError(f'Local config root must be a JSON object: {local_path}')
        config = _merge(config, local)
    return _expand_env(config)


def get_llm_config(config_or_path: Optional[Union[Dict[str, Any], str, Path]] = None,
                   section: str = 'llm') -> Dict[str, Any]:
    """Return a normalized model config for ``llm`` or an optional ``verifier`` section."""
    config = config_or_path if isinstance(config_or_path, dict) else load_config(config_or_path)
    llm = config.get(section)
    if not isinstance(llm, dict):
        if section != 'llm' and isinstance(config.get('llm'), dict):
            return get_llm_config(config, 'llm')
        raise ConfigError(f'Missing object "{section}" in config.json')
    llm = copy.deepcopy(llm)
    if section == 'llm':
        llm['model'] = (os.getenv('LLM_MODEL') or llm.get('model') or '').strip()
        llm['model_server'] = (os.getenv('LLM_BASE_URL') or llm.get('model_server')
                               or llm.get('base_url') or '').strip()
        api_key = (os.getenv('LLM_API_KEY') or llm.get('api_key') or '').strip()
    else:
        llm['model'] = (llm.get('model') or '').strip()
        llm['model_server'] = (llm.get('model_server') or llm.get('base_url') or '').strip()
        api_key = (llm.get('api_key') or '').strip()
    if not llm.get('model'):
        raise ConfigError(f'Missing "{section}.model" in config.json.')
    if not llm.get('model_server'):
        raise ConfigError(f'Missing "{section}.model_server" (base URL) in config.json.')
    llm['api_key'] = api_key or 'EMPTY'
    return llm


def get_agent_config(config_or_path: Optional[Union[Dict[str, Any], str, Path]] = None) -> Dict[str, Any]:
    """Return the optional ``agent`` section (max_rounds / exec_timeout / ...)."""
    config = config_or_path if isinstance(config_or_path, dict) else load_config(config_or_path)
    agent = config.get('agent') or {}
    if not isinstance(agent, dict):
        raise ConfigError('"agent" in config.json must be an object.')
    return copy.deepcopy(agent)


__all__ = [
    'ConfigError',
    'DEFAULT_CONFIG_PATH',
    'ROOT',
    'config_path',
    'get_agent_config',
    'get_llm_config',
    'load_config',
]
