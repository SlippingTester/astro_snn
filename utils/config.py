"""Утилита загрузки и валидации конфигурации ACM-SNN."""

from pathlib import Path
from typing import Any

import yaml


_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "configs" / "default_config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Загрузить конфигурацию из YAML-файла.

    Parameters
    ----------
    path : str | Path | None
        Путь к YAML-файлу. Если None — загружается default_config.yaml.

    Returns
    -------
    dict[str, Any]
        Словарь с параметрами конфигурации.
    """
    config_path = Path(path) if path is not None else _DEFAULT_CONFIG_PATH

    if not config_path.exists():
        raise FileNotFoundError(f"Файл конфигурации не найден: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


def get_nested(config: dict, *keys: str, default: Any = None) -> Any:
    """Безопасное извлечение вложенного параметра.

    Parameters
    ----------
    config : dict
        Словарь конфигурации.
    *keys : str
        Последовательность ключей для навигации.
    default : Any
        Значение по умолчанию, если ключ не найден.

    Returns
    -------
    Any
        Значение параметра или default.

    Examples
    --------
    >>> cfg = load_config()
    >>> get_nested(cfg, "neurons", "excitatory", "tau_m")
    20.0
    """
    current = config
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current
