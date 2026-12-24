"""Explicit settings from one private file. Nothing is read from the process environment."""
from __future__ import annotations

import json
import os
import stat
import tomllib
from dataclasses import MISSING, dataclass, field, fields
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

APP_DIR = Path(__file__).resolve().parents[1]
MAX_ID = 9223372036854775807


class ConfigError(RuntimeError):
    """Safe to print: names of settings only, never their values."""


@dataclass(frozen=True)
class Settings:
    bot_token: str = field(repr=False)
    expected_bot_username: str
    owner_telegram_id: int = field(repr=False)
    openai_api_key: str = field(repr=False)
    debug: bool
    myu_api_base_url: str
    myu_bot_id: str
    myu_bot_key: str = field(repr=False)
    myu_expected_user_id: int = field(repr=False)
    prompts_file: str
    only_one: bool = True  # answer the owner only; False: everybody who writes in a private chat
    allow_expensive_model: bool = False
    pricing_file: str = str(APP_DIR / 'config' / 'pricing.json')
    db_host: str = '/var/run/postgresql'
    db_port: int = 5432
    db_name: str = 'openaibot'
    db_user: str = 'openaibot'
    db_password: str = field(default='', repr=False)
    myu_http_timeout: int = 10
    facts_enabled: bool = True
    facts_model: str = 'gpt-4o-mini'
    facts_min_chars: int = 15
    conversation_search: bool = True
    conversation_query_chars: int = 1500
    query_rewrite: bool = False
    rewrite_model: str = 'gpt-4o-mini'
    rewrite_max_words: int = 6
    history_messages: int = 12
    memory_tokens: int = 2000
    prompt_tokens: int = 6000
    memory_top_k: int = 12
    memory_max_chars: int = 8000
    profile_tokens: int = 600
    log_dir: str = ''  # empty: questions, prompts and answers are not written to files


# The access list keeps its plural name so that an attempt to add a second ID is a visible error.
_FILE_KEYS = {'owner_telegram_id': 'ALLOWED_TELEGRAM_IDS'}
# Settings of earlier versions: ignored, so old files still work. Personal data now lives in the table "users".
_OBSOLETE = {'OWNER_NAME', 'OWNER_GENDER', 'OWNER_APPEAL', 'OWNER_LANGUAGE',
             'STRUCTURE_ENABLED', 'STRUCTURE_BYTES'}
_RANGES = {
    'owner_telegram_id': (1, MAX_ID), 'myu_expected_user_id': (1, MAX_ID), 'db_port': (1, 65535),
    'myu_http_timeout': (1, 60), 'facts_min_chars': (0, 4000),
    'conversation_query_chars': (200, 4000), 'rewrite_max_words': (1, 30), 'history_messages': (0, 40),
    'memory_tokens': (0, 32000), 'prompt_tokens': (1000, 64000), 'memory_top_k': (1, 50),
    'memory_max_chars': (1000, 10000), 'profile_tokens': (0, 8000),
}


def _file_key(name: str) -> str:
    return _FILE_KEYS.get(name, name.upper())


def _convert(name: str, kind: str, raw: str):
    if kind == 'bool':
        value = raw.casefold()
        if value in ('1', 'true', 'yes', 'on'):
            return True
        if value in ('0', 'false', 'no', 'off'):
            return False
        raise ValueError
    if kind == 'int':
        if not (raw.isascii() and raw.isdigit()):
            raise ValueError
        value = int(raw)
        low, high = _RANGES[name]
        if not low <= value <= high:
            raise ValueError
        return value
    return raw


def check_private_file(path: Path) -> None:
    """The file must belong to the service user (or root) and be closed to everybody else."""
    try:
        info = path.stat()
    except OSError as exc:
        raise ConfigError(f'Нет доступа к файлу {path.name}: {type(exc).__name__}') from None
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
        raise ConfigError(f'Файл {path.name} должен быть обычным файлом с правами 0600')
    if info.st_uid not in (os.geteuid(), 0):
        raise ConfigError(f'У файла {path.name} чужой владелец')


def load_settings(path: str | Path) -> Settings:
    path = Path(path)
    check_private_file(path)
    raw = {key: (value or '').strip() for key, value in dotenv_values(path, interpolate=False).items()}
    known = {_file_key(item.name): item for item in fields(Settings)}
    unknown = sorted(set(raw) - set(known) - _OBSOLETE)
    if unknown:
        raise ConfigError('Неизвестные параметры: ' + ', '.join(unknown))
    values, missing, invalid = {}, [], []
    for key, item in known.items():
        text = raw.get(key, '')
        if not text:
            if item.default is MISSING:
                missing.append(key)
            continue
        try:
            values[item.name] = _convert(item.name, item.type, text)
        except ValueError:
            invalid.append(key)
    if missing or invalid:
        parts = []
        if missing:
            parts.append('Не заданы параметры: ' + ', '.join(missing))
        if invalid:
            parts.append('Неверные значения параметров: ' + ', '.join(invalid))
        raise ConfigError('. '.join(parts))
    settings = Settings(**values)
    _validate(settings)
    return settings


def _validate(s: Settings) -> None:
    token_id, _, token_secret = s.bot_token.partition(':')
    if not token_id.isdigit() or len(token_secret) < 20:
        raise ConfigError('Неверный формат BOT_TOKEN')
    for name, key in (('MYU_BOT_KEY', s.myu_bot_key), ('OPENAI_API_KEY', s.openai_api_key)):
        if not 20 <= len(key) <= 512 or not all(33 <= ord(c) <= 126 for c in key):
            raise ConfigError(f'Неверный формат {name}')
    if not 1 <= len(s.myu_bot_id) <= 60 or not s.myu_bot_id.isascii() or any(c.isspace() for c in s.myu_bot_id):
        raise ConfigError('Неверный формат MYU_BOT_ID')
    if s.db_name != 'openaibot':
        raise ConfigError('DB_NAME должен быть openaibot')
    if not s.only_one and s.myu_expected_user_id != s.owner_telegram_id:
        # Other people are allowed only with the bot's own memory, where a user is known by the Telegram ID.
        raise ConfigError('ONLY_ONE=False требует отдельной памяти бота: MYU_EXPECTED_USER_ID должен быть '
                          'равен ALLOWED_TELEGRAM_IDS')
    if s.log_dir and not Path(s.log_dir).is_absolute():
        raise ConfigError('LOG_DIR должен быть полным путём')
    check_base_url(s.myu_api_base_url)
    if not s.debug and not s.allow_expensive_model:
        raise ConfigError('DEBUG=False включает дорогую модель: подтверди это параметром ALLOW_EXPENSIVE_MODEL=true')


def check_base_url(value: str) -> str:
    """HTTPS only, no credentials, query or fragment. Returns the URL with one trailing slash."""
    try:
        parsed = urlsplit(value)
        port_ok = parsed.port is None or parsed.port > 0
    except ValueError:
        raise ConfigError('Неверный MYU_API_BASE_URL') from None
    if (parsed.scheme != 'https' or not parsed.hostname or not port_ok or parsed.username is not None
            or parsed.password is not None or any(c in value for c in '?#\\') or any(c.isspace() for c in value)):
        raise ConfigError('Неверный MYU_API_BASE_URL: нужен адрес https:// без логина и параметров')
    return value.rstrip('/') + '/'


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens."""
    input: Decimal
    cached_input: Decimal
    cache_write: Decimal
    output: Decimal


def load_pricing(path: str | Path) -> dict[str, ModelPrice]:
    try:
        data = json.loads(Path(path).read_text('utf-8'), parse_float=Decimal, parse_int=Decimal)
        prices = {}
        for model, row in data['models'].items():
            price = ModelPrice(*(Decimal(row[k]) for k in ('input', 'cached_input', 'cache_write', 'output')))
            if any(not v.is_finite() or v < 0 for v in vars(price).values()):
                raise ValueError
            prices[model] = price
        return prices
    except (OSError, ValueError, KeyError, TypeError, AttributeError, InvalidOperation) as exc:
        raise ConfigError(f'Не читается файл тарифов: {type(exc).__name__}') from None


PROMPT_KEYS = (
    'system', 'about_named', 'about_gender', 'about_style', 'status_intro', 'save_confirmed', 'save_pending',
    'save_rejected', 'search_found', 'search_empty', 'search_found_in_context', 'search_failed',
    'dates_rule', 'fresh_start', 'profile_header', 'facts_instruction', 'rewrite_instruction',
)


def load_prompts(path: str | Path, *, private: bool = True) -> dict[str, str]:
    path = Path(path)
    if private:
        check_private_file(path)
    try:
        data = tomllib.loads(path.read_text('utf-8'))
    except (OSError, ValueError) as exc:
        raise ConfigError(f'Не читается файл инструкций: {type(exc).__name__}') from None
    missing = [k for k in PROMPT_KEYS if not isinstance(data.get(k), str) or not data[k].strip()]
    if missing:
        raise ConfigError('В файле инструкций нет разделов: ' + ', '.join(missing))
    return {key: data[key].strip() for key in PROMPT_KEYS}
