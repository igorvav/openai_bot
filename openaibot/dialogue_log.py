"""Optional private files with questions, prompts and answers. Off unless LOG_DIR is set.

LOG_DIR/<telegram id>/.msg_logs/<year>/<month>/<day>/{q,p,a}_<date>_<message row>.txt
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from .config import ConfigError

log = logging.getLogger('openaibot.dialogue_log')


def check_log_dir(value: str) -> None:
    if value and not (os.path.isdir(value) and os.access(value, os.W_OK | os.X_OK)):
        raise ConfigError('LOG_DIR: каталога нет или у службы нет права записи в него')


def format_prompt(messages: list[dict], model: str) -> str:
    return '\n\n'.join([f'model: {model}', *(f'=== {m["role"]} ===\n{m["content"]}' for m in messages)])


class DialogueLog:
    """A failed write never breaks the dialogue; only the error class goes to the journal."""

    def __init__(self, root: str):
        self._root = Path(root) if root else None

    def write(self, kind: str, row, text: str) -> None:
        if self._root is None:
            return
        try:
            day = row['sent_at'].astimezone()  # one date for all files of a message, even after midnight or a restart
            folder = self._root / str(row['sender_id']) / '.msg_logs' / f'{day:%Y}' / f'{day:%m}' / f'{day:%d}'
            folder.mkdir(parents=True, exist_ok=True)
            fd = os.open(folder / f'{kind}_{day:%Y%m%d}_{row["id"]}.txt',
                         os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'wb') as stream:
                stream.write((text.strip() + '\n').encode('utf-8', 'replace'))
        except OSError as exc:
            log.warning('row=%d kind=%s class=%s', row['id'], kind, type(exc).__name__)
