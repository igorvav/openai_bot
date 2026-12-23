"""Safe Telegram HTML: only <b>, <i>, <u> survive, long answers are split at natural places."""
from __future__ import annotations

import asyncio
import logging
import re
from html import escape

from aiogram.exceptions import TelegramAPIError, TelegramBadRequest, TelegramRetryAfter
from aiogram.types import ReplyParameters

log = logging.getLogger('openaibot.telegram')

MAX_UNITS = 3800  # visible UTF-16 units; the Telegram limit is 4096
_TAG = re.compile(r'<(/?)([biu])>')


def _units(char: str) -> int:
    return 2 if ord(char) > 0xFFFF else 1


def _styled(text: str) -> list[tuple[str, str]]:
    """Visible characters with their active tags; crossed and stray tags cannot break the markup."""
    result, active, position = [], [], 0
    for match in _TAG.finditer(text):
        result += [(c, ''.join(active)) for c in text[position:match.start()]]
        position = match.end()
        closing, tag = match.groups()
        if closing and tag in active:
            active.remove(tag)
        elif not closing and tag not in active:
            active.append(tag)
    return result + [(c, ''.join(active)) for c in text[position:]]


def _render(chars: list[tuple[str, str]]) -> str:
    output, previous = [], ''
    for char, tags in chars:
        if tags != previous:
            output += [f'</{t}>' for t in reversed(previous)] + [f'<{t}>' for t in tags]
            previous = tags
        output.append(escape(char, quote=False))
    return ''.join(output + [f'</{t}>' for t in reversed(previous)])


def split_answer(text: str) -> list[str]:
    chars, chunks = _styled(text), []
    while chars:
        size = end = 0
        while end < len(chars) and size + _units(chars[end][0]) <= MAX_UNITS:
            size += _units(chars[end][0])
            end += 1
        if end < len(chars):
            for separator in ('\n', ' '):
                found = next((i for i in range(end - 1, end // 2, -1) if chars[i][0] == separator), None)
                if found is not None:
                    end = found + 1
                    break
        part, chars = chars[:end], chars[end:]
        if any(not c.isspace() for c, _ in part):
            chunks.append(_render(part))
    return chunks


class Sender:
    """All outgoing messages. A delivery error is reported to the caller, never raised."""

    def __init__(self, bot, *, sleep=asyncio.sleep):
        self._bot = bot
        self._sleep = sleep

    async def _try(self, action, name: str, attempts: int = 3):
        for attempt in range(1, attempts + 1):
            try:
                return await action()
            except TelegramRetryAfter as exc:
                delay = min(exc.retry_after, 60)
            except TelegramBadRequest as exc:
                if 'message is not modified' in str(exc).lower():
                    return True  # a repeated edit after a lost reply: the text is already there
                log.warning('action=%s outcome=bad_request', name)
                return None
            except (TelegramAPIError, OSError, TimeoutError) as exc:
                log.warning('action=%s attempt=%d class=%s', name, attempt, type(exc).__name__)
                delay = attempt
            if attempt < attempts:
                await self._sleep(delay)
        return None

    async def send(self, chat_id: int, html: str, reply_to: int | None = None):
        reply = ReplyParameters(message_id=reply_to, allow_sending_without_reply=True) if reply_to else None
        return await self._try(lambda: self._bot.send_message(chat_id, html, parse_mode='HTML',
                                                              reply_parameters=reply), 'send')

    async def deliver(self, chat_id: int, wait_message_id: int | None, answer: str) -> bool:
        """Turn the waiting message into the answer; when editing fails, send the answer separately."""
        chunks = split_answer(answer)
        if not chunks:
            return False
        if wait_message_id is not None and await self._try(
                lambda: self._bot.edit_message_text(chunks[0], chat_id=chat_id, message_id=wait_message_id,
                                                    parse_mode='HTML'), 'edit'):
            chunks = chunks[1:]
        for chunk in chunks:
            if await self.send(chat_id, chunk) is None:
                return False
        return True
