"""HTTPS client of the MYU memory API: sessions, identity checks, save, search, profile, facts, structure.

Only the documented public endpoints are used. There is no database access and no other service.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import aiohttp

from .config import MAX_ID, check_base_url

log = logging.getLogger('openaibot.memory')

SCOPES = {'myu_read', 'myu_write'}
MAX_RESPONSE = 256 * 1024
MAX_TEXT, MAX_QUERY = 10000, 4000
FACT_KEY = re.compile(r'^[a-z0-9_]{1,64}$')
FACT_TEXT_MAX = 500


class MemoryUnavailable(RuntimeError):
    """Temporary: the same request may be repeated later."""


class MemoryRejected(RuntimeError):
    """Permanent: the API refused this very request. ``conflict`` marks HTTP 409."""

    def __init__(self, code: str):
        super().__init__(code)
        self.conflict = code == 'http_409'


class IdentityBlocked(RuntimeError):
    """The session belongs to another person, bot or rights. Latched until the process restarts."""


async def https_transport(base_url: str, method: str, path: str, token: str | None, body, timeout: float):
    headers = {} if token is None else {'Authorization': 'Bearer ' + token}
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout), trust_env=False) as session:
        # A redirect target must never receive the credentials.
        async with session.request(method, base_url + path, data=data, headers=headers,
                                   allow_redirects=False) as response:
            raw = bytearray()
            async for chunk in response.content.iter_chunked(16384):
                raw += chunk
                if len(raw) > MAX_RESPONSE:
                    return response.status, None
            try:
                return response.status, json.loads(raw)
            except ValueError:
                return response.status, None


def _bearer_ok(value) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 1000 and all(33 <= ord(c) <= 126 for c in value)


class MyuClient:
    def __init__(self, *, base_url: str, bot_id: str, bot_key: str, owner_telegram_id: int,
                 expected_user_id: int, only_one: bool = True, timeout: float = 10, transport=https_transport,
                 sleep=asyncio.sleep, clock=time.time):
        self._base_url = check_base_url(base_url)
        self._bot_id, self._key = bot_id, bot_key
        self._owner, self._user_id, self._only_one = owner_telegram_id, expected_user_id, only_one
        self._timeout, self._transport, self._sleep, self._clock = timeout, transport, sleep, clock
        self._tokens: dict[int, tuple[str, float]] = {}  # one session per person, never shared
        self._lock = asyncio.Lock()
        self.blocked: str | None = None

    async def _call(self, method, path, token, body=None):
        try:
            return await self._transport(self._base_url, method, path, token, body, self._timeout)
        except (aiohttp.ClientError, TimeoutError, OSError, ValueError) as exc:
            log.warning('operation=%s outcome=transport_error class=%s', path, type(exc).__name__)
            return None, None

    def _block(self, reason: str):
        self.blocked = reason
        log.error('operation=session outcome=identity_blocked reason=%s', reason)
        raise IdentityBlocked(reason)

    async def _session(self, telegram_id: int) -> str:
        if self.blocked:
            raise IdentityBlocked(self.blocked)
        if self._only_one and telegram_id != self._owner:
            raise IdentityBlocked('foreign_telegram_id')
        async with self._lock:
            if self.blocked:
                raise IdentityBlocked(self.blocked)
            now = self._clock()
            self._tokens = {person: item for person, item in self._tokens.items() if item[1] > now}
            if telegram_id not in self._tokens:
                self._tokens[telegram_id] = await self._open(telegram_id)
            return self._tokens[telegram_id][0]

    async def _open(self, telegram_id: int) -> tuple[str, float]:
        # Before the key leaves the server: an expired domain parked elsewhere has a valid
        # certificate too, but does not answer an anonymous request like the MYU API.
        status, data = await self._call('GET', 'session', None)
        if status != 401 or not isinstance(data, dict) or data.get('error') != 'unauthorized':
            log.error('operation=session outcome=not_myu_api http=%s', status)
            raise MemoryUnavailable('not_myu_api')
        started = self._clock()
        status, data = await self._call('POST', 'session', self._key, {'telegram_id': telegram_id})
        if status in (401, 403):
            log.error('operation=session outcome=refused http=%s', status)
            raise MemoryUnavailable(f'session_http_{status}')
        if status != 200 or not isinstance(data, dict):
            log.warning('operation=session outcome=failed http=%s', status)
            raise MemoryUnavailable('session')
        token, lifetime = data.get('access_token'), data.get('expires_in')
        if not _bearer_ok(token) or data.get('token_type') != 'Bearer' or type(lifetime) is not int \
                or not 0 < lifetime <= 300:
            raise MemoryUnavailable('invalid_session')
        status, details = await self._call('GET', 'session', token)
        if status != 200 or not isinstance(details, dict):
            log.warning('operation=session outcome=not_confirmed http=%s', status)
            raise MemoryUnavailable('session_check')
        scopes, expires = details.get('scopes'), details.get('expires_at')
        if details.get('bot_id') != self._bot_id:
            self._block('bot_id')
        expected = self._user_id if telegram_id == self._owner else telegram_id
        if type(details.get('user_id')) is not int or details['user_id'] != expected:
            self._block('user_id')
        if not isinstance(scopes, list) or any(not isinstance(s, str) for s in scopes) or set(scopes) != SCOPES:
            self._block('scopes')
        if type(expires) is not int or expires <= self._clock():
            raise MemoryUnavailable('expired_session')
        return token, min(started + lifetime, expires) - 5

    async def check_identity(self, telegram_id: int) -> None:
        await self._session(telegram_id)

    async def _request(self, telegram_id, method, path, body=None, *, attempts=1):
        reauthorized = False
        attempt = 0
        while True:
            attempt += 1
            status, data, failure = None, None, None
            try:
                token = await self._session(telegram_id)
            except MemoryUnavailable as exc:
                failure = exc
            else:
                started = time.monotonic()
                status, data = await self._call(method, path, token, body)
                log.info('operation=%s attempt=%d http=%s duration_ms=%d', path, attempt, status,
                         (time.monotonic() - started) * 1000)
                if status == 200 and isinstance(data, dict):
                    return data
                if status == 401 and not reauthorized:
                    reauthorized = True
                    if self._tokens.get(telegram_id, ('',))[0] == token:
                        del self._tokens[telegram_id]
                    attempt -= 1
                    continue
                if status in (400, 409, 413):
                    raise MemoryRejected(f'http_{status}')
                failure = MemoryUnavailable(f'http_{status}')
            if attempt >= attempts or status in (401, 403, 404, 405, 501):
                raise failure
            delay = min(0.5 * 2 ** (attempt - 1), 2)
            await self._sleep(delay + random.uniform(0, delay / 2))

    async def save(self, telegram_id: int, event_id: str, text: str) -> str:
        """``saved`` or ``duplicate``; anything else is an exception. The body has exactly two fields."""
        if not 1 <= len(text) <= MAX_TEXT or not 1 <= len(event_id) <= 200:
            raise MemoryRejected('invalid_text')
        data = await self._request(telegram_id, 'POST', 'memory/save', {'text': text, 'event_id': event_id})
        if data.get('status') not in ('saved', 'duplicate'):
            raise MemoryUnavailable('invalid_response')
        return data['status']

    async def search(self, telegram_id: int, query: str, top_k: int, max_chars: int) -> list['Fragment']:
        query = query[:MAX_QUERY]
        if not query.strip():
            return []
        data = await self._request(telegram_id, 'POST', 'memory/search',
                                   {'query': query, 'top_k': top_k, 'max_context_chars': max_chars}, attempts=3)
        results = data.get('results')
        if not isinstance(results, list):
            raise MemoryUnavailable('invalid_response')
        found = [Fragment(item['text'], parse_said_at(item.get('said_at')), parse_source(item.get('source')))
                 for item in results
                 if isinstance(item, dict) and isinstance(item.get('text'), str) and item['text']]
        return drop_cut_tail(found, max_chars)

    async def profile(self, telegram_id: int) -> list['ProfileFact']:
        data = await self._request(telegram_id, 'GET', 'memory/profile', attempts=3)
        if not isinstance(data.get('facts'), list):
            raise MemoryUnavailable('invalid_response')
        facts = []
        for item in data['facts'][:100]:
            if not isinstance(item, dict):
                continue
            key, text, pinned = item.get('key'), item.get('text'), item.get('pinned', False)
            if (isinstance(key, str) and FACT_KEY.match(key) and isinstance(text, str) and text.strip()
                    and len(text) <= FACT_TEXT_MAX and type(pinned) is bool):
                facts.append(ProfileFact(key, ' '.join(text.split()), parse_said_at(item.get('said_at')), pinned))
        return facts

    async def structure(self, telegram_id: int) -> dict:
        data = await self._request(telegram_id, 'GET', 'myu/structure', attempts=3)
        if not structure_ok(data):
            raise MemoryUnavailable('invalid_response')
        return data

    async def save_facts(self, telegram_id: int, facts: list[dict], pinned: bool) -> dict:
        return await self._request(telegram_id, 'POST', 'memory/facts', {'facts': facts, 'pinned': pinned},
                                   attempts=2)


@dataclass(frozen=True)
class Fragment:
    text: str
    said_at: datetime | None = None
    source: str | None = None

    @property
    def label(self) -> str:
        if self.said_at is None:
            return ''
        date = f'{self.said_at:%d.%m.%Y}'
        return f'[{date} · {self.source}]' if self.source else f'[{date}]'


@dataclass(frozen=True)
class ProfileFact:
    key: str
    text: str
    said_at: datetime | None = None
    pinned: bool = False

    def line(self) -> str:
        date = f' [{self.said_at:%d.%m.%Y}]' if self.said_at else ''
        return f'- {self.text}{date}' + (' (закреплено)' if self.pinned else '')


_SOURCES = {'telegram': 'Telegram', 'chatgpt': 'ChatGPT', 'claude_code': 'Claude Code', 'claude_ai': 'Claude',
            'summary': 'сводка'}


def parse_said_at(value) -> datetime | None:
    """Only a moment with an explicit offset counts; anything else is an unknown date."""
    if not isinstance(value, str) or not 10 <= len(value) <= 40:
        return None
    try:
        moment = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return moment.astimezone(timezone.utc) if moment.utcoffset() is not None else None


def parse_source(value) -> str | None:
    if not isinstance(value, str):
        return None
    code = ' '.join(re.sub(r'[\[\]\x00-\x1f\x7f]+', ' ', value).split())[:32]
    return _SOURCES.get(code.casefold(), code) or None


def drop_cut_tail(fragments: list[Fragment], max_chars: int) -> list[Fragment]:
    """The server cuts the last text at the limit: keep only its complete lines."""
    if not fragments or sum(len(f.text) for f in fragments) < max_chars:
        return fragments
    last = fragments[-1]
    head = last.text.rpartition('\n')[0].rstrip()
    return fragments[:-1] + ([Fragment(head, last.said_at, last.source)] if head else [])


def structure_ok(data: dict) -> bool:
    nodes, total = data.get('nodes'), data.get('total')
    if not isinstance(nodes, list) or len(nodes) > 500 or type(total) is not int or total < len(nodes) \
            or type(data.get('truncated')) is not bool:
        return False
    seen = {1}
    for node in nodes:
        if not isinstance(node, dict):
            return False
        node_id, index = node.get('id'), node.get('index')
        if type(node_id) is not int or not 1 < node_id <= MAX_ID or node_id in seen or node.get('parent_id') not in seen:
            return False
        if index is not None and type(index) is not int:
            return False
        if not isinstance(node.get('name'), str) or not isinstance(node.get('description'), str):
            return False
        seen.add(node_id)
    return True
