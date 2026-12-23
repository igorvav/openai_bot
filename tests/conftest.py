"""Real PostgreSQL in a temporary private cluster; Telegram, OpenAI and the MYU API are imitated."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import asyncpg
import pytest

from openaibot.config import Settings, load_pricing, load_prompts
from openaibot.db import MIGRATIONS, Database
from openaibot.memory import MyuClient
from openaibot.models import PaidCaller
from openaibot.service import Service

ROOT = Path(__file__).resolve().parents[1]
OWNER, STRANGER, BOT, MYU_USER = 1000000002, 1000000003, 1000000001, 1000
KEY = 'k' * 40


def pg_bin(name: str) -> str | None:
    found = sorted(glob.glob(f'/usr/lib/postgresql/*/bin/{name}'))
    return found[-1] if found else shutil.which(name)


@pytest.fixture(scope='session')
def cluster(tmp_path_factory):
    if not pg_bin('initdb'):
        pytest.fail('PostgreSQL server binaries are required for the tests')
    data, socket = tmp_path_factory.mktemp('pg') / 'data', Path('/tmp') / f'oabt{os.getpid()}'
    socket.mkdir(mode=0o700)
    run = lambda *cmd: subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    run(pg_bin('initdb'), '-D', str(data), '-U', 'admin', '-A', 'trust', '-E', 'UTF8', '--locale=C', '-N')
    run(pg_bin('pg_ctl'), '-D', str(data), '-w', '-l', str(data / 'log'), '-o',
        f"-c listen_addresses='' -c unix_socket_directories={socket} -c fsync=off", 'start')
    psql = lambda db, *args: run(pg_bin('psql'), '-v', 'ON_ERROR_STOP=1', '-q', '-h', str(socket), '-U', 'admin',
                                 '-d', db, *args)
    try:
        psql('postgres', '-c', 'CREATE ROLE openaibot LOGIN', '-c', 'CREATE DATABASE openaibot', '-c',
             'CREATE DATABASE other')
        for migration in MIGRATIONS:
            psql('openaibot', '-f', str(migration))
        yield SimpleNamespace(host=str(socket), psql=psql)
    finally:
        run(pg_bin('pg_ctl'), '-D', str(data), '-w', '-m', 'immediate', 'stop')
        shutil.rmtree(socket, ignore_errors=True)


@pytest.fixture
async def pool(cluster):
    cluster.psql('openaibot', '-c', 'TRUNCATE token_usage, user_messages, users RESTART IDENTITY')
    pool = await asyncpg.create_pool(host=cluster.host, user='openaibot', database='openaibot', min_size=1, max_size=5)
    yield pool
    await pool.close()


class FakeTelegram:
    def __init__(self):
        self.sent, self.edits, self.fail_edit = [], [], False

    async def send_message(self, chat_id, text, **kwargs):
        self.sent.append(text)
        return SimpleNamespace(message_id=9000 + len(self.sent))

    async def edit_message_text(self, text, **kwargs):
        if self.fail_edit:
            from aiogram.exceptions import TelegramBadRequest
            raise TelegramBadRequest(method=None, message='message to edit not found')
        self.edits.append(text)
        return True


class FakeOpenAI:
    """``script`` holds answers or exceptions; afterwards every call gets a default answer."""

    def __init__(self):
        self.calls, self.script = [], []

    @staticmethod
    def response(text, model='gpt-6-luna', usage=(100, 40, 20)):
        details = SimpleNamespace(cached_tokens=usage[1], cache_write_tokens=0) if usage else None
        return SimpleNamespace(
            model=model, choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=usage and SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[2],
                                            total_tokens=usage[0] + usage[2], prompt_tokens_details=details))

    async def create(self, **params):
        self.calls.append(params)
        item = self.script.pop(0) if self.script else (
            self.response('{"facts":[]}', 'gpt-4o-mini') if params['model'] == 'gpt-4o-mini'
            else self.response('Ответ модели'))
        if isinstance(item, BaseException):
            raise item
        return item


class FakeMyu:
    """The documented HTTP contract, including the anonymous 401."""

    def __init__(self):
        self.log, self.saved, self.results, self.facts = [], {}, [], []
        self.down, self.parked = False, False
        self.others = set()  # people besides the owner whom the API knows; user_id is their Telegram ID
        self.session = {'user_id': MYU_USER, 'bot_id': 'example-bot-myu', 'scopes': ['myu_read', 'myu_write'],
                        'expires_at': 4102444800}

    async def __call__(self, base_url, method, path, token, body, timeout):
        self.log.append((method, path, token, body))
        if self.parked:
            return 200, None
        if self.down:
            return 503, {'error': 'backend_unavailable'}
        if token is None:
            return 401, {'error': 'unauthorized'}
        if (method, path) == ('POST', 'session'):
            assert token == KEY and set(body) == {'telegram_id'}
            if body['telegram_id'] in self.others:
                return 200, {'access_token': f"token-{body['telegram_id']}", 'token_type': 'Bearer', 'expires_in': 300}
            assert body['telegram_id'] == OWNER
            return 200, {'access_token': 'user-token', 'token_type': 'Bearer', 'expires_in': 300}
        person = int(token.removeprefix('token-')) if token != 'user-token' else None
        assert person is None or person in self.others
        if path == 'session':
            return 200, {**self.session, 'user_id': person} if person else self.session
        if path == 'memory/save':
            assert set(body) == {'text', 'event_id'}
            old = self.saved.setdefault(body['event_id'], body['text'])
            if old != body['text']:
                return 409, {'error': 'event_conflict'}
            count = sum(1 for m, p, _, b in self.log if p == path and b['event_id'] == body['event_id'])
            return 200, {'status': 'saved' if count == 1 else 'duplicate'}
        if path == 'memory/search':
            return 200, {'results': self.results}
        if path == 'memory/profile':
            return 200, {'facts': self.facts, 'total': len(self.facts), 'truncated': False}
        if path == 'myu/structure':
            return 200, {'nodes': [{'id': 2, 'parent_id': 1, 'index': 0, 'name': 'Здоровье', 'description': 'Сон'}],
                         'total': 1, 'truncated': False}
        if path == 'memory/facts':
            return 200, {'saved': 1, 'unchanged': 0, 'superseded': 0, 'kept_pinned': 0}
        raise AssertionError(f'undocumented request {method} {path}')

    def paths(self, name):
        return [body for _, path, _, body in self.log if path == name]


def make_settings(**changes) -> Settings:
    values = dict(bot_token=f'{BOT}:' + 'x' * 30, expected_bot_username='example_bot', owner_telegram_id=OWNER,
                  openai_api_key='sk-' + 'x' * 30, debug=True, myu_api_base_url='https://myu.example.com/api/v1/',
                  myu_bot_id='example-bot-myu', myu_bot_key=KEY, myu_expected_user_id=MYU_USER,
                  prompts_file=str(ROOT / 'config/prompts.example.toml'))
    return Settings(**{**values, **changes})


async def no_sleep(_):
    return None


class World:
    def __init__(self, pool):
        self.pool, self.db = pool, Database(pool)
        self.telegram, self.openai, self.myu = FakeTelegram(), FakeOpenAI(), FakeMyu()
        self.next_id = 0
        self.start()

    def start(self, **changes):
        """A new process: empty memory, the same database and outside world."""
        s = make_settings(**changes)
        self.myu.session['user_id'] = s.myu_expected_user_id
        prompts = load_prompts(s.prompts_file, private=False)
        memory = MyuClient(base_url=s.myu_api_base_url, bot_id=s.myu_bot_id, bot_key=s.myu_bot_key,
                           owner_telegram_id=OWNER, expected_user_id=s.myu_expected_user_id,
                           only_one=s.only_one, transport=self.myu, sleep=no_sleep)
        self.service = Service(settings=s, prompts=prompts, db=self.db, bot=self.telegram, bot_id=BOT, memory=memory,
                               caller=PaidCaller(self.openai, self.db, load_pricing(s.pricing_file), sleep=no_sleep),
                               sleep=no_sleep)
        return self.service

    def update(self, text='Привет, расскажи о планах', *, sender=OWNER, chat=OWNER, chat_type='private', kind='message',
               message_id=None, **extra):
        from aiogram.types import Update
        self.next_id += 1
        message = {'message_id': message_id or self.next_id, 'date': 1766500000,
                   'chat': {'id': chat, 'type': chat_type, 'title': 'x'},
                   'from': {'id': sender, 'is_bot': False, 'first_name': 'X', 'language_code': 'ru'}, **extra}
        if text is not None:
            message['text'] = text
        return Update.model_validate({'update_id': self.next_id, kind: message})

    async def drain(self):
        while (row := await self.db.next_message()) is not None:
            await self.service.process(row)
        await self.service.finish_background()

    async def say(self, text='Привет, расскажи о планах', **kwargs):
        await self.service.intake(self.update(text, **kwargs))
        await self.drain()

    async def messages(self):
        return await self.pool.fetch('SELECT * FROM user_messages ORDER BY id')

    async def users(self):
        return await self.pool.fetch('SELECT * FROM users ORDER BY user_id')

    async def usage(self):
        return await self.pool.fetch('SELECT * FROM token_usage ORDER BY id')


@pytest.fixture
async def world(pool):
    return World(pool)
