import asyncio
import os
import signal
from types import SimpleNamespace

import pytest

import main
from conftest import BOT, World, make_settings
from openaibot.config import ConfigError, load_pricing, load_prompts


class Telegram:
    """Adds long polling and identity calls to the imitation from conftest."""

    def __init__(self, inner, updates):
        self.inner, self.updates, self.offsets, self.webhook, self.username = inner, updates, [], '', 'example_bot'
        self.session = SimpleNamespace(close=self._nothing)

    async def _nothing(self):
        return None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    async def get_me(self):
        return SimpleNamespace(id=BOT, username=self.username)

    async def get_webhook_info(self):
        return SimpleNamespace(url=self.webhook)

    async def get_updates(self, offset=None, timeout=0, **kwargs):
        self.offsets.append(offset)
        ready = [u for u in self.updates if offset is None or u.update_id >= offset]
        if not ready and timeout:
            await asyncio.sleep(3600)
        return ready


@pytest.fixture
def process(world: World, cluster, monkeypatch):
    settings = make_settings(db_host=cluster.host)
    telegram = Telegram(world.telegram, [world.update('Вопрос при запуске службы')])
    client = SimpleNamespace(chat=SimpleNamespace(completions=world.openai), close=telegram._nothing)

    async def no_missing(*_):
        return []
    monkeypatch.setattr(main, 'load', lambda path: (
        settings, load_prompts(settings.prompts_file, private=False), load_pricing(settings.pricing_file)))
    monkeypatch.setattr(main, 'Bot', lambda token: telegram)
    monkeypatch.setattr(main, 'build_openai_client', lambda key: client)
    monkeypatch.setattr(main, 'missing_models', no_missing)
    monkeypatch.setattr(main, 'build_memory', lambda s: world.service.memory)
    return telegram


async def test_run_answers_and_stops_cleanly(world, process):
    task = asyncio.create_task(main.run('unused'))
    for _ in range(100):
        await asyncio.sleep(0.05)
        if world.telegram.edits:
            break
    assert await main.run('unused') == main.EXIT_TEMPORARY  # a second copy refuses to start
    os.kill(os.getpid(), signal.SIGTERM)
    assert await asyncio.wait_for(task, 10) == 0
    assert world.telegram.edits == ['Ответ модели'] and process.offsets[-1] == 2
    row, = await world.messages()
    assert (row['processing_state'], row['vmem_state']) == ('answered', 'confirmed')


async def test_foreign_token_or_webhook_stops_the_start(world, process):
    process.webhook = 'https://example.com/hook'
    with pytest.raises(ConfigError, match='webhook'):
        await main.run('unused')
    process.webhook, process.username = '', 'another_bot'
    with pytest.raises(ConfigError, match='EXPECTED_BOT_USERNAME'):
        await main.run('unused')
    assert not process.offsets and not world.openai.calls
