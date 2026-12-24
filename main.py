"""Entry point: ``python main.py`` runs the bot, ``python main.py --check`` checks everything and exits."""
from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError

from openaibot.config import APP_DIR, ConfigError, Settings, load_pricing, load_prompts, load_settings
from openaibot.db import DB_ERRORS, Database, create_pool
from openaibot.dialogue_log import check_log_dir
from openaibot.memory import IdentityBlocked, MemoryUnavailable, MyuClient
from openaibot.models import PaidCaller, build_openai_client, check_model_policy, main_model, missing_models, used_models
from openaibot.service import Service

EXIT_CONFIG = 78  # the unit does not restart the service after this code
EXIT_TEMPORARY = 75
log = logging.getLogger('openaibot')


class SafeFormatter(logging.Formatter):
    """Exception texts can quote messages or requests, so only the class name is written."""

    def formatException(self, info):
        return f'exception={info[0].__name__}' if info and info[0] else ''

    def formatStack(self, stack_info):
        return ''


def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(SafeFormatter('%(levelname)s %(name)s %(message)s'))
    logging.basicConfig(level=logging.WARNING, handlers=[handler], force=True)
    logging.getLogger('openaibot').setLevel(logging.INFO)
    for name in ('aiogram', 'aiohttp', 'openai', 'httpx2', 'httpcore2', 'asyncpg'):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    sys.excepthook = lambda kind, exc, trace: log.critical('stopped exception=%s', kind.__name__)


def loop_error(loop, details) -> None:
    exc = details.get('exception')
    log.error('background exception=%s', type(exc).__name__ if exc else 'none')


def load(path: str):
    settings = load_settings(path)
    prompts, prices = load_prompts(settings.prompts_file), load_pricing(settings.pricing_file)
    check_model_policy(settings, prices)
    check_log_dir(settings.log_dir)
    return settings, prompts, prices


def build_memory(s: Settings) -> MyuClient:
    return MyuClient(base_url=s.myu_api_base_url, bot_id=s.myu_bot_id, bot_key=s.myu_bot_key,
                     owner_telegram_id=s.owner_telegram_id, expected_user_id=s.myu_expected_user_id,
                     only_one=s.only_one, timeout=s.myu_http_timeout)


async def check_telegram(bot: Bot, s: Settings) -> int:
    me = await bot.get_me()
    if (me.username or '').casefold() != s.expected_bot_username.lstrip('@').casefold():
        raise ConfigError('BOT_TOKEN принадлежит другому боту, не EXPECTED_BOT_USERNAME')
    if (await bot.get_webhook_info()).url:
        raise ConfigError('У бота включён webhook; long polling не запускаю и webhook не трогаю')
    return me.id


async def check(path: str) -> int:
    """Read-only and free: no message is sent, no paid call is made, nothing is written to memory."""
    failed = False

    def report(name: str, error: str | None = None) -> None:
        nonlocal failed
        failed = failed or error is not None
        print(f'{"FAIL" if error else "OK  "} {name}' + (f': {error}' if error else ''))

    try:
        s, _, prices = load(path)
    except ConfigError as exc:
        report('config', str(exc))
        return EXIT_CONFIG
    report('config')
    try:
        pool = await create_pool(s)
        try:
            await Database(pool).verify()
            report('postgresql')
        finally:
            await pool.close()
    except ConfigError as exc:
        report('postgresql', str(exc))
    except DB_ERRORS as exc:
        report('postgresql', type(exc).__name__)
    bot = Bot(s.bot_token)
    try:
        await check_telegram(bot, s)
        report('telegram')
    except ConfigError as exc:
        report('telegram', str(exc))
    except (TelegramAPIError, OSError, TimeoutError) as exc:
        report('telegram', type(exc).__name__)
    finally:
        await bot.session.close()
    client = build_openai_client(s.openai_api_key)
    try:
        missing = await missing_models(client, used_models(s))
        report(f'openai (модель ответа: {main_model(s).model}, reasoning: {main_model(s).effort})',
               'нет доступа к ' + ', '.join(missing) if missing else None)
    except Exception as exc:
        report('openai', type(exc).__name__)
    finally:
        await client.close()
    try:
        await build_memory(s).check_identity(s.owner_telegram_id)
        report('myu')
    except IdentityBlocked as exc:
        report('myu', f'сессия не совпала с настройками: {exc}')
    except MemoryUnavailable as exc:
        report('myu', f'недоступен: {exc}')
    return 1 if failed else 0


async def run(path: str) -> int:
    asyncio.get_running_loop().set_exception_handler(loop_error)
    s, prompts, prices = load(path)
    pool = await create_pool(s)
    db, bot, client = Database(pool), Bot(s.bot_token), build_openai_client(s.openai_api_key)
    try:
        await db.verify()
        if not await db.lock_single_instance():
            log.error('another instance is already running')
            return EXIT_TEMPORARY
        bot_id = await check_telegram(bot, s)
        try:
            missing = await missing_models(client, used_models(s))
        except Exception as exc:
            log.warning('model check skipped class=%s', type(exc).__name__)
            missing = []
        if missing:
            raise ConfigError('Нет доступа к моделям: ' + ', '.join(missing))
        service = Service(settings=s, prompts=prompts, db=db, bot=bot, bot_id=bot_id, memory=build_memory(s),
                          caller=PaidCaller(client.chat.completions, db, prices))
        for number in (signal.SIGTERM, signal.SIGINT):
            asyncio.get_running_loop().add_signal_handler(number, service.stop)
        await service.recover()
        log.info('started model=%s effort=%s only_one=%s', main_model(s).model, main_model(s).effort, s.only_one)
        polling, delivery = asyncio.create_task(service.poll()), asyncio.create_task(service.delivery.run())
        processing = asyncio.create_task(service.process_loop())
        # Polling and delivery never end by themselves: if one does, stop and let systemd restart.
        done, _ = await asyncio.wait({polling, delivery, processing}, return_when=asyncio.FIRST_COMPLETED)
        crashed = processing not in done
        service.stop()
        polling.cancel()
        await asyncio.gather(polling, return_exceptions=True)
        await processing
        await service.finish_background()
        delivery.cancel()
        await asyncio.gather(delivery, return_exceptions=True)
        if service.offset is not None:
            try:  # confirm committed updates; anything newer stays with Telegram
                await bot.get_updates(offset=service.offset, timeout=0, limit=1, request_timeout=5)
            except (TelegramAPIError, OSError, TimeoutError):
                pass
        log.info('stopped')
        return 1 if crashed else 0
    finally:
        await bot.session.close()
        await client.close()
        await db.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(APP_DIR.parent / 'openaibot.env'))
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    setup_logging()
    try:
        return asyncio.run(check(args.config) if args.check else run(args.config))
    except ConfigError as exc:
        log.critical('configuration: %s', exc)
        return EXIT_CONFIG
    except (*DB_ERRORS, TelegramAPIError) as exc:
        log.critical('start failed class=%s', type(exc).__name__)
        return 1


if __name__ == '__main__':
    sys.exit(main())
