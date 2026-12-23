"""PostgreSQL access: exactly three tables: users, incoming messages, token usage."""
from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

import asyncpg

from .config import ConfigError, Settings

MIGRATIONS = sorted((Path(__file__).resolve().parents[1] / 'migrations').glob('*.sql'))
TABLES = {'users', 'user_messages', 'token_usage'}
DB_ERRORS = (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError)
MAX_PROCESSING_ATTEMPTS = 3
_LOCK_KEY = 0x6F70656E616962  # one polling process per database


async def create_pool(s: Settings) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        host=s.db_host, port=s.db_port, database=s.db_name, user=s.db_user, password=s.db_password or None,
        min_size=1, max_size=5, command_timeout=15, timeout=10,
        server_settings={'application_name': 'openaibot', 'timezone': 'UTC'})


class Database:
    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool
        self._lock_connection = None

    async def verify(self) -> None:
        """Refuse to work with another database, another schema or a privileged role."""
        async with self.pool.acquire() as c:
            if await c.fetchval('SELECT current_database()') != 'openaibot':
                raise ConfigError('Подключение не к базе openaibot')
            tables = {r['tablename'] for r in await c.fetch(
                "SELECT tablename FROM pg_tables WHERE schemaname NOT IN ('pg_catalog','information_schema')")}
            if tables != TABLES:
                raise ConfigError('Схема базы openaibot не совпадает с миграцией')
            if await c.fetchval('SELECT rolsuper OR rolcreatedb OR rolcreaterole OR rolbypassrls '
                                'FROM pg_roles WHERE rolname=current_user'):
                raise ConfigError('У роли приложения лишние права')

    async def lock_single_instance(self) -> bool:
        self._lock_connection = await self.pool.acquire()
        return await self._lock_connection.fetchval('SELECT pg_try_advisory_lock($1)', _LOCK_KEY)

    async def release_lock(self) -> None:
        if self._lock_connection is not None:
            await self.pool.release(self._lock_connection)  # the reset of the session drops the lock
            self._lock_connection = None

    async def close(self) -> None:
        await self.release_lock()
        try:
            await asyncio.wait_for(self.pool.close(), 10)
        except TimeoutError:
            self.pool.terminate()

    # --- users -----------------------------------------------------------------
    async def ensure_user(self, tg_id: int, name: str, language: str | None) -> bool:
        """Create an unknown user; an existing row is never changed. Other columns take the table defaults."""
        return await self.pool.fetchval(
            '''INSERT INTO users(user_tg_id, name, language) SELECT $1, $2, COALESCE($3, 'ru')
               WHERE NOT EXISTS (SELECT 1 FROM users WHERE user_tg_id=$1)
               ON CONFLICT (user_tg_id) DO NOTHING RETURNING user_id''', tg_id, name, language) is not None

    async def user(self, tg_id: int) -> asyncpg.Record | None:
        return await self.pool.fetchrow('SELECT name, gender, appeal, language FROM users WHERE user_tg_id=$1', tg_id)

    # --- incoming messages ---------------------------------------------------
    async def store_message(self, *, bot_id: int, chat_id: int, message_id: int, sender_id: int, text: str,
                            sent_at: datetime, event_id: str, own_words: bool) -> bool:
        """True for a new message, False for a repeated update."""
        return await self.pool.fetchval(
            '''INSERT INTO user_messages(bot_id, chat_id, message_id, sender_id, message_text, sent_at, event_id, own_words)
               VALUES($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT (bot_id, chat_id, message_id) DO NOTHING RETURNING id''',
            bot_id, chat_id, message_id, sender_id, text, sent_at, event_id, own_words) is not None

    async def next_message(self) -> asyncpg.Record | None:
        return await self.pool.fetchrow(
            '''UPDATE user_messages SET processing_attempts = processing_attempts + 1
               WHERE id = (SELECT id FROM user_messages WHERE processing_state='received' ORDER BY id LIMIT 1)
               RETURNING *''')

    async def set_state(self, row_id: int, state: str) -> None:
        await self.pool.execute('UPDATE user_messages SET processing_state=$2 WHERE id=$1', row_id, state)

    async def recover(self) -> list[asyncpg.Record]:
        """After a restart: calls that may have reached the provider are never repeated."""
        async with self.pool.acquire() as c, c.transaction():
            await c.execute("UPDATE token_usage SET status='unknown' WHERE status='started'")
            return await c.fetch("UPDATE user_messages SET processing_state='unknown' "
                                 "WHERE processing_state='calling' RETURNING id, chat_id, message_id")

    # --- paid calls ----------------------------------------------------------
    async def begin_call(self, row_id: int, kind: str, attempt_key: str, model: str) -> bool:
        """Commit "about to pay" before the request. False means this attempt already happened."""
        async with self.pool.acquire() as c, c.transaction():
            if kind == 'answer' and not await c.fetchval(
                    "UPDATE user_messages SET processing_state='calling' "
                    "WHERE id=$1 AND processing_state IN ('received','calling') RETURNING id", row_id):
                return False
            return await c.fetchval(
                '''INSERT INTO token_usage(user_message_id, call_type, attempt_key, model)
                   VALUES($1,$2,$3,$4) ON CONFLICT (attempt_key) DO NOTHING RETURNING id''',
                row_id, kind, attempt_key, model) is not None

    async def finish_call(self, attempt_key: str, status: str, usage, cost, model: str | None) -> None:
        await self.pool.execute(
            '''UPDATE token_usage SET status=$2, input_tokens=$3, cached_input_tokens=$4, output_tokens=$5,
                      total_tokens=$6, cost_usd=$7, model=COALESCE($8, model) WHERE attempt_key=$1''',
            attempt_key, status, usage.input, usage.cached, usage.output, usage.total, cost, model)

    # --- delivery to VMEM ----------------------------------------------------
    async def due_deliveries(self, limit: int = 20) -> list[asyncpg.Record]:
        return await self.pool.fetch(
            '''SELECT * FROM user_messages WHERE vmem_state='pending' AND vmem_next_attempt_at <= now()
               ORDER BY id LIMIT $1''', limit)

    async def delivery_state(self, row_id: int) -> str:
        return await self.pool.fetchval('SELECT vmem_state FROM user_messages WHERE id=$1', row_id)

    async def delivery_result(self, row_id: int, state: str, retry_after: float = 0) -> None:
        await self.pool.execute(
            '''UPDATE user_messages SET vmem_state=$2, vmem_attempts=vmem_attempts+1,
                      vmem_next_attempt_at = CASE WHEN $2='pending' THEN now() + make_interval(secs => $3) END
               WHERE id=$1''', row_id, state, float(retry_after))
