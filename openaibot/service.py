"""Message pipeline: intake -> database -> memory -> model -> Telegram, plus delivery to VMEM.

Texts are never logged. Answers, prompts and retrieved memory live only in process memory.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import deque

import asyncpg
from aiogram.exceptions import TelegramAPIError
from aiogram.types import Message, Update

from . import context, facts
from .access import is_own_words, private_message
from .config import Settings
from .db import DB_ERRORS, MAX_PROCESSING_ATTEMPTS, Database
from .memory import MAX_TEXT, IdentityBlocked, MemoryRejected, MemoryUnavailable, MyuClient
from .models import CallFailed, PaidCaller, helper_model, main_model
from .presentation import Sender

log = logging.getLogger('openaibot.service')

GREETING = 'Привет! Это диалог с твоей Личной Вселенной. Напиши вопрос или мысль.'
ASK_TEXT = 'Напиши свой вопрос текстом.'
UNKNOWN_COMMAND = 'Такой команды нет. Просто напиши вопрос.'
BAD_TEXT = 'Не могу принять этот текст: в нём недопустимые символы. Отправь его ещё раз без них.'
WAIT_TEXT = 'Готовлю ответ…'
DB_DOWN = 'База данных временно недоступна. Отвечу после восстановления; если ответа не будет, повтори вопрос.'
IDENTITY_ERROR = 'Личность MYU не подтверждена, поэтому ответы и память остановлены. Нужна проверка настроек на сервере.'
UNKNOWN_RESULT = ('Ответ на это сообщение потерян, а запрос мог быть уже оплачен, поэтому сам я его не повторяю. '
                  'Если ответ нужен, отправь вопрос ещё раз.')
MODEL_FAILED = 'Сейчас не удалось получить ответ. Попробуй ещё раз немного позже.'

SAVE_WAIT, SEARCH_WAIT, EXTRA_WAIT = 10.0, 35.0, 8.0
PROFILE_CACHE = 300.0
REWRITE_TIMEOUT, REWRITE_OUTPUT = 8.0, 120


class Delivery:
    """Sends owner messages to VMEM until confirmed. Always the same event ID and the same text."""

    def __init__(self, db: Database, memory: MyuClient):
        self._db, self._memory = db, memory
        self._lock = asyncio.Lock()

    async def deliver(self, row) -> str:
        """Current state after one attempt: confirmed, pending, conflict or rejected."""
        async with self._lock:
            try:
                state = await self._db.delivery_state(row['id'])
                if state != 'pending':
                    return state
                delay = 0.0
                try:
                    await self._memory.save(row['sender_id'], row['event_id'], row['message_text'])
                    state = 'confirmed'
                except MemoryRejected as exc:
                    # Never repeated under another ID.
                    state = 'conflict' if exc.conflict else 'rejected'
                except MemoryUnavailable:
                    delay = min(30 * 2 ** min(row['vmem_attempts'], 7), 3600) * random.uniform(0.8, 1.2)
                except IdentityBlocked:
                    delay = 3600.0
                await self._db.delivery_result(row['id'], state, delay)
                log.log(logging.INFO if state == 'confirmed' else logging.WARNING, 'vmem row=%d state=%s attempts=%d',
                        row['id'], state, row['vmem_attempts'] + 1)
                return state
            except DB_ERRORS as exc:
                # The row stays pending; a repeated save is answered with "duplicate".
                log.warning('vmem row=%d database class=%s', row['id'], type(exc).__name__)
                return 'pending'

    async def run(self, interval: float = 15.0) -> None:
        while True:
            try:
                for row in await self._db.due_deliveries():
                    if await self.deliver(row) == 'pending':
                        break
            except DB_ERRORS as exc:
                log.warning('vmem loop database class=%s', type(exc).__name__)
            await asyncio.sleep(interval)


class Service:
    def __init__(self, *, settings: Settings, prompts: dict[str, str], db: Database, bot, bot_id: int,
                 memory: MyuClient, caller: PaidCaller, sleep=asyncio.sleep):
        self.s, self.prompts, self.db, self.bot, self.bot_id = settings, prompts, db, bot, bot_id
        self.memory, self.caller, self._sleep = memory, caller, sleep
        self.sender = Sender(bot, sleep=sleep)
        self.delivery = Delivery(db, memory)
        # The recent dialogue exists only here and is empty after a restart.
        self.history: deque[dict] = deque(maxlen=max(12, settings.history_messages))
        self.language = settings.owner_language
        self.offset: int | None = None
        self._profile: tuple[float, list] | None = None
        self._waiting: dict[int, int] = {}
        self._wake = asyncio.Event()
        self._stop = asyncio.Event()
        self._background: set[asyncio.Task] = set()

    # --- intake --------------------------------------------------------------------
    async def intake(self, update: Update) -> None:
        """Register the sender, then commit the owner's text; strangers get no answer and their text is not kept.
        A database error propagates, so Telegram keeps the update."""
        message = private_message(update)
        if message is None:
            return
        sender = message.from_user
        if await self.db.ensure_user(sender.id, self._clean(sender.first_name), self._clean(sender.language_code) or None):
            log.info('user outcome=created')
        if sender.id != self.s.owner_telegram_id:
            return
        chat_id = message.chat.id
        text = message.text if message.text is not None else message.caption
        if text is None or not text.strip():
            if self._is_content(message):
                await self.sender.send(chat_id, ASK_TEXT)
            return
        if text.lstrip().startswith('/'):
            command = text.split()[0].partition('@')[0]
            await self.sender.send(chat_id, GREETING if command == '/start' else UNKNOWN_COMMAND)
            return
        if not self._storable(text):
            await self.sender.send(chat_id, BAD_TEXT)
            return
        self.language = message.from_user.language_code or self.s.owner_language
        event_id = f'{self.s.myu_bot_id}:telegram:{self.bot_id}:chat:{chat_id}:message:{message.message_id}'
        created = await self.db.store_message(
            bot_id=self.bot_id, chat_id=chat_id, message_id=message.message_id, sender_id=message.from_user.id,
            text=text, sent_at=message.date, event_id=event_id, own_words=is_own_words(message))
        log.info('intake outcome=%s', 'stored' if created else 'repeated')
        self._wake.set()

    @staticmethod
    def _clean(value: str | None) -> str:
        """Profile text that PostgreSQL always accepts."""
        return (value or '').replace('\0', '').encode('utf-8', 'ignore').decode('utf-8').strip()

    @staticmethod
    def _is_content(message: Message) -> bool:
        return any(getattr(message, name, None) is not None for name in (
            'photo', 'video', 'document', 'audio', 'voice', 'video_note', 'animation', 'sticker', 'location',
            'contact', 'venue', 'poll', 'dice', 'story', 'paid_media'))

    @staticmethod
    def _storable(text: str) -> bool:
        try:
            text.encode('utf-8')
        except UnicodeEncodeError:
            return False
        return '\0' not in text and len(text) <= MAX_TEXT

    async def poll(self) -> None:
        """Long polling. The offset moves only after the update is committed."""
        while True:
            try:
                updates = await self.bot.get_updates(offset=self.offset, timeout=30, limit=20,
                                                     allowed_updates=['message'], request_timeout=45)
            except (TelegramAPIError, OSError, TimeoutError) as exc:
                log.warning('polling class=%s', type(exc).__name__)
                await self._sleep(5)
                continue
            for update in updates:
                await self._commit(update)
                self.offset = update.update_id + 1

    async def _commit(self, update: Update) -> None:
        # Only the owner is told about problems, and only about the owner's own message.
        message = private_message(update)
        delay, warned = 1, message is None or message.from_user.id != self.s.owner_telegram_id
        while True:
            try:
                return await self.intake(update)
            except (asyncpg.DataError, asyncpg.IntegrityConstraintViolationError) as exc:
                log.error('intake outcome=skipped class=%s', type(exc).__name__)
                if not warned:
                    await self.sender.send(self.s.owner_telegram_id, BAD_TEXT)
                return
            except DB_ERRORS as exc:
                log.error('intake outcome=database_unavailable class=%s', type(exc).__name__)
                if not warned:
                    warned = True
                    await self.sender.send(self.s.owner_telegram_id, DB_DOWN)
                await self._sleep(delay)
                delay = min(delay * 2, 60)
            except Exception as exc:
                log.error('intake outcome=skipped class=%s', type(exc).__name__)
                return

    # --- processing -----------------------------------------------------------------
    async def recover(self) -> None:
        for row in await self.db.recover():
            await self.sender.send(row['chat_id'], UNKNOWN_RESULT, reply_to=row['message_id'])

    async def process_loop(self) -> None:
        """One message at a time, in the order of arrival."""
        while not self._stop.is_set():
            self._wake.clear()
            try:
                row = await self.db.next_message()
                if row is not None:
                    await self.process(row)
                    continue
            except DB_ERRORS as exc:
                log.error('processing outcome=database_unavailable class=%s', type(exc).__name__)
                await self._sleep(5)
                continue
            try:
                await asyncio.wait_for(self._wake.wait(), 30)
            except TimeoutError:
                pass

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    async def finish_background(self, timeout: float = 25) -> None:
        if self._background:
            await asyncio.wait(set(self._background), timeout=timeout)

    async def process(self, row) -> None:
        chat_id = row['chat_id']
        if row['processing_attempts'] > MAX_PROCESSING_ATTEMPTS:
            await self._close(row, 'failed', MODEL_FAILED)
            return
        if row['id'] not in self._waiting:
            waiting = await self.sender.send(chat_id, WAIT_TEXT)
            if waiting is not None:
                self._waiting[row['id']] = waiting.message_id
        save = asyncio.create_task(self.delivery.deliver(row))
        self._track(save)
        question = row['message_text'].strip()
        try:
            recall = await self._recall(row, question, save)
            prompt = context.build_prompt(
                prompts=self.prompts, system=self._system(), history=list(self.history), recall=recall,
                question=question, fresh_start=not self.history, history_messages=self.s.history_messages,
                memory_tokens=self.s.memory_tokens, prompt_tokens=self.s.prompt_tokens,
                profile_tokens=self.s.profile_tokens, structure_bytes=self.s.structure_bytes)
            log.info('context row=%d save=%s search=%s found=%d memory_lines=%d profile=%d structure=%s history=%d '
                     'tokens_estimate=%d', row['id'], recall.save, recall.search, len(recall.fragments),
                     prompt.memory_lines, len(recall.profile), recall.structure is not None, len(self.history),
                     prompt.tokens)
            answer = await self.caller.complete(row['id'], row['event_id'], 'answer', main_model(self.s),
                                                prompt.messages)
        except IdentityBlocked:
            await self._close(row, 'blocked', IDENTITY_ERROR)
            return
        except CallFailed as exc:
            self._remember('user', question)
            lost = exc.outcome in ('unknown', 'not_allowed')
            await self._close(row, 'unknown' if lost else 'failed', UNKNOWN_RESULT if lost else MODEL_FAILED)
            return
        except DB_ERRORS:
            # No ledger row, no paid call. The message stays in the queue and reuses its waiting message.
            if not await self.sender.deliver(chat_id, self._waiting.get(row['id']), DB_DOWN):
                self._waiting.pop(row['id'], None)
            raise
        except Exception as exc:
            log.error('processing row=%d class=%s', row['id'], type(exc).__name__)
            await self._close(row, 'failed', MODEL_FAILED)
            return
        self._remember('user', question)
        self._remember('assistant', answer)
        await self._close(row, 'answered', answer)
        if self.s.facts_enabled and row['own_words'] and len(question) > self.s.facts_min_chars:
            self._track(asyncio.create_task(self._extract_facts(row, save, recall.profile)))

    def _track(self, task: asyncio.Task) -> None:
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _remember(self, role: str, content: str) -> None:
        self.history.append({'role': role, 'content': content})

    def _system(self) -> str:
        return context.system_prompt(self.prompts, name=self.s.owner_name, gender=self.s.owner_gender,
                                     appeal=self.s.owner_appeal, language=self.language)

    async def _close(self, row, state: str, text: str) -> None:
        delivered = await self.sender.deliver(row['chat_id'], self._waiting.pop(row['id'], None), text)
        if state == 'answered' and not delivered:
            state = 'undelivered'
        log.info('processing row=%d state=%s', row['id'], state)
        for delay in (1, 5, None):
            try:
                await self.db.set_state(row['id'], state)
                return
            except DB_ERRORS as exc:
                log.error('state row=%d class=%s', row['id'], type(exc).__name__)
                if delay is not None:
                    await self._sleep(delay)

    # --- memory ---------------------------------------------------------------------
    async def _recall(self, row, question: str, save: asyncio.Task) -> context.Recall:
        """Everything memory can give this turn. Unavailable parts are reported honestly."""
        recall, owner = context.Recall(), row['sender_id']
        try:
            await self.memory.check_identity(owner)
            available = True
        except MemoryUnavailable:
            available = False
        if available:
            history = list(self.history)[-self.s.history_messages:] if self.s.history_messages else []
            queries = [context.clip(question, self.s.conversation_query_chars)]
            if self.s.conversation_search and history:
                extra = await self._rewrite(row, question, history) or context.conversation_query(
                    question, history, self.s.conversation_query_chars)
                if extra:
                    queries.append(extra)
            searches = [self._limited(self.memory.search(owner, q, self.s.memory_top_k, self.s.memory_max_chars),
                                      SEARCH_WAIT) for q in queries]
            profile, structure, *found = await asyncio.gather(
                self._load_profile(owner), self._load_structure(owner), *searches)
            recall.profile, recall.structure = profile or [], structure
            recall.fragments = context.merge_fragments(
                found[0] or [], (found[1] if len(found) > 1 else None) or [], self.s.memory_top_k)
            recall.search = 'found' if recall.fragments else ('failed' if None in found else 'empty')
        await asyncio.wait({save}, timeout=SAVE_WAIT)
        state = save.result() if save.done() else 'pending'
        recall.save = {'confirmed': 'confirmed', 'pending': 'pending'}.get(state, 'rejected')
        return recall

    @staticmethod
    async def _limited(request, timeout: float):
        """The result, or None when memory did not answer. Identity errors stop the whole turn."""
        try:
            return await asyncio.wait_for(request, timeout)
        except (MemoryUnavailable, MemoryRejected, TimeoutError):
            return None

    async def _load_profile(self, owner: int):
        if self._profile and self._profile[0] > time.monotonic():
            return self._profile[1]
        profile = await self._limited(self.memory.profile(owner), EXTRA_WAIT)
        if profile is not None:
            self._profile = (time.monotonic() + PROFILE_CACHE, profile)
        return profile

    async def _load_structure(self, owner: int):
        return await self._limited(self.memory.structure(owner), EXTRA_WAIT) if self.s.structure_enabled else None

    # --- helper model calls ------------------------------------------------------------
    async def _rewrite(self, row, question: str, history: list[dict]) -> str | None:
        if not self.s.query_rewrite or not context.is_short(question, self.s.rewrite_max_words):
            return None
        try:
            text = await self.caller.complete(
                row['id'], row['event_id'], 'rewrite', helper_model(self.s.rewrite_model, REWRITE_TIMEOUT),
                context.rewrite_messages(self.prompts['rewrite_instruction'], question, history),
                max_output=REWRITE_OUTPUT)
        except CallFailed:
            return None
        return context.clip(text.strip('"«»'), self.s.conversation_query_chars) or None

    async def _extract_facts(self, row, save: asyncio.Task, profile: list) -> None:
        """Only the owner's own words, only after VMEM confirmed the source message."""
        try:
            if await save != 'confirmed':
                return
            answer = await self.caller.complete(
                row['id'], row['event_id'], 'facts', helper_model(self.s.facts_model, facts.TIMEOUT),
                facts.facts_messages(self.prompts['facts_instruction'], row['message_text'], profile),
                max_output=facts.MAX_OUTPUT_TOKENS)
            found = facts.parse_facts(answer)
            if found:
                said_at = row['sent_at'].replace(microsecond=0).isoformat()
                await self.memory.save_facts(
                    row['sender_id'], [{**f, 'event_id': row['event_id'], 'said_at': said_at} for f in found],
                    facts.is_remember_request(row['message_text']))
                self._profile = None
            log.info('facts row=%d count=%d', row['id'], len(found))
        except Exception as exc:
            log.warning('facts row=%d class=%s', row['id'], type(exc).__name__)
