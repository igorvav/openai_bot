"""Message pipeline: intake -> database -> memory -> model -> Telegram, plus delivery to VMEM.

Texts never go to the journal. Answers, prompts and retrieved memory live only in process memory,
unless the owner sets LOG_DIR (dialogue_log.py).
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import deque
from dataclasses import dataclass

import asyncpg
from aiogram.exceptions import TelegramAPIError
from aiogram.types import Message, Update

from . import context, facts
from .access import is_own_words, private_message
from .config import Settings
from .db import DB_ERRORS, MAX_PROCESSING_ATTEMPTS, Database
from .dialogue_log import DialogueLog, format_prompt
from .memory import MAX_TEXT, IdentityBlocked, MemoryRejected, MemoryUnavailable, MyuClient
from .models import CallFailed, PaidCaller, helper_model, main_model
from .presentation import Sender

log = logging.getLogger('openaibot.service')

GREETING = 'Привет! Я GURU. Помогаю идти к целям и доводить дела до результата. С чего начнём?'
ASK_TEXT = 'Пока я понимаю только текст. Можно рассказать словами.'
UNKNOWN_COMMAND = 'Такой команды нет. Можно просто написать, какое дело сейчас важнее всего.'
BAD_TEXT = 'Не могу принять этот текст: в нём недопустимые символы. Его можно отправить ещё раз без них.'
WAIT_TEXT = 'Готовлю ответ…'
DB_DOWN = 'База данных временно недоступна. Отвечу после восстановления; если ответа не будет, сообщение нужно повторить.'
IDENTITY_ERROR = 'Сейчас я не могу отвечать: нужна проверка настроек на сервере.'
UNKNOWN_RESULT = ('Ответ на это сообщение потерян, а запрос мог быть уже оплачен, поэтому сам я его не повторяю. '
                  'Если ответ нужен, сообщение можно отправить ещё раз.')
MODEL_FAILED = 'Сейчас не удалось получить ответ. Можно попробовать ещё раз немного позже.'

SAVE_WAIT, SEARCH_WAIT, EXTRA_WAIT = 10.0, 35.0, 8.0
PROFILE_CACHE = 300.0
REWRITE_TIMEOUT, REWRITE_OUTPUT = 8.0, 120


MAX_DIALOGUES = 1000


@dataclass
class Dialogue:
    """What the process remembers about one person. Empty after a restart, never shared between people."""
    history: deque
    profile: tuple[float, list] | None = None


class Delivery:
    """Sends messages to VMEM until confirmed. Always the same event ID and the same text."""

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
                failed = set()  # trouble with one person's memory does not hold up the others
                for row in await self._db.due_deliveries():
                    if row['sender_id'] not in failed and await self.deliver(row) == 'pending':
                        failed.add(row['sender_id'])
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
        self.files = DialogueLog(settings.log_dir)
        self._dialogues: dict[int, Dialogue] = {}
        self.offset: int | None = None
        self._waiting: dict[int, int] = {}
        self._wake = asyncio.Event()
        self._stop = asyncio.Event()
        self._background: set[asyncio.Task] = set()

    def answers_to(self, tg_id: int) -> bool:
        return not self.s.only_one or tg_id == self.s.owner_telegram_id

    def dialogue(self, tg_id: int) -> Dialogue:
        found = self._dialogues.pop(tg_id, None) or Dialogue(deque(maxlen=max(12, self.s.history_messages)))
        self._dialogues[tg_id] = found  # the most recent is last
        if len(self._dialogues) > MAX_DIALOGUES:
            del self._dialogues[next(iter(self._dialogues))]
        return found

    # --- intake --------------------------------------------------------------------
    async def intake(self, update: Update) -> None:
        """Register the sender, then commit the text. With ONLY_ONE strangers get no answer and their text is not kept.
        A database error propagates, so Telegram keeps the update."""
        message = private_message(update)
        if message is None:
            return
        sender = message.from_user
        if await self.db.ensure_user(sender.id, self._clean(sender.first_name), self._clean(sender.language_code) or None):
            log.info('user outcome=created')
        if not self.answers_to(sender.id):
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
        # Problems are reported only to the author, and only if the bot talks to this person.
        message = private_message(update)
        author = message.from_user.id if message is not None else 0
        delay, warned = 1, message is None or not self.answers_to(author)
        while True:
            try:
                return await self.intake(update)
            except (asyncpg.DataError, asyncpg.IntegrityConstraintViolationError) as exc:
                log.error('intake outcome=skipped class=%s', type(exc).__name__)
                if not warned:
                    await self.sender.send(author, BAD_TEXT)
                return
            except DB_ERRORS as exc:
                log.error('intake outcome=database_unavailable class=%s', type(exc).__name__)
                if not warned:
                    warned = True
                    await self.sender.send(author, DB_DOWN)
                await self._sleep(delay)
                delay = min(delay * 2, 60)
            except Exception as exc:
                log.error('intake outcome=skipped class=%s', type(exc).__name__)
                return

    # --- processing -----------------------------------------------------------------
    async def recover(self) -> None:
        for row in await self.db.recover():
            if self.answers_to(row['chat_id']):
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
        chat_id, owner = row['chat_id'], row['sender_id']
        if not self.answers_to(owner):  # accepted earlier, before ONLY_ONE was switched on
            await self.db.set_state(row['id'], 'blocked')
            return
        history = self.dialogue(owner).history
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
        await asyncio.to_thread(self.files.write, 'q', row, question)
        try:
            person = await self.db.user(owner)
            if person is None:
                raise LookupError('no such user')
            recall = await self._recall(row, question, save)
            prompt = context.build_prompt(
                prompts=self.prompts, system=self._system(person), history=list(history), recall=recall,
                question=question, fresh_start=not history, history_messages=self.s.history_messages,
                memory_tokens=self.s.memory_tokens, prompt_tokens=self.s.prompt_tokens,
                profile_tokens=self.s.profile_tokens)
            log.info('context row=%d save=%s search=%s found=%d memory_lines=%d profile=%d history=%d '
                     'tokens_estimate=%d', row['id'], recall.save, recall.search, len(recall.fragments),
                     prompt.memory_lines, len(recall.profile), len(history),
                     prompt.tokens)
            await asyncio.to_thread(self.files.write, 'p', row,
                                    format_prompt(prompt.messages, main_model(self.s).model))
            answer = await self.caller.complete(row['id'], row['event_id'], 'answer', main_model(self.s),
                                                prompt.messages)
        except IdentityBlocked:
            await self._close(row, 'blocked', IDENTITY_ERROR)
            return
        except CallFailed as exc:
            history.append({'role': 'user', 'content': question})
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
        history.append({'role': 'user', 'content': question})
        history.append({'role': 'assistant', 'content': answer})
        await self._close(row, 'answered', answer)
        if self.s.facts_enabled and row['own_words'] and len(question) > self.s.facts_min_chars:
            self._track(asyncio.create_task(self._extract_facts(row, save, recall.profile)))

    def _track(self, task: asyncio.Task) -> None:
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _system(self, person) -> str:
        """Personal data come only from the table, read for every message, so manual edits work at once."""
        return context.system_prompt(self.prompts, name=' '.join(person['name'].split())[:64], gender=person['gender'],
                                     appeal=person['appeal'], language=person['language'][:35])

    async def _close(self, row, state: str, text: str) -> None:
        delivered = await self.sender.deliver(row['chat_id'], self._waiting.pop(row['id'], None), text)
        if state == 'answered' and not delivered:
            state = 'undelivered'
        log.info('processing row=%d state=%s', row['id'], state)
        await asyncio.to_thread(self.files.write, 'a', row, text if state == 'answered' else f'[{state}]\n{text}')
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
            history = list(self.dialogue(owner).history)[-self.s.history_messages:] if self.s.history_messages else []
            queries = [context.clip(question, self.s.conversation_query_chars)]
            if self.s.conversation_search and history:
                extra = await self._rewrite(row, question, history) or context.conversation_query(
                    question, history, self.s.conversation_query_chars)
                if extra:
                    queries.append(extra)
            searches = [self._limited(self.memory.search(owner, q, self.s.memory_top_k, self.s.memory_max_chars),
                                      SEARCH_WAIT) for q in queries]
            profile, *found = await asyncio.gather(self._load_profile(owner), *searches)
            recall.profile = profile or []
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
        dialogue = self.dialogue(owner)
        if dialogue.profile and dialogue.profile[0] > time.monotonic():
            return dialogue.profile[1]
        profile = await self._limited(self.memory.profile(owner), EXTRA_WAIT)
        if profile is not None:
            dialogue.profile = (time.monotonic() + PROFILE_CACHE, profile)
        return profile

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
                self.dialogue(row['sender_id']).profile = None
            log.info('facts row=%d count=%d', row['id'], len(found))
        except Exception as exc:
            log.warning('facts row=%d class=%s', row['id'], type(exc).__name__)
