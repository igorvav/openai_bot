"""The very first gate: new messages of people in private chats; who gets answers is decided by the service."""
from __future__ import annotations

from aiogram.types import Message, Update


def private_message(update: Update) -> Message | None:
    """Return the message only when a person wrote it, as themselves, in their private chat with the bot."""
    message = update.message
    if message is None or update.event_type != 'message':
        return None
    sender, chat = message.from_user, message.chat
    if (sender is None or sender.is_bot
            or chat.type != 'private' or chat.id != sender.id or message.sender_chat is not None):
        return None
    return message


def is_own_words(message: Message) -> bool:
    """Forwarded or inline-bot text is kept as sent, but never becomes a fact about the owner."""
    return message.forward_origin is None and message.via_bot is None
