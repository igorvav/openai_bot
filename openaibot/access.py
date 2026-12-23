"""The very first gate: one human owner, one private chat, new messages only."""
from __future__ import annotations

from aiogram.types import Message, Update


def owner_message(update: Update, owner_id: int) -> Message | None:
    """Return the message only when it is the owner's own new message in the private chat."""
    message = update.message
    if message is None or update.event_type != 'message':
        return None
    sender, chat = message.from_user, message.chat
    if (sender is None or sender.is_bot or sender.id != owner_id
            or chat.type != 'private' or chat.id != owner_id or message.sender_chat is not None):
        return None
    return message


def is_own_words(message: Message) -> bool:
    """Forwarded or inline-bot text is kept as sent, but never becomes a fact about the owner."""
    return message.forward_origin is None and message.via_bot is None
