"""Lasting facts from the owner's own words, linked to the source message."""
from __future__ import annotations

import json
import re

from .memory import FACT_KEY, FACT_TEXT_MAX, ProfileFact

MAX_FACTS = 5
MAX_OUTPUT_TOKENS = 400
TIMEOUT = 20.0
_REMEMBER = re.compile(r'^\s*запомни(?:те)?(?!\w)', re.IGNORECASE)
_FENCE = re.compile(r'^\s*```(?:json)?\s*|\s*```\s*$', re.IGNORECASE)


def is_remember_request(text: str) -> bool:
    return bool(_REMEMBER.match(text))


def facts_messages(instruction: str, text: str, profile: list[ProfileFact]) -> list[dict]:
    known = json.dumps({'profile': [{'key': f.key, 'text': f.text} for f in profile[:100]]}, ensure_ascii=False)
    return [{'role': 'system', 'content': instruction},
            {'role': 'user', 'content': f'Текущий профиль: {known}\n\nСообщение пользователя:\n{text.strip()[:4000]}'}]


def parse_facts(content: str) -> list[dict]:
    """Strict check of the model answer; anything malformed is dropped."""
    try:
        data = json.loads(_FENCE.sub('', content.strip()))
    except ValueError:
        return []
    items = data.get('facts') if isinstance(data, dict) else None
    facts: dict[str, dict] = {}
    for item in items if isinstance(items, list) else []:
        key, text = (item.get('key'), item.get('text')) if isinstance(item, dict) else (None, None)
        if not isinstance(key, str) or not FACT_KEY.match(key) or key in facts or not isinstance(text, str):
            continue
        text = ' '.join(text.split())
        if 1 <= len(text) <= FACT_TEXT_MAX and '\0' not in text and len(facts) < MAX_FACTS:
            facts[key] = {'key': key, 'text': text}
    return list(facts.values())
