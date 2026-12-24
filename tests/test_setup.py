import ast
import logging
import re
import subprocess
import sys
from pathlib import Path

import asyncpg
import pytest

from conftest import ROOT, World, make_settings
from openaibot import context
from openaibot.config import ConfigError, check_base_url, load_pricing, load_prompts, load_settings
from openaibot.db import MIGRATIONS, Database
from openaibot.dialogue_log import check_log_dir
from openaibot.memory import Fragment
from openaibot.models import Usage, check_model_policy, cost_usd, main_model, price_for

EXAMPLE = (ROOT / '.env.example').read_text('utf-8')


def write(tmp_path, text, mode=0o600):
    path = tmp_path / 'bot.env'
    path.write_text(text, 'utf-8')
    path.chmod(mode)
    return path


def test_example_file_matches_settings(tmp_path):
    s = load_settings(write(tmp_path, EXAMPLE))
    assert s.debug and s.only_one and 'EXAMPLE_TOKEN' not in repr(s) and str(s.owner_telegram_id) not in repr(s)


@pytest.mark.parametrize('old,new,expected', [
    ('ALLOWED_TELEGRAM_IDS=1000000002', 'ALLOWED_TELEGRAM_IDS=', 'ALLOWED_TELEGRAM_IDS'),
    ('ALLOWED_TELEGRAM_IDS=1000000002', 'ALLOWED_TELEGRAM_IDS=1,2', 'ALLOWED_TELEGRAM_IDS'),
    ('ALLOWED_TELEGRAM_IDS=1000000002', 'ALLOWED_TELEGRAM_IDS=*', 'ALLOWED_TELEGRAM_IDS'),
    ('ALLOWED_TELEGRAM_IDS=1000000002', 'ALLOWED_TELEGRAM_IDS=0', 'ALLOWED_TELEGRAM_IDS'),
    ('DEBUG=True', 'DEBUG=', 'DEBUG'), ('DEBUG=True', 'DEBUG=False', 'ALLOW_EXPENSIVE_MODEL'),
    ('DB_NAME=openaibot', 'DB_NAME=other', 'DB_NAME'), ('DB_PORT=5432', 'DB_PORTS=5432', 'DB_PORTS'),
    ('https://myu', 'http://myu', 'MYU_API_BASE_URL'), ('LOG_DIR=', 'LOG_DIR=data', 'LOG_DIR'),
])
def test_bad_configuration_stops_the_start(tmp_path, old, new, expected):
    with pytest.raises(ConfigError, match=expected):
        load_settings(write(tmp_path, EXAMPLE.replace(old, new)))


def test_only_one_switch(tmp_path):
    old = EXAMPLE + 'OWNER_NAME=X\nOWNER_GENDER=\nOWNER_APPEAL=ты\nOWNER_LANGUAGE=ru\nSTRUCTURE_ENABLED=true\n'  # keys of the previous version
    assert load_settings(write(tmp_path, old.replace('ONLY_ONE=True\n', ''))).only_one
    everybody = EXAMPLE.replace('ONLY_ONE=True', 'ONLY_ONE=False')
    with pytest.raises(ConfigError, match='MYU_EXPECTED_USER_ID'):
        load_settings(write(tmp_path, everybody))
    own = everybody.replace('MYU_EXPECTED_USER_ID=1000', 'MYU_EXPECTED_USER_ID=1000000002')
    assert not load_settings(write(tmp_path, own)).only_one
    with pytest.raises(ConfigError, match='ONLY_ONE'):
        load_settings(write(tmp_path, EXAMPLE.replace('ONLY_ONE=True', 'ONLY_ONE=maybe')))


def test_log_dir_must_be_writable(tmp_path):
    check_log_dir('')
    check_log_dir(str(tmp_path) + '/')
    closed = tmp_path / 'closed'
    closed.mkdir(mode=0o500)
    for path in (closed, tmp_path / 'missing'):
        with pytest.raises(ConfigError, match='LOG_DIR'):
            check_log_dir(str(path))


def test_open_file_is_refused(tmp_path):
    with pytest.raises(ConfigError, match='0600'):
        load_settings(write(tmp_path, EXAMPLE, 0o640))


def test_model_policy_and_cost():
    prices = load_pricing(ROOT / 'config/pricing.json')
    assert (main_model(make_settings()).model, main_model(make_settings()).effort) == ('gpt-6-luna', 'none')
    with pytest.raises(ConfigError):
        main_model(make_settings(debug=False))
    with pytest.raises(ConfigError):
        check_model_policy(make_settings(facts_model='gpt-6-astra'), prices)
    with pytest.raises(ConfigError):
        check_model_policy(make_settings(facts_model='unknown'), prices)
    luna = price_for('gpt-6-luna-2026-10-01', prices)
    assert luna is prices['gpt-6-luna'] and price_for('gpt-6-luna-pro', prices) is None
    assert str(cost_usd(Usage(1000, 200, 100, 1100, 300), luna)) == '0.00013950'


def test_base_url_is_strict():
    assert check_base_url('https://a.example/api/v1') == 'https://a.example/api/v1/'
    for bad in ('http://a.example/', 'https://u:p@a.example/', 'https://a.example/?x=1', 'https:///x', 'https://a b/'):
        with pytest.raises(ConfigError):
            check_base_url(bad)


async def test_migration_is_repeatable_and_role_is_limited(cluster, pool):
    for migration in MIGRATIONS * 2:
        cluster.psql('openaibot', '-f', str(migration))
    await Database(pool).verify()
    for statement in ('DELETE FROM user_messages', 'TRUNCATE token_usage', "UPDATE user_messages SET message_text='x'",
                      'CREATE TABLE public.extra(id int)', 'DELETE FROM users', "UPDATE users SET name='x'"):
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await pool.execute(statement)


def test_migrations_refuse_another_database(cluster):
    for migration in MIGRATIONS:
        with pytest.raises(subprocess.CalledProcessError):
            cluster.psql('other', '-f', str(migration))


async def test_wrong_database_and_second_instance_are_refused(cluster, pool):
    other = await asyncpg.create_pool(host=cluster.host, user='openaibot', database='other', min_size=1, max_size=1)
    try:
        with pytest.raises(ConfigError):
            await Database(other).verify()
    finally:
        await other.close()
    first, second = Database(pool), Database(pool)
    try:
        assert await first.lock_single_instance() and not await second.lock_single_instance()
    finally:  # a pool cannot be closed while a connection is taken
        await first.release_lock()
        await second.release_lock()
    assert await second.lock_single_instance()
    await second.release_lock()


def test_context_respects_budget_and_keeps_question():
    recall = context.Recall(save='confirmed', search='found',
                            fragments=[Fragment(f'Сведение номер {i} ' + 'слово ' * 40) for i in range(60)])
    prompts = {k: k for k in ('status_intro', 'save_confirmed', 'search_found', 'dates_rule', 'profile_header',
                              'fresh_start')}
    history = [{'role': 'user' if i % 2 == 0 else 'assistant', 'content': f'реплика {i} ' * 60} for i in range(12)]
    result = context.build_prompt(prompts=prompts, system='s', history=history, recall=recall, question='Вопрос?',
                                  fresh_start=False, history_messages=12, memory_tokens=2000, prompt_tokens=3000,
                                  profile_tokens=600)
    assert result.tokens <= 3000 and result.memory_lines > 0 and result.messages[-1]['content'] == 'Вопрос?'


def test_nothing_shown_to_people_or_the_model_mentions_other_projects():
    from openaibot import facts, service
    texts = [v for k, v in vars(service).items() if k.isupper() and isinstance(v, str)] + [context.MEMORY_MARKER]
    texts += load_prompts(ROOT / 'config/prompts.example.toml', private=False).values()
    texts += [m['content'] for m in facts.facts_messages('', '', [])]
    assert 'Утешитель' in service.GREETING
    assert not [t for t in texts if re.search(r'вселенн|myu|universe|владел', t, re.IGNORECASE)]


def test_log_formatter_hides_exception_text():
    import main
    record = logging.LogRecord('x', logging.ERROR, '', 0, 'failed', (), (ValueError, ValueError('private'), None))
    assert main.SafeFormatter('%(message)s').format(record) == 'failed\nexception=ValueError'


def test_source_has_no_other_storage_or_sibling_imports():
    paths = [ROOT / 'main.py', *(ROOT / 'openaibot').glob('*.py')]
    source = '\n'.join(p.read_text('utf-8') for p in paths)
    modules = {name.partition('.')[0] for p in paths for node in ast.walk(ast.parse(p.read_text('utf-8')))
               for name in ([a.name for a in node.names] if isinstance(node, ast.Import)
                            else [node.module] if isinstance(node, ast.ImportFrom) and not node.level else [])}
    assert modules - set(sys.stdlib_module_names) == {'aiogram', 'aiohttp', 'asyncpg', 'dotenv', 'openai', 'openaibot'}
    assert 'sys.path' not in source
    writers = [p.name for p in paths if re.search(r"open\([^)]*['\"][wa]|write_text|write_bytes", p.read_text('utf-8'))]
    assert writers == ['dialogue_log.py']  # only there, and only with LOG_DIR
    assert set(re.findall(r'INSERT INTO (\w+)', source)) == {'users', 'user_messages', 'token_usage'}
