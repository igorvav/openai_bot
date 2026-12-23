-- Repeatable and additive. Run by an administrator: psql -v ON_ERROR_STOP=1 -d openaibot -f 001_init.sql
-- The application role "openaibot" must already exist; it owns nothing and cannot delete rows.
BEGIN;

DO $$
BEGIN
    IF current_database() <> 'openaibot' THEN
        RAISE EXCEPTION 'This migration is only for the database openaibot';
    END IF;
    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname NOT IN ('pg_catalog', 'information_schema')
               AND tablename NOT IN ('user_messages', 'token_usage', 'users')) THEN
        RAISE EXCEPTION 'Database openaibot contains other tables; check its purpose first';
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS public.user_messages (
    id                   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    bot_id               bigint      NOT NULL,
    chat_id              bigint      NOT NULL,
    message_id           bigint      NOT NULL,
    sender_id            bigint      NOT NULL,
    message_text         text        NOT NULL,
    own_words            boolean     NOT NULL DEFAULT true,   -- false: forwarded or sent through an inline bot
    sent_at              timestamptz NOT NULL,                -- Telegram time
    received_at          timestamptz NOT NULL DEFAULT now(),
    event_id             text        NOT NULL UNIQUE CHECK (length(event_id) BETWEEN 1 AND 200),
    processing_state     text        NOT NULL DEFAULT 'received' CHECK (processing_state IN
                             ('received', 'calling', 'answered', 'undelivered', 'failed', 'unknown', 'blocked')),
    processing_attempts  integer     NOT NULL DEFAULT 0,
    vmem_state           text        NOT NULL DEFAULT 'pending' CHECK (vmem_state IN
                             ('pending', 'confirmed', 'conflict', 'rejected')),
    vmem_attempts        integer     NOT NULL DEFAULT 0,
    vmem_next_attempt_at timestamptz DEFAULT now(),
    UNIQUE (bot_id, chat_id, message_id)
);
CREATE INDEX IF NOT EXISTS user_messages_open ON public.user_messages (id) WHERE processing_state = 'received';
CREATE INDEX IF NOT EXISTS user_messages_vmem ON public.user_messages (vmem_next_attempt_at) WHERE vmem_state = 'pending';

CREATE TABLE IF NOT EXISTS public.token_usage (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_message_id     bigint      NOT NULL REFERENCES public.user_messages (id),
    call_type           text        NOT NULL CHECK (call_type IN ('answer', 'facts', 'rewrite')),
    attempt_key         text        NOT NULL UNIQUE,
    model               text        NOT NULL,
    created_at          timestamptz NOT NULL DEFAULT now(),
    input_tokens        bigint CHECK (input_tokens >= 0),
    cached_input_tokens bigint CHECK (cached_input_tokens >= 0),  -- already included in input_tokens
    output_tokens       bigint CHECK (output_tokens >= 0),
    total_tokens        bigint CHECK (total_tokens >= 0),
    cost_usd            numeric(18, 8) CHECK (cost_usd >= 0),
    status              text        NOT NULL DEFAULT 'started' CHECK (status IN
                            ('started', 'ok', 'empty', 'rejected', 'not_sent', 'unknown'))
);
CREATE INDEX IF NOT EXISTS token_usage_message ON public.token_usage (user_message_id);

REVOKE ALL ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON public.user_messages, public.token_usage FROM PUBLIC, openaibot;
GRANT USAGE ON SCHEMA public TO openaibot;
GRANT SELECT, INSERT ON public.user_messages, public.token_usage TO openaibot;
GRANT UPDATE (processing_state, processing_attempts, vmem_state, vmem_attempts, vmem_next_attempt_at)
    ON public.user_messages TO openaibot;
GRANT UPDATE (model, input_tokens, cached_input_tokens, output_tokens, total_tokens, cost_usd, status)
    ON public.token_usage TO openaibot;

COMMIT;
