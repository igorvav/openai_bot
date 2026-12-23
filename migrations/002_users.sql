-- Repeatable and additive. Applied after 001_init.sql.
-- One row per person who has written to the bot in a private chat. The row itself gives no access to answers.
BEGIN;

DO $$
BEGIN
    IF current_database() <> 'openaibot' THEN
        RAISE EXCEPTION 'This migration is only for the database openaibot';
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS public.users (
    user_id    int8 GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_tg_id int8        NOT NULL UNIQUE CHECK (user_tg_id > 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    name       text        NOT NULL,                      -- first name in Telegram
    gender     text        NOT NULL DEFAULT 'мужской' CHECK (gender IN ('мужской', 'женский')),
    appeal     text        NOT NULL DEFAULT 'вы' CHECK (appeal IN ('ты', 'вы')),
    language   text        NOT NULL DEFAULT 'ru'          -- language code from Telegram
);

REVOKE ALL ON public.users FROM PUBLIC, openaibot;
GRANT SELECT, INSERT ON public.users TO openaibot;

COMMIT;
