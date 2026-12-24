#!/usr/bin/env bash
# Установка, обновление и откат бота. Запускает root:
#   bash install.sh <каталог установки> <каталог с закрытыми файлами> [ветка или коммит]
# Повторный запуск безопасен: закрытые файлы и данные не перезаписываются.
# Другие службы, базы и pg_hba.conf не меняются. Сервис включается, только если прошла проверка.
set -euo pipefail

REPO=https://github.com/igorvav/openai_bot.git
SVC=openaibot

die() { echo "СТОП: $*" >&2; exit 1; }
as_postgres() { runuser -u postgres -- psql -X -q -v ON_ERROR_STOP=1 "$@"; }

main() {
    [ "$(id -u)" = 0 ] || die "нужен root"
    [ $# -ge 2 ] || die "параметры: <каталог установки> <каталог с закрытыми файлами> [ветка или коммит]"
    local base private ref=${3:-main} app
    base=$(realpath -e "$1"); private=$(realpath -e "$2"); app=$base/app
    [[ $base =~ ^/[A-Za-z0-9._/-]+$ && $base != / ]] || die "неподходящий каталог установки"
    cd /

    echo "== 1. Пользователь"
    id "$SVC" >/dev/null 2>&1 || useradd --system --user-group --no-create-home --home-dir /nonexistent \
        --shell /usr/sbin/nologin "$SVC"
    chown root:"$SVC" "$base"; chmod 0750 "$base"

    echo "== 2. Код"
    if [ -d "$app/.git" ]; then
        [ "$(git -C "$app" remote get-url origin)" = "$REPO" ] || die "в $app другой репозиторий"
        [ -z "$(git -C "$app" status --porcelain)" ] || die "в $app есть локальные правки"
        git -C "$app" rev-parse HEAD > "$base/previous_commit"
        git -C "$app" fetch -q origin
    else
        [ -z "$(ls -A "$app" 2>/dev/null)" ] || die "$app не пуст"
        git clone -q "$REPO" "$app"
    fi
    if git -C "$app" rev-parse -q --verify "origin/$ref" >/dev/null; then ref=origin/$ref; fi
    git -C "$app" checkout -q --detach "$ref"
    chmod -R go-w "$app"
    echo "   коммит $(git -C "$app" rev-parse --short HEAD)"

    echo "== 3. Окружение Python"
    [ -x "$base/.venv/bin/python" ] || python3 -m venv "$base/.venv"
    "$base/.venv/bin/pip" install -q --disable-pip-version-check --require-hashes --only-binary :all: \
        -r "$app/requirements.txt"

    echo "== 4. Закрытые файлы"
    local name
    for name in openaibot.env prompts.toml; do
        if [ ! -e "$base/$name" ]; then
            [ -f "$private/$name" ] || die "нет $private/$name"
            install -o "$SVC" -g "$SVC" -m 0600 "$private/$name" "$base/$name"
        fi
        chown "$SVC:$SVC" "$base/$name"; chmod 0600 "$base/$name"
    done

    # Для LOG_DIR: писать сюда может только служба, читать она и root
    install -d -o "$SVC" -g "$SVC" -m 0700 "$base/data"

    echo "== 5. PostgreSQL"
    [ "$(as_postgres -d postgres -Atc "SELECT 1 FROM pg_roles WHERE rolname='$SVC'")" = 1 ] ||
        as_postgres -d postgres -c "CREATE ROLE $SVC LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS"
    if [ "$(as_postgres -d postgres -Atc "SELECT 1 FROM pg_database WHERE datname='$SVC'")" != 1 ]; then
        as_postgres -d postgres -c "CREATE DATABASE $SVC ENCODING 'UTF8' TEMPLATE template0"
    fi
    local migration
    for migration in "$app"/migrations/*.sql; do as_postgres -d "$SVC" < "$migration"; done
    as_postgres -d postgres -c "REVOKE ALL ON DATABASE $SVC FROM PUBLIC" -c "GRANT CONNECT ON DATABASE $SVC TO $SVC"
    runuser -u "$SVC" -- psql -X -w -d "$SVC" -Atc 'SELECT 1' >/dev/null ||
        echo "   Вход роли $SVC отклонён. Добавь в pg_hba.conf выше запрещающих строк: local $SVC $SVC peer"

    echo "== 6. Служба"
    sed "s|@BASE@|$base|g" "$app/deploy/openaibot.service" > "/etc/systemd/system/$SVC.service"
    chmod 0644 "/etc/systemd/system/$SVC.service"
    systemctl daemon-reload

    echo "== 7. Проверка (бесплатная, ничего не отправляет)"
    if (cd "$app" && runuser -u "$SVC" -- env PYTHONDONTWRITEBYTECODE=1 "$base/.venv/bin/python" "$app/main.py" \
            --config "$base/openaibot.env" --check); then
        systemctl enable -q "$SVC"
        systemctl restart "$SVC"
        sleep 5
        systemctl is-active "$SVC" || die "служба не запустилась: journalctl -u $SVC -n 30"
        echo "Готово: служба работает и включена в автозапуск."
    else
        echo "Служба НЕ изменена. Исправь настройки в $base/openaibot.env и запусти этот скрипт ещё раз."
        exit 2
    fi
}

main "$@"
