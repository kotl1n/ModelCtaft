#!/usr/bin/env bash
# ModelCraft — установка для текущего пользователя (без sudo).
# ModelCraft — per-user install for Linux (no root needed).
#
#   ./install.sh               установить / обновить   (install or update)
#   ./install.sh --uninstall   удалить программу        (remove the app)
#   ./install.sh --uninstall --purge
#                              …и удалить Python-среду и настройки
#                              (also remove the managed Python runtime and settings;
#                               your projects in ~/Documents/ModelCraft are NEVER deleted)
#
# Works both from the release archive (files next to this script) and from a
# source checkout (packaging/linux/install.sh after `cargo build --release`).
#
# Installs:
#   ~/.local/bin/modelcraft
#   ~/.local/share/applications/modelcraft.desktop
#   ~/.local/share/icons/hicolor/{256x256,512x512}/apps/modelcraft.png
#
# Overrides: MODELCRAFT_BIN_DIR (default ~/.local/bin), MODELCRAFT_BINARY (binary to install),
# XDG_DATA_HOME / XDG_CONFIG_HOME are respected.

set -euo pipefail

APP=modelcraft
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Source checkout: packaging/linux/ -> repository root.
REPO_ROOT=""
if [ -f "$SCRIPT_DIR/../../Cargo.toml" ]; then
    REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi

BIN_DIR="${MODELCRAFT_BIN_DIR:-$HOME/.local/bin}"
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
APPS_DIR="$DATA_HOME/applications"
ICONS_DIR="$DATA_HOME/icons/hicolor"

usage() {
    sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

if [ -t 1 ]; then B=$'\033[1m' Y=$'\033[33m' R=$'\033[31m' N=$'\033[0m'; else B="" Y="" R="" N=""; fi
say() { printf '%s==>%s %s\n' "$B" "$N" "$*"; }
warn() { printf '%s[!]%s %s\n' "$Y" "$N" "$*" >&2; }
die() { printf '%s[x]%s %s\n' "$R" "$N" "$*" >&2; exit 1; }

# First existing file from the arguments (empty if none).
first_existing() {
    local f
    for f in "$@"; do
        if [ -n "$f" ] && [ -f "$f" ]; then
            printf '%s\n' "$f"
            return 0
        fi
    done
    return 0
}

refresh_caches() {
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database -q "$APPS_DIR" 2>/dev/null || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1 && [ -d "$ICONS_DIR" ]; then
        gtk-update-icon-cache -q -f -t "$ICONS_DIR" 2>/dev/null || true
    fi
    if command -v kbuildsycoca6 >/dev/null 2>&1; then
        kbuildsycoca6 >/dev/null 2>&1 || true
    elif command -v kbuildsycoca5 >/dev/null 2>&1; then
        kbuildsycoca5 >/dev/null 2>&1 || true
    fi
}

do_install() {
    local bin desktop icon256 icon512
    bin="$(first_existing \
        "${MODELCRAFT_BINARY:-}" \
        "$SCRIPT_DIR/$APP" \
        "${REPO_ROOT:+$REPO_ROOT/target/release/$APP}")"
    desktop="$(first_existing \
        "$SCRIPT_DIR/$APP.desktop" \
        "${REPO_ROOT:+$REPO_ROOT/packaging/linux/$APP.desktop}")"
    icon256="$(first_existing \
        "$SCRIPT_DIR/icons/256x256/$APP.png" \
        "${REPO_ROOT:+$REPO_ROOT/assets/icon-256.png}")"
    icon512="$(first_existing \
        "$SCRIPT_DIR/icons/512x512/$APP.png" \
        "${REPO_ROOT:+$REPO_ROOT/assets/icon.png}")"

    [ -n "$bin" ] || die "Не найден исполняемый файл '$APP'. Соберите его: cargo build --release
    (binary '$APP' not found next to this script or in target/release)"
    [ -n "$desktop" ] || die "Не найден файл $APP.desktop (desktop entry not found)"

    say "Установка ModelCraft в $BIN_DIR"
    mkdir -p "$BIN_DIR" "$APPS_DIR"
    # Copy to a temp name first: replacing a running binary in place fails with ETXTBSY.
    install -m 0755 "$bin" "$BIN_DIR/.$APP.new"
    mv -f "$BIN_DIR/.$APP.new" "$BIN_DIR/$APP"

    # Absolute paths: launchers do not always have ~/.local/bin in PATH.
    sed -e "s|^Exec=$APP|Exec=$BIN_DIR/$APP|" \
        -e "s|^TryExec=$APP|TryExec=$BIN_DIR/$APP|" \
        "$desktop" > "$APPS_DIR/$APP.desktop"
    chmod 0644 "$APPS_DIR/$APP.desktop"

    local installed_icon=0
    if [ -n "$icon256" ]; then
        install -D -m 0644 "$icon256" "$ICONS_DIR/256x256/apps/$APP.png"
        installed_icon=1
    fi
    if [ -n "$icon512" ]; then
        install -D -m 0644 "$icon512" "$ICONS_DIR/512x512/apps/$APP.png"
        installed_icon=1
    fi
    [ "$installed_icon" = 1 ] || warn "Иконка не найдена — ярлык будет без значка (icon not found)"

    refresh_caches

    say "Готово! ModelCraft появится в меню приложений."
    echo "    Запуск из терминала: $BIN_DIR/$APP"
    echo "    Если окно чёрное:    $APP --gl     Проблемы на Wayland: $APP --x11"
    case ":$PATH:" in
        *":$BIN_DIR:"*) ;;
        *) warn "$BIN_DIR нет в PATH. Добавьте в ~/.bashrc или ~/.zshrc:  export PATH=\"$BIN_DIR:\$PATH\"" ;;
    esac
}

do_uninstall() {
    local purge="$1"
    say "Удаление ModelCraft"
    rm -f "$BIN_DIR/$APP" "$APPS_DIR/$APP.desktop"
    rm -f "$ICONS_DIR/256x256/apps/$APP.png" "$ICONS_DIR/512x512/apps/$APP.png"
    refresh_caches

    # Must match src/paths.rs (directories::ProjectDirs on Linux).
    local data_dir="$DATA_HOME/$APP" config_dir="$CONFIG_HOME/$APP"
    if [ "$purge" = 1 ]; then
        for dir in "$data_dir" "$config_dir"; do
            if [ -n "$dir" ] && [ "$dir" != "/" ] && [ -d "$dir" ]; then
                say "Удаляю $dir"
                rm -rf -- "$dir"
            fi
        done
    else
        if [ -d "$data_dir" ] || [ -d "$config_dir" ]; then
            echo "    Python-среда и настройки оставлены (Python runtime and settings kept):"
            [ -d "$data_dir" ] && echo "      $data_dir"
            [ -d "$config_dir" ] && echo "      $config_dir"
            echo "    Чтобы удалить и их:  $0 --uninstall --purge"
        fi
    fi
    echo "    Ваши проекты (папка ModelCraft в «Документах») не тронуты."
    say "ModelCraft удалён."
}

main() {
    local mode=install purge=0
    while [ $# -gt 0 ]; do
        case "$1" in
            --uninstall | -u) mode=uninstall ;;
            --purge) purge=1 ;;
            -h | --help) usage; exit 0 ;;
            *) usage; die "Неизвестный параметр: $1 (unknown option)" ;;
        esac
        shift
    done
    [ "$(id -u)" != 0 ] || warn "Скрипт запущен от root — установка пойдёт в домашнюю папку root. Обычно sudo не нужен."
    if [ "$mode" = uninstall ]; then
        do_uninstall "$purge"
    else
        [ "$purge" = 0 ] || die "--purge используется только вместе с --uninstall"
        do_install
    fi
}

main "$@"
