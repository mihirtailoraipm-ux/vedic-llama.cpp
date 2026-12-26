#!/usr/bin/env bash
# benchmarks/run-safe-iteration.sh
#
# Strict per-iteration safety wrapper for heavy local LLM benchmarks:
#   1. Waits if a matching scheduled cron job is already executing.
#   2. Snapshots the user's crontab + SHA-256 and installs an EXIT/INT/TERM/HUP trap
#      BEFORE modifying anything.
#   3. Pauses ONLY crontab lines matching --cron-pattern (leaving all other entries intact).
#   4. Unloads resident Ollama models cleanly so unified RAM / GPU VRAM is free.
#   5. Records pre/post swap and disk telemetry around the wrapped command.
#   6. Always restores the exact crontab on exit (even on crash, timeout, or SIGTERM)
#      and asserts byte-for-byte SHA-256 identity.
#
# Usage:
#   ./benchmarks/run-safe-iteration.sh --cron-pattern "my_job/run_cron.sh" -- <command...>

set -euo pipefail

CRON_PATTERN="${VEDIC_CRON_PATTERN:-}"
UNLOAD_OLLAMA=1
WAIT_MAX_S=600

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cron-pattern)
            CRON_PATTERN="${2:-}"
            shift 2
            ;;
        --no-ollama-unload)
            UNLOAD_OLLAMA=0
            shift
            ;;
        --wait-max)
            WAIT_MAX_S="${2:-600}"
            shift 2
            ;;
        --)
            shift
            break
            ;;
        -h|--help)
            sed -n '2,20p' "$0"
            exit 0
            ;;
        *)
            break
            ;;
    esac
done

if [[ $# -eq 0 ]]; then
    echo "[GUARD][ERROR] No command specified after options / --" >&2
    exit 2
fi

CRON_BAK=""
HAD_CRONTAB=0
PRE_SHA=""
CRON_MODIFIED=0
CHILD_PID=""

sha_of_crontab() {
    local content
    if content="$(crontab -l 2>/dev/null)"; then
        printf '%s\n' "$content" | shasum -a 256 | awk '{print $1}'
    else
        echo "NONE"
    fi
}

log_telemetry() {
    local phase="$1"
    echo "[GUARD][${phase}] time=$(date '+%Y-%m-%d %H:%M:%S %Z')"
    if command -v sysctl >/dev/null 2>&1; then
        local swap
        swap="$(sysctl -n vm.swapusage 2>/dev/null || true)"
        [[ -n "$swap" ]] && echo "[GUARD][${phase}] swap=${swap}"
    fi
    df -h / | awk 'NR==2 {printf "[GUARD]['"$phase"'] disk_avail=%s used=%s cap=%s\n", $4, $3, $5}'
}

restore_cron() {
    local exit_code=$?
    trap - EXIT INT TERM HUP
    if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill -TERM "$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
    fi
    if [[ "$CRON_MODIFIED" -eq 1 ]]; then
        if [[ "$HAD_CRONTAB" -eq 1 && -n "$CRON_BAK" && -f "$CRON_BAK" ]]; then
            crontab "$CRON_BAK"
            local post_sha
            post_sha="$(sha_of_crontab)"
            if [[ "$post_sha" == "$PRE_SHA" ]]; then
                echo "[GUARD] CRONTAB_RESTORED_IDENTICAL=OK sha256=${post_sha}"
            else
                echo "[GUARD][CRITICAL] Crontab SHA-256 mismatch! pre=${PRE_SHA} post=${post_sha} backup=${CRON_BAK}" >&2
                exit 99
            fi
        fi
    fi
    if [[ -n "$CRON_BAK" && -f "$CRON_BAK" ]]; then
        rm -f "$CRON_BAK"
    fi
    log_telemetry "POST"
    echo "[GUARD] iteration_exit_code=${exit_code}"
    exit "$exit_code"
}

trap restore_cron EXIT INT TERM HUP

# 1. Wait if a matching cron job is currently running
if [[ -n "$CRON_PATTERN" ]]; then
    waited=0
    while pgrep -f "$CRON_PATTERN" >/dev/null 2>&1; do
        if [[ "$waited" -ge "$WAIT_MAX_S" ]]; then
            echo "[GUARD][ERROR] Active job matching '${CRON_PATTERN}' still running after ${WAIT_MAX_S}s; aborting safely." >&2
            exit 3
        fi
        echo "[GUARD] Active cron job matching '${CRON_PATTERN}' detected; waiting 5s..."
        sleep 5
        waited=$((waited + 5))
    done

    # 2. Snapshot crontab + SHA-256 BEFORE modifying anything
    CRON_BAK="$(mktemp /tmp/vedic_cron_backup.XXXXXX)"
    chmod 600 "$CRON_BAK"
    if crontab -l > "$CRON_BAK" 2>/dev/null; then
        HAD_CRONTAB=1
        PRE_SHA="$(sha_of_crontab)"
        if grep -qF "$CRON_PATTERN" "$CRON_BAK"; then
            CRON_PAUSED="$(mktemp /tmp/vedic_cron_paused.XXXXXX)"
            chmod 600 "$CRON_PAUSED"
            grep -vF "$CRON_PATTERN" "$CRON_BAK" > "$CRON_PAUSED" || true
            if [[ -s "$CRON_PAUSED" ]]; then
                crontab "$CRON_PAUSED"
            else
                crontab -r 2>/dev/null || crontab /dev/null
            fi
            rm -f "$CRON_PAUSED"
            CRON_MODIFIED=1
            if crontab -l 2>/dev/null | grep -qF "$CRON_PATTERN"; then
                echo "[GUARD][ERROR] Failed to pause pattern '${CRON_PATTERN}' in crontab." >&2
                exit 4
            fi
            echo "[GUARD] CRON_PAUSED=OK pattern='${CRON_PATTERN}' pre_sha256=${PRE_SHA}"
        else
            echo "[GUARD] Pattern '${CRON_PATTERN}' not found in crontab; nothing to pause."
        fi
    else
        echo "[GUARD] No existing user crontab found."
    fi
fi

# 3. Unload any resident Ollama models so unified RAM / Metal VRAM is 100% free
if [[ "$UNLOAD_OLLAMA" -eq 1 ]] && command -v ollama >/dev/null 2>&1; then
    mapfile_models="$(ollama ps 2>/dev/null | awk 'NR>1 && NF>0 {print $1}' || true)"
    if [[ -n "$mapfile_models" ]]; then
        while IFS= read -r model_name; do
            [[ -z "$model_name" ]] && continue
            echo "[GUARD] Stopping resident Ollama model: ${model_name}"
            ollama stop "$model_name" || true
        done <<< "$mapfile_models"
        sleep 2
    fi
    rem="$(ollama ps 2>/dev/null | awk 'NR>1 && NF>0 {print $1}' || true)"
    echo "[GUARD] OLLAMA_LOADED=${rem:-none}"
fi

log_telemetry "PRE"

# 4. Run the wrapped benchmark iteration (background + wait so INT/TERM traps fire immediately)
t0="$(date +%s)"
set +e
"$@" &
CHILD_PID=$!
wait "$CHILD_PID"
cmd_rc=$?
CHILD_PID=""
set -e
t1="$(date +%s)"
echo "[GUARD] cmd_elapsed_s=$((t1 - t0)) cmd_rc=${cmd_rc}"

exit "$cmd_rc"
