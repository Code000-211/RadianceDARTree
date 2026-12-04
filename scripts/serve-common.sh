# serve-common.sh -- shared server lifecycle and markdown corpus helpers for scripts/*.sh.
# Sourced by POSIX /bin/sh scripts via: . "$ROOT/scripts/serve-common.sh"

# Stop any running radiance server and wait for it to exit, with an optional settle sleep.
rad_stop_server() {
    _settle="${1:-2}"
    pkill -f "bin/radianc[e]"
    while pgrep -f "bin/radianc[e]" >/dev/null; do sleep 1; done
    [ "$_settle" -gt 0 ] && sleep "$_settle"
}

# Wait until http://<host>:<port>/health returns 200, or abort if the server dies or times out.
# Usage: rad_wait_health <port> <log_file> [iters=150] [sleep_s=4] [host=localhost] [err_pat] [lines=20]
rad_wait_health() {
    _port="$1"
    _log="$2"
    _iters="${3:-150}"
    _sleep="${4:-4}"
    _host="${5:-localhost}"
    _pat="${6-^E |error|refus}"
    _lines="${7:-20}"
    for _i in $(seq 1 "$_iters"); do
        [ "$(curl -s -m 3 -o /dev/null -w %{http_code} "http://${_host}:${_port}/health" 2>/dev/null)" = 200 ] && return 0
        if ! pgrep -f "bin/radianc[e]" >/dev/null; then
            echo "DIED after ${_i}x${_sleep}s"
            if [ -n "$_pat" ]; then
                grep -iE "$_pat" "$_log" | tail -n "$_lines"
            else
                tail -n "$_lines" "$_log"
            fi
            exit 1
        fi
        sleep "$_sleep"
    done
    if [ "$(curl -s -m 3 -o /dev/null -w %{http_code} "http://${_host}:${_port}/health" 2>/dev/null)" != 200 ]; then
        echo "DID NOT START in $((_iters * _sleep))s"
        if [ -n "$_pat" ]; then
            grep -iE "$_pat" "$_log" | tail -n "$_lines"
        else
            tail -n "$_lines" "$_log"
        fi
        exit 1
    fi
}

# Print the public endpoints of a running radiance server.
rad_print_endpoints() {
    _port="$1"
    _ip=$(ip -4 -o addr show scope global | awk '{split($4,a,"/"); print a[1]; exit}')
    echo "UP  pid $(pgrep -f "bin/radianc[e]" | tr "\n" " ")"
    echo "  completions  http://$_ip:$_port/v1/completions"
    echo "  chat         http://$_ip:$_port/v1/chat/completions"
    echo "  dashboard    http://$_ip:$_port/"
    echo "  metrics      http://$_ip:$_port/metrics"
}

# Grow a markdown prompt corpus to at least <want_bytes> from the repository docs.
rad_build_corpus() {
    _corpus="$1"
    _want="$2"
    _root="${3:-$ROOT}"
    if [ "$(wc -c < "$_corpus" 2>/dev/null || echo 0)" -lt "$_want" ]; then
        : > "$_corpus"
        while [ "$(wc -c < "$_corpus")" -lt "$_want" ]; do
            cat "$_root"/spec.md "$_root"/docs/*.md >> "$_corpus" 2>/dev/null || exit 1
        done
    fi
}

# Greedy completion request for tierident.sh / tiercross.sh:
# Usage: tier_ask <prompt_file> <label> -> writes $work/<label>.{json,txt}, echoes sha1
tier_ask() {
    jq -n --rawfile p "$1" --argjson n "$N" \
        '{model:"m", prompt:$p, max_tokens:$n, temperature:0, seed:1234, stream:false}' \
        > "$work/req.json"
    curl -sS --fail -X POST "http://$H:$P/v1/completions" \
         -H 'Content-Type: application/json' --data @"$work/req.json" > "$work/$2.json"
    jq -r '.choices[0].text' < "$work/$2.json" > "$work/$2.txt"
    sha1sum < "$work/$2.txt" | cut -d' ' -f1
}

# Push idle sessions out of the host prefix-cache tier with a filler prompt of $FILL lines.
tier_fill_arena() {
    : > "$work/fill.txt"
    _i=0
    while [ "$_i" -lt "$FILL" ]; do
        printf 'Ledger line %d: warehouse north, shelf eleven, a part number and a count that nobody will ask about. ' "$_i" >> "$work/fill.txt"
        _i=$((_i + 1))
    done
    printf '\nName the warehouse.\n\nAnswer: ' >> "$work/fill.txt"
    jq -n --rawfile p "$work/fill.txt" '{model:"m", prompt:$p, max_tokens:4, temperature:0, stream:false}' \
        > "$work/fill.json"
    curl -sS --fail -X POST "http://$H:$P/v1/completions" -H 'Content-Type: application/json' \
         --data @"$work/fill.json" > /dev/null
}
