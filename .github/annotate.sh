#!/usr/bin/env bash
# Runs a command; when it fails, its error lines (and last lines) also become an annotation of the
# job, so they can be read without opening the log.   annotate.sh <command> [args]
log="$(mktemp)"
"$@" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
if [ "$rc" != 0 ]; then
  { grep -aiE -A6 "error|panicked|FAILED|fatal|Traceback" "$log" | head -n 70; echo "--- end of the log"; tail -n 25 "$log"; } \
    | cut -c1-400 | tr -d '\r' | sed 's/%/%25/g' | awk 'BEGIN{printf "::error::"} {printf "%s%%0A", $0} END{print ""}'
fi
exit "$rc"
