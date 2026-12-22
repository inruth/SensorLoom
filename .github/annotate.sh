#!/usr/bin/env bash
# Runs a command; when it fails, its error lines and last lines also become annotations of the job
# (GitHub cuts each at 4 KB), so they can be read without opening the log.   annotate.sh <command> [args]
log="$(mktemp)"
"$@" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
annotate() { tr -d '\r' | cut -c1-300 | head -c 3600 | sed 's/%/%25/g' | awk 'BEGIN{printf "::error::"} {printf "%s%%0A", $0} END{print ""}'; }
if [ "$rc" != 0 ]; then
  strong='error( C[0-9]+| LNK[0-9]+|\[E[0-9]+\])?:|error (C|LNK)[0-9]+|fatal|panicked|FAILED|Error:|MISSING'
  grep -aE "$strong" "$log" | grep -avE 'warning|cpp_extension.py:[0-9]+\]|/showIncludes' | sort -u | head -n 25 | annotate
  grep -aE -A8 'panicked|error(\[E[0-9]+\])?:|: error' "$log" | grep -avE '/showIncludes|cpp_extension.py:[0-9]+\]' | head -n 40 | annotate
  tail -n 25 "$log" | annotate
fi
exit "$rc"
