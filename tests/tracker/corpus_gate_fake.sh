#!/bin/bash
# The corpus gate's own must-fail check (tests/tracker/corpus_gate.cpp): the real harness (CORPUS_HARNESS), then one
# change to the CSV it wrote (its second argument), chosen by CORPUS_FAKE:
#   ok        unchanged: the gate passes
#   nanphase  one row's phase is nan: fails (a non-finite harness row)
#   norows    the header only: fails
#   none      no CSV: fails
#   crash     the harness is killed by a signal before it writes anything: fails
#   noonsets  every onset removed: recall, kick recall and drum F fall under their floors: fails
set -euo pipefail
case ${CORPUS_FAKE:-ok} in crash) kill -KILL $$ ;; esac
"${CORPUS_HARNESS:?the real harness}" "$@"
out=${2:?no output CSV}
col() {
    local c
    c=$(awk -F, -v n="$1" 'NR == 1 { for (i = 1; i <= NF; i++) if ($i == n) print i; exit }' "$out")
    [ -n "$c" ] || { echo "corpus_gate_fake: no column $1 in $out" >&2; exit 2; }
    echo "$c"
}
edit() { awk -F, -v OFS=, -v c="$(col "$1")" "$2" "$out" > "$out.x" && mv "$out.x" "$out"; }
case ${CORPUS_FAKE:-ok} in
  ok) ;;
  nanphase) edit phase 'NR == 1000 { $c = "nan" } 1' ;;
  norows) edit phase 'NR == 1' ;;
  none) rm -f "$out" ;;
  noonsets) edit onset 'NR > 1 { $c = 0 } 1'; edit onsets 'NR > 1 { $c = "-" } 1' ;;
  *) echo "corpus_gate_fake: unknown CORPUS_FAKE=$CORPUS_FAKE" >&2; exit 2 ;;
esac
