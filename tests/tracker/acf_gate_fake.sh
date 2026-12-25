#!/bin/bash
# The ACF gate's own must-fail check (tests/tracker/acf_gate.cpp): the real harness (ACF_HARNESS), then one change
# to its --acf-trace chosen by ACF_FAKE:
#   ok       unchanged: the gate passes
#   onerow   the header and the first valid decision: the gate passes
#   period   one decision's new period differs: fails
#   nan      one decision's new phase is nan: fails
#   novalid  no decision is valid: fails
#   empty    the header only (the trace hook unwired): fails
#   none     no trace file: fails
set -euo pipefail
"${ACF_HARNESS:?the real harness}" "$@"
t=
for a in "$@"; do case $a in --acf-trace=*) t=${a#--acf-trace=} ;; esac; done
[ -n "$t" ] || { echo "acf_gate_fake: no --acf-trace" >&2; exit 2; }
edit() { awk -F, -v OFS=, "$1" "$t" > "$t.x" && mv "$t.x" "$t"; }
case ${ACF_FAKE:-ok} in
  ok) ;;
  onerow) edit 'NR == 1 || (!kept && $3 == 1) { print; if (NR > 1) kept = 1 }' ;;
  period) edit 'NR == 20 { $5 = $5 + 1 } 1' ;;
  nan) edit 'NR == 20 { $15 = "nan" } 1' ;;
  novalid) edit 'NR > 1 { $3 = 0 } 1' ;;
  empty) edit 'NR == 1' ;;
  none) rm -f "$t" ;;
  *) echo "acf_gate_fake: unknown ACF_FAKE=$ACF_FAKE" >&2; exit 2 ;;
esac
