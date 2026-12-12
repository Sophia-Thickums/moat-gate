#!/usr/bin/env bash
# prove.sh — prove that each gate check fires its OWN reason, not some generic
# error path. Every injection must exit nonzero AND print the specific line that
# names the check that caught it.
set -u
BIN="${1:-./target/release/moat_gate}"
fail=0

check() { # name expected_exit grep_pattern command...
    local name="$1" want="$2" pat="$3"; shift 3
    local out rc
    out=$("$@" 2>&1); rc=$?
    if [ "$rc" -ne "$want" ]; then
        echo "FAIL $name: exit $rc, wanted $want"
        fail=1; return
    fi
    if ! grep -qE "$pat" <<<"$out"; then
        echo "FAIL $name: exit $rc right, but its reason did not appear (wanted /$pat/)"
        fail=1; return
    fi
    echo "ok   $name — exit $rc, reason matched /$pat/"
}

check "clean run"                    0 "GATE: PASS"                  "$BIN" --all
check "size mismatch caught"         1 "size got [0-9]+ want [0-9]+" env MOAT_GATE_FAKE_SIZE=1 "$BIN" --all
check "control stops failing"        1 "neg32 +PASS +FAIL"           env MOAT_GATE_NEG=fixed "$BIN" --all
check "missing row caught"           1 "saxpy: 0 rows, expected 1"   env MOAT_GATE_SKIP=saxpy "$BIN" --all
check "extra row caught"             1 "probe: 2 rows, expected 1"   env MOAT_GATE_DUP=probe "$BIN" --all
check "required width never ran"     1 "required width 128 never ran" "$BIN" --all --require-widths 32,64,128
check "too few devices"              1 "at least 9 required"         "$BIN" --all --min-devices 9
check "corrupt SAXPY caught"         1 "saxpy +FAIL"                env MOAT_GATE_BAD=saxpy "$BIN" --all
check "corrupt shuffle caught"       1 "shuffle +FAIL"              env MOAT_GATE_BAD=shuffle "$BIN" --all

if [ "$fail" -eq 0 ]; then
    echo
    echo "PROVED: nine injections, each caught by the check that owns it."
else
    echo
    echo "PROOF FAILED."
    exit 1
fi
