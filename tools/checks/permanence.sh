#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# ADR-022: no temporary code. Rejects stopgap markers in code.
#
#   tools/checks/permanence.sh           # lines added in the staged diff
#   tools/checks/permanence.sh --all     # every tracked code file
#
# Exit status 1 lists the offending lines. Documentation (Markdown) is not
# scanned: it may describe the rule itself.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

pattern='\b(TODO|FIXME|XXX|HACK)\b|\b(stopgap|placeholder|workaround|quick[ -]fix|for now)\b|\btemporar(y|ily) (code|fix|solution|hack|version|format|implementation|patch|build|path|backend)\b|\b(unimplemented|todo)!'
paths=('*.rs' '*.sh' '*.py' '*.sql' '*.toml' '*.cu' '*.c' '*.h')

if [[ "${1:-}" == "--all" ]]; then
    hits=$(git grep -n -I -i -E "$pattern" -- "${paths[@]}" ':!tools/checks/permanence.sh' || true)
else
    hits=$(git diff --cached -U0 --no-color -- "${paths[@]}" ':!tools/checks/permanence.sh' \
        | awk '/^\+\+\+ b\//{file=substr($0,7); next} /^@@/{split($3,a,/[+,]/); line=a[2]; next} /^\+/{print file ":" line ": " substr($0,2); line++}' \
        | grep -i -E "$pattern" || true)
fi

if [[ -n "$hits" ]]; then
    echo "check_permanence: temporary-code markers are not allowed (ADR-022):" >&2
    echo "$hits" >&2
    exit 1
fi
