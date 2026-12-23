#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Updates the installed evaluator to a commit of the public main branch,
# without an administrator (ADR-043), and records the installation in
# contracts/evaluator/installs.md:
#
#   tools/evaluator/update.sh [COMMIT]
#
# COMMIT defaults to the public main branch's head. The root-owned updater
# builds it from GitHub as `noetaryn-build`, installs it and logs it in
# /var/log/noetaryn/evaluator-installs.log; the new row cites that log.
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
git fetch -q origin main
commit=${1:-$(git rev-parse origin/main)}
result=$(sudo -n /usr/local/libexec/noetaryn/update-evaluator "$commit")
sha=$(printf '%s' "$result" | python3 -I -c 'import json, sys; print(json.load(sys.stdin)["binary_sha256"])')
[ "$(sha256sum /usr/local/libexec/noetaryn/noetaryn-evaluator | cut -d' ' -f1)" = "$sha" ]
key=$(awk '{print $3, $4}' contracts/evaluator/allowed_signers | ssh-keygen -lf - | awk '{print $2}')
printf '| %s | %s | %s | %s | Automatic update (ADR-043): built from the published commit by `noetaryn-build` and logged in /var/log/noetaryn/evaluator-installs.log. |\n' \
  "$(date -u +%Y-%m-%d)" "$commit" "$sha" "$key" >> contracts/evaluator/installs.md
echo "$result"
