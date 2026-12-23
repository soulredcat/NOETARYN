#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Replaces the installed evaluator with the build of a commit of the public
# main branch, without an administrator (ADR-043). install.sh places this
# script root-owned at /usr/local/libexec/noetaryn/update-evaluator, and one
# sudoers rule lets the researcher account run it as root:
#
#   sudo -n /usr/local/libexec/noetaryn/update-evaluator COMMIT
#
# It builds the commit as `noetaryn-build` (build-published), installs that
# binary root-owned, appends the installation to the root-owned log
# /var/log/noetaryn/evaluator-installs.log, and lets the new binary open the
# existing state and key. The researcher account chooses only which published
# commit runs; the exams, seeds and key stay with the evaluator account.
set -eu
commit=${1:?usage: update-evaluator COMMIT}
case "$commit" in
  *[!0-9a-f]*) echo "update_evaluator: COMMIT must be a full lowercase SHA-1" >&2; exit 2;;
esac
[ "${#commit}" -eq 40 ] || { echo "update_evaluator: COMMIT must be a full lowercase SHA-1" >&2; exit 2; }
[ "$(id -u)" -eq 0 ] || { echo "update_evaluator: run through its sudo rule" >&2; exit 1; }
dir=/usr/local/libexec/noetaryn
dest=$dir/noetaryn-evaluator
built=/var/lib/noetaryn-build/target/release/noetaryn-evaluator
log=/var/log/noetaryn/evaluator-installs.log
umask 022
cd /

exec 9> /run/noetaryn-evaluator-update.lock
flock 9

out=$(runuser -u noetaryn-build -- "$dir/build-published" "$commit" | tail -n 1)
[ "$out" = "$built" ] || { echo "update_evaluator: unexpected build output" >&2; exit 1; }
# The build account owns the built file. It is read as that account, so a
# link planted there reaches only what that account could read itself.
runuser -u noetaryn-build -- cat "$built" > "$dest.new"
chown root:root "$dest.new"
chmod 0755 "$dest.new"
previous=$(sha256sum "$dest" 2>/dev/null | cut -d' ' -f1 || true)
mv -f "$dest.new" "$dest"
sha=$(sha256sum "$dest" | cut -d' ' -f1)
install -d -o root -g root -m 0755 "$(dirname "$log")"
printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$commit" "$sha" "${previous:--}" "${SUDO_USER:-root}" >> "$log"
runuser -u noetaryn-eval -- "$dest" init >&2
echo "{\"source_revision\": \"$commit\", \"binary_sha256\": \"$sha\", \"previous_sha256\": \"${previous:-}\"}"
