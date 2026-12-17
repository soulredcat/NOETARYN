#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Installs the independent evaluator (docs/evaluation/EVALUATOR.md). The owner runs it
# with sudo; it needs administrator rights once, to create the evaluator's
# own account and the rule that lets the researcher account start the
# evaluator binary as that account and nothing else.
#
#   sudo tools/evaluator/install.sh target/evaluator/release/noetaryn-evaluator
#
# It
#   1. creates the system account `noetaryn-eval` (no login shell);
#   2. creates /var/lib/noetaryn-eval, owned by that account, mode 0700:
#      the exam seeds, exam items, signing key and audit log live there and
#      the researcher account cannot read them;
#   3. installs the binary root-owned at
#      /usr/local/libexec/noetaryn/noetaryn-evaluator, so the researcher
#      account cannot change the program that holds the exams;
#   4. writes /etc/sudoers.d/91-noetaryn-evaluator, allowing the invoking
#      user to run exactly that binary as `noetaryn-eval` without a
#      password, and checks it with visudo;
#   5. creates the signing key and prints its allowed-signers line and the
#      installed binary's SHA-256.
#
# Re-running it replaces the binary and keeps the account, key and data.
# To remove the evaluator: delete the sudoers file, the binary directory,
# /var/lib/noetaryn-eval (this destroys the exams and the key), and the
# account (`userdel noetaryn-eval`).
set -eu
bin=${1:?usage: sudo tools/evaluator/install.sh BINARY}
[ "$(id -u)" -eq 0 ] || { echo "evaluator_install: run with sudo" >&2; exit 1; }
researcher=${SUDO_USER:?run through sudo so the researcher account is known}
account=noetaryn-eval
state=/var/lib/noetaryn-eval
dir=/usr/local/libexec/noetaryn
dest=$dir/noetaryn-evaluator
rule=/etc/sudoers.d/91-noetaryn-evaluator

if ! id "$account" >/dev/null 2>&1; then
  useradd --system --user-group --home-dir "$state" --no-create-home --shell /usr/sbin/nologin "$account"
fi
install -d -o "$account" -g "$account" -m 0700 "$state"
install -d -o root -g root -m 0755 "$dir"
install -o root -g root -m 0755 "$bin" "$dest.new"
mv -f "$dest.new" "$dest"

tmp=$(mktemp)
printf '%s ALL=(%s) NOPASSWD: %s\n' "$researcher" "$account" "$dest" > "$tmp"
visudo -cqf "$tmp"
install -o root -g root -m 0440 "$tmp" "$rule"
rm -f "$tmp"

sudo -u "$account" "$dest" init
echo "installed binary SHA-256: $(sha256sum "$dest" | cut -d' ' -f1)"
