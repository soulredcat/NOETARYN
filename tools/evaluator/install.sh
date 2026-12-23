#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Installs the independent evaluator and its updater (docs/evaluation/EVALUATOR.md,
# ADR-043). The owner runs it once with sudo; afterwards every evaluator update
# runs without an administrator (tools/evaluator/update.sh):
#
#   sudo tools/evaluator/install.sh [COMMIT]
#
# COMMIT defaults to this checkout's HEAD and must be on the public main branch.
# It
#   1. creates the system account `noetaryn-eval` and /var/lib/noetaryn-eval,
#      mode 0700: the exam seeds, exam items, signing key and audit log live
#      there and the researcher account cannot read them;
#   2. creates the system account `noetaryn-build` with its own Rust toolchain
#      (rustup, pinned to the workspace's compiler), crate cache and mirror of
#      the public repository in /var/lib/noetaryn-build, mode 0700;
#   3. creates the system account `noetaryn-agent` and /var/lib/noetaryn-agent,
#      where Phase 2's self-improvement cycle runs (ADR-040): it has no sudo
#      rule, cannot update the evaluator and cannot read the researcher's keys;
#   4. installs build-published and update-evaluator root-owned in
#      /usr/local/libexec/noetaryn;
#   5. writes /etc/sudoers.d/91-noetaryn-evaluator, which lets the invoking user
#      run the evaluator as `noetaryn-eval`, update-evaluator as root and any
#      command as `noetaryn-agent`, without a password and nothing else, and
#      checks it with visudo;
#   6. runs update-evaluator for COMMIT: the evaluator is built from the public
#      commit as `noetaryn-build`, installed root-owned, logged in
#      /var/log/noetaryn/evaluator-installs.log, and its key is created or kept.
#
# Re-running it keeps the accounts, the toolchain, the key and the data.
# To remove the evaluator: delete the sudoers file, /usr/local/libexec/noetaryn,
# /var/lib/noetaryn-eval (this destroys the exams and the key),
# /var/lib/noetaryn-build, /var/lib/noetaryn-agent and the three accounts
# (`userdel noetaryn-eval`, `userdel noetaryn-build`, `userdel noetaryn-agent`).
set -eu
[ "$(id -u)" -eq 0 ] || { echo "evaluator_install: run with sudo" >&2; exit 1; }
researcher=${SUDO_USER:?run through sudo so the researcher account is known}
here=$(cd "$(dirname "$0")" && pwd)
commit=${1:-$(runuser -u "$researcher" -- git -C "$here" rev-parse HEAD)}
toolchain=1.99.0
dir=/usr/local/libexec/noetaryn
rule=/etc/sudoers.d/91-noetaryn-evaluator
build_home=/var/lib/noetaryn-build

account() {
  id "$1" >/dev/null 2>&1 || useradd --system --user-group --home-dir "$2" --no-create-home --shell /usr/sbin/nologin "$1"
  install -d -o "$1" -g "$1" -m 0700 "$2"
}
account noetaryn-eval /var/lib/noetaryn-eval
account noetaryn-build "$build_home"
account noetaryn-agent /var/lib/noetaryn-agent

if [ ! -x "$build_home/cargo/bin/cargo" ]; then
  (cd / && runuser -u noetaryn-build -- env HOME="$build_home" CARGO_HOME="$build_home/cargo" RUSTUP_HOME="$build_home/rustup" \
    sh -c "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y -q --no-modify-path --profile minimal --default-toolchain $toolchain")
fi

install -d -o root -g root -m 0755 "$dir"
install -o root -g root -m 0755 "$here/updater/build_published.sh" "$dir/build-published"
install -o root -g root -m 0755 "$here/updater/update_evaluator.sh" "$dir/update-evaluator"

tmp=$(mktemp)
{
  printf '%s ALL=(noetaryn-eval) NOPASSWD: %s\n' "$researcher" "$dir/noetaryn-evaluator"
  printf '%s ALL=(root) NOPASSWD: %s\n' "$researcher" "$dir/update-evaluator"
  printf '%s ALL=(noetaryn-agent) NOPASSWD: ALL\n' "$researcher"
} > "$tmp"
visudo -cqf "$tmp"
install -o root -g root -m 0440 "$tmp" "$rule"
rm -f "$tmp"

"$dir/update-evaluator" "$commit"
