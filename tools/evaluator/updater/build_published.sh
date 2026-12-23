#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Builds the independent evaluator from a commit of the public main branch
# (ADR-043). It runs as the `noetaryn-build` account, which owns its own Rust
# toolchain, crate cache and mirror of the repository and cannot read the
# evaluator's state, so the binary is the published source's and nothing the
# researcher account holds can change it. `update-evaluator` starts it:
#
#   runuser -u noetaryn-build -- build-published COMMIT
#
# Prints the built binary's path on its last line.
set -eu
commit=${1:?usage: build-published COMMIT}
remote=https://github.com/soulredcat/NOETARYN.git
home=/var/lib/noetaryn-build
mirror=$home/mirror.git
work=$home/work
export HOME="$home" CARGO_HOME="$home/cargo" RUSTUP_HOME="$home/rustup" PATH="$home/cargo/bin:/usr/bin:/bin"
umask 077

[ -d "$mirror" ] || git init -q --bare "$mirror"
git -C "$mirror" fetch -q --no-tags "$remote" +refs/heads/main:refs/heads/main
if ! git -C "$mirror" merge-base --is-ancestor "$commit" refs/heads/main; then
  echo "build_published: $commit is not on the public main branch" >&2
  exit 1
fi
rm -rf "$work"
mkdir -p "$work/src"
git -C "$mirror" archive "$commit" | tar -x -C "$work/src"
cd "$work/src"
CARGO_TARGET_DIR="$home/target" RUSTFLAGS="-C target-cpu=native" cargo build -q --locked --release -p noetaryn-eval
echo "$home/target/release/noetaryn-evaluator"
