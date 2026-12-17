#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Runs the installed independent evaluator as its own account (see
# tools/evaluator/install.sh). Arguments pass through, for example:
#   tools/evaluator/run.sh status --protocol r1
#   tools/evaluator/run.sh score --protocol r1 --role r1 --label seed1 < checkpoint.safetensors
exec sudo -n -u noetaryn-eval /usr/local/libexec/noetaryn/noetaryn-evaluator "$@"
