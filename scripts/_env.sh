#!/usr/bin/env bash
# Shared environment for every script in scripts/.
# Sourced, not executed:   source scripts/_env.sh
#
# Layout (all overridable through configs/paths.env or the environment):
#   TSE_OMNI_ROOT   repository root                (default: this checkout)
#   DATA_ROOT       scp lists + FunCodec tokens    (default: $TSE_OMNI_ROOT/data)
#   DPO_ROOT        switch / dpo lists + tokens    (default: $TSE_OMNI_ROOT/data_dpo)
#   ASSET_ROOT      checkpoints / codec / pretrain (default: $TSE_OMNI_ROOT/assets)
#   RUNS_ROOT       training outputs               (default: $TSE_OMNI_ROOT/runs)
#   OUTPUTS_ROOT   inference outputs               (default: $TSE_OMNI_ROOT/outputs)

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

export TSE_OMNI_ROOT=${TSE_OMNI_ROOT:-$REPO_ROOT}
export DATA_ROOT=${DATA_ROOT:-$TSE_OMNI_ROOT/data}
export DPO_ROOT=${DPO_ROOT:-$TSE_OMNI_ROOT/data_dpo}
export ASSET_ROOT=${ASSET_ROOT:-$TSE_OMNI_ROOT/assets}
export RUNS_ROOT=${RUNS_ROOT:-$TSE_OMNI_ROOT/runs}
export OUTPUTS_ROOT=${OUTPUTS_ROOT:-$TSE_OMNI_ROOT/outputs}

# Optional per-machine overrides (created by scripts/setup_env.sh).
if [ -f "$TSE_OMNI_ROOT/configs/paths.env" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$TSE_OMNI_ROOT/configs/paths.env"
  set +a
fi

# `src` is the import root:  models.*, data.*, train.*, infer.*, _funcodec
export PYTHONPATH="$TSE_OMNI_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# Python interpreter: conda env "FAcodec" by default.
if [ -z "${PYTHON:-}" ]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON=python
  else
    PYTHON=$(ls -d "$HOME"/anaconda3/envs/FAcodec/bin/python 2>/dev/null | head -n1)
  fi
fi
export PYTHON=${PYTHON:?python not found; activate the FAcodec env or set PYTHON}

# All scripts use repo-relative paths; run from the repo root.
cd "$TSE_OMNI_ROOT"
