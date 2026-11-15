#!/usr/bin/env bash
# Usage: setup_env.sh <env-name> <requirements-file>; installs a venv under $SOKO_ROOT/envs on the data disk.
set -euo pipefail
source /path/to/gridprobe-workdir/env.sh
name=$1; req=$2; env=$SOKO_ROOT/envs/$name
[ -x $env/bin/python ] || /usr/bin/python3 -m venv $env
$env/bin/python -m pip install -q --upgrade pip
$env/bin/python -m pip install -r $req
$env/bin/python -m pip freeze > $SOKO_ROOT/envs/$name.freeze.txt
$env/bin/python -c "import torch, transformers; print('READY', '$name', torch.__version__, torch.version.cuda, transformers.__version__, torch.cuda.is_available())"
