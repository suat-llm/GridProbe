#!/bin/bash
# Build $R/envs/swift (FT lane). Detached; log $FT/logs/install_swift_env.log
set -x
source /path/to/gridprobe-workdir/ft-v11/ft_env.sh
cd $FT
[ -e $R/envs/swift ] && { echo "env exists, refusing to overwrite"; exit 1; }
uv venv --python /usr/bin/python3.10 --seed $R/envs/swift || exit 1
P=$R/envs/swift/bin/python
uv pip install --python $P "torch==2.8.0" "torchvision==0.23.0" "triton==3.4.0" || exit 2
uv pip install --python $P "transformers==4.57.6" "ms-swift==4.6.0" peft accelerate "qwen-vl-utils" pillow "numpy<2.3" \
   "torch==2.8.0" "torchvision==0.23.0" || exit 3
DS_BUILD_OPS=0 uv pip install --python $P --no-build-isolation "deepspeed" "torch==2.8.0" || exit 4
uv pip freeze --python $P > $R/envs/swift.freeze.txt
$P -B -c "import torch,transformers,swift,peft,deepspeed,accelerate,qwen_vl_utils,PIL; print('torch',torch.__version__,torch.version.cuda,'tf',transformers.__version__,'swift',swift.__version__,'peft',peft.__version__,'ds',deepspeed.__version__,'acc',accelerate.__version__,'PIL',PIL.__version__)"
echo INSTALL_DONE
