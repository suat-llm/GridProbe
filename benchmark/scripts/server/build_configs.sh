#!/usr/bin/env bash
# Build verified model configs into the smoke config root. Usage: build_configs.sh <group>  (group: ready | late)
set -uo pipefail
source /path/to/gridprobe-workdir/env.sh
R=$SOKO_ROOT; CFG=$R/smoke-config; M=/data/shared/models/Qwen; D=$R/models; P4=$R/envs/tf457/bin/python; P5=$R/envs/tf5/bin/python
B="$P4 -B $R/code/scripts/build_model_config.py --config-root $CFG --verify-weights"
run() { echo "== $(date +%T) $*"; "$@" || echo "BUILD_FAILED: $*"; }
NT='{"enable_thinking": false}'; TH='{"enable_thinking": true}'
if [ "$1" = ready ]; then
run $B --model-id Qwen/Qwen3-VL-8B-Instruct --hf-repo Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --path $M/Qwen3-VL-8B-Instruct --backend transformers_qwen_vl --role vlm --decode-kind instruct --family-id qwen3 --pairing-id qwen3-8b --gpus 1 --env-python $P4
run $B --model-id Qwen/Qwen3-8B:nothink --hf-repo Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --path $M/Qwen3-8B --backend transformers_text --role pure_text --decode-kind instruct --chat-template-kwargs "$NT" --family-id qwen3 --pairing-id qwen3-8b --gpus 1 --env-python $P4
run $B --model-id Qwen/Qwen3-8B:thinking --hf-repo Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --path $M/Qwen3-8B --backend transformers_text --role pure_text --decode-kind thinking --chat-template-kwargs "$TH" --family-id qwen3 --pairing-id qwen3-8b-thinking --gpus 2 --env-python $P4
run $B --model-id OpenGVLab/InternVL3_5-8B-HF --hf-repo OpenGVLab/InternVL3_5-8B-HF --revision 741a7d03020411e666c6109218ab71e08151ef86 --path $D/OpenGVLab--InternVL3_5-8B-HF/741a7d03020411e666c6109218ab71e08151ef86 --backend transformers_vlm --role vlm --decode-kind instruct --family-id internvl3.5 --gpus 1 --env-python $P4
run $B --model-id openbmb/MiniCPM-V-4_6 --hf-repo openbmb/MiniCPM-V-4_6 --revision 36f34a661a4bd35d0dc2294cb044d2584646c7d3 --path $D/openbmb--MiniCPM-V-4_6/36f34a661a4bd35d0dc2294cb044d2584646c7d3 --backend transformers_vlm --role vlm --decode-kind instruct --family-id minicpm-v --gpus 1 --env-python $P5
run $B --model-id Qwen/Qwen2.5-VL-7B-Instruct --hf-repo Qwen/Qwen2.5-VL-7B-Instruct --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 --path $D/Qwen--Qwen2.5-VL-7B-Instruct/cc594898137f460bfe9f0759e9844b3ce807cfb5 --backend transformers_vlm --role vlm --decode-kind instruct --family-id qwen2.5-vl --gpus 1 --env-python $P4
run $B --model-id Qwen/Qwen3.5-9B:nothink --hf-repo Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --path $M/Qwen3.5-9B --backend transformers_vlm --role vlm --decode-kind instruct --chat-template-kwargs "$NT" --family-id qwen3.5 --gpus 2 --env-python $P5
run $B --model-id Qwen/Qwen3.6-27B:nothink --hf-repo Qwen/Qwen3.6-27B --revision 6a9e13bd6fc8f0983b9b99948120bc37f49c13e9 --path $M/Qwen3.6-27B --backend transformers_vlm --role vlm --decode-kind instruct --chat-template-kwargs "$NT" --family-id qwen3.6 --gpus 4 --env-python $P5
run $B --model-id Qwen/Qwen3-32B:nothink --hf-repo Qwen/Qwen3-32B --revision 9216db5781bf21249d130ec9da846c4624c16137 --path $M/Qwen3-32B --backend transformers_text --role pure_text --decode-kind instruct --chat-template-kwargs "$NT" --family-id qwen3 --pairing-id qwen3-32b --gpus 4 --env-python $P4
else
run $B --model-id zai-org/GLM-4.1V-9B-Thinking --hf-repo zai-org/GLM-4.1V-9B-Thinking --revision 3c1471e51dc811b589d4d12b1c1c7c1c941267c2 --path $D/zai-org--GLM-4.1V-9B-Thinking/3c1471e51dc811b589d4d12b1c1c7c1c941267c2 --backend transformers_vlm --role vlm --decode-kind thinking --family-id glm-4.1v --gpus 2 --env-python $P4
run $B --model-id google/gemma-4-12b-it --hf-repo google/gemma-4-12b-it --revision 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7 --path $D/google--gemma-4-12b-it/707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7 --backend transformers_vlm --role vlm --decode-kind instruct --family-id gemma-4 --gpus 2 --env-python $P5
run $B --model-id Qwen/Qwen3-VL-32B-Instruct --hf-repo Qwen/Qwen3-VL-32B-Instruct --revision 0cfaf48183f594c314753d30a4c4974bc75f3ccb --path $D/Qwen--Qwen3-VL-32B-Instruct/0cfaf48183f594c314753d30a4c4974bc75f3ccb --backend transformers_qwen_vl --role vlm --decode-kind instruct --family-id qwen3 --pairing-id qwen3-32b --gpus 4 --env-python $P4
fi
echo "== $(date +%T) END $1"
