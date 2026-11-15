#!/usr/bin/env bash
# Build verified vLLM model configs (same model identities/revisions as the HF smoke configs) into vllm-config/.
set -uo pipefail
source /path/to/gridprobe-workdir/env.sh
R=$SOKO_ROOT; CFG=$R/vllm-config; M=/data/shared/models/Qwen; D=$R/models; PV=$R/envs/vllm/bin/python
B="$PV -B $R/code/scripts/build_model_config.py --config-root $CFG --verify-weights --backend vllm --env-python $PV"
run() { echo "== $(date +%T) $*" | cut -c1-160; "$@" 2>&1 | tail -1 | cut -c1-220 || true; }
NT='{"enable_thinking": false}'; TH='{"enable_thinking": true}'; I="--max-model-len 8192"; T="--max-model-len 36864 --tensor-parallel 2"
run $B --model-id Qwen/Qwen3-VL-8B-Thinking --hf-repo Qwen/Qwen3-VL-8B-Thinking --revision 92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b --path /path/to/sokostate-bench/models/Qwen--Qwen3-VL-8B-Thinking/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b --role vlm --decode-kind thinking --family-id qwen3 --pairing-id qwen3-8b-thinking $T
run $B --model-id Qwen/Qwen3-VL-8B-Instruct --hf-repo Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --path $M/Qwen3-VL-8B-Instruct --role vlm --decode-kind instruct --family-id qwen3 --pairing-id qwen3-8b $I
run $B --model-id Qwen/Qwen3-8B:nothink --hf-repo Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --path $M/Qwen3-8B --role pure_text --decode-kind instruct --chat-template-kwargs "$NT" --family-id qwen3 --pairing-id qwen3-8b $I
run $B --model-id Qwen/Qwen3-8B:thinking --hf-repo Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --path $M/Qwen3-8B --role pure_text --decode-kind thinking --chat-template-kwargs "$TH" --family-id qwen3 --pairing-id qwen3-8b-thinking $T
run $B --model-id Qwen/Qwen3-VL-32B-Instruct --hf-repo Qwen/Qwen3-VL-32B-Instruct --revision 0cfaf48183f594c314753d30a4c4974bc75f3ccb --path $D/Qwen--Qwen3-VL-32B-Instruct/0cfaf48183f594c314753d30a4c4974bc75f3ccb --role vlm --decode-kind instruct --family-id qwen3 --pairing-id qwen3-32b $I --tensor-parallel 4
run $B --model-id Qwen/Qwen3-32B:nothink --hf-repo Qwen/Qwen3-32B --revision 9216db5781bf21249d130ec9da846c4624c16137 --path $M/Qwen3-32B --role pure_text --decode-kind instruct --chat-template-kwargs "$NT" --family-id qwen3 --pairing-id qwen3-32b $I --tensor-parallel 4
run $B --model-id OpenGVLab/InternVL3_5-8B-HF --hf-repo OpenGVLab/InternVL3_5-8B-HF --revision 741a7d03020411e666c6109218ab71e08151ef86 --path $D/OpenGVLab--InternVL3_5-8B-HF/741a7d03020411e666c6109218ab71e08151ef86 --role vlm --decode-kind instruct --family-id internvl3.5 $I
run $B --model-id openbmb/MiniCPM-V-4_6 --hf-repo openbmb/MiniCPM-V-4_6 --revision 36f34a661a4bd35d0dc2294cb044d2584646c7d3 --path $D/openbmb--MiniCPM-V-4_6/36f34a661a4bd35d0dc2294cb044d2584646c7d3 --role vlm --decode-kind instruct --family-id minicpm-v $I
run $B --model-id Qwen/Qwen2.5-VL-7B-Instruct --hf-repo Qwen/Qwen2.5-VL-7B-Instruct --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 --path $D/Qwen--Qwen2.5-VL-7B-Instruct/cc594898137f460bfe9f0759e9844b3ce807cfb5 --role vlm --decode-kind instruct --family-id qwen2.5-vl $I
run $B --model-id Qwen/Qwen3.5-9B:nothink --hf-repo Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --path $M/Qwen3.5-9B --role vlm --decode-kind instruct --chat-template-kwargs "$NT" --family-id qwen3.5 $I --tensor-parallel 2
run $B --model-id Qwen/Qwen3.6-27B:nothink --hf-repo Qwen/Qwen3.6-27B --revision 6a9e13bd6fc8f0983b9b99948120bc37f49c13e9 --path $M/Qwen3.6-27B --role vlm --decode-kind instruct --chat-template-kwargs "$NT" --family-id qwen3.6 $I --tensor-parallel 4
run $B --model-id zai-org/GLM-4.1V-9B-Thinking --hf-repo zai-org/GLM-4.1V-9B-Thinking --revision 3c1471e51dc811b589d4d12b1c1c7c1c941267c2 --path $D/zai-org--GLM-4.1V-9B-Thinking/3c1471e51dc811b589d4d12b1c1c7c1c941267c2 --role vlm --decode-kind thinking --family-id glm-4.1v $T
run $B --model-id google/gemma-4-12b-it --hf-repo google/gemma-4-12b-it --revision 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7 --path $D/google--gemma-4-12b-it/707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7 --role vlm --decode-kind instruct --family-id gemma-4 $I --tensor-parallel 2
echo "== $(date +%T) END"
