#!/usr/bin/env bash
# paint.sh NAME SEED WHO:ACTION PHOTO [ARGS] : on the GPU machine, work-NAME/ to out/NAME/.
# Next to it: code/ (this package), run.sh (python with the libraries CUDA needs), words/, models/.
cd "$(dirname "$0")" || exit 1; n=$1; seed=$2; who=$3; photo=$4; shift 4
w=models/wan22/Wan2.2-VACE-Fun-A14B; l=models/wan22/wan2.2_t2v_A14b; e=lora_rank64_lightx2v_4step_1217.safetensors
# 8 GB holds one job.
exec 9>gpu.lock; flock 9
cp words/prompt.safetensors "work-$n/"
{ ./run.sh code/passenger_repaint.py paint model "work-$n" "out/$n" --seed "$seed" --who "$who" --reference "photos/$photo" \
    --weights "$w-high-noise-Q4_K_M.gguf" "$w-low-noise-Q4_K_M.gguf" --config models/config \
    --lora "${l}_high_noise_$e" "${l}_low_noise_$e" "$@" \
  && ./run.sh code/passenger_matte.py "work-$n" "out/$n" models/birefnet-lite/model_fp16.onnx \
  && echo JOB_OK || echo JOB_FAILED; } > "$n.log" 2>&1 9>&-
grep -E '^(JOB_|PAINTED|MATTE)' "$n.log"; tail -1 "$n.log" | grep -q JOB_OK
