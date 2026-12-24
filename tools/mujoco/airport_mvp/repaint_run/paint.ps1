# paint.ps1 NAME SEED WHO:ACTION PHOTO [ARGS] : paint.sh for Windows. work-NAME\ holds prompt.safetensors.
param([string]$n, [int]$seed, [string]$who, [string]$photo, [string]$extra = "")
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot)
# Without UTF-8 mode Python reads the prompts in the system's code page.
$env:HF_HUB_OFFLINE = "1"; $env:USE_HUB_KERNELS = "0"; $env:PYTHONUTF8 = "1"; $env:PYTHONUNBUFFERED = "1"
$w = "wan22\Wan2.2-VACE-Fun-A14B"; $l = "wan22\wan2.2_t2v_A14b"; $e = "lora_rank64_lightx2v_4step_1217.safetensors"
# cmd redirects bytes; PowerShell 5 would write the log as UTF-16 and stop at stderr.
cmd /c "venv\Scripts\python.exe code\passenger_repaint.py paint model work-$n out\$n --seed $seed --who $who --reference photos\$photo --weights $w-high-noise-Q4_K_M.gguf $w-low-noise-Q4_K_M.gguf --config config --lora ${l}_high_noise_$e ${l}_low_noise_$e $extra > $n.log 2>&1 && venv\Scripts\python.exe code\passenger_matte.py work-$n out\$n model_fp16.onnx >> $n.log 2>&1 && echo JOB_OK>> $n.log || echo JOB_FAILED>> $n.log"
Get-Content "$n.log" -Tail 1
