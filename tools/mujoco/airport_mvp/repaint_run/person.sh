#!/usr/bin/env bash
# person.sh NUMBER NAME WHO:ACTION PHOTO SEED FIRST END [BEFORE] : one passenger of a group clip,
# repainted, lit with the hall's light and pasted over the frames of BEFORE (default: the render).
# Runs in the clip's folder, which holds $GROUP, $GROUP-around and photos/. Result: done-NAME/.
#   GPU=user@host GPU_DIR=/folder   where paint.sh, the weights and the encoded words are
#   PY=python REF=folder            with numpy, Pillow, OpenImageIO, onnxruntime; REF/models/pose
#   STAGE=light                     repeats only what follows the GPU
#   KEEP=128                        repaints only from that frame on
# A folder raw-NAME/ with a file "from-pc" was painted elsewhere and is used as it is.
set -euo pipefail
code=$(cd "$(dirname "$0")/.." && pwd)
number=$1; name=$2; who=$3; photo=$4; seed=$5; first=$6; end=$7
group=${GROUP:-v5}; before=${8:-$group}; run=${RUN:-s5}-$name
over=(); [ "$before" = "$group" ] || over=(--over "$before")
last=$(($(find "$group/" -name '[0-9]*.png' | wc -l) - 1))
rm -rf "only-$name"
"$PY" "$code/passenger_index.py" "$group" "$number" "only-$name" --frames "$first" "$end" --around "$group-around" ${over[@]+"${over[@]}"}
"$PY" "$code/passenger_repaint.py" prepare "only-$name" "work-$name"
while [ -f "on-pc-$name" ]; do sleep 5; done
if [ "${STAGE:-}" != light ] && [ ! -f "raw-$name/from-pc" ]; then
  ssh -o BatchMode=yes "$GPU" "mkdir -p $GPU_DIR/photos $GPU_DIR/work-$run"
  rsync -a "photos/$photo" "$GPU:$GPU_DIR/photos/"; rsync -a "work-$name/" "$GPU:$GPU_DIR/work-$run/"
  ssh -o BatchMode=yes "$GPU" "$GPU_DIR/paint.sh $run $seed $who $photo ${KEEP:+--keep $KEEP}" </dev/null
  mkdir -p "raw-$name"; rsync -a "$GPU:$GPU_DIR/out/$run/" "raw-$name/"
fi
rm -rf "lit-$name"; "$PY" "$code/passenger_light.py" "only-$name" "work-$name" "raw-$name" "lit-$name" --who "$who"
"$PY" "$code/passenger_repaint.py" restore "only-$name" "work-$name" "lit-$name"
# On its own, so that the GPU gets the next passenger a minute earlier.
("$PY" "$code/passenger_repaint_check.py" "only-$name" "work-$name" "lit-$name" "$REF/models/pose/end2end.onnx" > "check-$name.log" 2>&1 &)
"$PY" "$code/passenger_reflection.py" "only-$name" "lit-$name" 2>&1 | tail -1 || true
# Without a reflection for every frame, the pictures without one are used throughout.
n=$((end - first)); from=mirror; [ "$(ls "lit-$name/mirror" 2>/dev/null | wc -l)" -eq "$n" ] || from=full
rm -rf "done-$name"; mkdir "done-$name"
for i in $(seq 0 "$last"); do
  f=$(printf %04d "$i"); s="$before/$f.png"
  if [ "$i" -ge "$first" ] && [ "$i" -lt "$end" ]; then s="lit-$name/$from/$(printf %04d $((i - first))).png"; fi
  ln -f "$s" "done-$name/$f.png"
done
echo "DONE $name from $from"
