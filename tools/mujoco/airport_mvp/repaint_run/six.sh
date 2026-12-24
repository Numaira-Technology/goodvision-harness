#!/usr/bin/env bash
# six.sh : the 10-second scene of passenger_scene.py, farthest passenger first, each over the last.
# Stops at the first failure. Ends with done-cleo/, everyone pasted in.
here=$(cd "$(dirname "$0")" && pwd)
step() { "$here/person.sh" "$@" > "$2.log" 2>&1 && echo "$(date +%H:%M) $(tail -1 "$2.log")" || { echo "$2 failed: $(tail -2 "$2.log")"; exit 1; }; }
step 4 dan  han:stop  han-front-1.png  7 0 161
step 5 eve  tang:walk tang-front-1.png 7 0 145 done-dan
step 6 finn gao:walk  gao-front-1.png  7 0 157 done-eve
step 2 ben  wen:cross wen-side-1.png   7 0 133 done-finn
step 1 ada  qiu:walk  qiu-front-1.png  7 0 93  done-ben
step 3 cleo mei:away  mei-back-1.png   7 0 161 done-ada
echo SCENE_READY
