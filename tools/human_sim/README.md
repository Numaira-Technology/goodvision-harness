# One simulated person who trips

## By physics (current)

1. `walk_export.py` (Blender): joints of the Rocketbox person in CMU walks.
2. `person.py`: MuJoCo person with the same bones, masses, joint ranges and strength.
3. `fall.py`: follows the walk, a real object catches the swinging foot, then
   rules make him step, reach for the floor, bend and lift his head. A push on
   the pelvis balances the walk (0.36 to 0.65 body weights on average); it ends
   at the hit.
4. `fall_video.py`: four falls side by side.

## From a recording (stopped)

The owner wants falls that need no video. Kept for the readers they share.

Motion from a stereo recording, put on a 3D person and filmed in the hall.
Everything runs on the local machine. Recordings, assets and output stay out of git.

1. `track.py`: landmarks of the person in both cameras (MediaPipe Pose Landmarker heavy).
2. `solve.py`: joints in metres above the floor.
3. `trip.py` (Blender): a CMU walk faded into the fall, on a Rocketbox person.
   `actor.py` does the same for a plain CMU clip. `contact.py` prints how far
   each body part is from the floor.
4. `film.py` (Blender, with the hall open): PNG, depth and joints for the repaint.
5. `movie.py`: video and contact sheet.

| Part | Licence | Limit |
|---|---|---|
| Pose Landmarker heavy | Apache 2.0 | The model card puts surveillance out of scope |
| Rocketbox | MIT | |
| CMU mocap | Free, commercial use included | |

SMPL-based extractors (WHAM, GVHMR) were left out for the licence of the body model.
SAM 3D Body allows commercial use, but its weights need an approved request.
