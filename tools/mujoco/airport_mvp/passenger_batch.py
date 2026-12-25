"""Walk and drape travellers of a register on another machine, many at a time.

    python passenger_batch.py REGISTER.csv OUTDIR ID... \\
        --host USER@HOST --root DIR [--seconds 6] [--still 60]

DIR on that machine holds what does not change from run to run: `drape/kit` (see
passenger_drape.py), `census/run.sh` (a Python with numpy) and `census/roots/blender`.
OUTDIR receives d<ID>.npz for passenger_show.py: 50 MB each for 4 s, 3 MB if only the
`still` frame is kept. About 60 s for two people and 90 s for
eight on 22 threads.
"""

import argparse
import shlex
import subprocess
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).parent


def script(root, run, ids, seconds, jobs, still=None):
    """What the other machine runs.

    Every run has a folder of its own, so that two agents who send work at the same
    time do not delete each other's results.
    """
    kept = "" if still is None else f" {still}"
    one = (
        f"{root}/census/run.sh code/passenger_drape.py reg.csv $1 {root}/drape/kit"
        f" p$1.npz --seconds {seconds:g} >$1.log 2>&1 &&"
        f" {root}/census/roots/blender/bin/blender -b -t 2 --python-exit-code 1"
        f" --python code/passenger_drape.py -- p$1.npz d$1.npz{kept} >>$1.log 2>&1"
        " || { echo $1 failed; tail -5 $1.log; }; rm -f p$1.npz"
    )
    # numpy would start a thread per core in every one of the processes.
    return (
        f"cd {run} && printf '%s\\n' {' '.join(ids)} |"
        f" OMP_NUM_THREADS=1 xargs -P {jobs} -I{{}} sh -c {shlex.quote(one)} sh {{}}"
    )


def missing(out, ids):
    return [i for i in ids if not (out / f"d{i}.npz").exists()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("register", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("ids", nargs="+", type=int)
    parser.add_argument("--host", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--still", type=int, help="keep this frame alone")
    parser.add_argument("--jobs", type=int, default=11)
    a = parser.parse_args()
    ids = [str(i) for i in a.ids]
    a.out.mkdir(parents=True, exist_ok=True)
    for i in ids:  # an old result must not pass for one of this run
        (a.out / f"d{i}.npz").unlink(missing_ok=True)
    run = f"{a.root}/drape/run-{uuid.uuid4().hex[:8]}"

    def call(*command):
        subprocess.run(command, check=True)

    call("ssh", a.host, f"mkdir -p {run}/code")
    try:
        call(
            "rsync", "-a", *map(str, sorted(HERE.glob("*.py"))), f"{a.host}:{run}/code/"
        )
        call("rsync", "-a", str(a.register), f"{a.host}:{run}/reg.csv")
        call("ssh", a.host, script(a.root, run, ids, a.seconds, a.jobs, a.still))
        call(
            "rsync",
            "-a",
            "--include=d*.npz",
            "--exclude=*",
            f"{a.host}:{run}/",
            f"{a.out}/",
        )
    finally:
        call("ssh", a.host, f"rm -rf {run}")
    if lost := missing(a.out, ids):
        sys.exit(f"no result for {', '.join(lost)}")


if __name__ == "__main__":
    main()
