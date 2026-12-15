"""Optional offline render with Playwright Chromium and ffmpeg."""

import os
import subprocess

from build import pack
from cell import ROOT
from playwright.sync_api import sync_playwright


def render():
    # Use a fixed clock for recording only.
    js = ROOT / "viewer.js"
    script = js.read_text(encoding="utf-8").replace(
        "requestAnimationFrame(loop);",
        """window.paint=(idx,number)=>{
        if(idx!==index){choose(idx);setCam(idx===3)}
        pause();draw(Math.min(number/25,6.1));
        document.getElementById('timing').style.width=(Math.min(number/25/6.1,1)*100)+'%';
    };""",
    )
    out = ROOT / "outputs"
    html = (
        (ROOT / "viewer.html")
        .read_text(encoding="utf-8")
        .replace(
            "</head>",
            """<style>
    main{padding:26px 20px 0;max-width:1264px}.stage,.side{height:498px}
    .top div,.ctrl,.lower,details{display:none}footer{margin-top:9px}
    .side p,.foot,.line,.flag,button,.sub{font-size:14px}.side p{margin:10px 0}
    .top,.live{font-size:14px}.live b{font-size:16px}
    #timing{position:absolute;bottom:0;left:0;background:#4be1bc;height:4px;z-index:2}
    </style></head>""",
        )
        .replace('<div class="live">', '<div id="timing"></div><div class="live">')
    )
    pack(script, html, out / "movie-frame.html")
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.getenv("CHROMIUM") or None,
            args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"],
        )
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        page.on("pageerror", lambda msg: print(msg))
        page.goto((out / "movie-frame.html").as_uri())
        enc = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "image2pipe",
                "-framerate",
                "25",
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "17",
                "-movflags",
                "+faststart",
                str(out / "piper-demo.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
        try:
            for i in range(4):
                for f in range(154):
                    page.evaluate("([i,f])=>window.paint(i,f)", [i, f])
                    im = page.screenshot(type="jpeg", quality=94)
                    if f == 72:
                        print("scene", i + 1, flush=True)
                    enc.stdin.write(im)
                for _ in range(21):
                    enc.stdin.write(im)
        finally:
            enc.stdin.close()
            browser.close()
            (out / "movie-frame.html").unlink(missing_ok=True)
            if enc.wait():
                raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    render()
