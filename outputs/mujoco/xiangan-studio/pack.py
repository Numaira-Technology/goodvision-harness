"""Offline WebGL study with local CC0 granite and Three.js."""
from pathlib import Path
from base64 import b64encode
root = Path(__file__).resolve().parent
def read(name):
    return (root / name).read_text()
def build(extra=""):
    three = "/*" + read("LICENSE") + "*/\nconst THREE={};(function(exports){\n" + read("three.cjs") + "\n})(THREE);"
    images = []
    for suffix in ("rgb", "roughness", "normal"):
        data=b64encode((root/f"stone/floor_{suffix}.png").read_bytes()).decode()
        images.append(f'<img hidden id="stone-{suffix}" src="data:image/png;base64,{data}">')
    js='window.addEventListener("load",()=>{\n'+read("island.js")+'\n'+read("terminal.js")+'\n'+extra+'\n});'
    return read("index.html").replace("<script>", "".join(images)+"<script>").replace("/* ENGINE */", three).replace("/* VIEWER */", js)
if __name__=="__main__":
    (root / "XiangAn-T1.html").write_text(build())
