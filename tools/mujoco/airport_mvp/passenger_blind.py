"""Build one page that compares passenger routes without naming them.

    python passenger_blind.py SPEC.json OUT

SPEC lists rounds, each with a title, a question and candidates {route: file}.
Media is copied under random names. The answers sit encoded in the page until
every round has a vote.
"""

import base64
import html
import json
import random
import secrets
import shutil
import sys
from pathlib import Path

STYLE = """
:root { --ink: #1c2429; --soft: #5c6a72; --line: #d5dcdf; --paper: #f4f6f6;
  --card: #fff; --pick: #0b6e75; }
@media (prefers-color-scheme: dark) { :root { --ink: #e6ecee; --soft: #9aa8af;
  --line: #334046; --paper: #12181b; --card: #1a2327; --pick: #57c3cb; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink);
  font: 16px/1.65 system-ui, "PingFang SC", sans-serif; }
main { max-width: 1240px; margin: 0 auto; padding: 40px 20px 80px; }
h1 { font-size: 28px; line-height: 1.3; margin: 0 0 8px; }
h2 { font-size: 20px; margin: 56px 0 4px; }
p { max-width: 68ch; margin: 4px 0 16px; color: var(--soft); }
.row { display: grid; gap: 14px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr)); }
.row.wide { align-items: start;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 460px), 1fr)); }
.option { margin: 0; padding: 0; border: 2px solid var(--line); border-radius: 6px;
  background: var(--card); color: inherit; font: inherit; text-align: left;
  overflow: hidden; }
.option.picked { border-color: var(--pick); }
.option img, .option video { display: block; width: 100%; height: auto; }
.option video { max-height: 82vh; }
.option button { width: 100%; min-height: 48px; border: 0; background: none;
  color: inherit; font: inherit; cursor: pointer; }
.option.picked button { background: var(--pick); color: var(--card); }
button:focus-visible { outline: 3px solid var(--pick); outline-offset: -3px; }
.name { display: block; padding: 0 12px 12px; text-align: center;
  color: var(--soft); }
#done { margin-top: 48px; padding: 20px; border: 1px solid var(--line);
  border-radius: 6px; background: var(--card); }
#done button { min-height: 44px; padding: 0 18px; border: 1px solid var(--pick);
  border-radius: 4px; background: var(--pick); color: var(--card); font: inherit;
  cursor: pointer; }
#done button:disabled { opacity: .45; cursor: default; }
pre { white-space: pre-wrap; }
"""

SCRIPT = """
const key = 'passenger-blind-' + document.body.dataset.build;
let votes = {};
try { votes = JSON.parse(localStorage.getItem(key)) || {}; } catch {}
const bytes = Uint8Array.from(atob(document.body.dataset.sealed),
  c => c.charCodeAt(0));
const rounds = [...document.querySelectorAll('section[data-round]')];
const open = document.querySelector('#open');
function show() {
  for (const r of rounds) for (const o of r.querySelectorAll('.option')) {
    const on = votes[r.dataset.round] === o.dataset.slot;
    o.classList.toggle('picked', on);
    o.querySelector('button').setAttribute('aria-pressed', on);
  }
  const left = rounds.filter(r => !votes[r.dataset.round]).length;
  open.disabled = left > 0;
  document.querySelector('#left').textContent =
    left ? `还有 ${left} 组没选。` : '都选完了，可以揭晓。';
}
document.addEventListener('click', e => {
  const o = e.target.closest('.option button')?.closest('.option');
  if (!o) return;
  votes[o.closest('section').dataset.round] = o.dataset.slot;
  try { localStorage.setItem(key, JSON.stringify(votes)); } catch {}
  show();
});
open.addEventListener('click', () => {
  const names = JSON.parse(new TextDecoder().decode(bytes));
  const lines = [];
  for (const r of rounds) {
    const id = r.dataset.round;
    for (const o of r.querySelectorAll('.option')) {
      let n = o.querySelector('.name');
      if (!n) { n = document.createElement('span'); n.className = 'name'; o.append(n); }
      n.textContent = names[id][o.dataset.slot];
    }
    lines.push(`${r.querySelector('h2').textContent}：${names[id][votes[id]]}`);
  }
  document.querySelector('#result').textContent = lines.join('\\n');
  document.querySelector('#after').hidden = false;
});
show();
"""  # noqa: RUF001


def build(spec, base, out, seed=None):
    rng = random.Random(seed)
    media = out / "media"
    # Files of an earlier build would keep their old names beside the new ones.
    if media.exists():
        shutil.rmtree(media)
    media.mkdir(parents=True)

    def place(path):
        source = base / path
        name = secrets.token_hex(6) + source.suffix
        shutil.copyfile(source, media / name)
        return f"media/{name}"

    def show(path, label):
        source, label = place(path), html.escape(label)
        if source.endswith(".mp4"):
            return f'<video src="{source}" autoplay loop muted playsinline controls aria-label="{label}"></video>'  # noqa: E501
        return f'<img src="{source}" alt="{label}" loading="lazy">'

    answers, body = {}, []
    for i, item in enumerate(spec["rounds"]):
        order = list(item["candidates"].items())
        rng.shuffle(order)
        answers[i] = {}
        options = []
        for slot, (route, path) in zip("ABCDEF", order, strict=False):
            answers[i][slot] = route
            options.append(
                f'<div class="option" data-slot="{slot}">'
                f"{show(path, f'候选 {slot}')}"
                f'<button type="button" aria-pressed="false">选 {slot}</button></div>'
            )
        body.append(
            f'<section data-round="{i}"><h2>{html.escape(item["title"])}</h2>'
            f"<p>{html.escape(item['question'])}</p>"
            f'<div class="row">{"".join(options)}</div></section>'
        )
    after = []
    for item in spec.get("after", []):
        shown = "".join(
            f'<div class="option">{show(p, item["title"])}</div>'
            for p in item.get("media", [])
        )
        text = "".join(f"<p>{html.escape(t)}</p>" for t in item["text"])
        after.append(
            f"<section><h2>{html.escape(item['title'])}</h2>{text}"
            f'<div class="row wide">{shown}</div></section>'
        )
    sealed = base64.b64encode(json.dumps(answers, ensure_ascii=False).encode()).decode()
    title = html.escape(spec["title"])
    page = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{STYLE}</style></head>
<body data-build="{secrets.token_hex(4)}" data-sealed="{sealed}"><main>
<h1>{title}</h1><p>{html.escape(spec["intro"])}</p>
{"".join(body)}
<div id="done"><p id="left"></p>
<button type="button" id="open">揭晓方案名</button><pre id="result"></pre></div>
<div id="after" hidden>{"".join(after)}</div>
</main><script>{SCRIPT}</script></body></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    spec_path, folder = Path(sys.argv[1]), Path(sys.argv[2])
    build(json.loads(spec_path.read_text(encoding="utf-8")), spec_path.parent, folder)
