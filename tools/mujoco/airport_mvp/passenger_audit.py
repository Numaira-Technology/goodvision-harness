"""Let a person check a random sample of the labelled travellers in the browser.

    python passenger_audit.py LABELS.jsonl STRIPS AUDIT.jsonl [--each 8] [--port 8765]

Serves one traveller at a time on this computer only. Every answer goes straight
to AUDIT.jsonl, so closing the page loses nothing. The labeller's own answer is
never shown: a person who sees it agrees with it. `passenger_census.py tally
--audit AUDIT.jsonl` then moves the shares by what the labeller got wrong.
"""

# ruff: noqa: RUF001
import argparse
import json
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from passenger_census import video

UNSEEN = "看不清"
ASK = [
    {
        "key": "bags",
        "ask": "带着什么？可以多选",
        "many": True,
        "say": {
            "backpack": "双肩包",
            "crossbody": "斜挎包",
            "shoulder": "单肩包",
            "handbag": "手提包",
            "plastic": "袋子",
            "suitcase": "拉杆箱",
            "trolley": "行李车",
            "none": "什么都没带",
        },
    },
    {
        "key": "top_tone",
        "ask": "上衣",
        "say": {"dark": "深色", "light": "浅色", "colour": "彩色、花纹或中间色"},
    },
    {
        "key": "bottom",
        "ask": "下装",
        "say": {
            "trousers": "长裤",
            "shorts": "短裤",
            "skirt": "半身裙",
            "dress": "连衣裙",
        },
    },
    {
        "key": "fit",
        "ask": "长裤的宽窄",
        "only": {"bottom": "trousers"},
        "say": {"slim": "紧身", "straight": "直筒", "wide": "宽松"},
    },
]
WHO = {"adult": "是", "staff": "工作人员", "child": "小孩", "unclear": UNSEEN}

STYLE = """
:root { --ink: #1c2429; --soft: #5c6a72; --line: #d5dcdf; --paper: #f4f6f6;
  --card: #fff; --pick: #0b6e75; }
@media (prefers-color-scheme: dark) { :root { --ink: #e6ecee; --soft: #9aa8af;
  --line: #334046; --paper: #12181b; --card: #1a2327; --pick: #57c3cb; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink);
  font: 16px/1.5 system-ui, "PingFang SC", sans-serif; }
main { max-width: 900px; margin: 0 auto; padding: 16px 20px 40px; }
#at { color: var(--soft); font-variant-numeric: tabular-nums; }
#strip { display: block; height: 420px; max-width: 100%; object-fit: contain;
  object-position: left; margin: 8px 0 12px; }
fieldset { border: 0; margin: 0 0 10px; padding: 0; display: flex; flex-wrap: wrap;
  gap: 8px; align-items: center; }
legend { float: left; width: 9.5em; padding: 0; }
button { min-height: 40px; padding: 0 14px; border: 1px solid var(--line);
  border-radius: 4px; background: var(--card); color: inherit; font: inherit;
  cursor: pointer; }
button[aria-pressed=true] { background: var(--pick); border-color: var(--pick);
  color: var(--card); }
button:disabled { opacity: .45; cursor: default; }
button:focus-visible { outline: 3px solid var(--pick); outline-offset: 2px; }
[hidden] { display: none !important; }
"""

SCRIPT = """
const { ask, who, unseen, people, told } = JSON.parse(
  document.querySelector('#data').textContent);
const $ = s => document.querySelector(s);
let at = people.findIndex((_, i) => !told[i]);
if (at < 0) at = people.length;
const start = i => told[i] || { who: 'adult' };
let now = start(at);
const wants = q => now.who === 'adult' &&
  (!q.only || Object.entries(q.only).every(([k, v]) => now[k] === v));
const full = () => now.who && ask.every(q => !wants(q) || q.key in now);
function button(label, on, act) {
  const b = document.createElement('button');
  b.type = 'button'; b.textContent = label;
  b.setAttribute('aria-pressed', on); b.onclick = act; return b;
}
function row(title, buttons) {
  const f = document.createElement('fieldset');
  const l = document.createElement('legend');
  l.textContent = title; f.append(l, ...buttons); return f;
}
function draw() {
  const over = at >= people.length;
  $('#person').hidden = over; $('#over').hidden = !over;
  $('#at').textContent = `${Math.min(at + 1, people.length)} / ${people.length}`;
  if (over) return;
  $('#strip').src = `strip/${at}`;
  const rows = [row('是成年旅客吗？', Object.entries(who).map(([k, v]) =>
    button(v, now.who === k, () => { now = { who: k }; draw(); })))];
  for (const q of ask) {
    if (!wants(q)) continue;
    const said = now[q.key];
    const press = k => {
      if (k === null) now[q.key] = null;
      else if (!q.many) now[q.key] = k;
      else if (k === 'none') now[q.key] = [];
      else {
        const had = Array.isArray(said) ? said : [];
        now[q.key] = had.includes(k) ? had.filter(x => x !== k) : [...had, k];
      }
      draw();
    };
    const on = k => q.many
      ? Array.isArray(said) && (k === 'none' ? !said.length : said.includes(k))
      : said === k;
    rows.push(row(q.ask, [...Object.entries(q.say).map(([k, v]) =>
      button(v, on(k), () => press(k))),
      button(unseen, said === null, () => press(null))]));
  }
  $('#rows').replaceChildren(...rows);
  $('#next').disabled = !full(); $('#back').disabled = at === 0;
}
async function next() {
  if (!full()) return;
  const r = await fetch('answer', { method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ at, said: now }) });
  if (!r.ok) { $('#trouble').hidden = false; return; }
  $('#trouble').hidden = true; told[at] = now; at += 1; now = start(at); draw();
}
$('#next').onclick = next;
$('#back').onclick = () => { at -= 1; now = start(at); draw(); };
document.addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.target.tagName !== 'BUTTON') next();
});
draw();
"""


def sample(rows, each, seed=1):
    """`each` labelled people of every video at random, in mixed order."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for r in rows:
        if not r.get("same_as"):
            groups[video(r["clip"])].append(r)
    picked = [
        groups[name][i]
        for name in sorted(groups)
        for i in rng.permutation(len(groups[name]))[:each]
    ]
    return [
        {"id": picked[i]["id"], "clip": picked[i]["clip"]}
        for i in rng.permutation(len(picked))
    ]


def accept(said):
    """The answer in the labeller's own words, or None if it is not one."""
    if not isinstance(said, dict) or said.get("who") not in WHO:
        return None
    out = {"who": said["who"]}
    if out["who"] != "adult":
        return out
    for q in ASK:
        if any(out.get(k) != v for k, v in q.get("only", {}).items()):
            continue
        if q["key"] not in said:
            return None
        value = said[q["key"]]
        if value is not None:
            parts = value if q.get("many") else [value]
            if not isinstance(parts, list) or any(p not in q["say"] for p in parts):
                return None
        out[q["key"]] = value
    return out


def page(people, told):
    data = {"ask": ASK, "who": WHO, "unseen": UNSEEN, "told": told}
    data["people"] = [p["id"] for p in people]
    text = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return (
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>核对旅客</title>'
        '<meta name="viewport" content="width=device-width">'
        f"<style>{STYLE}</style><main><details open><summary>这一页要做什么</summary>"
        "<p>这些人 Astra 已经贴过标签。请按你自己看到的再点一遍，"
        "用来算出它错了多少，再改正统计比例。看不清就点“看不清”。"
        "点“下一个”就存好了，随时可以停，做一部分也有用。</p></details>"
        '<span id="at"></span>'
        '<div id="person"><img id="strip" alt="同一个人的一到三个画面">'
        '<div id="rows"></div><button type="button" id="back">上一个</button> '
        '<button type="button" id="next">下一个</button>'
        '<p id="trouble" hidden>没有存上，请再点一次。</p></div>'
        '<p id="over" hidden>都核对完了，谢谢。可以关掉这一页。</p></main>'
        f'<script type="application/json" id="data">{text}</script>'
        f"<script>{SCRIPT}</script></html>"
    )


def serve(people, strips, answers, port):
    """A server for this computer only; `answers` keeps the latest say on each."""
    answers = Path(answers)
    said = {}
    if answers.exists():
        said = {r["id"]: r for r in map(json.loads, answers.read_text().splitlines())}

    class Page(BaseHTTPRequestHandler):
        def reply(self, code, kind, body=b""):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            part = self.path.strip("/").split("/")
            if part == [""]:
                told = {
                    i: said[p["id"]] for i, p in enumerate(people) if p["id"] in said
                }
                self.reply(200, "text/html; charset=utf-8", page(people, told).encode())
            elif (
                part[0] == "strip"
                and part[-1].isdigit()
                and int(part[-1]) < len(people)
            ):
                strip = Path(strips) / f"{people[int(part[-1])]['id']}.jpg"
                self.reply(200, "image/jpeg", strip.read_bytes())
            else:
                self.reply(404, "text/plain")

        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            try:
                told = json.loads(self.rfile.read(min(size, 10_000)))
                person, answer = people[int(told["at"])], accept(told["said"])
            except (ValueError, KeyError, IndexError, TypeError):
                answer = None
            if self.path != "/answer" or answer is None:
                self.reply(400, "text/plain")
                return
            said[person["id"]] = person | answer
            lines = [json.dumps(r, ensure_ascii=False) for r in said.values()]
            answers.write_text("\n".join(lines) + "\n")
            self.reply(204, "text/plain")

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("strips", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--each", type=int, default=8)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    rows = [json.loads(x) for x in args.labels.read_text().splitlines()]
    people = sample(rows, args.each)
    server = serve(people, args.strips, args.audit, args.port)
    print(f"{len(people)} people at http://127.0.0.1:{server.server_port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
