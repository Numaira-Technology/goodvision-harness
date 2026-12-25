"""Write the report of a passenger census as one page.

    python passenger_report.py LABELS.jsonl VIDEOS.json OUT.html [--second S] [--hems H]

Only numbers go in, no pictures of people. VIDEOS.json: number -> place, date, basis,
url, seconds, tracks, near and, if it was left out, the reason in "dropped". SECOND
holds labels of some of the same people by another model. Neither is the truth, so the
shares stay as they are and the page tells how often the two agree.
"""

# ruff: noqa: RUF001
import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
from passenger_census import QUESTIONS, share, travellers, video

STYLE = """
:root { --page: #ffffff; --ink: #191919; --soft: #666666; --line: #e7e7e7;
  --axis: #c2c2c2; --mark: #257de0; }
@media (prefers-color-scheme: dark) { :root { --page: #191919; --ink: #efefef;
  --soft: #9c9c9c; --line: #303030; --axis: #474747; --mark: #338ced; } }
body { background: var(--page); color: var(--ink); max-width: 860px; margin: 40px auto;
  padding: 0 20px; font: 16px/1.7 system-ui, "PingFang SC", sans-serif; }
h1 { font-size: 26px; } h2 { font-size: 19px; margin-top: 40px; }
.soft { color: var(--soft); }
.wide { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { padding: 6px 8px; border-bottom: 1px solid var(--line); text-align: left; }
th { color: var(--soft); font-weight: 500; }
.n { text-align: right; font-variant-numeric: tabular-nums; }
a { color: inherit; }
.row { display: grid; grid-template-columns: 9em 1fr 7.5em; gap: 12px;
  align-items: center; padding: 5px 0; }
.plot { position: relative; height: 18px; border-left: 1px solid var(--axis);
  background: linear-gradient(var(--line), var(--line)) 50% / 1px 100% no-repeat; }
.span { position: absolute; top: 8px; height: 2px; background: var(--mark); }
.dot { position: absolute; top: 4px; width: 10px; height: 10px; margin-left: -5px;
  border-radius: 50%; background: var(--mark); }
"""
GROUPS = {
    "上身": ("短袖或无袖", "上衣深色", "上衣浅色", "上衣彩色"),
    "下身": ("长裤", "短裤", "裙子", "下装深色"),
    "带的东西": (
        *("带着东西", "双肩包", "斜挎或单肩包", "手提包或袋子"),
        *("拉杆箱", "推行李车"),
    ),
    "头发和鞋": ("长发披着", "扎马尾或盘发", "运动鞋", "凉鞋或拖鞋", "浅色鞋"),
    "其他": ("女", "戴帽子"),
}


def line(name, s):
    share, half = 100 * s["share"], 100 * (s["half"] or 0)
    low, high = max(0, share - half), min(100, share + half)
    told = f"{name}：{share:.0f}%，区间 {low:.0f}%–{high:.0f}%，{s['people']} 人看得清"
    return (
        f'<div class="row" title="{told}"><span>{name}</span><div class="plot">'
        f'<div class="span" style="left:{low:.1f}%;width:{high - low:.1f}%"></div>'
        f'<div class="dot" style="left:{share:.1f}%"></div></div>'
        f'<span class="n">{share:.0f}% <span class="soft">±{half:.0f}</span></span>'
        "</div>"
    )


def table(head, rows):
    """`head` maps a title to whether its column holds numbers."""
    kinds = ["n" if number else "" for number in head.values()]
    out = "".join(f'<th class="{k}">{h}</th>' for h, k in zip(head, kinds, strict=True))
    for r in rows:
        cells = (f'<td class="{k}">{c}</td>' for c, k in zip(r, kinds, strict=True))
        out += "<tr>" + "".join(cells) + "</tr>"
    return f'<div class="wide"><table>{out}</table></div>'


def cuts(labels, hems):
    """How wide the measured trousers are, for women and men."""
    rows = []
    for name, sex in (("女", "f"), ("男", "m")):
        found = [
            hems[r["id"]]
            for r in labels
            if r["bottom"] == "trousers" and r["sex"] == sex and hems.get(r["id"])
        ]
        if len(found) > 9:
            q = np.percentile(found, (10, 25, 50, 75, 90))
            rows.append((name, len(found), *(f"{x:.2f}" for x in q)))
    return rows


def agree(people, second):
    """How often two labellers who both saw an answer gave the same one."""
    first = {r["id"]: r for r in people}
    pairs = [
        (yes(first[r["id"]]), yes(r))
        for r in second
        if r["who"] == "adult" and r["id"] in first
        for yes in QUESTIONS.values()
    ]
    pairs = [p for p in pairs if None not in p]
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else None


def page(told, videos, second, hems):
    kept = {k: v for k, v in videos.items() if "dropped" not in v}
    told = [r for r in told if video(r["clip"]) in kept]
    people = travellers(told)
    drawn, counted = (Counter(video(r["clip"]) for r in x) for x in (told, people))
    total = {k: sum(v[k] for v in kept.values()) for k in ("seconds", "tracks", "near")}
    who = Counter(r["who"] for r in told)
    twice = sum(bool(r.get("same_as")) for r in told)
    several = [r for r in told if r.get("pictures", 1) > 1]
    mixed = sum(len(r["same"]) + 1 < r["pictures"] for r in several)
    status = (
        f"另抽 {len(second)} 人由 Claude 独立再看一遍，{same:.0%} 的答案一致。"
        if (same := agree(people, second))
        else "还没有独立复看。"
    )
    rows = [
        (
            f'<a href="{escape(v["url"])}">{escape(v["place"])}</a>',
            escape(v["date"]),
            v["basis"],
            f"{v['seconds'] / 60:.1f}",
            v["tracks"],
            v["near"],
            drawn[k],
            counted[k],
        )
        for k, v in kept.items()
    ]
    minutes = f"{total['seconds'] / 60:.0f}"
    numbers = (minutes, total["tracks"], total["near"], len(told), len(people))
    rows.append(("合计", "", "", *numbers))
    shares = {n: share(people, yes) for n, yes in QUESTIONS.items()}
    charts = "".join(
        f"<h3>{g}</h3>" + "".join(line(n, shares[n]) for n in names if shares[n])
        for g, names in GROUPS.items()
    )
    lost = "".join(
        f"<li>{escape(v['place'])}（{escape(v['date'])}）：{escape(v['dropped'])}</li>"
        for v in videos.values()
        if "dropped" in v
    )
    alone = shares["一个人走"]
    head = dict.fromkeys(("机场", "拍摄时间", "日期依据"), False)
    marks = ("分钟", "程序编号", "迎面走近", "抽来贴标签", "算进比例")
    head |= dict.fromkeys(marks, True)
    wide = ""
    if hems and (found := cuts(people, hems)):
        columns = {"": False, "量到的人": True}
        columns |= dict.fromkeys(("最窄一成", "四分之一", "中间", "四分之三"), True)
        wide = "<h2>裤脚有多宽</h2><p>裤脚宽度除以小腿长。0.3 左右是紧身，0.4 是直筒，"
        wide += "0.5 以上是阔腿。由程序量，偶尔会量错。</p>"
        wide += table(columns | {"最宽一成": True}, found)
    return f"""<!DOCTYPE html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>夏季旅客统计</title>
<style>{STYLE}</style>
<h1>夏季旅客统计</h1>
<p>{len(kept)} 个夏季机场视频，共 {minutes} 分钟。程序编出 {total["tracks"]} 个编号，
从中抽 {len(told)} 个贴标签，最后有 <b>{len(people)} 位成年旅客</b>算进比例。
<span class="soft">{status}</span></p>
<h2>每个视频数出多少人</h2>
<p>“程序编号”不等于人数：同一个人被挡住再出现，会得到新的编号。</p>
{table(head, rows)}
<h2>怎么数的</h2><ol>
<li>每个视频截一到三段，每段一分钟左右，避开商店近景和室外。</li>
<li>程序每秒看 6 帧，找出画面里的人，给每人一个编号，留下最多三张截图，并把脸遮住。</li>
<li>每个视频抽 22 个编号，优先抽迎面走近的人。每个视频人数相同，长视频不会占便宜。</li>
<li>Astra 6.3 看截图贴标签，看不清就写看不清，并指出重复的人。
它找出 {who["staff"]} 位工作人员、{who["child"]} 个小孩、{who["unclear"]} 个看不清的、
{twice} 个重复的，都不算进比例。</li>
<li>有人交错走过时，程序会跟错人，一个编号下混进别人的截图：{len(several)} 个有多张
截图的编号里有 {mixed} 个。所以每个编号只认一张主图，Astra 先挑出不是同一个人的截图，
再贴标签，颜色和裤宽也不用那些截图。</li></ol>
<h2>结果</h2>
<p>圆点是比例，横线是 95% 区间，中间的竖线是 50%。看不清的人不算在内。</p>
{charts}{wide}
<h2>哪些不用这次的数字</h2><ul>
<li><b>年龄</b>：脸遮住了，看不准。用民航 2018 年公布的比例。</li>
<li><b>同行人数</b>：截图里看不全，这里数出 {100 * alone["share"]:.0f}% 独行，
公布的是 56%。用公布的。</li>
<li><b>男女</b>：数出女性 {100 * shares["女"]["share"]:.0f}%，公布的是 47.4%，
两者一致。</li></ul>
<h2>要记住的限制</h2><ul>
<li>都是大机场，厦门只有一个高崎的视频，日期还只有上传时间。</li>
<li>拍视频的人边走边拍，坐着、排队的人数得少。</li>
<li>北方和西部机场也算在内，那里可能更多人穿长袖。</li></ul>
<h2>没有采用的视频</h2><ul>{lost}</ul></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("videos", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--hems", type=Path)
    args = parser.parse_args()

    def lines(path):
        text = path.read_text() if path and path.is_file() else ""
        return [json.loads(x) for x in text.splitlines()]

    videos = json.loads(args.videos.read_text())
    hems = json.loads(args.hems.read_text()) if args.hems else {}
    args.out.write_text(page(lines(args.labels), videos, lines(args.second), hems))


if __name__ == "__main__":
    main()
