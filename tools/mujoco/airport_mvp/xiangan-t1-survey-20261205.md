# Xiamen Xiang'an T1 departure hall from public posts (2026-12-05)

What Xiang'an T1's departure hall looks like and measures, from public
Xiaohongshu notes and Douyin videos, to build the customer demo before we have
drawings. Every figure is marked: **stated** (a post gives the number),
**measured** (read off photos, with the reference used) or **assumed** (an
industry-typical value with nothing in the photos against it). Replace them
with the drawings when we get them.

## Method and limits

Searched 2026-12-05 in a logged-in browser: Xiaohongshu for 翔安机场 plus 值机,
出发大厅, T1 内部, 航站楼 实景, 安检, 候机 (147 notes opened, 79 kept for
mentioning Xiang'an's interior, 493 images), and Douyin for 翔安机场 plus
出发大厅, 值机, 航站楼 内部, 实拍 (5 videos kept, frames every 5 s). The
images are copyrighted and stay out of the repository; the sources below are
links. Photos date from the fit-out (2026-01) to the trial runs (2026-11);
some show protective film, unfinished signage or a screen showing a 千里江山图
landscape that was later replaced by airline branding (6ae5a17f).

No post gives plan dimensions beyond the counts below. Distances read off
photos are rough (single wide-angle frames, a standing adult of about 1.7 m
as the scale).

## Facts stated in posts, checked against official sources

Checked 2026-12-06. **Official** is a government or operator document, or
a named official or the designer quoted directly. **Press** is a state
newspaper (厦门日报, 厦门晚报, 海峡导报) in its own words, with no official
quoted. **Unconfirmed** means only posts or self-media give it. The
official and press sources are listed under Sources.

| Fact | Value | Posts | Check |
| --- | --- | --- | --- |
| Departure check-in | 3F; part of domestic check-in and security on 2F | 6a0edfb7, 6af7de4c | press (X1) |
| Check-in islands | 6: three international and HK/Macau/Taiwan, three domestic | 6b0ce95b | press (X1); the letters A-C international, D-F domestic in X3 contradict photo 284's sign "国际/港/澳/台 F13-23", and X3 also letters the piers A-F |
| Check-in counters | 138 in all; 23 per island | 6af7de4c, 6b0ce95b | unconfirmed |
| Self-service terminals | 274 | 69a43b9a, 6af7de4c | unconfirmed: press X3, X4 give 274, while a named official gave "两百台左右" in Dec 2025 (X1) |
| Island display | a 360-degree LED ring over each island | 69a43b9a | press (X4); "first in China" unconfirmed |
| Dragon-boat skylight 同舟竞渡 | 602 wood-grain battens (木纹格栅, 方通), 13 strip skylights a side as its oars, 8000 m2 of roof skylights; 258 m long north to south | 6af7c3f6 | official (X5, the builder's correspondent; X6 from the designer's interview); the length press (X7) |
| Commercial mezzanine | 3.5F, over the departure hall's dock wall | 69a43b9a | press (X4); the designer describes it (X6) |
| Terminal area | 550,000 m2 | 69ef5193, 6a7cbef6 | official (X2) |
| Design throughput | 45 million passengers a year: the airport's present phase (T1 its only terminal), 85 million long term | 6af7c3f6 | official (X2) |
| Security to furthest gate | 640 m | 6af7c3f6 | press (X1, X6); a timed walk to gate B72 gives about 750 m (X3) |
| Opening | 2026-12-24, Gaoqi closing at the same time | 6a125d62 | official (X8, X9); "the night of 2026-12-23" is unconfirmed |
| Roof | 118,000 m2 of metal roof, double-pitched in three tiers of eaves; one main building and six piers | | press (X7, X6) |
| Boarding bridges | 78 fixed | | official (X2) |

No official or press source gives the hall's plan dimensions, its ceiling
height, the number of security lanes, or a floor plan or section.

## Site plan from satellite imagery

Measured 2026-12-05 on Esri World Imagery tiles at zoom 18 (0.543 m a
pixel at this latitude), stitched and rotated onto the boat's axis. The
imagery predates opening (site works still visible) and stays out of the
repository, like the photos. OpenStreetMap (Overpass API, ODbL) maps the two
runways but not the terminal; their ends, projected onto the tiles, fall on
the runway strips, which checks the tiles' georeferencing.

Frame: origin at the middle of the boat skylight, x along the boat's axis,
y towards landside (the GTC). Readings are to about ±3 m: roof edges and
parapets are not sharp at this resolution.

| Element | Value | Basis |
| --- | --- | --- |
| Runways (OSM) | 07/25: 3803 m, bearing 237.7°; 06/24: 3523 m, bearing 57.6° | OSM ways, measured between their end nodes |
| Terminal plan | X: a main building with four piers leaving its corners diagonally | measured |
| Boat axis | bearing about 148°/328°, perpendicular to the runways; landside faces about 238° | measured |
| Boat skylight | about 250 m long (x −125 to +127), about 33 m wide at mid-length, a lens tapering to points | measured |
| Oar skylights | 13 a side (stated) at about 18 m pitch (x −108 to +108). Each is a shaft from the boat out to a blade about 3.3 m wide: on the roof the shaft is a dark line about 1 m wide, from below a thin slot (photo 286; assumed 0.2 m). Landside blades, metres from the axis, middle oar to outermost: 45-85, 45-83, 42-78, 41-72, 39-62, 36-56, 30-41 (±3 m; the middle ones partly under a label). A blade is as wide all along with round ends (photos 51, 286; the sheet's dark bars); a smooth flare from the shaft, modelled until 2026-12-06, made it read narrowing away from the camera | measured |
| Main building roof | about 300 m along x; about 270 m deep (y −140 to +129) | measured |
| Landside roof edge | y +129, over the curb road to the GTC; a glazed band at y +100 to +106 and a 22 m strip of roof beyond it, likely a canopy | measured |
| Piers | four, about 40 m wide, leaving at about 45° from the main building's corners | measured |

Structure from motion does not recover the hall from the public videos
(tried 2026-12-05, COLMAP 4.2 via pycolmap, SIFT, sequential matching): the
official tour (7699502194597563049, 52-80 s, 140 frames) cuts every 3 s and
falls apart into five unconnected pieces, the largest only the dock wall;
the walkthrough (7650441149425196517, 226-330 s, 313 frames) gives ten
pieces of up to 64 frames, mostly close-ups of the ceiling, the wall and the
presenter, with no common frame to tie the islands to the boat. Placing the
islands needs single-photo calibration or the drawings instead.

How the plan and the photos fit together, as `xiangan_t1.py` now builds it:

- The boat runs **parallel** to the landside facade along the middle of the
  building. The facade is taken at the glazed band 104 m from the boat's
  axis, the 22 m beyond it as a canopy over the curb (inferred).
- The gunwale, the battens' lower ends, waves: down to about 5.5 m at the
  tree columns' forks, up to about 10 m midway between them (photos 51,
  172, scaled by the welcome screen taken as 3.5 m tall; rough). The
  battens run straight from the glazing down to the gunwale, and between
  the tree columns plain columns rise through them (172). In daylight the
  battens are a pale wood (51, 172); the orange of 45, 46 and 277 is their
  own lighting at dusk.
- The islands run in from the facade towards the boat, their pods at the
  landside end (photos 51, 284: the pod faces the camera, the boat and its
  tree columns beyond the islands' far ends). Photo 284 shows F, E and D in
  a row.
- Islands on every other oar, the oars between over the aisles (inferred):
  6 islands and 7 aisles make the 13 oars at 18 m, so islands 36 m apart,
  symmetric about the boat's middle.
- The islands' far ends stop about 8 m short of the gunwale: matched to
  photo 51 (69° across), where the far end, the gunwale and the tree column
  beyond are all about 58 m from the camera by the rings' and the battens'
  heights.
- Domestic security is beyond the boat (photo 51 shows the dock wall past
  it; photo 173 the security line under the mezzanine). Its distance from
  the boat is assumed.
- Island F's international counters are 13-23 (photo 284's sign), one side
  of the island: the 12 and 11 split.
- We model the whole 300 m of the facade, all six islands, and from the
  facade to security, 138 m. (Until 2026-12-06 the middle 180 m and islands
  B-E; the reference views end at F and see the hall go on beyond it.)

## What the hall looks like

**Check-in island** (36, 37, 47, 90, 169, 206, 209, 284, 330). A long island of
white counters with light-oak posts between positions, a bag belt and scale
at each, under a white bulkhead. Its landside end is a rounded white pod
(information or premium counter). Over the whole island hangs the LED ring:
a stadium-shaped band that follows both counter rows and wraps round the
end, with a white soffit and top fascia, hung from the ceiling on the island's
centre line. The ring shows airline branding (Xiamen Air blue, China
Southern, Hebei Airlines), "厦门翔安国际机场欢迎您" and scenic pictures. A
black cube with the island's letter in green sits on top of the ring at the
landside end.

**Ceiling** (36, 41, 90, 97, 285). Mostly a flat, light grey-white ceiling
with long strip skylights fitted with white grilles, set in rows.
Down the hall's middle runs the dragon boat (60-65, 158, 279, 280, 482):
a long hull-shaped skylight whose sides are hundreds of vertical
wood-grain battens (木纹格栅, X5), orange-gold in daylight, rising from white tree columns
that branch into three or four arms. Outside the boat the columns are plain
white cylinders.

**Floor** (36, 90, 156, 284). Light grey speckled polished stone, reflecting
like a mirror: ceiling, rings and people show clearly in it. Large tiles
with thin darker joints.

**Self-service kiosks** (39, 41, 123, 442). Rows of slim white kiosks with a
tilted blue screen, about 1 m apart, in front of the islands and beside them,
marked by a black totem "自助值机 Self Check-in" with a green pictogram.

**Signs** (84, 124, 389). Black panels with white Chinese and English text:
green pictograms for departures and check-in, red for services and toilets,
white arrows. Overhead signs hang from the ceiling; free-standing ones stand
on two posts. Flight information on large black screens on stands.

**Security entrance** (374, 457, 459). White e-gates with face-recognition
screens on posts, behind a long LED banner "厦门翔安国际机场欢迎您 / Welcome to
Xiamen Xiang'an International Airport".

**Also in the hall.** Planters of palms and shrubs in white curved beds (279,
375, 454-456); a "dock wall" of carved granite blocks planted on top (31, 78,
Douyin 7650441149425196517 at 300-390 s); a red-brick 大厝 facade with arches
(29, 306, 384); a glass curtain wall with white mullions on the landside.

## Dimensions

| Element | Value | Basis |
| --- | --- | --- |
| Islands | 6 | press (X1) |
| Counters per island | 23: 12 and 11 on the two sides | posts only (unconfirmed); split from photo 284 (F13-23 international) |
| Counter pitch | 2.0-2.4 m | measured for Chinese halls in terminal-survey-20261204.md; 37 consistent |
| Ring screen | lower edge 3.1 m, upper edge 4.0 m above the floor | measured by structure from motion on the door-4 walk (`references/xiangan_t1/landmarks.json`: `ring_screen_bottom_m`, `ring_screen_top_m`); supersedes about 4 m / 1 m read off adult heights in 284 |
| Ring plan | stadium around the island, 13.3 m across at its landside end (island F), a white brim 0.7 m beyond the screen | width measured by structure from motion (`landmarks.json`: `ring_head_width_m`); brim assumed. The earlier 8.1 m came from photo 36, which shows the information desk's ring, not an island's |
| End pod | counter about 6 m across; white core about 5.3 m, up to the ring, round the column | measured in 36, 47 against the person |
| Ring screen brightness | white about 500 cd/m2 | assumed: indoor LED displays are dimmed to 400-600 of their 800-1500 cd/m2. The photos cannot give it: in 36 the ring reads 245/255, near clipping, where the ceiling reads 107, which says only that it is several times brighter (and 36's ring is the information desk's) |
| Kiosk | about 1.6 m tall, 0.5 m wide, 1 m apart | assumed (typical); spacing measured in 39 |
| Boat battens | 602 | official (X5) |
| Boat strip skylights | 13 a side | official (X5) |
| Ceiling height | about 18 m | measured roughly in 42: about 14 ring heights from the ring's top to the ceiling up a column |
| Building plan | about 300 × 270 m; boat about 250 × 33 m | measured on satellite imagery (above); the boat's 258 m stated (X7) |
| Island positions, security line | unknown | not visible from above; next from the Douyin walkthrough |

## Sources

Xiaohongshu notes are at `https://www.xiaohongshu.com/explore/<id>`; numbers
in brackets above are the photo numbers in our private contact sheets.

- 69a43b9a000000001b0155c2 有被厦门翔安机场惊艳到！ (36, 37, 39, 41, 47)
- 69c67060000000001f001467 厦门翔安国际机场等待起飞 (51)
- 6af7c3f60000000009023a9e 中国院作品：厦门翔安国际机场 (277-292; boat facts)
- 6af7de4c000000002a02bdf0 厦大记者抢先看翔安新机场 (138 counters, 274 terminals)
- 6b0ce95b000000002b03fd2e 翔安机场出发大厅 (6 islands, 23 counters; 442)
- 6ab2206e000000003003dd31 首次旅客演练，亲历国际出港全流程 (169)
- 6ae5a17f000000001001036f 翔安机场细节有在改进 (206)
- 6afb04450000000018026a6a 翔安新机场初体验 (330)
- 6b0d3892000000002903fdf0 实景曝光！厦门翔安机场内部大剧透 (457, 459)
- 6b055fc9000000002501c323 翔安国际机场T1航站楼 (374, 375)
- 6a125d62000000000603238d 翔安国际机场内部新图 (84)
- 6b058a9b0000000026010829 翔安机场的配置也太懂出行 (389)

Douyin videos are at `https://www.douyin.com/video/<id>`:

- 7650441149425196517: a 10-minute walk through the hall during trials
  (check-in islands 225-240 s, boat 245-280 s, dock wall 300-390 s,
  security 420-515 s).
- 7699502194597563049: official tour with captions naming each space (值机岛
  环形屏, 龙舟天窗, 国内/国际出发安检).

Maps:

- Esri World Imagery, `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer`,
  zoom 15 for the site and 18 for the terminal (24.5365-24.5525 N,
  118.3495-118.3675 E). Read for measurement only, not copied in.
- OpenStreetMap via the Overpass API (`aeroway` within 24.50-24.58 N,
  118.31-118.40 E), © OpenStreetMap contributors, ODbL.

Not Xiang'an: photos 183-191, 199 and 200 are a speculative northern
expansion of Gaoqi (T5) posted with Xiang'an tags; they are not evidence
for anything here.

Official and press sources (checked 2026-12-06):

- X1 厦门日报 via 厦门网, 2025-12-22, 《值机➝安检➝登机 翔安国际机场"刷脸通行"超丝滑》,
  https://news.xmnn.cn/xmxw/202512/t20251222_384496.html
- X2 福建省发展和改革委员会, 2021-11-11, 《厦门新机场航站区及配套工程初步设计获中国民航局、福建省政府联合批复》,
  https://fgw.fujian.gov.cn/zwgk/xwdt/bwdt/202111/t20211112_5772624.htm
- X3 海峡导报 via 光明网, 2026-11-16, 《厦门翔安国际机场乘机全流程实测》,
  https://m.gmw.cn/2026-11/16/content_1304586635.htm
- X4 海峡导报 via 东南网, 2026-01-23, https://xm.fjsen.com/wap/2026-01/23/content_32119802.htm
- X5 中国民航网, 2026-08-14, 《厦门翔安国际机场：风从海上来，翼自"云"端生》,
  http://caacnews.com.cn/1/5/202608/t20260814_1396738.html
- X6 厦门晚报, 2026-11-06, interview with the design lead 杨金鹏 (中国建筑设计研究院),
  https://news.ifeng.com/c/8xpgzpYOeGv
- X7 厦门日报 via 东南网, 2025-11-30, https://xm.fjsen.com/wap/2025-11/30/content_32088114.htm
- X8 民航局空管局航行情报服务中心, 2025-12, 2026 aeronautical data change plan,
  华东 sheet row 16 (厦门翔安国际机场启用, AIRAC 2026-12-24),
  https://www.aischina.com/CN/News.aspx?id=C03765C96F42D2F6
- X9 海西晨报 via 厦门网, 2026-10-12, the operator's announcement that Gaoqi
  closes as Xiang'an opens, https://news.xmnn.cn/xmxw/202610/t20261012_455242.html
