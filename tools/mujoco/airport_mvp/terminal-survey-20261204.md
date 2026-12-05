# Chinese terminal interiors against the generator (2026-12-04)

What the departure halls of eleven Chinese airports look like in public
photos, and where `generate_terminal.py` differs. It guides what to build next
until we have the Xiang'an drawings. Dated: the generator described is the one
in this directory on that day.

## Method and limits

41 photos from Wikimedia Commons (CC BY-SA or CC0, listed at the end), chosen
for wide shots of departure halls, check-in islands and security, were
reviewed by eye, six per airport (Kunming and Xi'an share a sheet). Nothing
was measured: photos give layout, objects and materials, not dimensions.
Coverage is uneven (Xiamen Gaoqi T3 is the oldest hall here; Chongqing and
Wuhan had no usable photos, Xi'an two), and most photos are from 2017-2025.

OpenStreetMap was checked as a source of geometry: Baiyun T2, Pudong T1/T2
and Gaoqi T3 have their terminal outlines, gates and jet bridges mapped, but
no indoor features (`indoor=*` count 0 in each extract). Public BIM models of
whole terminals were not found; DWG plans exist on paid Chinese and English
CAD sites with licences to check one by one.

## By airport

| Airport | Check-in | Notable |
| --- | --- | --- |
| Beijing Daxing | Islands with lettered signs; numbered screen over each counter; self bag-drop and kiosks in front | Very high flowing ceiling with skylights; light polished granite; moving walkways; carpeted seating |
| Beijing Capital T3 | Islands with lettered totems (B, E) and a numbered band (H13, H14); belts between paired counters | Very tall slatted ceiling with skylights; large round columns; many trolleys; security as rows of lanes |
| Shanghai Pudong T2 | Islands lettered by banners hung in a row from the ceiling (B-E) | Wavy timber ceiling on Y-shaped steel columns; kiosk rows; carpet in the concourse |
| Shanghai Hongqiao T2 | **Linear**: counters along one wall in zones A-E with large letters on the wall | Flat, lower ceiling with downlights; free-standing kiosk rows in the hall; large flight board; art installations |
| Guangzhou Baiyun T2 | Islands with lettered totems (E-G) and sculpted end caps | Continuous skylights; moving walkways; shop atrium; ground staff in hi-vis vests; electric carts; indoor garden |
| Shenzhen Bao'an T3 | Islands with tall lettered totems | Honeycomb ceiling casting patches of daylight on the floor; white tree-like columns; free-standing flight boards; red-carpet priority lanes; yellow floor lines |
| Chengdu Tianfu | Islands lettered on the end caps, with screens | Information desk between islands; security as a long row of numbered lanes with gates; staff in hi-vis vests; strip skylights |
| Hangzhou Xiaoshan | Islands with lettered boxes (H, K, M, N) | Tree columns opening into skylights; kiosk rows in front of islands; security at the end of the hall |
| Xiamen Gaoqi | T3: islands (B), crowded | T3: lower suspended ceiling with downlights, dark patterned granite, school groups in matching vests, trolleys; T4: glass atrium with palms |
| Kunming Changshui | Islands with large lettered totems (D, E) | Golden ribbed ceiling; palm planters in the hall |
| Xi'an Xianyang T3 | Island (L) with kiosk rows | Steel truss roof; bins |

## Common to most halls

1. **Islands perpendicular to the landside facade**, their ends facing the
   landside aisle, each named by a large letter on a totem, end cap or banner
   (10 of 11; Hongqiao T2 is linear along a wall). The generator has this
   topology but no letters.
2. **Queue mazes** of retractable-belt stanchions in front of every counter
   bank. The generator has two straight rows of posts.
3. **Kiosk rows** (self check-in, self bag-drop) in front of or between
   islands, in at least seven airports. The generator has none.
4. **Passengers with luggage**: rolling suitcases, backpacks, shopping bags,
   trolleys; also groups, children, staff in uniform or hi-vis vests,
   cleaners. The generator's people carry nothing and are all alike in role.
5. **Polished stone floors** of large light or speckled tiles that reflect
   lights, signs and people; yellow guide lines. The generator's floor is a
   checkerboard.
6. **High ceilings with daylight** (skylights, honeycomb, strips) in the newer
   halls; flat lower ceilings with downlights in the older ones. The
   generator has a flat ceiling at 14 m and one directional light.
7. **Wayfinding and screens**: free-standing flight boards in the aisles,
   overhead direction signs, advertising lightboxes. The generator has a few
   sign boxes.
8. **Security** as a row of numbered lanes with gates and queue mazes, at the
   back or end of the hall. The generator has this at the end of the hall.
9. **Plants, art, retail** along the edges or on mezzanines.

## What to change, by priority

Priority weighs how much the camera sees it at 0.66 m and how often it appears.

1. People with suitcases, backpacks and trolleys; staff and groups.
2. Queue mazes; kiosk rows; lettered island signs.
3. Floor material (large reflective tiles instead of a checkerboard) and
   daylight patches.
4. A linear check-in layout as a second template.
5. Flight boards, advertising, plants; ceiling height and skylights varied by
   seed.
6. More islands for hub-sized halls (one source gives Capital T3 eleven
   check-in islands and 314 counters, [Airport Technology](https://www.airport-technology.com/projects/beijing-terminal/),
   unconfirmed).

Dimensions (island length and spacing, aisle widths, ceiling height) still
need drawings or design guidance; none of the above is measured.

## Dimensions from planning guidance

No public Chinese standard found gives check-in queue dimensions. The CAAC
draft [运输机场航站楼规划设计技术要求](https://www.caac.gov.cn/PHONE/HDJL/YJZJ/202401/P020240103308730644904.pdf)
sizes facilities from peak-hour passengers, processing rates and waiting
time; [MH/T 5047-2020](http://www.caac.gov.cn/XXGK/XXGK/BZGF/HYBZ/201708/P020210601432349029399.pdf)
sets accessible counters at 700-850 mm with a 1.5 m wheelchair turning circle
in front. US guidance gives the queue in front of a counter:

| Source | Queue depth from the counter | Other |
| --- | --- | --- |
| [ACRP Report 25, vol. 2](https://crp.trb.org/acrp0715/wp-content/themes/acrp-child/documents/031/original/ACRP_25_Airport_Passenger_Terminal_Planning_and_Design_Volume_2.pdf) | about 15-25 ft (4.5-7.6 m) | queue lane 4.5-5 ft (1.4-1.5 m) wide; at least 12 ft (3.7 m) of cross-circulation behind the queue |
| [FAA AC 150/5360-9](https://www.faa.gov/documentLibrary/media/advisory_circular/150-5360-9/150_5360_9_part3.pdf) (1980, superseded by [AC 150/5360-13A](https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC-150-5360-13A-Airport-Terminal-Planning.pdf)) | at least 20 ft (6 m) | |

These figures were read from search excerpts, some garbled; check the PDFs
before relying on them. Against them, the generator's island (desk faces
2.8 m either side of the island centre, queue posts at 4.6 m, islands 18 m
apart) has a queue zone about 1.8 m deep, three or four times too shallow,
and 12.4 m between facing counters, where two standard queues and the
circulation between them need about 13-19 m. Deepening the queues to
standard therefore also needs islands further apart than one 18 m bay.

## Dimensions measured from photos

Single-view metrology on five photos whose originals carry a 35 mm equivalent
focal length in EXIF (read through the Commons API). The focal length in pixels
comes from the full sensor diagonal; the principal point is the image centre
and roll is ignored. Standing people found by YOLO26-S, taken as 1.65 m tall,
fix the camera height and pitch by least squares; ground pixels are then
intersected with the floor. Counter screens are intersected with the vertical
plane of the counter row, whose direction is the one that makes the screens
evenly spaced (a free angle; checked against the row's base where visible).

| Photo | Camera fit | Counter pitch | Queue: counter face to front stanchion | Check |
| --- | --- | --- | --- | --- |
| Shenzhen T3, China Southern D | 1.74 m, 4 deg down, 11 px rms | 2.50 m (6 pitches, spread 0.08) | 5.6 and 5.9 m (two rows) | ball-top VIP posts 1.12-1.14 m |
| Chengdu Tianfu, Sichuan Airlines B | 1.75 m, 3 deg down, 20 px rms | pairs: 3.84 m module (spread 0.02), 1.46 m within a pair, 1.92 m per counter | 5.9 m priority lane; economy maze 8.4-10.3 m | |
| Hangzhou Xiaoshan, island H | 1.53 m, 10 deg up, 22 px rms | 1.80 m (spread 0.08) | stanchion row 4.5 m from the counter front (row direction from two base points, which disagrees with the screens' direction: uncertain) | retractable-belt post 0.97 m |
| Shanghai Hongqiao T2, Juneyao E | 1.73 m, 1 deg up, 32 px rms (poor) | 1.7 m, unreliable (spread 0.21) | maze front 10.6-11.8 m; kiosk row 11.3 m | |
| Guangzhou Baiyun T2, islands E-G | 1.73 m, 5 deg up, 31 px rms | not measurable: island ends lie within 100 px of the horizon | | |

Scale uncertainty is about +/-10 %: people vary by 4 % around 1.65 m, and the
two post checks read 0.97 m (a 1.0 m post) and 1.12-1.14 m (posts of about
1.0-1.05 m), so the Shenzhen figures may be up to 10 % high. Counter screens
hang 2.2-2.9 m above the floor.

Against the generator:

| Quantity | Measured | Generator |
| --- | --- | --- |
| Counter pitch | 1.8-2.5 m; often in pairs sharing a belt (3.8 m module) | 3.0 m |
| Queue depth, counter face to front stanchion | 4.5-6 m (single lanes), 8-12 m (economy mazes) | 1.8 m |
| Stanchion height | about 1.0 m | 1.0 m |
| Overhead counter screens | 2.2-2.9 m high | none (desk monitors only) |

The generator columns are as surveyed. The generator now draws counter pitch
from 2.0-2.4 m and queue depth from 4.5-7 m, hangs a lit display over every
counter, and spaces islands by two queues plus an 8-9.5 m aisle;
`test_islands_have_the_photographed_dimensions` holds it to these ranges.

Island width and the spacing between islands could not be measured from these
photos; they need a nearer view of island ends or drawings.

## Photos

- Shanghai Hongqiao T2: [Shanghai Hongqiao International Airport Terminal 2 Check in Hall](https://commons.wikimedia.org/wiki/File:Shanghai_Hongqiao_International_Airport_Terminal_2_Check_in_Hall.jpg) (CC BY-SA 2.5); [Shanghai Hongqiao International Airport Terminal 2 Check in Hall 20121117](https://commons.wikimedia.org/wiki/File:Shanghai_Hongqiao_International_Airport_Terminal_2_Check_in_Hall_20121117.JPG) (CC BY-SA 3.0); [201604 check-in area at SHA T2](https://commons.wikimedia.org/wiki/File:201604_check-in_area_at_SHA_T2.JPG) (CC BY-SA 4.0); [201806 MU and FM Check-in Terminals at Area B of SHA T2](https://commons.wikimedia.org/wiki/File:201806_MU_and_FM_Check-in_Terminals_at_Area_B_of_SHA_T2.jpg) (CC BY-SA 4.0); [China Eastern Airlines check-in area C at ZSSS T2 (20191112130719)](https://commons.wikimedia.org/wiki/File:China_Eastern_Airlines_check-in_area_C_at_ZSSS_T2_(20191112130719).jpg) (CC BY-SA 4.0); [Juneyao Airlines check-in area E at ZSSS T2 (20191112133450)](https://commons.wikimedia.org/wiki/File:Juneyao_Airlines_check-in_area_E_at_ZSSS_T2_(20191112133450).jpg) (CC BY-SA 4.0)
- Guangzhou Baiyun T2: [CAN T2 domestic zone 01](https://commons.wikimedia.org/wiki/File:CAN_T2_domestic_zone_01.jpg) (CC0); [CAN T2 domestic zone 03](https://commons.wikimedia.org/wiki/File:CAN_T2_domestic_zone_03.jpg) (CC0); [广州白云机场T2航站楼E岛](https://commons.wikimedia.org/wiki/File:%E5%B9%BF%E5%B7%9E%E7%99%BD%E4%BA%91%E6%9C%BA%E5%9C%BAT2%E8%88%AA%E7%AB%99%E6%A5%BCE%E5%B2%9B.jpg) (CC BY-SA 4.0); [白雲T2國内值機島](https://commons.wikimedia.org/wiki/File:%E7%99%BD%E9%9B%B2T2%E5%9C%8B%E5%86%85%E5%80%BC%E6%A9%9F%E5%B3%B6.jpg) (CC BY-SA 4.0); [Hall for Baiyun Airport T2](https://commons.wikimedia.org/wiki/File:Hall_for_Baiyun_Airport_T2.jpg) (CC BY-SA 4.0); [Interior of Guangzhou Baiyun International Airport Terminal 2 20190721-01](https://commons.wikimedia.org/wiki/File:Interior_of_Guangzhou_Baiyun_International_Airport_Terminal_2_20190721-01.jpg) (CC BY-SA 4.0)
- Shenzhen Bao'an T3: [深圳机场T3航站楼 出发大厅 indoor - panoramio](https://commons.wikimedia.org/wiki/File:%E6%B7%B1%E5%9C%B3%E6%9C%BA%E5%9C%BAT3%E8%88%AA%E7%AB%99%E6%A5%BC_%E5%87%BA%E5%8F%91%E5%A4%A7%E5%8E%85_indoor_-_panoramio.jpg) (CC BY-SA 3.0); [深圳机场T3航站楼 出发大厅 indoor - panoramio (1)](https://commons.wikimedia.org/wiki/File:%E6%B7%B1%E5%9C%B3%E6%9C%BA%E5%9C%BAT3%E8%88%AA%E7%AB%99%E6%A5%BC_%E5%87%BA%E5%8F%91%E5%A4%A7%E5%8E%85_indoor_-_panoramio_(1).jpg) (CC BY-SA 3.0); [Shenzhen Bao'an International Airport T3 Departure hall 20250412](https://commons.wikimedia.org/wiki/File:Shenzhen_Bao%27an_International_Airport_T3_Departure_hall_20250412.jpg) (CC BY-SA 4.0); [Shenzhen Bao'an Int Airport T3 Hall 深圳宝安国际机场 photo Christian Gänshirt 2014](https://commons.wikimedia.org/wiki/File:Shenzhen_Bao%27an_Int_Airport_T3_Hall_%E6%B7%B1%E5%9C%B3%E5%AE%9D%E5%AE%89%E5%9B%BD%E9%99%85%E6%9C%BA%E5%9C%BA_photo_Christian_G%C3%A4nshirt_2014.jpg) (CC BY-SA 4.0); [China Southern Airlines check-in counters D at ZGSZ (20190717113256)](https://commons.wikimedia.org/wiki/File:China_Southern_Airlines_check-in_counters_D_at_ZGSZ_(20190717113256).jpg) (CC BY-SA 4.0); [Shenzhen Bao'an International Airport T3 Check-in Counter](https://commons.wikimedia.org/wiki/File:Shenzhen_Bao%27an_International_Airport_T3_Check-in_Counter.jpg) (CC BY-SA 4.0)
- Chengdu Tianfu: [Tianfu Int’ Airport Terminal 2-Check-in Islands](https://commons.wikimedia.org/wiki/File:Tianfu_Int%E2%80%99_Airport_Terminal_2-Check-in_Islands.jpg) (CC BY-SA 4.0); [Tianfu Int’ Airport Terminal 2-Check-in Gate](https://commons.wikimedia.org/wiki/File:Tianfu_Int%E2%80%99_Airport_Terminal_2-Check-in_Gate.jpg) (CC BY-SA 4.0); [Tianfu Int’ Airport Terminal 2-Security Check](https://commons.wikimedia.org/wiki/File:Tianfu_Int%E2%80%99_Airport_Terminal_2-Security_Check.jpg) (CC BY-SA 4.0); [2025 TFU Airport 08](https://commons.wikimedia.org/wiki/File:2025_TFU_Airport_08.jpg) (CC BY-SA 4.0); [2025 TFU Airport 10](https://commons.wikimedia.org/wiki/File:2025_TFU_Airport_10.jpg) (CC BY-SA 4.0); [Sichuan Airlines check-in counters at ZUTF T1 (20250403121807)](https://commons.wikimedia.org/wiki/File:Sichuan_Airlines_check-in_counters_at_ZUTF_T1_(20250403121807).jpg) (CC BY-SA 4.0)
- Hangzhou Xiaoshan: [201607 Check-in island H at HGH](https://commons.wikimedia.org/wiki/File:201607_Check-in_island_H_at_HGH.jpg) (CC BY-SA 4.0); [J&K check-in island](https://commons.wikimedia.org/wiki/File:J%26K_check-in_island.jpg) (CC BY-SA 4.0); [N check-in island](https://commons.wikimedia.org/wiki/File:N_check-in_island.jpg) (CC BY-SA 4.0); [萧山机场T4出发, 2022-02-20 01](https://commons.wikimedia.org/wiki/File:%E8%90%A7%E5%B1%B1%E6%9C%BA%E5%9C%BAT4%E5%87%BA%E5%8F%91,_2022-02-20_01.jpg) (CC BY-SA 4.0); [萧山机场T4出发, 2022-02-20 02](https://commons.wikimedia.org/wiki/File:%E8%90%A7%E5%B1%B1%E6%9C%BA%E5%9C%BAT4%E5%87%BA%E5%8F%91,_2022-02-20_02.jpg) (CC BY-SA 4.0); [Hangzhou Xiaoshan International Airport T4 South Security Checkpoint](https://commons.wikimedia.org/wiki/File:Hangzhou_Xiaoshan_International_Airport_T4_South_Security_Checkpoint.jpg) (CC BY-SA 4.0)
- Xiamen Gaoqi: [Xiamen Gaoqi International Airport T3 Departure hall 20170729](https://commons.wikimedia.org/wiki/File:Xiamen_Gaoqi_International_Airport_T3_Departure_hall_20170729.jpg) (CC BY-SA 4.0); [Interior of Xiamen Gaoqi International Airport T3 20170729](https://commons.wikimedia.org/wiki/File:Interior_of_Xiamen_Gaoqi_International_Airport_T3_20170729.jpg) (CC BY-SA 4.0); [Xiamen Gaoqi International Airport Terminal 3 Interior 01](https://commons.wikimedia.org/wiki/File:Xiamen_Gaoqi_International_Airport_Terminal_3_Interior_01.jpg) (CC BY-SA 4.0); [Xiamen Gaoqi International Airport Terminal 3 Interior 03](https://commons.wikimedia.org/wiki/File:Xiamen_Gaoqi_International_Airport_Terminal_3_Interior_03.jpg) (CC BY-SA 4.0); [Xiamen Gaoqi International Airport Terminal 3 Interior 05](https://commons.wikimedia.org/wiki/File:Xiamen_Gaoqi_International_Airport_Terminal_3_Interior_05.jpg) (CC BY-SA 4.0); [XMN T4 Interior](https://commons.wikimedia.org/wiki/File:XMN_T4_Interior.jpg) (CC BY-SA 4.0)
- Kunming Changshui, Xi'an Xianyang T3: [Kunming Changshui Airport interior1](https://commons.wikimedia.org/wiki/File:Kunming_Changshui_Airport_interior1.JPG) (CC BY-SA 3.0); [Kunming Changshui interior](https://commons.wikimedia.org/wiki/File:Kunming_Changshui_interior.jpg) (CC BY-SA 3.0); [西安咸阳国际机场T3航站楼](https://commons.wikimedia.org/wiki/File:%E8%A5%BF%E5%AE%89%E5%92%B8%E9%98%B3%E5%9B%BD%E9%99%85%E6%9C%BA%E5%9C%BAT3%E8%88%AA%E7%AB%99%E6%A5%BC.jpg) (CC BY-SA 4.0); [西安咸阳国际机场T3航站楼东航柜台](https://commons.wikimedia.org/wiki/File:%E8%A5%BF%E5%AE%89%E5%92%B8%E9%98%B3%E5%9B%BD%E9%99%85%E6%9C%BA%E5%9C%BAT3%E8%88%AA%E7%AB%99%E6%A5%BC%E4%B8%9C%E8%88%AA%E6%9F%9C%E5%8F%B0.jpg) (CC BY-SA 4.0); [2025 TFU Airport 11](https://commons.wikimedia.org/wiki/File:2025_TFU_Airport_11.jpg) (CC BY-SA 4.0)
