# 翔安 T1 漫游和 Go1 巡逻

## 更新当前模型

在仓库根目录用 Python 3.12 安装 `python -m pip install '.[sim]'`。每次改完[场地布局](../layouts/xiangan_t1.py)或[构件](../assets/)，运行同一条命令。

```sh
python tools/mujoco/airport_mvp/produce.py --out outputs/mujoco/current \
  --layouts xiangan-t1 --seeds 0 --mode demo --web --stills --labels-only
```

`--stills` 使用 Blender Cycles 渲染七个机位。脚本优先找 PATH 中的 `blender`，也支持仓库下的 `outputs/mujoco/assets/blender/Blender.app/Contents/MacOS/Blender`。本机已用 Blender 5.1.1 验证。要快速迭代，可去掉 `--stills`，仅生成实时预览和巡逻回放。

打开 `outputs/mujoco/current/xiangan-t1-0/web/replay.html`。浏览器需要支持 WebGL 2。数字 1 至 7 切换视角，拖动转向，WASD 移动，C 切换视高，M 打开平面图。点「Go1 巡逻」进入同一场景的单人回放。网页已内嵌 Three.js、贴图和轨迹，可以离线打开。

`--labels-only` 保留整段标注并跳过整段 MP4。去掉它即可生成完整视频。脚本按源码与参数决定是否重建，生成物统一写到上述目录。几何、材质和坐标只在[主流程](../README.md)的源文件中修改。不要直接编辑导出的 HTML、JSON、USD 或 Blender 导入副本。旧版源码可从 Git 恢复。

## 看光追静帧

点「光追静帧」或按 P 进入，再按 P 返回漫游。数字键选机位，左右方向键翻页，H 隐藏界面。直接打开 `replay.html#photo` 可以从 F 值机岛的光追画面开始。静帧使用预设机位，切换时会回到所选机位。完整 PNG 位于同级的 `../stills/`。网页内嵌 JPEG，便于离线分享。

场景几何、材质、屏幕贴图、灯具参数和相机预设在两个渲染器之间共享。WebGL 通过两层光照图、局部环境反射和地面镜像实现实时预览。Cycles 用光线追踪计算间接光，按机位设定曝光。两种画面的色调与反射会有差别。静帧只展示建筑，人物动作在巡逻模式中查看。航显为模拟班次。

## F 岛建筑对照实验

这条路径只研究建筑。起点是与 WebGL 相同的 `world.usdc`。Blender 用原生网格、节点材质、灯具和相机构建研究层，再用 Cycles 渲染。浏览器仅用于看结果。CAD 尺寸、照度和现场色温没有实测数据。研究层改过吊顶、柜台、柱子、自助机和排队设施的位置，不能用于碰撞或通行净宽验收。经核实后再把构件移入共用布局，并删除相应实验覆盖。

在仓库根目录运行下列命令。输出路径和作为输入的既有相机记录分开，避免覆盖上次评审。没有轨迹文件时省略 `--studio-track` 即可生成静帧和可编辑模型。

```sh
m=tools/mujoco/airport_mvp
world=outputs/mujoco/reports/island-review/world.usdc
track=outputs/mujoco/reports/blender-f/route.json
study=outputs/mujoco/reports/blender-study
python "$m/render_stills.py" "$world" --baseline --out "$study" --width 1920 --samples 48
python "$m/render_stills.py" "$world" --studio --studio-track "$track" --out "$study" \
  --width 1920 --samples 48 --views F04 F03 F02 F01 F05 walk edge low side atrium
```

- [studio_f.py](../studio_f.py) 负责生成建筑实验层。程序化改动保存在这里。输出的 `F.blend` 带打包纹理，可在 Blender 单独打开、调整和试渲。直接在文件里做的调整不会自动回写 USD 或代码。
- [studio_views.py](../studio_views.py) 管理五个实拍近似机位和五个检查机位。两版共用水平传感器、镜头位移和曝光。竖图 F02 的高宽比为 4:3，切换静帧相机时请按 `cameras.json` 中的 `aspect` 设置高度。
- 动画相机 `Walk · 24 fps` 使用宽高比 16:9。输入有 720 行姿态，依次为世界坐标、xyzw 四元数、垂直视场角（度）。帧 1 对应 0 秒，帧 529 对应 22 秒。默认活动相机是 F04，手动播放前需切到动画相机。

使用相同的打包文件输出无声视频帧。以下命令需要 Blender 与 FFmpeg。样片用相同机位和模型，分辨率和每像素采样数低于静帧。

```sh
blender -b --factory-startup --disable-autoexec "$study/F.blend" --python-exit-code 1 \
  -P "$m/studio_track.py" -- "$study/frames" --width 896 --samples 6
ffmpeg -framerate 24 -i "$study/frames/%04d.png" \
  -vf "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p" \
  -c:v libx264 -crf 15 -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -movflags +faststart "$study/walkthrough.mp4"
```

另一路巡检使用冻结模型后保存的 `east-camera.json`。每条记录依次为眼点、目标点和垂直视角。两条相机轨迹的帧率不同。东侧巡检的帧目录单独保存，并用上面的 FFmpeg 参数按 12 帧每秒编码。

```sh
east=outputs/mujoco/reports/blender-f/east-camera.json
blender -b --factory-startup --disable-autoexec "$study/F.blend" --python-exit-code 1 \
  -P "$m/studio_track.py" -- "$study/east" --inspection "$east" --width 704 --samples 6
```

### 本机评审

打开 `outputs/mujoco/reports/blender-f/index.html`。地址末尾加 `#blind` 会先隐去版本名。两幅候选图都是渲染。五组完成后可保存本地 JSON，首轮对照期间见过版本名的机位会标记。系统没有收集、上传或汇总投票。浏览器无法识别刷新前或其他途径看过的图。

[studio_review.py](../studio_review.py) 依据已复核的 `review.json`、`cameras.json`、`baseline/cameras.json`、`ref/sources.json` 重建对照页。初次导入五张实拍可加 `--survey "$HOME/xiangan/01 室内参考"`。对照页使用本地相对路径，保留原始出处。更新模型或图片后要重新评审，避免将旧结论用于新片。保留评语时可直接重建同一版页面。

```sh
python "$m/studio_review.py" outputs/mujoco/reports/blender-f
```

## F 岛客流静帧

在已缓存 Rocketbox 模型与动作的环境中，从同一个 USD 渲染六组空场和客流。可将下面的路径改为本地最新的 `world.usdc`。两次渲染使用相同的相机和曝光。客流图、角色位置及许可写入输出目录的 `occupied/`。

```sh
world=outputs/mujoco/reports/island-review/world.usdc
python tools/mujoco/airport_mvp/render_stills.py "$world" --width 1600 --samples 32 --views queue bank west island apron close
python tools/mujoco/airport_mvp/render_stills.py "$world" --width 1600 --samples 32 --views queue bank west island apron close --passengers
```

[queue_study.py](../queue_study.py) 从场景中读取柜台、排队隔离带、自助机、座椅与地毯的位置。人物由 22 个成人角色重复组合，使用行走、站立、扶箱、看票和坐姿等动作。F05 用于构图参考。旅客分布用于渲染演示，未写入 MuJoCo 的仿真轨迹或 WebGL 漫游。整合页的 `#f-queue`、`#f-bank` 等机位可在空场和有旅客之间切换。

柜台参考近照 C04，背面的工作台、座椅及尺寸按坐姿空间推定。两侧共安排 13 个值机员，按座椅中心落位并面向旅客。旧场景没有座椅时跳过坐姿。Blender 通过 [terminal_people.py](../terminal_people.py) 的 `--service` 烘焙坐姿，沿用同一套手脚、头部与表情骨架。若调整 [fixtures.py](../assets/fixtures.py) 里的椅高或台面深度，需要同步检查姿态解算中的腕部目标和座面接触。两种渲染器共用人物位置和骨骼动作，WebGL 另有服装着色与眼部动画。

## F 岛人流样片

[render_concourse.py](../render_concourse.py) 读取 `reports/island-review` 的 `world.usdc` 和 `passengers.json`，验证场景摘要后，复用漫游页面的 [terminal.js](terminal.js)。[film.js](film.js) 保留队列站位，另行编排横向人流、手机、自助机、行李与镜头。前 22 秒从入口走到自助机，后 8 秒采用 Go1 记录的平均相机高度沿队列行进。路线和客流为演示编排，无法用于测量通行能力或机器人避障效果。

在仿真环境中准备 Chrome、Playwright 的 Python 包、Pillow、Blender 5.1 与带 libx264 的 FFmpeg（也支持 imageio-ffmpeg）。首次运行加 `--fetch` 获取约 1.1 GiB 的 [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) 人物、动作及许可。源文件版本与校验值见 [rocketbox.json](../references/rocketbox.json)。使用已有缓存时可以离线渲染。

```sh
python tools/mujoco/airport_mvp/render_concourse.py
python tools/mujoco/xiangan_atlas.py
```

第一条输出 `outputs/mujoco/reports/island-review/concourse.mp4` 和同名 JSON 摘要。抽帧测试可加 `--work /tmp/xiang-an-test --frames 0 433 520 528 719`，只保留测试帧和中间文件。更改骨骼动作或源文件后换用新的工作目录。第二条重建本地图册。打开 `outputs/mujoco/xiang-an.html#sample` 可跳转片段、逐帧检查和保存 MP4。没有新样片时，打包脚本兼容 [render_island.py](../render_island.py) 生成的原始 Cycles 镜头。原始人物文件和实拍视频留在图册外。

### 检查地面和行李细节

- 在入口检查玻璃电梯和环屏的倒影。石材的抛光差异和微小坡度按大厅坐标分块，镜头移动时应固定在地面。地毯使用独立的织物材质，保留鞋底与车轮的接触阴影。
- 约 23.5 秒检查米色箱的行李签，约 28.5 秒检查橙箱与绿箱。箱壳、包边、侧把手和绑带由 `caseStyle` 按人物序号确定，与迈步相位分开。调整排队次序会改变细节。修改人物握持点时应检查 `terminal_people.py` 的 `handle` 和渲染器中拉杆的顶点是否一致。
- 本版 WebGL 样片包括 163 名旅客、13 名值机员和 85 只行李箱。检查人数时，`people` 包括值机员。Cycles 静帧只有队列和预设的行人，服饰、箱体细节和运动人流与样片有差异。

### 复核另一条相机路线

先保存未参与调参的相机路径。路径 JSON 包含两段，第一段是旅客视角，第二段是巡检视角。每段的 `path` 是相对 F 岛服务台中心的水平坐标序列，`target` 是水平坐标加离地高度，单位均为米。`fov` 是垂直视场角，单位为度。高度、帧率、22 秒切点和人群与主片共用。入口人流在切机位后继续前进。

本地验收页保留在 `outputs/mujoco/reports/island-review/验收/`。复渲会更新视频，适合在新一轮验收时使用。主片和另一条路线可以共用同一个空白工作目录，第二次运行复用第一次的动作缓存。

```sh
work=$(mktemp -d)
film=tools/mujoco/airport_mvp/render_concourse.py
python "$film" --work "$work"
python "$film" --work "$work" --inspection-route outputs/mujoco/reports/island-review/验收/独立路线相机.json
```

对照 `concourse.json` 与 `验收/独立路线.json` 的 `world_sha256`、`screen_sha256`、`cast_sha256`，分别检查 USD、编译后的场景页面、人物动作与贴图是否一致。相机路径在页面载入后传入。视频的 `video_sha256` 用于把评语对应到实际看过的成片。重渲后应重新看两片，原有评语只对应原有视频。旅客走位与视线由场景脚本控制，画面中的行李和人群没有参与机器人动力学计算。

## 室内对照

整合页的 `#architecture`、`#f-belt` 和 `#arcade` 分别对照 F 岛西侧、托运设备和夹层拱廊。室内选图中的 F04、F05 可参考顶棚色彩，C03、C04 可参考托运设备，S04、S05 可参考夹层立面。拱廊沿石墙的具体位置、开间数以及各柜台的设备配置为推测，原始照片保留在本地。

[screen_spill.py](../screen_spill.py) 按 USD 环屏的位姿和 UV 分段读取发光纹理，在线性 RGB 空间减去中性色分量，再按平面位置扩散。Cycles 和 WebGL 从同一份数据读取顶棚色彩。扩散半径与强度按实拍试调，仅用于画面匹配。照度验算和 MuJoCo 的物理场景不使用这张色彩图。

## 数据流

1. 先由 `scenario.py` 展开布局。`record_world.py --go1` 从本次 USD 场景取碰撞体，运行 Go1，再把相机、人物和事件写进同一个 `world.usdc`。参见[主流程](../README.md)。这个试验取第一条单人 fall 事件，以其开始时间向下取整后再提前 3 秒作为片头，采样 12 秒。
2. [preview_fall.py](../preview_fall.py) 读取 `/World/Robot/front` 的世界矩阵、针孔视场和 `/World/People/<actor>/Skeleton` 的 UsdSkel 世界矩阵。建筑、相机和人物全部保留 USD 世界坐标，单位为米，Z 轴向上。对照组沿用全部相机矩阵，只往返播放片头 3 秒的站立骨骼。
3. [layout_bridge.py](../layout_bridge.py) 从 `/World/Layout` 提取实例、位姿、尺寸、材质和纹理。[terminal.js](terminal.js) 按 `layout.json` 批量绘制。[replay.js](replay.js) 按骨骼挂接临时衣着与身体，按同一台相机输出 RGB 和遮挡检测用的实例图。人物框只包含直接可见的人物像素，透过玻璃可见的部分计入，地面倒影不计入。相机效果用项目的 `sensor.Camera`，参数为样片选值。预览 HTML 使用原始 WebGL 画面，视频还经过 JPEG 帧传输、传感器和 H.264 编码。
4. MP4 与 `tracks.jsonl` 交给现有 [scene_video_run.py](../../../scene_video_run.py)。人物框为仿真真值。测试识别时只给模型待测画面，保留 `actor.json` 和 `track.json` 在评测端。记录模式只用中性人物 ID。不要把视频名、事件类型或起始时刻当作模型输入。

## 可选的单人视频对照

用同一个巡逻镜头比较摔倒和正常站立。下面的命令从刚生成的记录导出两条样片，放在独立的评测目录。Three.js 下载后会校验 SHA-256 并内嵌 MIT 许可证。

```sh
base=$(mktemp -d outputs/mujoco/evaluation.XXXXXX)
world=outputs/mujoco/current/xiangan-t1-0/world.usdc
chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
python tools/mujoco/airport_mvp/preview_fall.py "$world" \
  --chrome "$chrome" --ground-arms --out "$base/fall"
python tools/mujoco/airport_mvp/preview_fall.py "$world" \
  --chrome "$chrome" --control --out "$base/standing"
for variant in fall standing; do
  path="$base/$variant"
  python tools/scene_video_run.py "$path/walk.mp4" --recorded-tracks "$path/tracks.jsonl" \
    --events fall --fps 5 --no-inference --output "$path/harness"
done
```

运行时选择新输出目录，尤其是 scene_video_run 要求目标目录不存在。每条 960 × 540、25 fps 的样片有 300 帧。5 fps 回放应产生 60 个采样点。此模式不调用 SAM 或 VLM，不衡量识别准确率。

## 漫游与碰撞核对

在「Go1 巡逻」中拖动时间条定位。点「自由漫游」冻结动作，拖动转向，WASD 平移，Q 降 E 升，Esc 回到原巡逻帧。点击建筑可查看 USD 实例 ID、名称、中心位置和障碍物标志。漫游相机可以穿过建筑，无法操控 MuJoCo 里的机器狗。

在同一布局上单独重跑步态时，`--obstacles` 读取与 WebGL 相同的实例。模型沿用 Go1 原地面，给与离地 0 至 1 米范围相交的静态构件添加碰撞体，排除地面。盒子使用半边长，圆柱使用半径和半高，四元数为 WXYZ。障碍物的 `geom_user[0]` 对应 `layout.json` 的 `id`。`walk.json` 给出障碍物数量和接触过的实例 ID。人物目前不参与这组接触计算。

要单独复测步态，可运行 `python tools/mujoco/airport_mvp/walk_robot.py "$(dirname "$world")/route.json" --obstacles "$world" --out "$base/go1-full"`。复测不修改已有 USD。网页始终使用输入 USD 内的相机。

## 交接与边界

- 场景侧负责大厅、光照、反射、相机与可见性。当前适配项目的盒体、带 UV 的盒状网格、Z 轴圆柱、球体与椭球。WebGL 使用记录中的石材纹理、屏幕贴图和太阳方向，环境光、阴影及地面反射为预览近似。更换相机或角色后应重新生成可见框。
- 人物侧交付一个带材质和蒙皮的角色、摔倒和弯腰系鞋带两段动作，注明骨骼映射、单位、帧率、脚底基准、动作起止与素材许可。优先在写入端重定向到项目骨架，保持根运动和接地信息。当前读端使用 [people.SKELETON](../people.py) 的关节名，尚未实现任意蒙皮资产的导入。
- `--ground-arms` 只适配当前临时人体。它按帧绕肩局部 Y 轴调整上臂及前臂，保留肘角，避免肘、掌和指尖检查点低于设定高度。角度记录在 `track.json` 的 `arm_lift_deg`。这是一项视觉修正，无法代替接触动力学。换用校准动作后关闭。
- `actor.json` 区分源事件区间与人物可见框。源事件可持续到人物离开画面之后。框使用左上原点、右下边界不含的像素坐标。切片开始时间与原始轨迹使用秒。传给 harness 的框归一化到 0 到 1。
- 对比时先盲看完整视频，再回看动作前后帧。记录是否发生摔倒、第一次确认的时间、可见依据及不确定性。下一对用系鞋带替换静止对照，检验模型能否区分主动弯腰和失衡倒地。另用真实巡逻视频盲测画面真实度。
