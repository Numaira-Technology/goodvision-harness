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
