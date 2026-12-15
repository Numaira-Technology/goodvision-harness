# 翔安 T1 单人巡逻样片

目标是用同一个巡逻镜头比较一次摔倒和一次正常站立。先检查画面、动作与时序，再把同一对视频输入视频理解任务。两条片只用于开发联调，保持现有基准数据集不变。

## 数据流

1. 现有的 `scenario.py`、`walk_robot.py` 和 `record_world.py` 生成带 Go1 步态的 `world.usdc`。参见[主流程](../README.md)。这个试验取第一条单人 fall 事件，以其开始时间向下取整后再提前 3 秒作为片头，采样 12 秒。
2. [preview_fall.py](../preview_fall.py) 读取 `/World/Robot/front` 的世界矩阵、针孔视场和 `/World/People/<actor>/Skeleton` 的 UsdSkel 世界矩阵。建筑、相机和人物全部保留 USD 世界坐标，单位为米，Z 轴向上。对照组沿用全部相机矩阵，只往返播放片头 3 秒的站立骨骼。
3. [layout_bridge.py](../layout_bridge.py) 从 `/World/Layout` 提取实例、位姿、尺寸、材质和纹理。[terminal.js](terminal.js) 按 `layout.json` 批量绘制。[replay.js](replay.js) 按骨骼挂接临时衣着与身体，按同一台相机输出 RGB 和遮挡检测用的实例图。人物框只包含直接可见的人物像素，透过玻璃可见的部分计入，地面倒影不计入。相机效果用项目的 `sensor.Camera`，参数为样片选值。预览 HTML 使用原始 WebGL 画面，视频还经过 JPEG 帧传输、传感器和 H.264 编码。
4. MP4 与 `tracks.jsonl` 交给现有 [scene_video_run.py](../../../scene_video_run.py)。人物框为仿真真值。测试识别时只给模型待测画面，保留 `actor.json` 和 `track.json` 在评测端。记录模式只用中性人物 ID。不要把视频名、事件类型或起始时刻当作模型输入。

## 复现

在仓库根目录使用安装了项目 sim extra 的 Python 3.12 和支持 WebGL 2 的 Chrome。下载的 Three.js 归档仅供本地打包，脚本验证 SHA-256 并内嵌 MIT 许可证。没有 Chrome 参数时只导出可拖动的 HTML 回放和轨迹。下例使用已有的 Xiang'an seed 0 巡逻记录。

```sh
base=outputs/mujoco/xiangan-unified
world=outputs/mujoco/produce-v2/xiangan-t1-0/world.usdc
chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
mkdir -p "$base"
python tools/mujoco/airport_mvp/walk_robot.py "$(dirname "$world")/route.json" \
  --obstacles "$world" --out "$base/go1-full"
curl -fsSL https://registry.npmjs.org/three/-/three-0.180.0.tgz -o "$base/three.tgz"
python tools/mujoco/airport_mvp/preview_fall.py "$world" --three "$base/three.tgz" \
  --chrome "$chrome" --ground-arms --out "$base/fall"
python tools/mujoco/airport_mvp/preview_fall.py "$world" --three "$base/three.tgz" \
  --chrome "$chrome" --control --out "$base/standing"
for variant in fall standing; do
  path="$base/$variant"
  python tools/scene_video_run.py "$path/walk.mp4" --recorded-tracks "$path/tracks.jsonl" \
    --events fall --fps 5 --no-inference --output "$path/harness"
done
```

运行时选择新输出目录，尤其是 scene_video_run 要求目标目录不存在。每条 960 × 540、25 fps 的样片有 300 帧。5 fps 回放应产生 60 个采样点。此模式不调用 SAM 或 VLM，不衡量识别准确率。

## 漫游与碰撞核对

打开 `replay.html`，拖动时间条定位。点「自由漫游」冻结动作，拖动转向，WASD 平移，Q 降 E 升，Esc 回到原巡逻帧。点击建筑可查看 USD 实例 ID、名称、中心位置和障碍物标志。漫游相机可以穿过建筑，无法操控 MuJoCo 里的机器狗。

在同一布局上单独重跑步态时，`--obstacles` 读取与 WebGL 相同的实例。模型沿用 Go1 原地面，给与离地 0 至 1 米范围相交的静态构件添加碰撞体，排除地面。盒子使用半边长，圆柱使用半径和半高，四元数为 WXYZ。障碍物的 `geom_user[0]` 对应 `layout.json` 的 `id`。`walk.json` 给出障碍物数量和接触过的实例 ID。人物目前不参与这组接触计算。

步态复测不修改已有 USD。用 `cmp "$base/go1-full/robot-trace.csv" "$(dirname "$world")/go1/robot-trace.csv"` 核对轨迹。如果复测产生不同轨迹，需要用新轨迹重跑主流程中的 `record_world.py` 再生成回放。回放始终使用输入 USD 内的相机。

## 交接与边界

- 场景侧负责大厅、光照、反射、相机与可见性。当前适配项目的盒体、带 UV 的盒状网格、Z 轴圆柱、球体与椭球。WebGL 使用记录中的石材纹理、屏幕贴图和太阳方向，环境光、阴影及地面反射为预览近似。更换相机或角色后应重新生成可见框。
- 人物侧交付一个带材质和蒙皮的角色、摔倒和弯腰系鞋带两段动作，注明骨骼映射、单位、帧率、脚底基准、动作起止与素材许可。优先在写入端重定向到项目骨架，保持根运动和接地信息。当前读端使用 [people.SKELETON](../people.py) 的关节名，尚未实现任意蒙皮资产的导入。
- `--ground-arms` 只适配当前临时人体。它按帧绕肩局部 Y 轴调整上臂及前臂，保留肘角，避免肘、掌和指尖检查点低于设定高度。角度记录在 `track.json` 的 `arm_lift_deg`。这是一项视觉修正，无法代替接触动力学。换用校准动作后关闭。
- `actor.json` 区分源事件区间与人物可见框。源事件可持续到人物离开画面之后。框使用左上原点、右下边界不含的像素坐标。切片开始时间与原始轨迹使用秒。传给 harness 的框归一化到 0 到 1。
- 对比时先盲看完整视频，再回看动作前后帧。记录是否发生摔倒、第一次确认的时间、可见依据及不确定性。下一对用系鞋带替换静止对照，检验模型能否区分主动弯腰和失衡倒地。另用真实巡逻视频盲测画面真实度。
