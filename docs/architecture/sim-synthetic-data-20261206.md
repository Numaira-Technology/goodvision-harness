# 仿真合成数据：背景认得出，力气放在相机和人，场景用模块化资产搭

架构决策记录（ADR），2026-12-06，状态：已采纳。实现在
[`tools/mujoco/airport_mvp`](../../tools/mujoco/airport_mvp/README.md)；世界记录的格式见
[仿真世界的存储格式](sim-world-format-20261205.md)。

## 目的

仿真为机器狗巡检的事件检测（跌倒、打架、持械）生成训练数据，也出能让人认出厦门翔安 T1 的演示视频。

## 决定：三件事

| | 做什么 | 怎么判断做到了 |
| --- | --- | --- |
| 1. 背景只做到认得出 | 翔安 T1 的布局、标志性构件（环形屏、值机岛、开花柱、龙舟天窗）和配色对上就够，不追照片级 | 熟悉现场的人看固定片段，能认出是翔安 |
| 2. 力气放在相机模型、人物和事件动作 | 机器狗相机的高度、俯角、曝光、白平衡、模糊、噪声和 H.264 压缩；外观多样的人；多种跌倒、打架、持械动作 | 用仿真数据训练、在 robot41 真实视频上测试（TSTR）；检测器在仿真和真实上的排序一致 |
| 3. 场景用模块化资产搭，按规则摆，在合理范围内随机 | 每种构件是一个带参数的资产；布局配方决定放在哪；每个 seed 在真实大厅见到的范围内抽尺寸、配色、灯光、人群和相机（结构化域随机化） | 资产换个位置、换个朝向仍然一样（测试）；每段视频的随机参数记在数据清单里，可以按参数做消融 |

## 为什么不追照片级

做车辆检测的几组对比里，多样且合理的布局比照片级真实感更有用：

- Prakash 等 2019（[arXiv:1810.10093](https://arxiv.org/abs/1810.10093)，表 I）。Faster R-CNN，KITTI 车辆，AP@0.7，中等难度：
  - 结构化域随机化：65.6
  - 照片级的 Virtual KITTI：53.6
  - GTA 数据：52.6
  - 纯随机化：38.8
- Tremblay 等 2018（[arXiv:1804.06516](https://arxiv.org/abs/1804.06516)）。纯随机化与 Virtual KITTI 相比，三个检测器里 R-FCN、SSD 更好，Faster R-CNN 略差（78.1 对 79.7）。灯光固定不变时 AP 降 6.1。
- Carlson 等 2018（[arXiv:1803.07721](https://arxiv.org/abs/1803.07721)）。只加相机效果（模糊、曝光、噪声、色差）就有 +4 到 +7 AP。

这些结论有几处限制：

- 各组数据量不同；
- 结构化域随机化是 Prakash 他们自己的方法；
- Tremblay 在测试集上挑了检查点；
- 只覆盖车辆检测；
- 没有我们场景（人和事件）的对照实验。

所以它们只是方向，最终靠我们自己的 2×2 实验来定：(胶囊人或真人模型) × (灰模大厅或翔安大厅)，同样的事件，在 robot41 上做 TSTR。

## 架构

一条管线，每一步一个模块，每个模块藏起一个可能会变的决定：

| 模块 | 藏起的决定 | 现状 |
| --- | --- | --- |
| `assets/` | 一个构件长什么样：由哪些零件组成、尺寸、每个零件的语义类别 | 值机岛（柜台、排队栏、岛头圆台、环形屏、自助机）、龙舟天窗、桨形天窗、开花柱、安检、码头墙和置石、亭子、导向牌、电梯 |
| `layouts/`（`xiangan_t1.py`、`generated.py`） | 构件放在哪：翔安按照片和卫星图定位；生成的大厅按国内航站楼的规划尺寸摆放 | 两份配方共用值机岛和开花柱资产；翔安的尺寸由 `landmarks.json` 的实测值和测试约束，`compare_photos.py` 按参考照片的机位出对比图 |
| `hall.py` | 大厅的公共尺寸、语义类别词表，以及配方要实现的 `Scene` 接口 | 零件的类别不在词表里，就拒绝建 |
| `variation.py` | 每个 seed 还能变什么：配色、色温、灯光强度、日光、人群密度、相机高度和俯角、传感器参数 | 演示用 `DEMO`（现场原样）；训练用 `sample(seed)` |
| `lighting.py` | 灯具的光通量、光束角和色温，按 GB 50034 的 200 lx 算出；室外日光（`Daylight`：太阳、CIE 阴天天空、地面，透过玻璃的透射比） | 由 variation 缩放；烘焙和渲染共用这一个日光模型 |
| `scenario.py` | 巡逻路线、行人、事件放在哪、什么时候发生 | 只读布局给出的导航标注 |
| `people.py` | 人的骨架（契约）；`Body` 决定外观，`Motion` 决定动作 | 现在是胶囊体加脚本动作；带蒙皮的人和动作捕捉以后通过这两个接口接入 |
| `walk_robot.py` | 机器狗怎么走 | Go1 加训练好的步态策略 |
| `record_world.py` → `world.usdc` | 世界记录 W(t) 的格式 | OpenUSD，见格式 ADR |
| `bake.py` | 渲染器画不出的间接光：天光、相互反射 | 光线投射，每个零件一个照度值，写进 `world.usdc`；与渲染器无关 |
| `mjcf/` | 世界记录怎么变成 MuJoCo 场景：Filament 的实测单位（`filament.py`）、材质和补上的发光（`looks.py`）、几何与合批、灯、人 | 换渲染器时只换这一层 |
| `render_route.py` + `sensor.py` | 怎么出画面；真实相机给理想画面加了什么 | MuJoCo Filament；传感器只做光度效果和模糊，像素不移位，所以标注保持精确 |
| `labels.py` | 事件什么时候可见、外接框 | 用射线算，与渲染器无关 |
| `produce.py` | 一条命令：布局 × seed，跑完整条管线，写 `manifest.jsonl` | 每段视频带它的 variation 参数；中断后可续跑 |

### 资产接口

- 资产在自己的局部坐标系里建一次。布局给它一个 `Pose(x, y, z, heading_deg)`，把它放到大厅里。
- 资产只通过 `Builder` 建零件（`box`、`cylinder`、`ellipsoid`、`strut`、`downlight`）。每个零件都声明 `cls=`（语义类别），标注不再按名字猜类别。
- 尺寸和开关（有没有岛头圆台、环形屏）是一个规格数据类，如 `CheckinIsland`、`Ring`、`Pod`、`DragonBoat`、`OarSkylight`，默认值就是翔安的。外观是另一个数据类 `IslandLooks`。布局配方可以固定它们（翔安），也可以按 seed 抽取（生成的大厅）。
- 新增构件的做法：在 `assets/` 写一个函数和它的规格类，在布局配方里放，在 `tests/test_mujoco_assets.py` 里检查平移、旋转和各种规格下零件都留在构件内。

## 约束

- **公开照片和视频只做内部参考**：只拿来量尺寸、定位置，不进仓库，不进训练数据。外观来自自建、程序生成或授权允许训练的素材。
- **素材授权**：
  - 不能用的：SMPL、SMPL-X、AMASS、BEDLAM。它们禁止商用，并且点名禁止监控用途（[SMPL-X](https://smpl-x.is.tue.mpg.de/modellicense.html)、[BEDLAM](https://bedlam.is.tue.mpg.de/license.html)）。Mixamo 禁止用于机器学习训练。
  - 可以考虑的人体：[Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox)（MIT）、[MakeHuman/MPFB](https://static.makehumancommunity.org/about/license.html)（CC0）、[SOMA-X](https://github.com/NVlabs/SOMA-X)、[Anny](https://pypi.org/project/anny/)。
  - 可以考虑的动作：[Kimodo](https://github.com/nv-tlabs/kimodo)、[CMU 动捕库](https://mocap.cs.cmu.edu/)。
  - 人群仿真：[JuPedSim](https://www.jupedsim.org/stable/)。
  - 上面这些在用之前都要逐项确认条款。
- **随机参数可重现**：每个写入方用自己独立的随机流，种子和 variation 写进 `scene.json` 和数据清单。

## 本 PR 之后

- 用 robot41 校准传感器参数和 variation 的范围。现在的范围是假设。
- 带蒙皮的人和动作捕捉，授权确认后单独一个 PR，接到 `people.Body` 和 `people.Motion`。
- 镜头畸变。它会移动像素，所以要和标注的投影一起做。
- 做上面的 2×2 实验。
