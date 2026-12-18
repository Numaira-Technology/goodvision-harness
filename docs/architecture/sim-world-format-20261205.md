# 仿真世界的存储格式：OpenUSD 记录 W(t)

架构决策记录（ADR），2026-12-05，状态：已采纳。适用于机器狗巡检的合成数据管线，目前的实现在
[`tools/mujoco/airport_mvp`](../../tools/mujoco/airport_mvp/README.md)。

## 背景

我们在电脑里造一个世界，让它随时间演化，用机器人的相机去看它，同时从同一个世界读出真值作为标注。这是合成数据生成（synthetic data generation）的通用形式，与机场、MuJoCo 或机器狗无关。

以后要接入的写入方（布局生成、BIM/CAD 导入、素材库、人群动作、事件、机器人步态）和读取方（渲染器、相机效果、标注、真实度评估）都不应改动核心。

要决定的是这个核心，即世界状态 W(t)，用什么格式表达：OpenUSD，还是我们自己的格式。

## 决定

一次仿真分三层，对应“程序 → 运行 → 运行记录”：

| 层 | 内容 | 格式 | 归谁 |
| --- | --- | --- | --- |
| 场景描述（spec） | 意图与国内机场知识：区域、值机岛数量范围、实测尺寸及出处、人流密度、事件安排、随机种子 | 我们自己的 JSON，带 `schema` 与 `version` | 生成器读取，编译成初始世界和行为脚本 |
| 仿真 | 机器人步态、物理，以及以后机器人对事件的反应 | MuJoCo 运行时状态 | **仿真进行时以 MuJoCo 为准** |
| 世界记录 W(t) | 每个实体的几何、材质、语义类别、实例编号、位姿和骨骼姿态随时间的变化；相机、灯光、事件 | **OpenUSD**（`.usdc`） | 仿真结束后写出；所有读取方只读它 |

W 是运行记录，不是运行时。需要闭环（机器人看到事件后改变路线）时，闭环发生在仿真层，W 只记录结果，所以核心不受影响。

### 翔安 T1 的建模入口与记录（2026-12-15）

场地只在 [layouts/xiangan_t1.py](../../tools/mujoco/airport_mvp/layouts/xiangan_t1.py) 排布，构件只在 [assets/](../../tools/mujoco/airport_mvp/assets/) 定义。每次运行[生成命令](../../tools/mujoco/airport_mvp/README.md#one-xiangan-model)，`record_world.py --go1` 将展开的布局写入 `/World/Layout`，用该层的实例和尺寸计算碰撞，再把实际轨迹、人物与事件写到同一份 USD。网页漫游、巡逻回放、渲染和标注从这份记录派生。Blender 可以导入它检查几何。输出目录里的文件不作为建模输入，历史版本交给 Git。

### W 用 OpenUSD 的标准部分

- 几何：`UsdGeom`（Mesh、基本体、原生实例化）。
- 材质：`UsdPreviewSurface`；需要更高保真时用 OpenPBR（MaterialX）。`emissiveColor` 是以 683 cd/m² 为 1 的辐亮度（白色 1 即 683 cd/m²）。读取方用 `world.read_look` 取回颜色、不透明度和以 cd/m² 计的发光，用 `world.world_surface` 取三角面，不各自解析材质网络和几何。
- 人物：`UsdSkel`。同一段动作作为共享片段（clip）引用并加时间偏移，不把每个人烘焙成逐帧网格。
- 时间：时间采样（time samples），长序列用值片段（value clips）。
- 语义：`UsdSemantics` 的 `LabelsAPI`（OpenUSD 24.11 起进入核心），写在每个实体上，不从名字推断。
- 代理与渲染外形：`purpose = proxy | render`。
- 碰撞（2026-12-18，world schema v2）：什么会碰撞由 W 记录，读取方不再自己推断。`/World/Layout` 的 gprim 自身就是碰撞形状时带 `UsdPhysics` 的 `CollisionAPI`；只参与碰撞、不渲染的形状放在 `/World/Colliders`，`purpose = guide`。`record_world.py` 对每个部件调用 `WorldWriter.solid`。读取方只按自己的机器人裁剪够不着的形状（Go1 是 1 m 以下）。
  - 椭球体：`UsdPhysics` 没有椭球，OpenUSD 的 `ColliderChecker` 和 PhysX 都不接受非均匀缩放的 Sphere。渲染用的 Sphere 不变，碰撞用 `/World/Colliders` 里同名的凸包（`MeshCollisionAPI`，`convexHull`），所有凸包引用同一个 162 顶点的单位球，最差处达到半径的 0.982。MuJoCo 也用这个凸包，不用解析椭球，各物理引擎碰到的形状才相同。
  - 没有对应渲染部件的碰撞盒（翔安 T1 门廊的 `court_return_*`）：由场馆在录制时给出，`WorldWriter.contact` 写入。
  - 否决：在适配层按语义类别和高度现算（此前的做法）。只有 MuJoCo 知道结果，别的引擎拿到的 W 没有碰撞信息。

### OpenUSD 没有标准的部分：我们的扩展 schema

用带版本的 codeless applied API schema 声明，命名空间 `goodvision:`，声明放在 [`usd_schema/`](../../tools/mujoco/airport_mvp/usd_schema)。`world.py` 只是这套已声明 schema 的类型化接口，不另成一种格式。

校验分两层，都在 CI 里跑：

- OpenUSD 自带的校验器（UsdValidation）检查类型、蒙皮绑定、材质网络和外部文件；
- `world.validate` 检查我们自己的规则：元数据齐全、Z 轴向上、单位为米、50 Hz、每个实体都有语义类别和唯一实例编号、事件合法、相机有镜头模型。`record_world.py` 保存前先跑它，不合格就拒绝写出。

| schema | 内容 |
| --- | --- |
| `GoodvisionInstanceAPI` | 实例编号（整数，整个场景内唯一，渲染实例编号图要用）；稳定 ID 以 prim 路径为准 |
| `GoodvisionEvent`（类型化 prim，放在 `/World/Events`） | 类型、开始与结束时间（秒）、参与者关系 |
| `GoodvisionLensAPI` | 镜头模型：针孔、OpenCV 畸变 k1 k2 p1 p2 k3 k4 k5 k6（与 MuJoCo 相机 `distortion` 同序）、Kannala-Brandt 鱼眼；参数来自相机参数表或标定 |
| `GoodvisionProvenanceAPI` | 素材编号、来源、许可证、SHA-256 |
| `GoodvisionPhotometricAPI` | 灯光的光度量：照度（lux）或发光强度（cd）。UsdLux 的 `intensity` 没有物理单位，基于物理的渲染器需要 |
| `GoodvisionColliderAPI` | `/World/Colliders` 下的碰撞体指向它所属的 `/World/Layout` 实体（`goodvision:collider:entity`）；碰到它时上报该实体的实例编号。USD 没有表达"这个碰撞体属于那个 prim"的标准关系，层级关系用不了（gprim 不能嵌套） |
| `GoodvisionMujocoMaterialAPI` | MuJoCo 的平面镜面反射（`reflectance`），UsdPreviewSurface 没有对应项 |
| `GoodvisionBakedLightAPI` | 布局部件的烘焙间接照度（`goodvision:light:indirect`，lux）：`bake.py` 录制时按光线投射算出天光与多次反射；不画面间光照的渲染器（Filament）据此补上，路径追踪渲染器忽略它 |

层元数据（`customLayerData`）记录：场景描述的版本与 SHA-256、各写入方的随机种子、代码 git commit、usd-core 版本、扩展 schema 版本。

### 素材

素材按原格式入库（优先 glTF，其次 `.blend`、FBX），登记来源、许可证和是否允许用于训练模型。W 里每个实体只放：

- 代理外形（`purpose = proxy`），供 MuJoCo、几何标注和碰撞检查；
- 素材编号，每个渲染器按编号取自己最擅长的原始文件（如 Filament 用 glTF）。

许可证不允许训练模型的素材不得入库。Mixamo、RenderPeople、Reallusion、CGTrader 默认许可、SMPL-X、AMASS 都属此类，除非另签协议。

### 读取方

| 读取方 | 输入 | 说明 |
| --- | --- | --- |
| MuJoCo（Filament / 经典渲染器）、Go1 步态 | W → MJCF 适配器 | 我们自己写；不依赖 `mujoco-usd`，它锁定 usd-core 25.11，并丢弃发光、相机、时间采样和骨骼动画 |
| Blender、Unreal 等离线渲染器 | W + 按素材编号取原始文件 | 需要时再接；Blender 自带的 USD 导入器能读 W（2026-12-05 验证过），只需补基本体的材质绑定和代理挂骨骼 |
| Isaac Sim / Omniverse | W 直接读 | 需要时再接；静态碰撞体已按 `UsdPhysics` 写入（未在 Isaac Sim 里实测），灯光强度和贴图打包还没处理 |
| Cosmos-Transfer 等生成式渲染 | 任一渲染器输出的深度、分割、边缘视频 | 不读场景格式 |
| 相机模型（`sensor.py`） | 渲染画面 + `GoodvisionLensAPI` | 曝光、白平衡、模糊、噪声、压缩不移动像素；畸变要同时作用于画面和标注投影 |
| 标注 | 见下 | |

标注分两类：

- **几何标注**（是否可见、外接框、事件时段）从 W 的代理外形和相机算，与渲染器无关。
- **像素标注**（实例分割、深度）由渲染器按实例编号输出一张通道，每个渲染器负责保证它与画面一致。

## 约定

- 坐标：Z 轴向上，单位米（`metersPerUnit = 1`，`upAxis = Z`）。相机轴的对应关系（USD 相机看向 −Z；MuJoCo 用 `xyaxes`；Blender 导出为 Y 向前）只在各适配器里转换一次。
- 时间：`timeCodesPerSecond` 等于仿真控制频率（50 Hz），视频帧从中采样；事件时间用秒。位姿线性插值；离散量（事件状态、类别）保持上一个采样值。运动模糊需要的帧内采样由渲染适配器在相邻采样之间插值。
- 随机性：每个写入方一条独立的随机流，种子写进 W；渲染噪声的种子由渲染器记录在自己的输出里。
- 以谁为准：场景描述是输入；仿真进行时以 MuJoCo 为准；仿真结束后以 W 为准，渲染和标注只读 W。迁移期间 `people.json`、`events.json` 仍由生成器写出，W 必须能重现它们，测试检查两者一致；迁移完成后删掉这两份文件。

## 拿变化检验

| 变化 | 核心是否不变 | 代价 |
| --- | --- | --- |
| 机场换商场、车站 | 是 | 新场景描述和生成器；语义类别表不能写死成机场专用 |
| 新渲染器 | 是 | 一个适配器加素材查找 |
| 新素材来源 | 是 | 一个入库转换加许可证登记 |
| 动作捕捉数据驱动人物 | 是 | 统一一套标准骨骼，动作重定向到它 |
| 新相机、新镜头效果 | 是 | 相机效果同时作用于画面和标注；卷帘快门需要帧内采样 |
| 逐像素实例分割 | 是 | 每个渲染器输出实例编号通道；代理外形要与渲染外形对齐 |
| 批量生成 1000 个场景（Linux） | 是 | usd-core 有 Linux wheel；成本在渲染时间 |
| 换机器人 | 是 | W 里只有相机轨迹；换 MJCF 和步态策略 |
| 机器人对事件做出反应 | 是 | 闭环在仿真层，W 只记录 |

## 考虑过的其他方案

- **我们自己的 JSON + glTF 作为 W，需要时单向导出 USD。** 事件、实例编号、镜头这几项在自己的格式里最顺手。但网格、蒙皮、材质、时间、组合、校验和查看工具都要重新发明，等于写一个缩水版 USD；每接一个新读取方都要我们自己写导出。
- **以 Blender `.blend` 为中心**（BlenderProc、Infinigen 的做法）。只在永远只用 Blender 渲染时占优；对 MuJoCo 标注和 Linux 批量都不利。
- **以 Kubric 式的内存场景模型为核心，USD 只作导出。** 与本决定只差在落盘格式。我们保留它的好处，写入方通过 `world.py` 写，读取方不直接依赖 `pxr`，但落盘就是 USD，不另设中间格式。

## 风险与早期检测

- **pxr 版本更替**（每年四个版本，有破坏性弃用）：全管线固定一个 usd-core 版本，只在 `world.py` 和各适配器里调用 `pxr`。
- **组合关系复杂**：每个场景一个生成层，变体（variant）等真正需要时再用；调试时读组合后的结果。
- **格式漂移**：往返测试。固定种子生成 W，转成 MJCF 后，几何、人物、相机、事件和标注都要与迁移前一致。

## 实施状态

- `record_world.py` 写出 `world.usdc`；MuJoCo（`mjcf/` 包）、渲染和标注都只读它。往返测试（`tests/test_mujoco_world.py`）检查每个物体的类别、位置和尺寸，事件与 `events.json` 一致，视频帧时刻每个人的位置、朝向、关节角与 `people.py` 一致，两层校验都没有错误。
- 意图层分成场景和情景：场景（`layouts/` 里的布局配方，实现 `hall.Scene`）给出大厅的物体和导航标注；情景（`scenario.py`）只读这些标注，放巡逻路线、行人和事件。翔安 T1 和按 seed 生成的大厅是两个场景，共用同一套情景和测试。
- 间接光：`record_world.py` 调 `bake.py` 用光线投射算出每个零件的间接照度，记在 `GoodvisionBakedLightAPI` 的 `goodvision:light:indirect`（lx）；`--no-bake` 不算。玻璃在 W 里只是玻璃，不带发光：透过它看到的室外亮度属于渲染器，MuJoCo 适配器（`mjcf/looks.py`）按 `lighting.Daylight` 补上，路径追踪器不需要补。
- 屏幕内容：layout 第 4 版起物体可带 `screen` 字段。`record_world.py` 用 `screen_content.py` 画出画面，写成 `UsdPreviewSurface` 的 `emissiveColor` 贴图；MuJoCo 用画面的平均颜色加同样的发光强度。

## 证据（2026-12-05 调研）

- 实测（M3 Max，usd-core 26.11，Python 3.12）：seed 7 的大厅（1300 个物体、181 s 相机轨迹、一个 UsdSkel 行人）写成 USD 用时 1.6 s，`.usdc` 1.5 MB，打开 9 ms。106 行的 USD→MJCF 适配器重现 `scene.xml` 的静态几何，位置、尺寸、旋转、颜色无差异。`usdchecker` 校验通过。
- usd-core 26.11 在 PyPI 上有 macOS universal2、manylinux_2_28 x86_64 和 aarch64 的 Python 3.11–3.14 wheel。许可证 TOST-1.0，即 Apache 2.0 只改了商标条款。
- 同类系统：ProcTHOR、Infinigen、CARLA（OpenDRIVE/OpenSCENARIO）、Isaac Lab 都自己维护意图层，再编译成几何场景；Kubric 用自己的场景模型同步到多个渲染视图。
- 能放心商用并允许训练模型的素材（MakeHuman/MPFB CC0、Microsoft Rocketbox MIT、Poly Haven、ambientCG、CC-BY 的 Sketchfab 模型）几乎都是 glTF、FBX 或 `.blend`。

主要来源：

- OpenUSD 更新日志：<https://github.com/PixarAnimationStudios/OpenUSD/blob/release/CHANGELOG.md>
- OpenUSD 性能指南：<https://openusd.org/release/maxperf.html>
- usd-core：<https://pypi.org/project/usd-core/>
- MuJoCo OpenUSD：<https://mujoco.readthedocs.io/en/stable/OpenUSD/importing.html>
- mujoco-usd：<https://pypi.org/project/mujoco-usd/>
- Blender USD 导入：<https://docs.blender.org/manual/en/5.1/files/import_export/usd.html>
- Kubric：<https://arxiv.org/abs/2203.03570>
- ProcTHOR：<https://arxiv.org/abs/2206.06994>
- Infinigen-Indoors：<https://arxiv.org/abs/2406.11824>
- SimReady 语义标签：<https://nvidia.github.io/simready-foundation/latest/rules_and_reqs/semantic_labels/capability-semantic_labels.html>
- Cosmos-Transfer2.5：<https://docs.nvidia.com/cosmos/latest/transfer2.5/index.html>
- 素材许可证：
  - MakeHuman：<https://static.makehumancommunity.org/about/license.html>
  - Microsoft Rocketbox：<https://github.com/microsoft/Microsoft-Rocketbox>
  - SMPL-X：<https://smpl-x.is.tue.mpg.de/modellicense.html>
  - AMASS：<https://amass.is.tue.mpg.de/license.html>
  - Mixamo 附加条款：<https://wwwimages2.adobe.com/content/dam/cc/en/legal/servicetou/Mixamo-Addl-Terms-en_US-20210623.pdf>
