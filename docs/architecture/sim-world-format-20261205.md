# 仿真世界的存储格式：OpenUSD 记录 W(t)

架构决策记录（ADR），2026-12-05，状态：已采纳。适用于机器狗巡检的合成数据管线，目前的实现在
[`tools/mujoco/airport_mvp`](../../tools/mujoco/airport_mvp/README.md)。

## 背景

我们在电脑里造一个世界，让它随时间演化，用机器人的相机去看它，同时从同一个世界读出真值作为标注。这是合成数据生成（synthetic data generation）的通用形式，与机场、MuJoCo 或机器狗无关。

当前目标：画面达到照片级，尽量接近国内航站楼；以后要接入的写入方（布局生成、BIM/CAD 导入、素材库、人群动作、事件、机器人步态）和读取方（渲染器、相机效果、标注、真实度评估）都不应改动核心。

要决定的是这个核心，即世界状态 W(t)，用什么格式表达：OpenUSD，还是我们自己的格式。

## 决定

一次仿真分三层，对应“程序 → 运行 → 运行记录”：

| 层 | 内容 | 格式 | 归谁 |
| --- | --- | --- | --- |
| 场景描述（spec） | 意图与国内机场知识：区域、值机岛数量范围、实测尺寸及出处、人流密度、事件安排、随机种子 | 我们自己的 JSON，带 `schema` 与 `version` | 生成器读取，编译成初始世界和行为脚本 |
| 仿真 | 机器人步态、物理，以及以后机器人对事件的反应 | MuJoCo 运行时状态 | **仿真进行时以 MuJoCo 为准** |
| 世界记录 W(t) | 每个实体的几何、材质、语义类别、实例编号、位姿和骨骼姿态随时间的变化；相机、灯光、事件 | **OpenUSD**（`.usdc`） | 仿真结束后写出；所有读取方只读它 |

W 是运行记录，不是运行时。需要闭环（机器人看到事件后改变路线）时，闭环发生在仿真层，W 只记录结果，所以核心不受影响。

### W 用 OpenUSD 的标准部分

- 几何：`UsdGeom`（Mesh、基本体、原生实例化）。
- 材质：`UsdPreviewSurface`；需要更高保真时用 OpenPBR（MaterialX）。
- 人物：`UsdSkel`。同一段动作作为共享片段（clip）引用并加时间偏移，不把每个人烘焙成逐帧网格。
- 时间：时间采样（time samples），长序列用值片段（value clips）。
- 语义：`UsdSemantics` 的 `LabelsAPI`（OpenUSD 24.11 起进入核心），写在每个实体上，不从名字推断。
- 代理与渲染外形：`purpose = proxy | render`。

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
| `GoodvisionPhotometricAPI` | 灯光的光度量：照度（lux）或发光强度（cd）。UsdLux 的 `intensity` 没有物理单位，Filament 和 Cycles 需要 |
| `GoodvisionMujocoMaterialAPI` | MuJoCo 的平面镜面反射（`reflectance`），UsdPreviewSurface 没有对应项 |

层元数据（`customLayerData`）记录：场景描述的版本与 SHA-256、各写入方的随机种子、代码 git commit、usd-core 版本、扩展 schema 版本。

### 素材

素材按原格式入库（优先 glTF，其次 `.blend`、FBX），登记来源、许可证和是否允许用于训练模型。W 里每个实体只放：

- 代理外形（`purpose = proxy`），供 MuJoCo、几何标注和碰撞检查；
- 素材编号，每个渲染器按编号取自己最擅长的原始文件（Cycles 用 `.blend`，Filament 用 glTF）。

许可证不允许训练模型的素材不得入库。Mixamo、RenderPeople、Reallusion、CGTrader 默认许可、SMPL-X、AMASS 都属此类，除非另签协议。

### 读取方

| 读取方 | 输入 | 说明 |
| --- | --- | --- |
| MuJoCo（Filament / 经典渲染器）、Go1 步态 | W → MJCF 适配器 | 我们自己写；不依赖 `mujoco-usd`，它锁定 usd-core 25.11，并丢弃发光、相机、时间采样和骨骼动画 |
| Blender Cycles（照片级主路线） | W + 按素材编号取 `.blend` / glTF | 直接用 Blender 自带的 USD 导入器（引用和 layer offset 都能正确组合）；适配器补材质绑定、代理挂骨骼、光度量换算 |
| Isaac Sim / Omniverse | W 直接读 | 需要时再接 |
| Cosmos-Transfer 等生成式渲染 | 任一渲染器输出的深度、分割、边缘视频 | 不读场景格式 |
| 相机效果 | 渲染画面 + `GoodvisionLensAPI` | 畸变同时作用于画面和标注投影 |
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

- **我们自己的 JSON + glTF 作为 W，需要时单向导出 USD。** 事件、实例编号、镜头这几项在自己的格式里最顺手。但网格、蒙皮、材质、时间、组合、校验和查看工具都要重新发明，等于写一个缩水版 USD；每接一个新读取方都要我们自己写导出。在“只用 Cycles、永不接 Isaac/BIM/实拍重建”的前提下它会更省事，但这个前提与目标不符。
- **以 Blender `.blend` 为中心**（BlenderProc、Infinigen 的做法）。只在永远只用 Cycles 时占优；对 MuJoCo 标注和 Linux 批量都不利。
- **以 Kubric 式的内存场景模型为核心，USD 只作导出。** 与本决定只差在落盘格式。我们保留它的好处，写入方通过 `world.py` 写，读取方不直接依赖 `pxr`，但落盘就是 USD，不另设中间格式。

## 风险与早期检测

- **pxr 版本更替**（每年四个版本，有破坏性弃用）：全管线固定一个 usd-core 版本，只在 `world.py` 和各适配器里调用 `pxr`。
- **组合关系复杂**：每个场景一个生成层，变体（variant）等真正需要时再用；调试时读组合后的结果。
- **Blender 导入我们的人物骨骼**：已验证。骨骼和动画能导入，刚性绑定的代理形状由适配器挂到骨骼上（见“实施状态”）。
- **格式漂移**：往返测试。固定种子生成 W，转成 MJCF 后，几何、人物、相机、事件和标注都要与迁移前一致。

## 实施状态

第一步已完成：生成器和 Go1 仿真跑完后，由 `record_world.py` 写出 `world.usdc`；MuJoCo（`world_mjcf.py`）、渲染和标注都只读它，旧的 `scene_mjcf.py` 已删除。往返测试（`tests/test_mujoco_world.py`）检查：每个物体的类别、位置和尺寸不变；事件与 `events.json` 一致；在视频帧时刻，每个人的位置、朝向、关节角与 `people.py` 的动作模型一致；两层校验都没有错误。seed 7 迁移前后三个事件的可见时长完全相同（5.2、5.72、14.76 s）。

照片级实验也已完成：`world_blender.py` 让 Blender Cycles 读同一份 W 渲染。Blender 5.1.1 自带 OpenUSD 25.08，能直接读 26.11 写出的文件；它的导入器能导入几何、材质与贴图、灯光、相机、带动画的变换和骨骼动画。导入器不处理的两件事由适配器补上，`tests/test_blender_world.py` 检查：

- 基本体（Cube、Cylinder 等）上的材质绑定；
- 刚性绑定到单个关节的代理形状，挂到对应骨骼上。

这次实验还查出 W 的一个缺口：地面材质读 `st` 纹理坐标，几何体却没有提供（MuJoCo 按世界坐标铺贴图，所以没暴露）。现在带贴图的物体写成附带 `st` 的网格；玻璃改为半透明，日光才能照进室内。

渲染器已不是瓶颈，差距在内容：和厦门高崎 T3 的实拍相比，缺低矮吊顶和成排筒灯、暖色温灯光、密集人群与行李车、指示牌和灯箱广告，以及比胶囊体更真实的人物。下一步是素材层。

意图层随后拆成场景和情景两部分（2026-12-05）：场景（`generate_terminal.Scene`）给出大厅的物体和导航标注（主通道、值机岛位置、巡逻折返处）；情景（`generate_terminal.generate`）只读这些标注，放巡逻路线、行人和事件。客户的翔安 T1（`xiangan_t1.py`，依据公开照片，见 `xiangan-t1-survey-20261205.md`）和按 seed 生成的大厅是两个场景，共用同一套情景和测试。拿到图纸后只改场景，下游不动。拆分本身不改变原有 seed 的 layout、路线、行人和事件（seed 3、7 逐字节比对）。

屏幕内容（2026-12-05）：layout 第 4 版允许物体带 `screen` 字段（显示什么、岛号、尺寸、本段显示整幅画面的哪一截）。`record_world.py` 用 `screen_content.py` 画出画面，写成 `UsdPreviewSurface` 的 `emissiveColor` 贴图，盒子换成带 UV 的网格，外侧面（局部 -y）显示画面。屏幕本身的漫反射是黑色，只靠画面发光。Cycles 直接读这张贴图；MuJoCo 没法在盒子上按我们的 UV 贴图，`world_mjcf.py` 改用画面的平均颜色加同样的发光强度。屏幕画面属于场景，不属于情景：渲染器和标注都不需要知道屏幕上写了什么。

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
- Blender 4.5 发布说明：<https://developer.blender.org/docs/release_notes/4.5/pipeline_assets_io/>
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
