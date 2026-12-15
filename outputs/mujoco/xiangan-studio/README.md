# 翔安 T1 出发厅 · WebGL 场景研究

直接用支持 WebGL 2 的浏览器打开 `XiangAn-T1.html`。所有素材均已内嵌，可以单独复制这个文件离线查看。默认机位是 F 岛，按 6 查看服务台，按 7 查看柜台。用鼠标拖动转向，滚轮变焦，WASD 移动，Shift 加速，C 切换 1.63 米和 0.62 米视高，H 隐藏界面，Esc 恢复。

这是独立的建筑预览，基于先前的 xiang-an-studio 工程。保留原版，修正服务台机位、设备底座与支架、台面屏幕、岛号及地板镜面高度。各岛共用模型，显示的航班与柜台安排为演示数据。建筑尺寸和材料为视觉近似。低视角是自由相机，尚未连接 Go1 的巡逻轨迹、USD 布局或物理碰撞。漫游只检查平面障碍范围。

## 修改和验证

- `terminal.js` 构建大厅、灯光、阴影、反射、机位和漫游控制。坐标单位为米，Z 轴向上，地面为 Z = 0。
- `island.js` 构建 A 至 F 岛复用的柜台、航显、自助机与输送带。柜台位置由 `terminal.js` 的 `island` 函数传入。
- `index.html` 是打包模板。在本目录运行 `python3 pack.py` 更新可直接打开的成品。
- 运行 `python3 smoke.py` 生成 `smoke.html`。用 Chrome 打开后，成功时标题为 CHECKS PASSED。脚本检查预设位置、基础阻挡、键盘、地图、变焦、视高、反射相机和 WebGL 错误。画面遮挡和模型接缝仍需目视检查。
- `view-4.png`、`view-6.png`、`view-7.png` 分别为 F 岛全景、服务台和侧面柜台。

Three.js 许可见 LICENSE。地面贴图来自 ambientCG Granite002A，授权与处理记录见 stone/SOURCE.json。
