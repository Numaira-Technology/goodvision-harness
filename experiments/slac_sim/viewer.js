import * as T from "three";
import { toCreasedNormals } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
const $ = (id) => document.getElementById(id),
  data = JSON.parse($("payload").textContent);
const messages = [
  [
    "夹紧后稳定落位",
    "工件居中，夹指有足够摩擦。松爪后方壳保持直立，落位误差在演示容差 3 mm 内。",
    "用实际分格盘和干壳复现取放，记录落位偏差并检查夹痕。",
  ],
  [
    "抓得起，放不准",
    "来料沿长边偏移 8 mm，机械臂仍按原点抓取。误差随方壳一起带到了目检入口。",
    "量出料盘内的最大窜动，比较机械限位和拍照定位两种方法。",
  ],
  [
    "修正抓取点后落位",
    "假设准确测到 8 mm 偏移，只修正下抓位置，放置目标不变。该结果未计入相机测量误差。",
    "用标定板和真实样件测定位残差，再将实测偏差带回仿真。",
  ],
  [
    "夹持面发生滑移",
    "摩擦系数从 0.55 降为 0.08。夹爪闭合后方壳未跟随抬升，离目标仍约一个工位间距。",
    "对干壳和带油壳分别做拉脱试验，量测不产生压痕的夹持力范围。",
  ],
];
const scene = new T.Scene(),
  camera = new T.PerspectiveCamera(38, 1, 0.01, 12);
camera.up.set(0, 0, 1);
const view = $("view"),
  renderer = new T.WebGLRenderer({
    antialias: true,
    alpha: true,
    preserveDrawingBuffer: true,
  });
renderer.setPixelRatio(Math.min(1.65, window.devicePixelRatio));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFSoftShadowMap;
view.prepend(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.maxPolarAngle = 1.54;
controls.minDistance = 0.23;
controls.maxDistance = 2.3;
let close = false;
function setCam(near = false) {
  close = near;
  $("cam").textContent = near ? "工位全景" : "夹爪近景";
  const wide = view.clientWidth > view.clientHeight * 1.25;
  if (near) {
    camera.position.set(0.95, -0.12, 0.35);
    controls.target.set(0.3, 0, 0.127);
  } else {
    camera.position.set(wide ? 0.93 : 1.08, -0.79, 0.685);
    controls.target.set(0.157, 0, 0.228);
  }
  controls.update();
}
function fit() {
  const w = view.clientWidth,
    h = view.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  setCam(close);
}
new ResizeObserver(fit).observe(view);
fit();
controls.addEventListener("change", () => renderer.render(scene, camera));
scene.add(new T.HemisphereLight(0xffffff, 0xc4d9f5, 1.68));
const key = new T.DirectionalLight(0xfff8ec, 2.5);
key.position.set(0.7, -0.6, 1.6);
key.castShadow = true;
Object.assign(key.shadow.camera, {
  left: -0.88,
  right: 0.88,
  top: 0.88,
  bottom: -0.88,
  near: 0.05,
  far: 4,
});
key.shadow.mapSize.set(1024, 1024);
key.shadow.bias = -0.00022;
key.shadow.normalBias = 0.00045;
scene.add(key);
const rim = new T.DirectionalLight(0x9edbff, 2.1);
rim.position.set(-1, 1, 0.7);
scene.add(rim);
function material(color, metalness = 0.22) {
  return new T.MeshStandardMaterial({ color, roughness: 0.46, metalness });
}
function mesh(geo, mat, parent = scene) {
  const o = new T.Mesh(geo, mat);
  o.castShadow = true;
  o.receiveShadow = true;
  parent.add(o);
  return o;
}
function box(dim, pos, color, parent = scene) {
  const b = mesh(new T.BoxGeometry(...dim), material(color), parent);
  b.position.set(...pos);
  return b;
}
const grid3 = new T.GridHelper(4, 80, 0x496378, 0x496378);
grid3.rotation.x = Math.PI / 2;
grid3.position.z = -0.06;
grid3.material.transparent = true;
grid3.material.opacity = 0.24;
scene.add(grid3);
for (const [name, p, s] of data.fixtures) {
  const col =
    name === "table"
      ? 0x34495e
      : name === "riser"
        ? 0x517289
        : name === "tray"
          ? 0x52799b
          : name === "target"
            ? 0x138f85
            : name.startsWith("tray")
              ? 0x99bbcf
              : 0x50e1bc;
  box(s, p, col);
}
for (const x of [
  -0.145, -0.075, 0, 0.075, 0.145, 0.215, 0.285, 0.355, 0.425, 0.495,
])
  for (const y of [-0.29, 0.29]) {
    const b = mesh(
      new T.CylinderGeometry(0.004, 0.004, 0.001, 16),
      material(0x172735),
    );
    b.position.set(x, y, -0.0108);
    b.rotation.x = Math.PI / 2;
  }
for (const a of [-1, 1])
  for (const b of [-1, 1]) {
    const bolt = mesh(
      new T.CylinderGeometry(0.006, 0.006, 0.004, 6),
      material(0xa3b6c8),
    );
    bolt.rotation.x = Math.PI / 2;
    bolt.position.set(a * 0.054, b * 0.054, 0.122);
  }
function decode(s, kind) {
  const raw = atob(s);
  const a = new Uint8Array(raw.length);
  for (let i = 0; i < a.length; i++) a[i] = raw.charCodeAt(i);
  return new kind(a.buffer);
}
const arm = data.meshes.map(([p, tri], i) => {
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.BufferAttribute(decode(p, Float32Array), 3));
  g.setIndex(new T.BufferAttribute(decode(tri, Uint16Array), 1));
  g.computeVertexNormals();
  return mesh(
    toCreasedNormals(g, 0.46),
    material(
      [
        0x839aaa, 0xdbe7ea, 0xf5f9ff, 0xe8f2f7, 0x567891, 0xc7dae3, 0x213e56,
        0x164460, 0x95b1c4, 0x95b1c4,
      ][i],
      0.32,
    ),
  );
});
const shell = new T.Group();
scene.add(shell);
const [x, y, z] = data.clips[0].settings.shell_mm.map((v) => v / 1000),
  w = 0.0015;
for (const s of [-1, 1]) {
  box([x, w, z], [0, (s * (y - w)) / 2, 0], 0xff9f37, shell);
  box([w, y - 2 * w, z], [(s * (x - w)) / 2, 0, 0], 0xee8123, shell);
}
box([x, y, w], [0, 0, -(z - w) / 2], 0xef9b34, shell);
arm.push(shell);
function label(txt, x, y, z, col) {
  const c = document.createElement("canvas");
  c.width = 384;
  c.height = 92;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#102734";
  ctx.beginPath();
  ctx.roundRect(0, 0, 384, 92, 18);
  ctx.fill();
  ctx.font = "bold 45px sans-serif";
  ctx.textAlign = "center";
  ctx.fillStyle = col;
  ctx.fillText(txt, 192, 62);
  const tex = new T.CanvasTexture(c);
  tex.colorSpace = T.SRGBColorSpace;
  const s = new T.Sprite(
    new T.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }),
  );
  s.scale.set(0.133, 0.032, 1);
  s.position.set(x, y, z);
  scene.add(s);
}
label("A   分格盘", 0.21, -0.211, 0.037, "#b8ddff");
label("B   目检入口", 0.41, 0.169, 0.034, "#88f8dc");
let trail;
const fmt = (n) => n.toFixed(2) + "<em>mm</em>",
  tabs = [...$("tabs").children];
let index = 0,
  time = 0,
  playing = true,
  clip,
  prev = 0;
function choose(i) {
  index = i;
  clip = data.clips[i];
  time = 0;
  playing = true;
  prev = 0;
  tabs.forEach((b, j) => {
    b.classList.toggle("active", i === j);
    b.setAttribute("aria-pressed", i === j);
  });
  const m = clip.metrics,
    s = clip.settings;
  $("result").className = m.passed ? "pass" : "fail";
  $("result").textContent = m.passed ? "仿真通过" : "未通过";
  [
    $("headline").textContent,
    $("comment").textContent,
    $("advice").textContent,
  ] = messages[i];
  $("error").innerHTML = fmt(m.xy_mm);
  $("maxlift").innerHTML = fmt(m.lift_mm);
  $("spec").innerHTML = [
    ["演示件 · 长 × 宽 × 高", s.shell_mm.join(" × ") + " mm"],
    ["质量 / 单指驱动力上限", s.mass_g + " g　/　" + s.force_per_pad_N + " N"],
    ["夹持面摩擦系数", s.pad_mu.toFixed(2)],
    [
      "来料偏移 / 抓取补偿",
      s.part_dx_mm + " mm　/　" + s.measured_dx_mm + " mm",
    ],
    ["底座垫高", s.base_mm + " mm"],
  ]
    .map(
      ([a, b]) =>
        '<div class="line"><span>' + a + "</span><b>" + b + "</b></div>",
    )
    .join("");
  if (trail) {
    scene.remove(trail);
    trail.geometry.dispose();
    trail.material.dispose();
  }
  const path = clip.frames.map((f) => new T.Vector3(...f[4][10].slice(0, 3)));
  trail = new T.Line(
    new T.BufferGeometry().setFromPoints(path),
    new T.LineDashedMaterial({
      color: 0xffcb7c,
      dashSize: 0.008,
      gapSize: 0.005,
    }),
  );
  trail.computeLineDistances();
  scene.add(trail);
  $("seek").max = clip.frames.length - 1;
  $("play").textContent = "暂停";
  draw(0);
}
function draw(t) {
  const idx = Math.min(clip.frames.length - 1, Math.round(t * 50));
  const [sec, h, f, n, poses] = clip.frames[idx];
  arm.forEach((body, i) => {
    const [x, y, z, w, a, b, c] = poses[i];
    body.position.set(x, y, z);
    body.quaternion.set(a, b, c, w).normalize();
  });
  trail.geometry.setDrawRange(0, idx + 1);
  $("stage").textContent = (data.states.find((v) => sec <= v[1]) ||
    data.states.at(-1))[0];
  $("lift").textContent = Math.max(0, h).toFixed(1);
  $("force").textContent = f.toFixed(1);
  $("clock").textContent =
    sec.toFixed(2) + " / " + clip.frames.at(-1)[0].toFixed(2) + " s";
  $("seek").value = idx;
  controls.update();
  renderer.render(scene, camera);
}
function pause() {
  playing = false;
  $("play").textContent = "播放";
}
$("play").onclick = () => {
  if (playing) pause();
  else {
    if (time >= clip.frames.at(-1)[0]) time = 0;
    prev = 0;
    playing = true;
    $("play").textContent = "暂停";
  }
};
$("seek").oninput = (e) => {
  pause();
  time = +e.target.value / 50;
  draw(time);
};
$("cam").onclick = () => setCam(!close);
$("reset").onclick = () => setCam(false);
tabs.forEach((b, i) => (b.onclick = () => choose(i)));
function grid() {
  const selected = $("align").checked ? data.corrected : data.grid;
  const rows = selected.filter((r) => r.part_dx_mm === +$("dx").value);
  let html =
    "<b>质量 / μ</b>" +
    [0.08, 0.12, 0.2, 0.55].map((n) => "<b>" + n.toFixed(2) + "</b>").join("");
  for (const r of rows) {
    if (r.pad_mu === 0.08) html += "<b>" + r.mass_g + " g</b>";
    html +=
      '<span class="' +
      (r.passed ? "pass" : "fail") +
      '" title="' +
      r.reason +
      " · " +
      r.xy_mm.toFixed(2) +
      ' mm">' +
      (r.passed ? "通过" : r.lift_mm < 67.5 ? "未提起" : "偏位") +
      "</span>";
  }
  $("grid").innerHTML = html;
  $("summary").textContent =
    "当前切片 " +
    rows.filter((r) => r.passed).length +
    " / " +
    rows.length +
    " 通过，合计 " +
    selected.filter((r) => r.passed).length +
    " / " +
    selected.length +
    " 组通过。离散对照结果不能换算为量产成功率。";
}
$("align").onchange = grid;
$("dx").onchange = grid;
grid();
$("bases").innerHTML = data.bases
  .map(
    (r) =>
      '<div class="' +
      (r.passed ? "pass" : "fail") +
      '"><b>' +
      r.base_mm +
      " mm</b>" +
      (r.planned ? r.joint_margin_deg.toFixed(2) + "° 余量" : "未解出路径") +
      "</div>",
  )
  .join("");
choose(0);
function loop(ms) {
  if (playing && prev)
    time += Math.min((ms - prev) / 1000, 0.08) * Number($("rate").value);
  if (time > clip.frames.at(-1)[0] + 0.65) time = 0;
  prev = ms;
  if (playing) draw(time);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
