import * as T from "three";
import { toCreasedNormals } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
const $ = (id) => document.getElementById(id);
const mask = (txt) => {
  $("mask").textContent = txt;
  $("mask").hidden = !txt;
};
async function main() {
  const [data, meshes, chains, matrix, distance] = await Promise.all(
    ["/info", "/mesh", "/arms", "/matrix", "/distance"].map(async (path) => {
      const res = await fetch(path);
      if (!res.ok)
        throw Error(path + " 加载失败。请按 README 重新生成本机模型。");
      return res.json();
    }),
  );
  const keys = Object.keys(data.rigs),
    name = (k) => data.rigs[k].name;
  const nav = new URLSearchParams(location.search);
  let job = [1, 2, 3].includes(+nav.get("job")) ? +nav.get("job") : 1;
  let active = keys.includes(nav.get("arm")) ? nav.get("arm") : "elite",
    p = { ...data.defaults[job - 1] },
    records = {},
    busy = "",
    auto = true;
  let showDistance = false;
  const memory = {};
  const defaults = () => data.defaults[job - 1],
    jobSpec = () => data.jobs[job - 1],
    presets = () => jobSpec().presets;

  for (const k of keys) $("arm").add(new Option(name(k), k));
  $("arm").value = active;
  $("sources").innerHTML = keys
    .map(
      (k) =>
        '<a target="_blank" rel="noopener" href="' +
        data.rigs[k].url +
        '">' +
        name(k) +
        " 原厂模型</a>",
    )
    .join("　");
  $("version").textContent = "MuJoCo " + data.version + "  ·  本机仿真";
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(38, 1, 0.01, 12);
  camera.up.set(0, 0, 1);
  const view = $("view"),
    renderer = new T.WebGLRenderer({
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: false,
    });
  renderer.setPixelRatio(Math.min(1.65, window.devicePixelRatio));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFSoftShadowMap;
  view.prepend(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.maxPolarAngle = 1.54;
  controls.minDistance = 0.23;
  controls.maxDistance = 3.5;
  let close = false;
  function setCam(near = false) {
    close = near;
    $("cam").textContent = near ? "工位全景" : "夹爪近景";
    const x = p.tray_x_mm / 1000,
      aspect = view.clientWidth / Math.max(1, view.clientHeight);
    const scale = Math.max(1, 1.25 / aspect);
    if (near) {
      const f = Math.max(1, p.span_mm / 352, p.count === 3 ? 1.18 : 1) * scale;
      camera.position.set(x + 0.77 * f, -0.32 * f, 0.098 + 0.367 * f);
      controls.target.set(x, 0, 0.1);
    } else {
      const big = active === "cs612";
      const midX = Math.max(0.13, x * 0.48),
        midZ = (big ? 0.417 : 0.294) + (p.base_mm - 120) / 2000;
      const f =
        Math.max(big ? 1.58 : 1.115, x * 1.56, 1 + (p.lift_mm - 115) / 710) *
        scale;
      camera.position.set(midX + 1.12 * f, -0.9 * f, midZ + 0.55 * f);
      controls.target.set(midX, 0, midZ);
    }
    controls.update();
  }
  function fit() {
    const w = view.clientWidth,
      h = view.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    if (!fit.ready) {
      setCam(close);
      fit.ready = true;
    }
    renderer.render(scene, camera);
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
  function decode(s, kind) {
    const raw = atob(s);
    const a = new Uint8Array(raw.length);
    for (let i = 0; i < a.length; i++) a[i] = raw.charCodeAt(i);
    return new kind(a.buffer);
  }
  function makeLink([p, tri], i) {
    const g = new T.BufferGeometry();
    g.setAttribute(
      "position",
      new T.BufferAttribute(decode(p, Float32Array), 3),
    );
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
  }
  const chains3 = {};
  for (const k of keys) chains3[k] = chains[k].map(makeLink);
  const fingers = meshes.map((o, i) => makeLink(o, i + 7));
  const loads = [],
    fixtures = new T.Group();
  scene.add(fixtures);
  function label(txt, x, y, z, col) {
    const c = document.createElement("canvas");
    c.width = 384;
    c.height = 92;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#102734";
    ctx.beginPath();
    ctx.roundRect(0, 0, 384, 92, 18);
    ctx.fill();
    ctx.font = "bold 44px sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = col;
    ctx.fillText(txt, 192, 62);
    const tex = new T.CanvasTexture(c);
    tex.colorSpace = T.SRGBColorSpace;
    const s = new T.Sprite(
      new T.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }),
    );
    s.scale.set(0.152, 0.036, 1);
    s.position.set(x, y, z);
    fixtures.add(s);
  }
  function clearGroup(obj) {
    obj.traverse((node) => {
      if (!node.isSprite) node.geometry?.dispose();
      node.material?.map?.dispose();
      node.material?.dispose();
    });
    obj.clear();
  }
  const toM = (a) => a.map((x) => x / 1000);
  function assemble(r) {
    clearGroup(fixtures);
    const x = p.tray_x_mm / 1000,
      half = p.span_mm / 2000;
    for (const [n, pos, dim] of r.fixtures) {
      const color =
        n === "table"
          ? 0x31495c
          : n === "riser"
            ? 0x527389
            : n.startsWith("basket")
              ? 0x42c5b7
              : n.startsWith("target")
                ? n.includes("_")
                  ? 0x54ddbb
                  : 0x128a80
                : n.startsWith("pallet")
                  ? 0xa2decd
                  : n.startsWith("cart")
                    ? 0x93b3cc
                    : n.includes("_")
                      ? 0x99bbcf
                      : 0x52799b;
      const wall = box(dim, pos, color, fixtures);
      if (n.startsWith("basket")) {
        const outline = new T.LineSegments(
          new T.EdgesGeometry(wall.geometry),
          new T.LineBasicMaterial({ color: 0x93efe5 }),
        );
        wall.add(outline);
        wall.material.transparent = true;
        wall.material.opacity = 0.65;
        wall.material.depthWrite = false;
      }
    }
    for (const a of [-1, 1])
      for (const b of [-1, 1]) {
        const bolt = mesh(
          new T.CylinderGeometry(0.006, 0.006, 0.004, 6),
          material(0xa3b6c8),
          fixtures,
        );
        bolt.rotation.x = Math.PI / 2;
        bolt.position.set(a * 0.054, b * 0.054, p.base_mm / 1000 + 0.002);
      }
    // Recessed bolts and printed markings do not take part in contact.
    const w = p.carrier ? 0.099 : 0.083;
    const A = jobSpec().a,
      B = jobSpec().b;
    label("A  " + A, x - 0.105, -half - w - 0.026, 0.022, "#c4e4ff");
    label("B  " + B, x + 0.095, half + w + 0.025, 0.022, "#8bffe1");
    if (job === 3) {
      const X = x + p.part_dx_mm / 1000;
      for (const s of [-1, 1])
        box(
          [0.013, 0.014, 0.003],
          [X + s * 0.043, -half - w + 0.028, -0.0095],
          0xf5bc62,
          fixtures,
        );
    }
    if (job === 2) {
      for (let i = -2; i <= 2; i++)
        box(
          [0.15, 0.0015, 0.00025],
          [x, half + i * 0.017, 0.00012],
          0x6bc4b7,
          fixtures,
        );
    }
    loads.forEach((o) => {
      scene.remove(o);
      clearGroup(o);
    });
    loads.length = 0;
    for (const xyz of r.initial) {
      const shell = new T.Group();
      scene.add(shell);
      loads.push(shell);
      shell.position.set(...toM(xyz));
      if (p.carrier) {
        for (const [title, center, dims] of r.components)
          box(
            toM(dims),
            toM(center),
            title === "block" ? 0xffbf6f : 0xe98928,
            shell,
          );
        for (const a of [-1, 1])
          for (let j = -2; j <= 2; j++)
            box(
              [0.012, 0.0005, 0.023],
              [j * 0.021, a * 0.044, -0.027],
              0x9d531b,
              shell,
            );
      } else {
        const [x, y, z] = data.shell_mm.map((v) => v / 1000),
          w = 0.0015;
        for (const s of [-1, 1]) {
          box([x, w, z], [0, (s * (y - w)) / 2, 0], 0xffab49, shell);
          box([w, y - 2 * w, z], [(s * (x - w)) / 2, 0, 0], 0xed8526, shell);
        }
        box([x, y, w], [0, 0, -(z - w) / 2], 0xef9b34, shell);
      }
    }
  }
  function parameters() {
    const station = {
      tray_x_mm: [
        "工位中心 X",
        "mm",
        "相对机器人底座的 X 坐标。取放点同时外移，X 不等于实际工作半径。",
      ],
      span_mm: ["取放间距 Y", "mm", "从 A 到 B 的横向行程，两端各分一半。"],
      base_mm: ["底座垫高", "mm", "调整机械臂安装面与取放面的高度差。"],
      open_mm: [
        "夹爪初始开口",
        "mm",
        "抓取部位宽 36 mm。开得太大可能碰到高篮壁。",
      ],
      rate: [
        "动作速度",
        "倍",
        "实际改变轨迹执行时间并重新解算接触。播放条只改变观看速度。",
      ],
      xy_tolerance_mm: [
        "允许落位误差",
        "mm",
        "以目标中心为圆心的水平半径。仍同时检查姿态、稳定性与干涉。",
      ],
    };
    if (mode === "station") return station;
    const basic = {
      force_per_pad_N: [
        "单指驱动力上限",
        "N",
        "夹爪每一侧驱动器的最大推力。画面实时显示两指法向接触力合计。",
      ],
      pad_mu: [
        "夹垫摩擦系数 μ",
        "",
        "降低摩擦观察是否滑脱。该系数仅描述接触，不模拟水膜或油膜。",
      ],
      mass_g: [
        p.carrier ? "子篮含货质量" : "方壳质量",
        "g",
        "每次取一件。夹具另计 500 g。超出额定负载则跳过动力学。",
      ],
      lift_mm: [
        "提起高度",
        "mm",
        "相对取料面的竖直提升量。低于篮壁时容易在横移中碰撞。",
      ],
      part_dx_mm: [
        job === 3 ? "周转车停车偏差 X" : "来料偏移 X",
        "mm",
        job === 3
          ? "改变整台周转车和产品的 X 位置，母篮不动。"
          : "实际位置偏差；机械臂只读取你输入的抓取补偿。",
      ],
      measured_dx_mm: [
        "抓取补偿 X",
        "mm",
        "向抓取点加入已知偏差。这个值由你输入，没有接入相机。",
      ],
    };
    if (job !== 1) {
      basic.rim_mm = [
        "母篮壁高度",
        "mm",
        "从母篮底面量起。高壁可能限制张开的夹爪进出。",
      ];
      basic.clearance_mm = [
        "篮口单侧间隙 X",
        "mm",
        "篮口相对工件两端各多出的距离。Y 轴单侧间隙固定为 12 mm。",
      ];
    } else basic.tray_x_mm = station.tray_x_mm;
    return basic;
  }
  function showKind() {
    if (mode !== "task") return;
    const el = $("kind");
    el.hidden = false;
    el.innerHTML = "<span>" + (job === 1 ? "连续放料" : "取放对象") + "</span>";
    const choices =
      job === 1
        ? [
            ["1 件", 1],
            ["2 件", 2],
            ["3 件", 3],
          ]
        : [
            ["单壳", 0],
            ["带柄子篮", 1],
          ];
    for (const [s, v] of choices) {
      const b = document.createElement("button");
      b.textContent = s;
      const key = job === 1 ? "count" : "carrier";
      b.setAttribute("aria-pressed", p[key] === v);
      b.onclick = () => {
        if (p[key] === v) return;
        p[key] = v;
        fields();
        schedule(0);
        if (key === "carrier")
          tip(
            "只切换载具形状，质量和夹力保持不变。可选择“带柄子篮”预设加载 400 g、单指 8 N。",
          );
      };
      el.append(b);
    }
  }

  const ctl = {
    j5_deg: [
      "PiPER 专用 · J5 限位 ±",
      "°",
      "仅改变 PiPER 手腕。模型文件约 ±69.9°，更大角度仅用于对比产品页假设，其他机型保留各自限位。",
    ],
    kp_scale: [
      "位置增益 Kp",
      "倍",
      "根据目标角度与实际角度之差产生驱动力矩。这里统一缩放六个关节的位置增益。",
    ],
    kd_scale: [
      "阻尼增益 Kd",
      "倍",
      "阻尼抑制关节运动过冲。这里统一缩放六个关节的速度反馈增益。",
    ],
  };

  const modes = ["task", "station", "manual", "control"];
  let mode = "task",
    angles = [...data.rigs[active].start],
    gap = p.open_mm;
  let current,
    trails = [],
    timer,
    abort,
    serial = 0,
    playing = false,
    lastTime = 0,
    t = 0;
  const tip = (txt) => ($("tip").textContent = txt);
  function picker() {
    [...$("presets").querySelectorAll("button")].forEach((b, i) => {
      const pp = { ...defaults(), ...presets()[i][1] };
      b.setAttribute(
        "aria-pressed",
        mode !== "manual" && Object.keys(pp).every((k) => p[k] === pp[k]),
      );
    });
    $("facts").textContent =
      "工位 X " +
      p.tray_x_mm +
      " mm · 跨距 " +
      p.span_mm +
      " mm · " +
      p.rate +
      " 倍动作速度";
    const load = p.mass_g / 1000 + 0.5;
    $("loadLine").textContent =
      "含夹具 " +
      Number(load.toFixed(3)) +
      " kg  /  当前机型额定 " +
      data.rigs[active].payload +
      " kg" +
      (load > data.rigs[active].payload ? " · 超额定负载" : "");
    $("loadLine").style.color =
      load > data.rigs[active].payload ? "#b34929" : "";
  }
  function gains() {
    $("gain").innerHTML =
      "<div><span>关节</span><span>Kp</span><span>Kd</span></div>" +
      data.kp
        .map(
          (v, i) =>
            "<div><span>J" +
            (i + 1) +
            "</span><span>" +
            Number((v * p.kp_scale).toFixed(2)) +
            "</span><span>" +
            Number((data.kd[i] * p.kd_scale).toFixed(2)) +
            "</span></div>",
        )
        .join("");
  }
  function field(id, [name, unit, msg], [min, max, step], value, update) {
    const box = document.createElement("div");
    box.className = "slider";
    box.innerHTML =
      '<label for="' +
      id +
      '">' +
      name +
      '</label><div class="units"><input type="number" aria-label="' +
      name +
      '数值" min="' +
      min +
      '" max="' +
      max +
      '" step="' +
      step +
      '"><span>' +
      unit +
      '</span></div><input id="' +
      id +
      '" type="range" min="' +
      min +
      '" max="' +
      max +
      '" step="' +
      step +
      '">';
    const [num, slider] = box.querySelectorAll("input");
    const fmt = (v) =>
      Number(v).toFixed((String(step).split(".")[1] || "").length);
    num.value = fmt(value);
    slider.value = value;
    function apply() {
      num.value = fmt(slider.value);
      update(+slider.value);
      tip(msg);
      picker();
      if (mode === "control") gains();
      schedule(mode === "manual" ? 16 : 280);
    }
    slider.oninput = apply;
    num.onchange = () => {
      if (num.value === "") {
        num.value = fmt(slider.value);
        return;
      }
      slider.value = num.value;
      apply();
    };
    num.onkeydown = (e) => {
      if (e.key === "Enter") num.blur();
    };
    box.onfocusin = () => tip(msg);
    $("fields").append(box);
  }
  function fields() {
    const hand = mode === "manual";
    modes.forEach((k) => $(k).setAttribute("aria-pressed", k === mode));
    $("kind").hidden = true;
    $("kind").replaceChildren();
    $("fields").replaceChildren();
    $("gain").hidden = mode !== "control";
    $("transport").hidden = hand;
    $("compare").hidden = hand;
    $("metrics").hidden = !hand;
    $("export").hidden = hand;
    $("run").textContent = hand ? "恢复初始姿态" : "重新运行五款";
    $("calc").textContent = hand
      ? "拖动关节立即预览 · 不计入取放结果"
      : "拖动滑块或输入数值后回车，自动重算";
    $("default").textContent = hand ? "返回取放" : "恢复默认";
    if (hand) {
      if (active === "piper")
        angles[4] = Math.min(p.j5_deg, Math.max(-p.j5_deg, angles[4]));
      angles.forEach((v, i) => {
        const r =
          i === 4 && active === "piper"
            ? [-p.j5_deg, p.j5_deg]
            : data.rigs[active].jointLimits[i];
        field(
          "j" + i,
          [
            "J" +
              (i + 1) +
              "  " +
              [
                "底座旋转",
                "肩关节",
                "肘关节",
                "前臂旋转",
                "手腕俯仰",
                "末端旋转",
              ][i],
            "°",
            "可调范围 " +
              r[0] +
              "° 至 " +
              r[1] +
              "°。这里只预览姿态，完整取放会重新规划。",
          ],
          [...r, 0.1],
          v,
          (val) => (angles[i] = val),
        );
      });
      field(
        "jaw",
        ["夹爪开口", "mm", "两指对称张合。本模式不施加夹力，工件保持在原位。"],
        [0, 70, 1],
        gap,
        (val) => (gap = val),
      );
      tip(
        "先拖动 J1 看底座旋转，再拖动 J5 看手腕俯仰。切回取放参数时，自动规划将接管关节。",
      );
    } else {
      showKind();
      for (const [key, spec] of Object.entries(
        mode === "control" ? ctl : parameters(),
      ))
        field(key, spec, data.limits[key], p[key], (val) => (p[key] = val));
      if (mode === "control") gains();
      tip(
        mode === "control"
          ? "Kp 控制关节追随目标的力度，Kd 抑制振荡。下表是仿真用的六轴增益，未经实机标定。"
          : "调参后自动重算五款。点结果行换臂，暂停后可对照同一时刻。预设会重置其他参数。",
      );
    }
    picker();
  }
  function setMode(which) {
    const was = mode;
    if (was === which) return;
    mode = which;
    if (which === "manual") {
      angles = current
        ? [...current[0][6]].map((x) => Number(x.toFixed(1)))
        : [...data.rigs[active].start];
      gap = p.open_mm;
    }
    fields();
    if (was === "manual" || mode === "manual") schedule(0);
  }
  modes.forEach((k) => ($(k).onclick = () => setMode(k)));
  function setPreset(i) {
    mode = "task";
    p = { ...defaults(), ...presets()[i][1] };
    angles = [...data.rigs[active].start];
    gap = p.open_mm;
    fields();
    schedule(0);
  }
  function changeStation(which, first = false) {
    if (!first) memory[job] = { ...p };
    job = which;
    mode = "task";
    p = { ...(memory[job] || defaults()) };
    document
      .querySelectorAll("[data-job]")
      .forEach((e) => e.setAttribute("aria-pressed", +e.dataset.job === job));
    $("scope").textContent = jobSpec().desc;
    $("presets").innerHTML = "<label>快速试验</label>";
    presets().forEach(([name], i) => {
      const b = document.createElement("button");
      b.textContent = name;
      b.onclick = () => setPreset(i);
      $("presets").append(b);
    });
    $("matrixTitle").textContent =
      jobSpec().name + " · " + presets().length + " 组工况对照";
    angles = [...data.rigs[active].start];
    gap = p.open_mm;
    fields();
    schedule(0);
  }
  document.querySelectorAll("[data-job]").forEach(
    (el) =>
      (el.onclick = () => {
        if (job !== +el.dataset.job) changeStation(+el.dataset.job);
      }),
  );
  $("default").onclick = () =>
    mode === "manual" ? setMode("task") : setPreset(0);
  $("run").onclick = () => {
    if (mode === "manual") {
      angles = [...data.rigs[active].start];
      gap = p.open_mm;
      fields();
    }
    schedule(0);
  };
  function show(poses) {
    for (const k of keys) chains3[k].forEach((m) => (m.visible = k === active));
    [...chains3[active], ...fingers, ...loads].forEach((body, i) => {
      const [x, y, z, w, a, b, c] = poses[i];
      body.visible = true;
      body.position.set(x, y, z);
      body.quaternion.set(a, b, c, w).normalize();
    });
    controls.update();
    renderer.render(scene, camera);
  }

  function stageText(kind, description, style = "") {
    $("verdict").className = "tag " + style;
    $("verdict").textContent = kind;
    $("desc").textContent = description;
  }
  const metric = (name, value, unit, sub, style = "") =>
    '<div class="metric"><span>' +
    name +
    '</span><strong class="' +
    style +
    '">' +
    value +
    "<em>" +
    unit +
    "</em></strong><small>" +
    sub +
    "</small></div>";
  function animateFrame() {
    if (!current) return;
    // The final sample may not be on a 20 ms boundary.
    const frame =
      t >= current.at(-1)[0]
        ? current.length - 1
        : Math.max(0, Math.min(current.length - 1, Math.round(t * 50)));
    const [s, l, f, n, poses, tcp, q, slip, idx] = current[frame];
    trails.forEach((trail) => trail.geometry.setDrawRange(0, frame + 1));
    const states = records[active].states;
    $("phase").textContent =
      (p.count > 1 ? idx + 1 + "/" + p.count + " · " : "") +
      (states.find((st) => s <= st[1]) || states.at(-1))[0];
    $("lift").textContent = Math.max(0, l).toFixed(1);
    $("force").textContent = f.toFixed(1);
    $("slip").textContent = slip === null ? "—" : slip.toFixed(2);
    $("touch").textContent = ["无接触", "单指", "双指"][n];
    $("clock").textContent =
      s.toFixed(2) + " / " + current.at(-1)[0].toFixed(2) + " s";
    $("seek").value = frame;
    show(poses);
  }

  function play(yes) {
    playing = yes;
    auto = yes;
    $("play").textContent = yes ? "暂停" : "播放";
    lastTime = performance.now();
  }
  function loop(now) {
    if (playing && current && !document.hidden) {
      t +=
        Math.min(0.09, Math.max(0, (now - lastTime) / 1000)) *
        Number($("speed").value);
      lastTime = now;
      if (t > current.at(-1)[0] + 0.65) t = 0;
      animateFrame();
    }
    requestAnimationFrame(loop);
  }
  function enable(active) {
    for (const el of $("transport").children)
      if ("disabled" in el) el.disabled = !active;
  }
  $("play").onclick = () => play(!playing);
  $("replay").onclick = () => {
    t = 0;
    play(true);
    animateFrame();
  };
  $("seek").oninput = () => {
    play(false);
    t = current[Number($("seek").value)][0];
    animateFrame();
  };
  $("cam").onclick = () => setCam(!close);
  $("reset").onclick = () => setCam(false);
  function poseResult(r) {
    mask("");
    assemble(r);
    show(r.poses);
    $("phase").textContent = "关节试动";
    $("live").textContent = "";
    stageText(
      "姿态预览",
      "工件保持原位。这里只计算关节姿态，未验证碰撞和抓取效果。",
    );
    $("metrics").innerHTML =
      r.tcp
        .map((v, i) =>
          metric(
            "夹爪中心 " + ["X", "Y", "Z"][i],
            v.toFixed(1),
            "mm",
            "工位坐标",
          ),
        )
        .join("") + metric("夹爪开口", gap, "mm", "两指间距");
  }
  const two = (v) => (v == null ? "—" : v.toFixed(2));
  function resultText(r) {
    if (r.code) return r.code;
    const m = r.metrics;
    if (m.passed) return "通过";
    if (m.collisions.length)
      return m.collisions.some((v) => v.includes("母篮")) ? "碰篮壁" : "干涉";
    if (m.slip_state === "未夹住") return "未夹住";
    if (m.slip_state === "中途脱落") return "中途脱落";
    if (m.slip_state === "滑脱") return "滑脱";
    if (m.slipped) return "滑移超标";
    if (!m.lifted) return "未达高度";
    if (!m.released_on_target) return "未落位";
    if (!m.placed) return "落位超差";
    if (m.reason.includes("速度超限")) return "速度超限";
    if (m.reason.includes("关节超限")) return "关节超限";
    return "未通过";
  }
  $("example").onclick = () => {
    showDistance = false;
    renderMatrix();
  };
  $("distance").onclick = () => {
    showDistance = true;
    renderMatrix();
  };
  function renderMatrix() {
    $("example").setAttribute("aria-pressed", !showDistance);
    $("distance").setAttribute("aria-pressed", showDistance);
    const cases = showDistance ? distance : matrix;
    const list = cases.filter((a) => a.job === job && a.arm === keys[0]);
    $("matrixLegend").textContent = showDistance
      ? "固定本岗单壳基准参数，只改变取、放两点的 X 坐标。每格一次实验，未测的距离不作推断。点击结果载入该组参数。"
      : "每格对应一次固定预设实验。点击任意结果可加载该工况并重算五款。自定义调参只更新上方实时表。";
    $("downloadCases").textContent = showDistance
      ? "下载三岗距离测试 CSV ↓"
      : "下载三岗预设 CSV ↓";
    $("downloadCases").href = showDistance ? "/distance.csv" : "/cases.csv";
    $("downloadCases").download = showDistance
      ? "三工位距离测试.csv"
      : "三工位工况对照.csv";
    $("matrixTitle").textContent =
      jobSpec().name +
      " · " +
      list.length +
      (showDistance ? " 个距离采样点" : " 组工况对照");
    const table = $("matrix");
    table.replaceChildren();
    if (!list.length) {
      $("downloadCases").hidden = true;
      $("matrixLegend").textContent =
        "尚未生成此表。可先在上方实时调参，或按 README 运行 " +
        (showDistance ? "position_matrix.py" : "job_matrix.py") +
        " 后刷新。";
      return;
    }
    $("downloadCases").hidden = false;
    const head = table.insertRow();
    for (const s of [
      showDistance ? "工位位置" : "固定预设",
      "PiPER",
      "CS66",
      "Zu 5",
      "iS7",
      "CS612（近似 CS612F）",
    ]) {
      const th = document.createElement("th");
      th.textContent = s;
      head.append(th);
    }
    list.forEach(({ label, params: inputs, case: j }) => {
      const line = table.insertRow(),
        title = document.createElement("th");
      title.textContent = label;
      line.append(title);
      const match = Object.keys(p).every((n) => p[n] === inputs[n]);
      if (match && mode !== "manual") line.className = "match";
      for (const k of keys) {
        const r = cases.find(
          (a) => a.job === job && a.case === j && a.arm === k,
        );
        const td = line.insertCell();
        if (!r) {
          td.textContent = "—";
          continue;
        }
        const b = document.createElement("button");
        b.className =
          (r.code ? "dim" : r.metrics.passed ? "ok" : "bad") +
          (match && k === active ? " focused" : "");
        b.textContent = resultText(r);
        b.title =
          name(k) + " · " + label + " · " + (r.blocked || r.metrics.reason);
        b.setAttribute("aria-label", b.title);
        b.onclick = () => {
          active = k;
          $("arm").value = k;
          mode = showDistance ? "station" : "task";
          p = { ...inputs };
          fields();
          schedule(0);
          window.scrollTo({ top: 0, behavior: "smooth" });
        };
        td.append(b);
      }
    });
  }
  function rows() {
    $("rows").replaceChildren();
    for (const k of keys) {
      const r = records[k],
        m = r?.metrics;
      const btn = document.createElement("button");
      btn.className = "results";
      btn.setAttribute("aria-pressed", active === k);
      btn.setAttribute("aria-label", name(k) + " 结果");
      const vals = m
        ? [
            [name(k)],
            [r.completed + "/" + p.count, m.passed ? "" : "no"],
            [two(m.held_peak_mm), m.lifted ? "" : "no"],
            [two(m.slip_mm), m.slipped ? "no" : ""],
            [
              m.released_on_target ? two(m.placement_error_mm) : "未落位",
              m.placed ? "" : "no",
            ],
            [resultText(r), m.passed ? "yes" : "no"],
          ]
        : [
            [name(k)],
            ["—"],
            ["—"],
            ["—"],
            ["—"],
            [
              r?.blocked
                ? r.code
                : r?.error
                  ? "计算异常"
                  : busy === k
                    ? "计算中"
                    : "等待",
              r?.blocked ? "pending" : r ? "no" : "pending",
            ],
          ];
      for (const [s, cls] of vals) {
        const text = document.createElement("span");
        text.textContent = s;
        text.className = cls || "";
        btn.append(text);
      }
      if (m)
        btn.title =
          "提起目标 " +
          p.lift_mm +
          " mm，横移双指接触 " +
          (100 * m.contact_ratio).toFixed(1) +
          "%，关节余量 " +
          two(m.joint_margin_deg) +
          "°。" +
          m.reason;
      if (r?.blocked) btn.title = r.blocked;
      btn.onclick = () => selectArm(k);
      $("rows").append(btn);
    }
    const count = Object.keys(records).length;
    $("export").disabled = count !== keys.length;
    if (mode !== "manual")
      $("calc").textContent =
        count === keys.length
          ? keys.length +
            " / " +
            keys.length +
            " 已计算 · 切换机型保留参数和回放时间"
          : "已计算 " +
            count +
            " / " +
            keys.length +
            (busy ? " · 正在计算 " + name(busy) : "");
  }
  function clearPath() {
    for (const trail of trails) {
      scene.remove(trail);
      trail.geometry.dispose();
      trail.material.dispose();
    }
    trails = [];
    current = null;
    playing = false;
    enable(false);
    $("live").replaceChildren();
    $("items").hidden = true;
    $("items").replaceChildren();
    $("jump").hidden = true;
    $("play").textContent = "播放";
    $("clock").textContent = "— / — s";
    $("seek").value = 0;
  }
  function jump(s) {
    if (!current) return;
    t = s;
    play(false);
    animateFrame();
  }
  function display() {
    clearPath();
    const r = records[active];
    if (!r) {
      $("phase").textContent = "计算中";
      mask(name(active) + " · 正在计算" + jobSpec().name + "…");
      stageText("计算中", "依次对五款机械臂求解轨迹并计算夹持接触。");
      return;
    }
    if (r.blocked || r.error) {
      const msg = r.blocked || r.error;
      stageText(r.blocked ? "未执行" : "计算异常", msg, "bad");
      $("phase").textContent = "未执行";
      for (const k of keys) chains3[k].forEach((m) => (m.visible = false));
      fingers.forEach((m) => (m.visible = false));
      if (!r.error) assemble(r);
      renderer.render(scene, camera);
      mask(
        name(active) +
          " · " +
          (r.code || "未执行") +
          "\n" +
          msg +
          "\n可点击下方其他机型查看结果。",
      );
      return;
    }
    const m = r.metrics;
    assemble(r);
    mask("");
    enable(true);
    current = r.frames;
    $("seek").max = current.length - 1;
    $("live").innerHTML =
      '<span>抬升 <b id="lift"></b> mm</span><span><b id="touch"></b> <b id="force"></b> N</span><span>滑移 <b id="slip"></b> mm</span>';
    for (let i = 0; i < p.count; i++) {
      const path = current.map(
        (f) => new T.Vector3(...f[4][10 + i].slice(0, 3)),
      );
      const trail = new T.Line(
        new T.BufferGeometry().setFromPoints(path),
        new T.LineDashedMaterial({
          color: 0xffce7a,
          dashSize: 0.008,
          gapSize: 0.005,
        }),
      );
      trail.computeLineDistances();
      scene.add(trail);
      trails.push(trail);
    }
    const first = r.events[0];
    if (first) {
      $("jump").hidden = false;
      $("jump").textContent = "查看异常 " + first[0].toFixed(2) + " s";
      $("jump").onclick = () => {
        setCam(true);
        jump(first[0]);
      };
    }
    if (p.count > 1) {
      $("items").hidden = false;
      r.items.forEach((item, i) => {
        const b = document.createElement("button");
        b.textContent =
          "第 " +
          (i + 1) +
          " 件 · " +
          (item.passed ? "通过" : resultText({ metrics: item })) +
          " · " +
          (item.released_on_target
            ? two(item.placement_error_mm) + " mm"
            : "未落位");
        b.title = item.reason;
        b.className = item.passed ? "ok" : "bad";
        b.onclick = () => jump((i * 7.5 + 5.97) / p.rate);
        $("items").append(b);
      });
    }
    let msg = m.passed
      ? "横移双指接触 " +
        (m.contact_ratio * 100).toFixed(1) +
        "% · 最小关节余量 " +
        two(m.joint_margin_deg) +
        "° · 动作耗时 " +
        r.duration.toFixed(2) +
        " s"
      : m.reason;
    if (!m.passed && first)
      msg =
        "首次异常 · " +
        first[2] +
        "。" +
        (m.collisions.length
          ? "检查工件偏移、篮壁与提起高度。"
          : m.slipped
            ? "请复核摩擦、夹力和重量。"
            : m.reason);
    if (!m.passed && !first && !m.placed) msg += " · 检查偏移、补偿和姿态";
    if (!m.passed && first && first[2].includes("篮") && job === 3)
      msg = "首次异常 · " + first[2] + "。检查停车偏差、补偿和篮口间隙。";
    if (m.placed === false && m.angle_deg > 3 && m.released_on_target)
      msg += " 姿态偏差 " + m.angle_deg.toFixed(1) + "°。";
    $("desc").title = m.reason + " · 终态角度偏差 " + two(m.angle_deg) + "°";
    stageText(m.passed ? "仿真通过" : "未通过", msg, m.passed ? "ok" : "bad");
    t = Math.min(t, current.at(-1)[0]);
    play(auto);
    animateFrame();
  }

  function selectArm(k) {
    if (k === active) return;
    active = k;
    $("arm").value = k;
    if (!close) setCam(false);
    picker();
    renderMatrix();
    if (mode === "manual") {
      angles = [...data.rigs[k].start];
      gap = p.open_mm;
      fields();
      $("phase").textContent = "换臂";
      schedule(0);
      return;
    }
    rows();
    display();
  }
  $("arm").onchange = (e) => selectArm(e.target.value);
  async function post(url, input, signal) {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify(input),
    });
    const r = await response.json();
    if (!response.ok) throw new Error(r.error || "仿真失败");
    return r;
  }
  const fail = (e) =>
    e instanceof TypeError
      ? "请重新启动「打开仿真.command」后刷新。"
      : e.message;
  function schedule(delay) {
    clearTimeout(timer);
    if (abort) abort.abort();
    const id = ++serial,
      hand = mode === "manual",
      inputs = { ...p };
    const controller = new AbortController();
    abort = controller;
    if (hand) {
      if ($("phase").textContent !== "关节试动") {
        clearPath();
        stageText("姿态预览", "正在计算关节姿态。");
        $("metrics").replaceChildren();
        mask("正在加载 " + name(active));
      }
    } else {
      auto = true;
      t = 0;
      busy = "";
      records = {};
      rows();
      display();
      setCam(close);
      renderMatrix();
    }
    timer = setTimeout(async () => {
      if (hand) {
        try {
          const r = await post(
            "/pose",
            { angles, gap, p: inputs, arm: active },
            controller.signal,
          );
          if (serial === id) poseResult(r);
        } catch (e) {
          if (serial === id) {
            mask(fail(e));
            $("metrics").replaceChildren();
            stageText("姿态异常", fail(e), "bad");
          }
        }
        return;
      }
      const queue = new Set(keys);
      while (queue.size && serial === id) {
        const k = queue.has(active) ? active : queue.values().next().value;
        queue.delete(k);
        busy = k;
        rows();
        try {
          const r = await post(
            "/run",
            { ...inputs, arm: k },
            controller.signal,
          );
          if (serial !== id) return;
          if (r.arm !== k) throw new Error("机型不一致，请重试");
          records[k] = r;
        } catch (e) {
          if (serial !== id) return;
          records[k] = { error: fail(e) };
        }
        busy = "";
        rows();
        if (k === active) display();
      }
    }, delay);
  }
  $("export").onclick = () => {
    const labels = [
      "岗位",
      "机型",
      "工件",
      "件数",
      "合格件数",
      "判定",
      "详情",
      "首次异常时间 s",
      "首次异常",
      "提起 mm",
      "滑移 mm",
      "落位偏差 mm",
      "横移双指接触 %",
      "最小关节余量 °",
      "总时长 s",
      "工位中心 X mm",
      "两点间距 mm",
      "提起目标 mm",
      "垫高 mm",
      "开口 mm",
      "单指力 N",
      "摩擦系数",
      "单件重量 g",
      "含夹具 kg",
      "额定负载 kg",
      "实际偏移 mm",
      "补偿 mm",
      "篮壁 mm",
      "端隙 mm",
      "动作倍率",
      "允许偏差 mm",
      "Kp",
      "Kd",
      "PiPER J5 限位 °",
      "模型",
      "说明",
    ];
    const lines = [labels];
    for (const k of keys) {
      const r = records[k],
        m = r.metrics,
        e = r.events?.[0];
      lines.push([
        jobSpec().name,
        name(k),
        p.carrier ? "带柄子篮" : "方壳",
        p.count,
        r.completed,
        m ? (m.passed ? "通过" : "未通过") : r.blocked ? "未执行" : "计算异常",
        m?.reason || r.blocked || r.error,
        e?.[0],
        e?.[2],
        m?.held_peak_mm,
        m?.slip_mm,
        m?.placement_error_mm,
        m ? (m.contact_ratio * 100).toFixed(2) : "",
        m?.joint_margin_deg,
        r.duration,
        p.tray_x_mm,
        p.span_mm,
        p.lift_mm,
        p.base_mm,
        p.open_mm,
        p.force_per_pad_N,
        p.pad_mu,
        p.mass_g,
        r.total_kg,
        r.rated_kg,
        p.part_dx_mm,
        p.measured_dx_mm,
        job === 1 ? "" : p.rim_mm,
        job === 1 ? "" : p.clearance_mm,
        p.rate,
        p.xy_tolerance_mm,
        p.kp_scale,
        p.kd_scale,
        k === "piper" ? p.j5_deg : "",
        data.rigs[k].url,
        "合成工位、刚体、模拟增益，未经实机标定。多件取最不利值。CS612 近似 CS612F，未验证 F 版腕部惯量、六维力传感器与实际力控性能。",
      ]);
    }
    const csv = lines
      .map((line) =>
        line
          .map((v) => '"' + String(v ?? "").replaceAll('"', '""') + '"')
          .join(","),
      )
      .join("\r\n");
    const a = document.createElement("a");
    const url = URL.createObjectURL(
      new Blob(["\ufeff" + csv], { type: "text/csv;charset=utf-8" }),
    );
    a.href = url;
    a.download =
      jobSpec().name +
      "-五机型对比-" +
      new Date().toISOString().replace(/[:.]/g, "-") +
      ".csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  };
  changeStation(job, true);
  if (nav.has("case") && presets()[+nav.get("case")])
    setPreset(+nav.get("case"));
  requestAnimationFrame(loop);
}
main().catch((e) =>
  mask("界面载入失败，请确认本机服务与 WebGL 已启用。\n" + e.message),
);
