'use strict';
const T = THREE,
  $ = (id) => document.getElementById(id),
  V = (...a) => new T.Vector3(...a),
  Q = () => new T.Quaternion();
const { cos, sin, PI } = Math,
  clamp = T.MathUtils.clamp,
  lerp = T.MathUtils.lerp;
const ease = (t, a, b) => T.MathUtils.smootherstep(t, a, b);
const pulse = (t, a, b, c, d) => ease(t, a, b) - ease(t, c, d);
const turn = (x = 0, y = 0, z = 0) => Q().setFromEuler(new T.Euler(x, y, z, 'ZXY'));
const loader = new T.TextureLoader(),
  textures = new Map(),
  pending = [];
function skin(data) {
  const geo = new T.BufferGeometry();
  function attr(name, values, n) {
    geo.setAttribute(name, new T.Float32BufferAttribute(values.flat(), n));
  }
  attr('position', data.bind_xyz, 3);
  geo.setIndex(data.tri.flat());
  geo.computeVertexNormals();
  attr('skinIndex', data.joints, 4);
  attr('skinWeight', data.weights, 4);
  const expanded = geo.toNonIndexed();

  expanded.setAttribute('uv', new T.Float32BufferAttribute(data.uv.flat(), 2));
  expanded.setIndex(data.order.flatMap((i) => [3 * i, 3 * i + 1, 3 * i + 2]));
  let start = 0;
  const mat = data.textures.map((url, i) => {
    expanded.addGroup(start, data.sizes[i], i);
    start += data.sizes[i];
    if (!textures.has(url)) {
      let done, fail;
      pending.push(
        new Promise((resolve, reject) => {
          done = resolve;
          fail = reject;
        }),
      );
      const tex = loader.load(url, done, undefined, fail);
      tex.colorSpace = T.SRGBColorSpace;
      tex.anisotropy = 4;
      textures.set(url, tex);
    }
    return new T.MeshStandardMaterial({
      map: textures.get(url),
      roughness: 0.81,
      side: T.DoubleSide,
      alphaTest: 0.38,
    });
  });
  const mesh = new T.SkinnedMesh(expanded, mat);
  mesh.frustumCulled = false;
  // All joint deltas are in mesh axes. Preserve the FBX hierarchy separately
  // so a child's bind orientation cannot be applied twice.
  const bones = data.rest.map((r) => {
    const bone = new T.Bone();
    bone.position.fromArray(r);
    mesh.add(bone);
    return bone;
  });
  mesh.updateMatrixWorld(true);
  mesh.bind(new T.Skeleton(bones));
  mesh.castShadow = true;
  return mesh;
}
function person(name) {
  const d = clips[name],
    group = new T.Group(),
    mesh = skin(d);
  group.add(mesh);
  const bones = mesh.skeleton.bones;
  const tree = Object.fromEntries(d.bones.map((n, i) => [n, bones[i]]));
  const children = bones.map(() => []);
  // In this Biped rig thighs descend from Spine and clavicles from Neck.
  // For additive motion keep legs independent of bends and shoulders independent of gaze.
  const parents = d.parents.map((parent, i) => {
    const bone = d.bones[i];
    if (bone.endsWith(' Thigh')) return d.bones.indexOf('Pelvis');
    if (bone.endsWith(' Clavicle')) return d.bones.indexOf('Spine2');
    return parent;
  });
  parents.forEach((_, i) => {
    for (let j = i; j >= 0; j = parents[j]) children[j].push(bones[i]);
  });
  const pt = (k) => tree[k].position;
  function shift(k, offset) {
    for (const b of children[d.bones.indexOf(k)]) b.position.add(offset);
  }
  function rotate(k, q) {
    const pivot = pt(k).clone();
    for (const b of children[d.bones.indexOf(k)]) {
      b.position.sub(pivot).applyQuaternion(q).add(pivot);
      b.quaternion.premultiply(q);
    }
  }
  function aim(k, child, target) {
    const src = pt(child).clone().sub(pt(k)).normalize();
    const dest = target.clone().sub(pt(k)).normalize();
    rotate(k, Q().setFromUnitVectors(src, dest));
  }
  function solve(a, b, c, target, pole, orient) {
    const joint = pt(a),
      l = joint.distanceTo(pt(b)),
      m = pt(b).distanceTo(pt(c));
    const ray = target.clone().sub(joint);
    const dist = clamp(ray.length(), Math.abs(l - m) + 1e-5, l + m - 1e-5);
    ray.normalize();
    const axis = pole.clone().addScaledVector(ray, -ray.dot(pole)).normalize();
    const h = (l * l - m * m + dist * dist) / (2 * dist);
    const to = joint
      .clone()
      .addScaledVector(ray, h)
      .addScaledVector(axis, Math.sqrt(Math.max(0, l * l - h * h)));
    aim(a, b, to);
    aim(b, c, joint.clone().addScaledVector(ray, dist));
    if (orient) rotate(c, orient.clone().multiply(tree[c].quaternion.clone().invert()));
    return pt(c).distanceTo(target);
  }
  const arm = (s, target, pole, q) => solve(s + ' UpperArm', s + ' Forearm', s + ' Hand', target, pole, q);
  const leg = (s, target, q) =>
    solve(s + ' Thigh', s + ' Calf', s + ' Foot', target, V(s === 'R' ? -0.09 : 0.09, -1, 0.01), q);
  const n = d.poses.length - 1,
    step = d.distance[n],
    tmp = Q(),
    vec = V();
  const suitcase = d.handle && ['f05_hold', 'm05'].includes(name) ? makeCase(group, d.handle) : null;
  const phone = d.phones.length ? makePhone(group) : null;
  function sample(t) {
    const phase = step ? t / step : t / 10;
    const w = step ? phase - Math.floor(phase) : 1 - Math.abs((phase % 2) - 1);
    const frame = w * n,
      k = Math.min(n - 1, Math.floor(frame)),
      u = frame - k;
    for (let i = 0; i < bones.length; i++) {
      const a = d.poses[k][i],
        b = d.poses[k + 1][i];
      bones[i].position.fromArray(a).lerp(vec.fromArray(b), u);
      bones[i].quaternion.fromArray(a, 3).slerp(tmp.fromArray(b, 3), u);
    }
    if (phone) {
      phone.position.fromArray(d.phones[k]).lerp(vec.fromArray(d.phones[k + 1]), u);
      phone.quaternion.fromArray(d.phones[k], 3).slerp(tmp.fromArray(d.phones[k + 1], 3), u);
    }
    if (suitcase) suitcase.position.fromArray(d.handle);
    group.position.set(
      0,
      step ? -(Math.floor(phase) * step + lerp(d.distance[k], d.distance[k + 1], u)) : 0,
      0,
    );
    group.rotation.set(0, 0, 0);
  }
  const contactIndices = name === 'm03' ? [...new Map(d.tri.flat().map((v, i) => [v, i])).values()] : [];
  return { contactIndices, name, d, mesh, group, tree, pt, shift, rotate, arm, leg, sample, phone, suitcase };
}
function block(parent, color, x, y, z, w, d, h, metal = 0) {
  const m = new T.Mesh(
    new T.BoxGeometry(w, d, h),
    new T.MeshStandardMaterial({ color, metalness: metal, roughness: 0.55 }),
  );
  m.position.set(x, y, z);
  parent.add(m);
  return m;
}
function makeCase(group, [x, y, z]) {
  const g = new T.Group();
  group.add(g);
  g.position.set(x, y, z);
  const make = (...a) => {
    const m = block(g, ...a);
    m.castShadow = true;
    return m;
  };
  const dark = 0x272e32;
  make(0x8499a2, 0, 0.092, 0.333 - z, 0.356, 0.214, 0.538);
  make(0x384850, 0, 0.102, 0.333 - z, 0.362, 0.018, 0.54);
  for (let i = -3; i <= 3; i++) make(0x91a4ae, i * 0.043, -0.018, 0.333 - z, 0.016, 0.013, 0.461);
  for (let side of [-1, 1]) {
    make(0xb2b9bb, side * 0.064, 0, (0.59 - z) / 2, 0.011, 0.013, z - 0.59, 0.45);
    for (let dy of [0.014, 0.167]) {
      const wheel = new T.Mesh(
        new T.CylinderGeometry(0.035, 0.035, 0.032, 14),
        new T.MeshStandardMaterial({ color: dark }),
      );
      wheel.rotation.z = PI / 2;
      wheel.position.set(side * 0.142, dy, 0.035 - z);
      g.add(wheel);
      wheel.castShadow = true;
    }
  }
  make(dark, 0, 0, 0, 0.154, 0.035, 0.031);
  make(dark, 0.18, 0.14, 0.35 - z, 0.013, 0.03, 0.117);
  make(0xf3e6c9, 0.105, -0.034, 0.516 - z, 0.054, 0.008, 0.116).rotation.y = 0.12;
  return g;
}
function makePhone(group) {
  const g = new T.Group();
  group.add(g);
  block(g, 0x17212a, 0, 0, 0, 0.077, 0.153, 0.012);
  block(g, 0xa2c9d8, 0, 0, 0.006, 0.069, 0.143, 0.002);
  block(g, 0x34404a, 0.017, -0.055, -0.008, 0.031, 0.034, 0.005);
  return g;
}
// Preserve the worker's captured foot contacts while the torso follows the gaze.
function weight(a, dx, dz, forward = 0) {
  const ends = ['R', 'L'].map((s) => [s, a.pt(s + ' Foot').clone(), a.tree[s + ' Foot'].quaternion.clone()]);
  a.shift('Pelvis', V(dx, -forward, dz));
  return ends.map(([s, p, q]) => a.leg(s, p, q));
}
function queue(a, t) {
  const step = (s) => ease(t, s, s + 0.49);
  const r = step(2.02) + step(5.79),
    l = step(2.64) + step(6.43);
  const progress = 0.32 * (ease(t, 1.93, 3.25) + ease(t, 5.68, 7.08));
  const balance = 0.026 * sin(1.62 * t) + 0.044 * (r - l);
  const orig = a.pt('R Hand').clone(),
    q = a.tree['R Hand'].quaternion.clone();
  const feet = ['R', 'L'].map((s) => [s, a.pt(s + ' Foot').clone(), a.tree[s + ' Foot'].quaternion.clone()]);
  const drop = 0.008 + 0.02 * (r - l) + 0.007 * sin(PI * (r + l)) ** 2;
  a.shift('Pelvis', V(balance, -progress, -drop));
  for (const [s, f, quat] of feet) {
    const amt = s === 'R' ? r : l;
    f.y -= 0.32 * amt;
    f.z += 0.052 * sin(PI * amt) ** 2;
    a.leg(s, f, quat);
  }
  a.rotate('Spine1', turn(0.03 + 0.02 * (r - l), -0.022 * sin(1.62 * t), -0.09 * (r - l)));
  a.rotate('L UpperArm', turn(-0.21 * (r - l) + 0.036 * sin(3.2 * t), 0, 0));
  const focus = pulse(t, 0.36, 1.14, 2.1, 2.92) - 0.69 * pulse(t, 3.7, 4.42, 5.1, 5.84);
  a.rotate('Neck', turn(-0.09 * focus, 0.018 * sin(t * 2), 0.39 * focus));
  const shift = V(0.07, -0.065 - 0.32 * (ease(t, 2.1, 3.38) + ease(t, 5.83, 7.16)), 0);
  a.suitcase.position.add(shift);
  a.arm('R', orig.add(shift), V(-0.06, 1, -0.24), q);
}
function phoneAction(a, t) {
  const originalRot = a.tree['R Hand'].quaternion.clone();
  const grip = a.phone.position.clone().sub(a.pt('R Hand')).applyQuaternion(originalRot.clone().invert());
  const glance = pulse(t, 2.27, 2.98, 4.1, 4.86),
    scroll = pulse(t, 5.44, 5.87, 6.13, 6.39);
  weight(a, 0.032 * sin(t * 1.85), -0.01);
  a.rotate(
    'Spine1',
    turn(0.052 - 0.1 * glance, 0.016 * sin(t * 1.85), 0.21 * pulse(t, 2.56, 3.35, 4.05, 4.7)),
  );
  a.rotate('Neck', turn(0.058 - 0.28 * glance, 0, 0.43 * glance));
  const rot = a.tree['R Hand'].quaternion.clone();
  const to = a
    .pt('R UpperArm')
    .clone()
    .add(V(0.089, -0.327 + 0.065 * glance, -0.123 - 0.184 * glance + 0.033 * scroll));
  const q = turn(0.11 * glance + 0.085 * scroll, 0, 0.08 * sin(2.3 * t));
  a.arm('R', to, V(-0.3, 0.48, -1), q.clone().multiply(rot));
  // The phone follows the solved wrist, including any reach limit.
  // Restore the captured grip before applying the wrist's extra rotation.
  a.phone.position.copy(a.pt('R Hand')).add(grip.applyQuaternion(rot).applyQuaternion(q));
  a.phone.quaternion.premultiply(q.multiply(rot).multiply(originalRot.invert()));
}
function paired(actors, t, enhance) {
  const distance = t * walkSpeed;
  actors.forEach((a, i) => {
    const s = i ? -1 : 1,
      look = i
        ? pulse(t, 1.58, 2.27, 3.53, 4.11) + 0.6 * pulse(t, 5.18, 5.63, 6.35, 6.91)
        : pulse(t, 0.72, 1.32, 2.69, 3.45) + 0.83 * pulse(t, 4.73, 5.36, 6.01, 6.74);
    a.sample(distance + i * 0.32);
    a.group.position.x = -s * 0.44;
    a.group.position.y += distance + i * 0.14;
    if (!enhance) return;
    const wrist = a.pt('R Hand').clone(),
      rot = a.tree['R Hand'].quaternion.clone();
    a.rotate('Spine1', turn(0.008, 0, s * 0.13 * look));
    a.rotate('Neck', turn(0.038 * sin(7 * t) * look, 0, s * 0.78 * look));
    if (!i) {
      const slide = V(0.041 + 0.007 * sin(t * 3), -0.077 + 0.017 * sin(4.62 * t - 0.74), 0);
      a.suitcase.position.add(slide);
      a.arm('R', wrist.add(slide), V(-0.31, 1, -0.04), rot);
    } else {
      const gesture = pulse(t, 1.86, 2.55, 3.18, 3.86);
      a.rotate('R UpperArm', turn(-0.34 * gesture, 0.11 * gesture, 0));
      a.rotate('R Forearm', turn(-0.93 * gesture, 0, 0));
    }
  });
}
function guide(a, t) {
  const left = pulse(t, 0.52, 1.26, 1.96, 2.97),
    right = pulse(t, 2.64, 3.59, 5.73, 6.53);
  const cue = pulse(t, 3.3, 4.18, 5.46, 6.39);
  weight(a, 0.031 * left - 0.049 * right, -0.012 - 0.006 * cue);
  a.rotate('Spine1', turn(0.01, 0.027 * right, 0.29 * (left - right)));
  a.rotate(
    'Neck',
    turn(-0.09 * left + 0.044 * right, 0, 0.65 * (left - right) + 0.55 * pulse(t, 4.54, 5.04, 5.56, 6.19)),
  );
  a.rotate('R UpperArm', turn(-0.61 * cue, 0.99 * cue, 0.11 * cue));
  a.rotate('R Forearm', turn(-0.21 * cue, 0, -0.14 * cue));
}
function lower(a, t, fall) {
  const dip = fall ? ease(t, 2.42, 3.26) : pulse(t, 1.61, 3.05, 5.17, 6.6);
  const lean = fall ? ease(t, 2.07, 2.8) : dip;
  const roll = fall ? ease(t, 2.72, 3.36) : 0;
  const brace = fall ? pulse(t, 2.28, 2.84, 3.28, 3.88) : 0;
  const foot = a.pt('R Foot').clone();
  weight(a, 0.02 * sin(t * 3) * (1 - dip), -(fall ? 0.6 : 0.52) * dip, -0.21 * dip);
  a.rotate('Spine', turn(0.84 * lean - 0.42 * roll, -0.14 * lean + 0.185 * roll, 0.11 * lean));
  a.rotate('Neck', turn(0.14 * lean, -0.24 * roll));
  for (const s of ['L', 'R']) {
    const side = s === 'L' ? 1 : -1;
    const to = a.pt(s + ' Hand').clone();
    const end = fall
      ? V(0.29 * side, -0.28 - 0.3 * brace, 0.08 + 0.18 * brace)
      : foot.clone().add(V(0.085 * side, -0.098, 0.022));
    const target = to.lerp(end, fall ? lean : dip);
    a.arm(s, target, V(side * 0.62, 1, 0.12));
  }
  if (fall) {
    a.rotate('Pelvis', turn(0.12 * roll, -1.49 * roll, -0.06 * roll));
    a.shift('Pelvis', V(-0.53 * roll, -0.1 * roll, 0));
    if (roll > 0) {
      const settle = ease(t, 2.94, 3.65);
      a.rotate('R Thigh', turn(0, -0.06 * settle, 1.17 * settle));
      a.rotate('R Calf', turn(0, -0.175 * settle, -1.33 * settle));
      a.rotate('R Foot', turn(-0.33 * settle, -0.34 * settle, 0));
      a.rotate('L Thigh', turn(0.23 * settle, 0, 0.51 * settle));
      a.rotate('L Calf', turn(0.18 * settle, 0.24 * settle, -0.97 * settle));
      a.arm(
        'L',
        a
          .pt('L Hand')
          .clone()
          .lerp(V(-0.75, -0.372, 0.205), settle),
        V(0.86, -0.2, 0.5),
      );
      a.rotate('Neck', turn(0, -0.58 * settle, 0));
      const reach = V(-0.89, -0.62, 0.12);
      const wrist = a
        .pt('R Hand')
        .clone()
        .lerp(reach, ease(t, 2.73, 3.23));
      a.arm('R', wrist, V(-1, 0.04, 0.16));
      // Contact changes from shoe to knee to shoulder during the roll.
      // Measure skinned vertices once per original index, ignoring UV duplicates.
      a.mesh.updateMatrixWorld(true);
      const v = V();
      let low = Infinity;
      for (const j of a.contactIndices) low = Math.min(low, a.mesh.getVertexPosition(j, v).z);
      a.shift('Pelvis', V(0, 0, -low));
    }
  }
}
const programs = [
  [
    '排队扶箱',
    '队伍前移，手与箱子怎么跟上？',
    ['f05_hold'],
    '看右侧的两次挪步。脚先迈出，箱子稍后跟上。比较手肘离身体的距离和双脚的落点。',
  ],
  [
    '低头看手机',
    '看手机的人也会抬头找方向',
    ['m04_phone'],
    '约第 3 秒，手放低，头先转向侧前方，胸口跟转。第 5 秒回到手机。',
  ],
  [
    '同行交谈',
    '同行时，谁先转头？',
    ['m05', 'f07'],
    '观察两人的视线如何先后交会。拖箱的一侧需要保持握持，另一位用手势回应。相机随行。',
  ],
  [
    '工作人员',
    '巡视、指引，再看向旅客',
    ['f07_idle'],
    '注意目光、肩膀和手臂的先后顺序。此处只演示动作，尚未制作机场制服。',
  ],
  [
    '跌倒辨别',
    '同样是突然变低，随后发生了什么？',
    ['m03'],
    '左侧主动下蹲再站起，右侧失去支撑后侧倒。两条都是运动学示意，未用于训练。',
  ],
];
const renderer = new T.WebGLRenderer({ canvas: document.querySelector('canvas'), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.6));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFSoftShadowMap;
renderer.setScissorTest(true);
const camera = new T.PerspectiveCamera(32, 1, 0.04, 100);
camera.up.set(0, 0, 1);
const scene = new T.Scene();
scene.background = new T.Color(0xe7f0ef);
scene.fog = new T.FogExp2(0xe8f0f0, 0.039);
const key = new T.DirectionalLight(0xfff1e0, 2.12);
key.position.set(-3, -4, 6);
key.castShadow = true;
key.shadow.mapSize.set(1536, 1536);
Object.assign(key.shadow.camera, { left: -2.5, right: 2.5, top: 2.5, bottom: -2.5, near: 0.5, far: 14 });
key.shadow.normalBias = 0.006;
key.shadow.bias = -0.0002;
const rim = new T.DirectionalLight(0xe2f1ff, 1.66);
rim.position.set(1, 4, 2.3);
scene.add(key, rim, new T.HemisphereLight(0xf6faff, 0xd4c8bc, 1.94));
const ground = block(scene, 0xbebdb6, 0, 0, -0.05, 80, 80, 0.1);
ground.receiveShadow = true;
const tiles = new T.GridHelper(50, 40, 0xa09d97, 0xa09d97);
tiles.rotation.x = PI / 2;
tiles.position.z = 0.001;
tiles.material.transparent = true;
tiles.material.opacity = 0.35;
scene.add(tiles);
function signage() {
  const panel = document.createElement('canvas');
  panel.width = 1024;
  panel.height = 160;
  const c = panel.getContext('2d');
  c.fillStyle = '#1a3033';
  c.fillRect(0, 0, 1024, 160);
  c.fillStyle = '#ffd285';
  c.font = 'bold 96px sans-serif';
  c.fillText('F', 52, 115);
  c.fillStyle = 'white';
  c.font = 'bold 54px sans-serif';
  c.fillText('国内出发', 190, 74);
  c.font = '32px sans-serif';
  c.fillText('Domestic Departures', 190, 120);
  c.font = 'bold 59px sans-serif';
  c.fillText('01 – 16   →', 651, 100);
  const map = new T.CanvasTexture(panel);
  map.colorSpace = T.SRGBColorSpace;
  const sign = new T.Mesh(new T.PlaneGeometry(5, 0.78), new T.MeshBasicMaterial({ map }));
  sign.rotation.x = PI / 2;
  sign.position.set(1.1, 6, 3.05);
  scene.add(sign);
}
signage();
for (let i = -12; i <= 12; i++) {
  block(scene, 0x99aeb2, 2 * i, 10, 4, 0.092, 0.17, 8);
  if (i % 3 === 0) block(scene, 0xd9dcda, 2 * i, 7, 4, 0.54, 0.62, 8);
  block(scene, 0xb6c7c7, 1 + 2 * i, 10.2, 1.5, 1.99, 0.05, 3);
  block(scene, 0xe6e8e4, 2 * i, 5.5, 0.52, 1.97, 0.9, 1.04);
  block(scene, 0x637980, 2 * i, 5.5, 1.04, 1.97, 0.94, 0.06);
  block(scene, 0x164d64, 2 * i, 5.6, 1.28, 0.57, 0.1, 0.34);
  if (i % 2 === 0) block(scene, 0xbfa985, 2 * i, 5, 5, 0.12, 25, 0.25);
}
for (let z = 2; z < 9; z += 2) block(scene, 0x92a5a5, 0, 10, z, 48, 0.12, 0.062);
for (let i = -5; i <= 5; i++) {
  const x = i * 2.2 + 0.3;
  block(scene, 0x485959, x, 2.8, 0.46, 0.042, 0.042, 0.91, 0.4);
  block(scene, 0x374951, x, 2.8, 0.018, 0.31, 0.3, 0.036);
  block(scene, 0x205f76, x + 1.1, 2.8, 0.846, 2.2, 0.02, 0.058);
}
const walkSpeed = 1.06;
const backdrop = new T.Group();
backdrop.add(...scene.children.filter((o) => !o.isLight));
scene.add(backdrop);
const pool = programs.map((entry) => [0, 1].map(() => entry[2].map(person)));
let mode = 0,
  time = 0,
  paused = false,
  slow = false,
  yaw = -0.48,
  zoom = 1,
  eye = 1.36,
  single = false,
  actors = [],
  w,
  h;
function button(parent, text, fn) {
  const b = document.createElement('button');
  b.textContent = text;
  b.onclick = fn;
  $(parent).append(b);
  return b;
}
function choose(i) {
  mode = i;
  time = 0;
  paused = false;
  $('play').textContent = '暂停';
  yaw = i === 2 ? -0.22 : i === 4 ? 0.41 : i === 0 ? 0.46 : -0.55;
  zoom = 1;
  eye = 1.36;
  $('title').textContent = programs[i][1];
  $('cue').textContent = programs[i][3];
  $('left').textContent = i === 4 ? '下蹲后起身' : '原始片段';
  $('right').textContent = i === 4 ? '侧向跌倒' : '动作叠加';
  [...$('modes').children].forEach((b, j) => b.classList.toggle('on', i === j));
  actors = pool[i];
  if (i === 4) setSingle(false);
}
function size() {
  w = $('stage').clientWidth;
  h = $('stage').clientHeight;
  renderer.setSize(w, h, false);
}
function draw(t) {
  backdrop.position.y = mode === 2 ? t * walkSpeed : 0;
  const mid = Math.floor(w / 2);
  for (const side of single ? [1] : [0, 1]) {
    const set = actors[side],
      a = set[0];

    if (mode === 2) paired(set, t, side);
    else {
      a.sample(mode === 4 && side ? Math.min(t, 3.5) : t);
      if (mode === 4) lower(a, t, side);
      else if (side && mode === 0) queue(a, t);
      else if (side && mode === 1) phoneAction(a, t);
      else if (side && mode === 3) guide(a, t);
    }
    for (const p of set) scene.add(p.group);
    const left = single ? 0 : side * mid,
      sw = single ? w : side ? w - mid : mid;
    renderer.setScissor(left, 0, sw, h);
    renderer.setViewport(left, 0, sw, h);
    camera.aspect = sw / h;
    const width = mode === 2 || mode === 4 ? 2.58 : 1.62;
    const dist = Math.max(3.99, width / (2 * camera.aspect * Math.tan((16 * PI) / 180))) * zoom;
    const target = V(mode === 4 ? -0.18 : 0, mode === 0 ? -0.3 : 0, 0.94);
    camera.position.set(target.x + dist * sin(yaw), target.y - dist * cos(yaw), eye);
    camera.lookAt(target);
    camera.updateProjectionMatrix();
    renderer.render(scene, camera);
    for (const p of set) scene.remove(p.group);
  }
  slider.value = t;
  document.querySelector('output').textContent = t.toFixed(2) + ' s';
}
const slider = document.querySelector('input');
programs.forEach(([n], i) => {
  const b = button('modes', n, () => choose(i));
  b.innerHTML = '<span>0' + (i + 1) + '</span>' + n;
});
function view(angle, height, z = 1) {
  yaw = angle;
  eye = height;
  zoom = z;
}
button('views', '正面', () => view(0, 1.38));
button('views', '侧面', () => view(-1.36, 1.25));
button('views', '巡检 0.65 m', () => view(-0.55, 0.65));
button('views', '近看', () => view(-0.8, 1.26, 0.72));
function setSingle(on) {
  single = on;
  $('stage').classList.toggle('split', !on);
  $('left').hidden = on;
  $('right').classList.toggle('next', !on);
  toggle.textContent = single ? '左右对照' : '单看右侧';
}
const toggle = button('views', '单看右侧', () => setSingle(!single));
function pause(v) {
  if (!v && time >= 8) time = 0;
  paused = v;
  $('play').textContent = v ? '播放' : '暂停';
}
$('play').onclick = () => pause(!paused);
$('replay').onclick = () => {
  time = 0;
  pause(false);
};
$('slow').onclick = () => {
  slow = !slow;
  $('slow').classList.toggle('on', slow);
};
slider.oninput = () => {
  time = +slider.value;
  pause(true);
};
window.onkeydown = (e) => {
  if (e.code === 'Space') {
    e.preventDefault();
    pause(!paused);
  }
  if (['ArrowLeft', 'ArrowRight'].includes(e.code)) {
    e.preventDefault();
    pause(true);
    time = clamp(time + (e.code === 'ArrowRight' ? 1 : -1) / 24, 0, 8);
  }
};
const canvas = renderer.domElement;
let start;
canvas.onpointerdown = (e) => {
  start = [e.clientX, yaw];
  canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove = (e) => {
  if (canvas.hasPointerCapture(e.pointerId)) yaw = start[1] - (e.clientX - start[0]) * 0.008;
};
canvas.onwheel = (e) => {
  e.preventDefault();
  zoom = clamp(zoom * Math.exp(0.001 * e.deltaY), 0.53, 1.7);
};
window.onresize = size;
size();
choose(2);
let prev = 0,
  lastView;
function tick(ms) {
  if (!paused && prev) {
    time += Math.min(0.1, (ms - prev) / 1000) * (slow ? 0.5 : 1);
    if (time >= 8) {
      time = mode === 4 ? 8 : 0;
      if (mode === 4) pause(true);
    }
  }
  prev = ms;
  const frame = [time, mode, yaw, zoom, eye, single, w, h].join();
  if (lastView !== frame) draw(time);
  lastView = frame;
  requestAnimationFrame(tick);
}
Promise.all(pending).then(
  () => {
    $('load').hidden = true;
    window.study = {
      seek(i, t) {
        if (mode !== i) choose(i);
        pause(true);
        time = t;
        draw(t);
        return actors;
      },
      view,
    };
    requestAnimationFrame(tick);
  },
  () => {
    $('load').textContent = '纹理载入失败，请重新生成预览。';
  },
);
