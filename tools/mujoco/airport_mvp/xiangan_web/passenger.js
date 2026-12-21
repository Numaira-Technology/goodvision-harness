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
  const suitcase = d.handle && (name.endsWith('_hold') || name === 'm05') ? makeCase(group, d.handle) : null;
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
function paired(actors, t, enhance, distance = t * walkSpeed) {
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

// The source faces share a volume with the hair. Keep rotation modest to
// avoid dragging the collar when looking across the check-in area.
function lookAround(a, t, amplitude = 1) {
  const glance = pulse(t, 0.45, 1.48, 3.27, 4.5) - 0.8 * pulse(t, 5.2, 6.41, 8.18, 9.75);
  const angle = amplitude * glance;
  a.rotate('Spine1', turn(0.012 * Math.sin(2.2 * t), 0.025 * Math.sin(1.16 * t), 0.14 * angle));
  a.rotate('Neck', turn(0.023 * Math.cos(1.88 * t) - 0.08 * angle, 0, 0.3 * angle));
}
