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
