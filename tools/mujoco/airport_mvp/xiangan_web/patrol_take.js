// Clip-local additive gestures share a clock, while walking is driven by
// travelled metres. Retiming dialogue must never restart a stride.
function castFor(plan) {
  return plan.map(({ style }) => person(style));
}
function direct(actors, plan, seconds, enhanced) {
  const pair = [];
  for (const [i, a] of actors.entries()) {
    const p = plan[i],
      t = seconds - p.start;
    if (p.role === 'pair') {
      pair.push(a);
      continue;
    }
    if (p.role === 'incident') {
      const u = p.action === 'down' ? 4 : t;
      a.sample(p.action === 'squat' ? u : Math.min(3.5, u));
      lower(a, u, p.action !== 'squat');
      continue;
    }
    a.sample(seconds + p.phase);
    if (!enhanced) continue;
    switch (p.role) {
      case 'queue':
        queue(a, t);
        break;
      case 'phone':
        phoneAction(a, t);
        break;
      case 'guide':
        guide(a, t);
        break;
      case 'wait':
        lookAround(a, seconds + p.phase, p.gaze);
        break;
      default:
        throw Error('Unknown action ' + p.role);
    }
  }
  if (pair.length) {
    const p = plan.find((p) => p.role === 'pair');
    const metres = seconds * p.speed;
    paired(pair, seconds - p.start, enhanced, metres);
    for (const a of pair) a.group.position.y -= metres;
  }
  for (const [i, a] of actors.entries()) {
    const p = plan[i];
    a.group.position.add(V(p.x, p.y, 0));
    a.group.rotation.z = p.yaw;
  }
}
function serialize(actors, target, offset) {
  for (const a of actors) {
    a.group.position.toArray(target, offset);
    target[offset + 3] = a.group.rotation.z;
    offset += 4;
    const prop = a.suitcase || a.phone;
    if (prop) {
      prop.position.toArray(target, offset);
      prop.quaternion.toArray(target, offset + 3);
    } else target[offset + 6] = 1;
    offset += 7;
    for (const b of a.mesh.skeleton.bones) {
      b.position.toArray(target, offset);
      b.quaternion.toArray(target, offset + 3);
      offset += 7;
    }
  }
  return offset;
}
window.recordChunk = ({ first, count, fps, enhanced }) => {
  const out = new Float32Array(count * actors.length * (11 + 80 * 7));
  let offset = 0;
  for (let j = 0; j < count; j++) {
    direct(actors, plan, (first + j) / fps, enhanced);
    offset = serialize(actors, out, offset);
  }
  if (offset !== out.length) throw Error('Rebuild clips with the common 80-joint rig');
  let s = '';
  const bytes = new Uint8Array(out.buffer);
  for (let k = 0; k < bytes.length; k += 16384) s += String.fromCharCode(...bytes.subarray(k, k + 16384));
  return btoa(s);
};
let actors = [],
  plan = [];
window.chooseCast = async (listing) => {
  for (const a of actors) {
    scene.remove(a.group);
    a.group.traverse((o) => {
      o.geometry?.dispose();
      if (o.material) for (const mat of [o.material].flat()) mat.dispose();
    });
    a.mesh.skeleton.dispose();
  }
  plan = listing;
  actors = castFor(plan);
  for (const a of actors) {
    scene.add(a.group);
    a.group.traverse((o) => {
      if (!o.isMesh) return;
      o.layers.enable(1);
      // terminal.js stores display-encoded colour in both offscreen passes.
      for (const m of [o.material].flat())
        m.onBeforeCompile = (shader) => {
          shader.fragmentShader = shader.fragmentShader.replace(
            '#include <colorspace_fragment>',
            'gl_FragColor.rgb=sqrt(max(gl_FragColor.rgb,vec3(0.)));',
          );
        };
    });
  }
  await Promise.all(pending);
  return actors.map((a) => (a.suitcase ? 'case' : a.phone ? 'phone' : 'none'));
};
