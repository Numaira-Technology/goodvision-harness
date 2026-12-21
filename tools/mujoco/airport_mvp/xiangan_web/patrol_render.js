const height = (width * 9) / 16;
renderer.setSize(width, height, false);
renderer.getDrawingBufferSize(uniforms.viewport.value);
frameTarget.setSize(width, height);
reflection.setSize(Math.floor(width * 0.65), Math.floor(height * 0.65));
camera.aspect = width / height;
camera.up.set(0, 0, 1);
camera.fov = fovy;
camera.updateProjectionMatrix();
const hemi = new T.HemisphereLight(0xfafcff, 0xe2d4c8, 2.05);
hemi.position.set(0, 0, 1);
scene.add(hemi);
for (const [colour, strength, x, y, z] of [
  [0xfff7ef, 1.38, -5, -6, 9],
  [0xdcf0ff, 0.68, 0, -22, 5.4],
  [0xffecd9, 0.75, 0.2, 5, 8],
]) {
  const lamp = new T.DirectionalLight(colour, strength);
  lamp.position.set(x, y, z);
  scene.add(lamp);
}
captureConcourse(-90, 53);
const ground = new T.OrthographicCamera(-14, 14, 26, -26, 0.01, 3.21);
ground.position.set(-78, 53, -0.15);
ground.up.set(0, 1, 0);
ground.lookAt(-78, 53, 0);
ground.layers.set(1);
ground.updateMatrixWorld();
uniforms.passengerVP.value.multiplyMatrices(ground.projectionMatrix, ground.matrixWorldInverse);
const feet = new T.WebGLRenderTarget(1344, 2496, {
  minFilter: T.LinearMipmapLinearFilter,
  generateMipmaps: true,
});
const heights = new T.ShaderMaterial({
  side: T.DoubleSide,
  vertexShader: `
  #include <common>
  #include <skinning_pars_vertex>
  varying float clearance;
  void main(){
    #include <skinbase_vertex>
    #include <begin_vertex>
    #include <skinning_vertex>
    vec4 point=modelMatrix*vec4(transformed,1.);
    clearance=max(point.z-.008,0.);
    gl_Position=projectionMatrix*viewMatrix*point;
  }`,
  fragmentShader: `varying float clearance;
  void main(){gl_FragColor=vec4(exp(-clearance*vec3(28.,4.6,1.24)),1.);}`,
});
const unlit = new T.Color(0);
function projectFeet() {
  const background = scene.background;
  scene.background = unlit;
  scene.overrideMaterial = heights;
  renderer.setRenderTarget(feet);
  renderer.render(scene, ground);
  scene.overrideMaterial = null;
  scene.background = background;
  uniforms.passengerContact.value = feet.texture;
  uniforms.hasTravellers.value = true;
  renderer.setRenderTarget(null);
}
let samples;
window.loadSamples = (encoded) => {
  const s = atob(encoded);
  const bytes = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
  samples = new Float32Array(bytes.buffer);
};
window.replayFrame = ({ index, cam, inspect, events, frame }) => {
  let k = index * actors.length * (11 + 80 * 7);
  if (k < 0 || k >= samples.length) throw Error('Frame outside the loaded take');
  camera.matrix.fromArray(cam).transpose().decompose(camera.position, camera.quaternion, camera.scale);
  camera.updateMatrixWorld();
  const report = {};
  for (const [i, a] of actors.entries()) {
    a.group.position.fromArray(samples, k);
    a.group.rotation.z = samples[k + 3];
    k += 4;
    const prop = a.suitcase || a.phone;
    if (prop) {
      prop.position.fromArray(samples, k);
      prop.quaternion.fromArray(samples, k + 3);
    }
    k += 7;
    for (const b of a.mesh.skeleton.bones) {
      b.position.fromArray(samples, k);
      b.quaternion.fromArray(samples, k + 3);
      k += 7;
    }
    if (inspect) {
      a.group.updateMatrixWorld(true);
      const tri = a.d.tri.flat();
      report[plan[i].name] = {
        vertices: [0, 1, 2].map((j) =>
          a.mesh.localToWorld(a.mesh.getVertexPosition(tri.indexOf(j), V())).toArray(),
        ),
        prop: prop ? prop.getWorldPosition(V()).toArray() : null,
      };
    }
  }
  if (inspect)
    return { frame, events, actors: report, camera: camera.matrixWorld.clone().transpose().toArray() };
  if (renderer.getContext().isContextLost()) throw Error('Lost WebGL context');
  projectFeet();
  drawWorld();
  return view.toDataURL('image/jpeg', 0.965).split(',')[1];
};
