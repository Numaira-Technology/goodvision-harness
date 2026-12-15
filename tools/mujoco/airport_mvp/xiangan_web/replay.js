(function replay(){
// The scene stays static. The USD adapter supplies world matrices in metres on every frame.
const {width,height,fovy,frames,fps}=clip;
renderer.setPixelRatio(1);
renderer.setSize(width,height,false);
renderer.getDrawingBufferSize(uniforms.viewport.value);
frameTarget.setSize(width,height);
reflection.setSize(width,height);
camera.aspect=width/height;
camera.fov=fovy;
camera.updateProjectionMatrix();

// Joint-local wardrobe for visual checks until the skinned character is supplied.
// No local animation. Even the root tilt and the feet are driven by UsdSkel.
const joints=new Map();
const trousers=0x293042, shirt=0x256873, leather=0x292422, skin=0xc98e69;
function ell(x,y,z,a,b,c,tint){
  add(orb,mat,tint,V(x,y,z),V(a,b,c));
}
function attach(name,build){
  const start=scene.children.length;
  build();submit();
  const parent=new T.Group();
  parent.matrixAutoUpdate=false;
  for(const mesh of scene.children.slice(start))parent.add(mesh);
  scene.add(parent);joints.set(name,parent);
}
attach('pelvis',()=>{
  ell(0,0,.012,.115,.17,.102,trousers);
  disc(0,0,.063,.113,.042,leather);
});
attach('chest',()=>{
  // Horizontal sections form the shirt. X points towards the face.
  const sections=[[.04,.119,.169],[.065,.128,.17],[.125,.118,.164],
    [.23,.113,.159],[.34,.12,.19],[.455,.117,.222],[.5,.095,.185],[.54,.074,.084]];
  surface(28,sections.length-1,(u,v)=>{
    const [z,rx,ry]=sections[Math.round(v*(sections.length-1))];
    return [rx*cos(TAU*u),ry*sin(TAU*u),z];
  },mat,shirt);
  disc(0,0,.556,.064,.114,skin);
  disc(0,0,.536,.083,.042,0x194453);
  ell(.012,0,.687,.096,.082,.119,skin);
  ell(-.012,0,.728,.101,.089,.089,0x231c1a);
  ell(-.054,0,.687,.063,.081,.088,0x231c1a);
  ell(.104,0,.675,.015,.014,.022,skin);
  for(const s of [-1,1]){
    ell(.003,s*.082,.669,.018,.011,.026,skin);
    ell(.098,s*.033,.695,.005,.009,.005,leather);
  }
});
for(const [suffix,s] of [['_l',1],['_r',-1]]){
  attach('thigh'+suffix,()=>{
    ell(0,0,-.19,.087,.079,.275,trousers);
    disc(0,0,-.254,.071,.35,trousers);
  });
  attach('shin'+suffix,()=>{
    ell(0,0,-.015,.071,.07,.081,trousers);
    ell(-.005,0,-.185,.066,.064,.221,trousers);
    disc(0,0,-.307,.057,.213,trousers);
    ell(.041,0,-.427,.119,.056,.047,0x413d37);
    ell(.043,0,-.461,.126,.057,.013,0xcccac3);
  });
  attach('upperarm'+suffix,()=>{
    ell(0,0,-.04,.079,.068,.108,shirt);
    disc(0,0,-.113,.063,.18,shirt);
    disc(0,0,-.2,.064,.018,0x224952);
    disc(0,0,-.251,.046,.094,skin);
  });
  attach('forearm'+suffix,()=>{
    ell(0,0,-.093,.046,.044,.14,skin);
    disc(0,0,-.185,.031,.121,skin);
    ell(.006,0,-.273,.042,.03,.067,skin);
    if(s===1)disc(0,0,-.211,.037,.033,ink);
  });
}
const indices=clip.joints.map(name=>joints.get(name));
if([...joints.keys()].some(name=>!clip.joints.includes(name)))throw Error('Unexpected skeleton');
const flipZ=new T.Matrix4().makeScale(1,1,-1), flipY=new T.Matrix4().makeScale(1,-1,1);
function pose(i){
  const frame=frames[i];
  camera.matrix.fromArray(frame.camera).decompose(camera.position,camera.quaternion,camera.scale);
  indices.forEach((node,k)=>{
    if(!node)return;
    node.matrix.fromArray(frame.bones[k]);node.matrixWorldNeedsUpdate=true;
  });
  const contact=uniforms.bodyContact.value;
  for(const [k,name] of ['shin_l','shin_r','pelvis','chest','chest'].entries()){
    contact[k].set(0,0,[-.44,-.44,0,.32,.7][k]).applyMatrix4(joints.get(name).matrix);
  }
}
function drawFrame(i){
  if(i!==undefined)pose(i);
  camera.updateMatrixWorld();
  // Reflect both the eye and the basis, preserving Go1 roll. Floor shader flips screen Y.
  mirror.copy(camera);
  mirror.matrix.multiplyMatrices(flipZ,camera.matrixWorld).multiply(flipY);
  mirror.matrix.decompose(mirror.position,mirror.quaternion,mirror.scale);
  slab.visible=false;uniforms.reflected.value=null;
  renderer.setRenderTarget(reflection);renderer.render(scene,mirror);
  slab.visible=true;uniforms.reflected.value=reflection.texture;
  renderer.setRenderTarget(frameTarget);renderer.render(scene,camera);
  renderer.setRenderTarget(null);renderer.render(postScene,screenCam);
}
// Object-ID pass from the same eye. Ignore reflections and transmissive panes.
const idTarget=new T.WebGLRenderTarget(width,height);
const bytes=new Uint8Array(width*height*4);
const foreground=new T.MeshBasicMaterial({color:0xffffff});
const background=new T.MeshBasicMaterial({color:0});
const objects=[];
scene.traverse(o=>{if(o.isMesh)objects.push([o,o.material,o.parent===scene?background:foreground])});
function bounds(){
  const bg=scene.background;scene.background=new T.Color(0);
  for(const [o,m,id] of objects){o.material=id;o.visible=m!==glass}
  renderer.setRenderTarget(idTarget);renderer.render(scene,camera);
  renderer.readRenderTargetPixels(idTarget,0,0,width,height,bytes);
  renderer.setRenderTarget(null);scene.background=bg;
  for(const [o,m] of objects){o.material=m;o.visible=true}
  let left=width,right=0,top=height,bottom=0,pixels=0;
  for(let k=0;k<bytes.length;k+=4)if(bytes[k]){
    const u=(k/4)%width,v=height-1-Math.floor(k/4/width);
    left=min(left,u);right=max(right,u);top=min(top,v);bottom=max(bottom,v);pixels++;
  }
  return {pixels,box_px:pixels?[left,top,right+1,bottom+1]:null};
}
const batch=location.hash.slice(1).split(',').map(Number);
if(batch.length===2){
  const result=[];
  for(let i=batch[0];i<batch[1];i++){
    drawFrame(i);
    const jpg=view.toDataURL('image/jpeg',.97).split(',')[1];
    result.push({i,jpg,...bounds()});
  }
  if(renderer.getContext().getError())throw Error('WebGL render failed');
  document.body.replaceChildren(document.createElement('pre'));
  const output=document.querySelector('pre');
  output.id='frames';
  output.textContent=JSON.stringify(result);
}else{
  const slider=$('#slider'),button=$('#play'),time=$('output');
  const roam=$('#roam'),pick=$('#pick'),hint=pick.textContent;
  const keys=new Set(),ray=new T.Raycaster();
  const architecture=scene.children.filter(o=>o.isInstancedMesh);
  let free=false,previous=0,drag=null,dirty=false;
  slider.max=frames.length-1;
  let play=false,origin=0,current=-1;
  function seek(i){
    if(i===current)return;
    drawFrame(i);current=i;slider.value=i;
    time.textContent=(i/fps).toFixed(2)+' s';
  }
  function toggle(){
    play=!play;
    button.textContent=play?'暂停':'播放';
    origin=performance.now()-current*1000/fps;
  }
  function setFree(on){
    if(free===on)return;
    if(play)toggle();
    keys.clear();free=on;
    roam.textContent=free?'返回巡逻':'自由漫游';
    pick.textContent=free?'拖动转向 · WASD 移动 · Q 降 E 升 · Esc 返回 · 点击查看构件':hint;
    if(free){
      const dir=camera.getWorldDirection(V());
      camera.rotation.set(PI/2+Math.asin(dir.z),0,Math.atan2(-dir.x,dir.y),'ZXY');
      dirty=true;
    }else drawFrame(current);
  }
  slider.oninput=()=>{setFree(false);if(play)toggle();seek(+slider.value)};
  button.onclick=()=>{setFree(false);toggle()};
  roam.onclick=()=>setFree(!free);
  window.addEventListener('keydown',e=>{
    if(e.code==='Escape')setFree(false);
    if(free&&/^Key[WASDQE]$/.test(e.code))keys.add(e.code);
  });
  window.addEventListener('keyup',e=>keys.delete(e.code));
  window.addEventListener('blur',()=>keys.clear());
  view.onpointerdown=e=>{
    view.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,moved:false};
  };
  view.onpointermove=e=>{
    if(!free||!drag)return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(!drag.moved&&Math.hypot(dx,dy)<3)return;
    camera.rotation.z-=dx*.003;
    camera.rotation.x=max(.05,min(PI-.05,camera.rotation.x-dy*.003));
    drag={x:e.clientX,y:e.clientY,moved:true};dirty=true;
  };
  view.onpointercancel=()=>drag=null;
  view.onpointerup=e=>{
    const click=drag&&!drag.moved;drag=null;
    if(!click)return;
    const rect=view.getBoundingClientRect();
    ray.setFromCamera({x:2*(e.clientX-rect.left)/rect.width-1,
      y:1-2*(e.clientY-rect.top)/rect.height},camera);
    const hit=ray.intersectObjects(architecture,false)[0];
    if(!hit){pick.textContent=hint;return}
    const part=hit.object.userData.parts[hit.instanceId];
    pick.textContent='#'+part.id+' · '+part.name+' · '+part.class+' · '+
      (part.obstacle?'Go1 障碍物':part.name==='floor'?'Go1 地面':'无障碍物代理')+
      ' · 中心 ('+part.pos.map(v=>v.toFixed(2)).join(', ')+') m';
  };
  function tick(now){
    if(play)seek(max(0,Math.floor((now-origin)*fps/1000))%frames.length);
    if(free&&(dirty||keys.size)){
      const axis=(pos,neg)=>Number(keys.has('Key'+pos))-Number(keys.has('Key'+neg));
      const step=V(axis('D','A'),axis('W','S'),axis('E','Q')).normalize();
      step.applyAxisAngle(V(0,0,1),camera.rotation.z);
      camera.position.addScaledVector(step,min(.1,(now-previous)*.001)*3);
      camera.position.z=max(.18,camera.position.z);
      drawFrame();dirty=false;
    }
    previous=now;
    requestAnimationFrame(tick)
  }
  seek(0);requestAnimationFrame(tick);
}
})();
