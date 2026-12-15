// Camera presets only. Anchor them to the recorded instances, even when
// reviewing a recording made at another pitch or with a relocated island.
const map=$('#map'),rad=PI/180,Z=V(0,0,1);
const pods=layout.parts.filter(p=>/^island_\d+_pod_wall$/.test(p.name));
const head=pods.at(-1);
const [fx,fy]=head?.pos||floorPart.pos;
const first=byName.get(head?.name.replace(/pod_wall$/,'desk_e_0'));
const [cx,cy]=first?.pos||floorPart.pos;
const boatY=uniforms.atriumY.value;
const views=[
  ['龙舟天窗',originX-8,boatY-26,9,15,66],
  ['树形柱',originX-29,boatY-7,77,19,74],
  ['值机大厅',originX+2,fy-20,10,7,65],
  ['F 值机岛',fx-10,fy-14,30,6,54],
  ['中央景观',originX-9,boatY+3,17,8,68],
  ['服务台',fx,fy-12.8,0,3,56],
  ['柜台细节',cx+4.6,cy-1.75,-44,-1,57]
];
let x,y,yaw,pitch,dirty=true,stick=[0,0],drag=null;
const keys=new Set(),nav=$('nav'),ui=$('aside');
function jump(i){
  const [,a,b,r,t,f]=views[i];x=a;y=b;yaw=r*rad;pitch=t*rad;camera.fov=f;
  nav.querySelectorAll('button').forEach((el,j)=>{
    el.classList.toggle('active',i===j);
    if(i===j)el.scrollIntoView({block:'nearest',inline:'nearest'});
  });
  dirty=true;
}
views.forEach(([label],i)=>{
  const b=document.createElement('button');b.innerHTML='<b>0'+(i+1)+'</b>'+label;b.onclick=()=>jump(i);nav.append(b);
});
function resize(){
  const ratio=min(devicePixelRatio,1.65,2200/innerWidth);
  renderer.setPixelRatio(ratio);renderer.setSize(innerWidth,innerHeight,false);
  camera.aspect=innerWidth/innerHeight;
  renderer.getDrawingBufferSize(uniforms.viewport.value);
  frameTarget.setSize(view.width,view.height);reflection.setSize(Math.floor(view.width*.73),Math.floor(view.height*.73));dirty=true;
}
function valid(a,b){
  return abs(a-originX)<halfWidth-.3&&abs(b-originY)<halfDepth-.3&&
    !blockers.some(o=>abs(a-o.x)<o.w*.5+.24&&abs(b-o.y)<o.d*.5+.24);
}
const mapScale=min(600/boundsXY.z,286/boundsXY.w);
function plan(){
  const g=map.getContext('2d');g.setTransform(1,0,0,1,0,0);g.clearRect(0,0,620,306);
  g.translate(310,153);g.scale(mapScale,-mapScale);g.translate(-originX,-originY);
  g.fillStyle='#fff2';g.fillRect(boundsXY.x,boundsXY.y,boundsXY.z,boundsXY.w);
  g.fillStyle='#eee';
  for(const b of blockers)g.fillRect(b.x-b.w/2,b.y-b.d/2,max(.5,b.w),max(.5,b.d));
  g.translate(x,y);g.rotate(-yaw);g.fillStyle='#a2f2ff66';g.beginPath();g.moveTo(0,0);g.lineTo(-14,18);g.lineTo(14,18);g.fill();
  g.fillStyle='#7defff';g.beginPath();g.arc(0,0,3,0,TAU);g.fill();
}
map.onclick=e=>{
  const a=originX+(e.offsetX/map.clientWidth*620-310)/mapScale;
  const b=originY+(153-e.offsetY/map.clientHeight*306)/mapScale;
  if(valid(a,b)){x=a;y=b;dirty=true;nav.querySelector('.active')?.classList.remove('active')}
};
// Compare the normal eye level with the recorded Go1 camera's mean.
const go1Height=clip.frames.reduce((sum,f)=>sum+f.camera[14],0)/clip.frames.length;
let eyeHeight=1.63;
function changeHeight(){
  eyeHeight=eyeHeight===1.63?go1Height:1.63;
  $('#height').textContent=eyeHeight.toFixed(2)+' m';dirty=true;
}
$('#height').onclick=changeHeight;
function draw(){
  camera.updateProjectionMatrix();camera.up.copy(Z);camera.position.set(x,y,eyeHeight);
  const dx=sin(yaw)*cos(pitch),dy=cos(yaw)*cos(pitch);
  camera.lookAt(x+dx,y+dy,eyeHeight+sin(pitch));
  drawWorld();
  if(!map.hidden)plan();
}
function toggle(){ui.hidden=!ui.hidden}
$('#mapBtn').onclick=()=>{map.hidden=!map.hidden;dirty=true};
$('#clean').onclick=toggle;
$('#full').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
onkeydown=e=>{
  keys.add(e.code);if(e.repeat)return;
  if(/^[1-7]$/.test(e.key))jump(+e.key-1);
  if(e.code==='KeyH')toggle();
  if(e.code==='KeyC')changeHeight();
  if(e.code==='KeyM')$('#mapBtn').click();
  if(e.code==='KeyF')$('#full').click();
  if(e.code==='Escape')ui.hidden=false;
};
onkeyup=e=>keys.delete(e.code);
onblur=()=>{keys.clear();drag=null;stick=[0,0]};
view.onpointerdown=e=>{view.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,e.pointerId]};
view.onpointermove=e=>{
  if(!drag||drag[2]!==e.pointerId)return;
  yaw-=(e.clientX-drag[0])*.003;pitch+=(e.clientY-drag[1])*.003;
  drag=[e.clientX,e.clientY,e.pointerId];dirty=true;
};
view.onlostpointercapture=()=>drag=null;
view.onclick=()=>{if(ui.hidden&&matchMedia('(pointer:coarse)').matches)ui.hidden=false};
view.ondblclick=()=>{ui.hidden=false};
view.onwheel=e=>{camera.fov=min(92,max(32,camera.fov+e.deltaY*.04));dirty=true};
const pad=$('#pad');
pad.onpointerdown=e=>{pad.setPointerCapture(e.pointerId);pad.onpointermove(e)};
pad.onpointermove=e=>{
  if(!pad.hasPointerCapture(e.pointerId))return;
  const r=pad.getBoundingClientRect(),u=e.clientX-r.left-52,v=e.clientY-r.top-52,k=max(34,Math.hypot(u,v));
  stick=[u/k,-v/k];pad.firstChild.style.transform='translate('+u/k*32+'px,'+v/k*32+'px)';
};
pad.onlostpointercapture=()=>{stick=[0,0];pad.firstChild.style.transform=''};
let last=performance.now();
function frame(now){
  const dt=min(.08,(now-last)*.001);last=now;
  const key=k=>+keys.has(k);
  const a=key('KeyW')-key('KeyS')+stick[1],b=key('KeyD')-key('KeyA')+stick[0];
  if(a||b){
    const d=dt*(key('ShiftLeft')||key('ShiftRight')?9:3.7)/max(1,Math.hypot(a,b));
    const dx=(sin(yaw)*a+cos(yaw)*b)*d,dy=(cos(yaw)*a-sin(yaw)*b)*d;
    const n=Math.ceil(d/.14)||1;
    for(let i=0;i<n;i++){if(valid(x+dx/n,y))x+=dx/n;if(valid(x,y+dy/n))y+=dy/n}
    nav.querySelector('.active')?.classList.remove('active');dirty=true;
  }
  if(keys.size){
    yaw+=dt*(key('ArrowRight')-key('ArrowLeft'))*1.6;
    pitch+=dt*(key('ArrowUp')-key('ArrowDown'))*1.25;dirty=true;
  }
  if(dirty){pitch=min(1.52,max(-1.52,pitch));draw();dirty=false}
  requestAnimationFrame(frame);
}
onresize=resize;resize();
const initialView=Number(location.hash.slice(1));
jump(Number.isInteger(initialView)&&initialView>=1&&initialView<=views.length?initialView-1:3);
draw();requestAnimationFrame(frame);
