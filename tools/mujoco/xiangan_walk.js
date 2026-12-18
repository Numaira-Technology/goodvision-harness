// Positions below are local camera blocking. All visible architecture is in the GLB.
const frames=@@NEAR@@,eye=new T.PerspectiveCamera(65,1,.05,1600);
const lookout={
 curb:[['落客区',-18,-7.24,.12,.085],['3 号门',-.8,-8.15,1.46,.41],['雨棚',-14,-7.75,-.72,.13]],
 pier:[['自动步道',-23,.99,-.05,.06],['指廊',3.3,.27,-.035,.095],['候机区',14.7,-6.6,-1.32,.035],['座椅',5.1,-9.5,-1.11,-.10]],
};
const mirCam=eye.clone(),mirror=new T.WebGLRenderTarget(768,432,{type:T.HalfFloatType,generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter});
let near=false,px=0,py=0,turn=0,tilt=0,preset=0;
const floorScreen=new T.Vector2(1,1),held=new Set(),clamp=T.MathUtils.clamp;
const hemi=ambient.intensity,direct=sun.intensity,back=scene.background;
const daylight=new T.CanvasTexture((()=>{
 const c=document.createElement('canvas');c.width=1024;c.height=512;
 const g=c.getContext('2d'),grad=g.createLinearGradient(0,0,0,512);
 for(const [u,k] of [[0,'#538dc5'],[.32,'#adcfea'],[.48,'#f2f8fe'],[.51,'#cad9e1'],[.63,'#858d91'],[1,'#dce0df']])grad.addColorStop(u,k);
 g.fillStyle=grad;g.fillRect(0,0,1024,512);return c;
})());
daylight.mapping=T.EquirectangularReflectionMapping;daylight.colorSpace=T.SRGBColorSpace;
const env=new T.PMREMGenerator(renderer).fromEquirectangular(daylight).texture;
const reflectionMaterials=new Set(['reflection','weather','glazing','chrome','satin','railglass','framing']);
// Project the low part of furniture from the same GLB to softened contact maps.
function contactMap(group,frame){
 const {angle,origin:[x,y,z]}=frame,c=Math.cos(angle),s=Math.sin(angle);
 const sheet=document.createElement('canvas');sheet.width=2048;sheet.height=1024;
 const pen=sheet.getContext('2d');pen.fillStyle='black';pen.fillRect(0,0,2048,1024);pen.fillStyle='white';
 for(const o of objs){
   if(o.userData.layer!==group||['Pier_polished','Pier_wool','Dropoff_asphalt','Dropoff_roadmark','Dropoff_joint'].includes(o.name))continue;
   const p=o.geometry.attributes.position.array;
   for(let i=0;i<p.length;i+=9){
     const h=Math.min(p[i+1],p[i+4],p[i+7])-z;
     if(h>1.2||Math.max(p[i+1],p[i+4],p[i+7])-z<(group==='Pier'?.065:.22))continue;
     pen.beginPath();
     for(let j=i;j<i+9;j+=3){
       const dx=p[j]-x,dy=-p[j+2]-y;
       pen.lineTo(1024+(c*dx+s*dy)*16,512+(s*dx-c*dy)*16);
     }
     pen.closePath();pen.fill();pen.strokeStyle='white';pen.stroke();
   }
 }
 const soft=document.createElement('canvas');soft.width=2048;soft.height=1024;
 const g=soft.getContext('2d');g.fillStyle='black';g.fillRect(0,0,2048,1024);
 g.globalCompositeOperation='lighter';
 for(const [radius,amount] of [[1.5,.37],[5,.36],[14,.27]]){
   g.filter='blur('+radius+'px)';g.globalAlpha=amount;g.drawImage(sheet,0,0)
 }
 return new T.CanvasTexture(soft);
}
const contact={pier:contactMap('Pier',frames.pier),curb:contactMap('Dropoff',frames.curb)};
const probes={};
function glazing(){
  const exterior=mode==='curb',list=objs.filter(o=>reflectionMaterials.has(o.name.split('_')[1]));
  if(!probes[mode]){
    const buffer=new T.WebGLCubeRenderTarget(384,{type:T.HalfFloatType,generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter});
    const probe=new T.CubeCamera(.05,1100,buffer);
    const [x,y,h]=frames[mode].origin;
    probe.position.copy(exterior?vec(x,y-4.5,h+2.3):vec(x+10,y-4.2,h+2.2));
    const skip=objs.filter(o=>o.visible&&['Pier_polished','Dropoff_weather','Dropoff_glazing','Dropoff_reflection'].includes(o.name));
    for(const o of skip)o.visible=false;
    probe.update(renderer,scene);
    for(const o of skip)o.visible=true;
    const pmrem=new T.PMREMGenerator(renderer);
    probes[mode]=pmrem.fromCubemap(buffer.texture).texture;
    pmrem.dispose();buffer.dispose();
  }
  for(const o of list){
    const mat=o.material;
    mat.envMap=probes[mode];mat.envMapIntensity=1.15;mat.roughness=.115;
    mat.metalness=.83;mat.needsUpdate=true;
  }
}

function mapped(mat,key){
 const polished=key==='polished',carpet=key==='wool';
 mat.customProgramCacheKey=()=>key;
 mat.onBeforeCompile=shader=>{
   const region=key==='basalt'||key==='asphalt'?'curb':'pier';
   shader.uniforms.aoMap={value:contact[region]};
   shader.uniforms.floorScreen={value:floorScreen};shader.uniforms.reflected={value:mirror.texture};
   shader.vertexShader='varying vec3 localP;\n'+shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\n localP=position;');
   shader.fragmentShader='varying vec3 localP; uniform vec2 floorScreen; uniform sampler2D reflected; uniform sampler2D aoMap;\n'+shader.fragmentShader;
   const a=frames[region].angle,[x,y]=frames[region].origin;
   const start=`
    vec2 pt=mat2(${Math.cos(a)},${-Math.sin(a)},${Math.sin(a)},${Math.cos(a)})*(vec2(localP.x,-localP.z)-vec2(${x},${y}));
    float grain=fract(sin(dot(floor(pt*370.),vec2(12.9898,78.233)))*43758.54);
    float aa=max(fwidth(pt.x),fwidth(pt.y));
   `;
   const grain=carpet?`
     vec2 weave=pt*vec2(.8,1.2);weave.x+=.34*sin(weave.y*2.)+.23*sin(weave.x*2.);
     float band=sin(weave.x*7.)+.62*sin(weave.y*3.+weave.x*2.);
     diffuseColor.rgb*=.85+.3*sin(weave.x*12.+weave.y)+grain*.32;
     diffuseColor.rgb+=vec3(.029,.097,.115)*smoothstep(.78,.93,band);
     diffuseColor.rgb+=vec3(.05,.14,.14)*(1.-smoothstep(.02,.09+aa,abs(band-.36)));
   `:polished?`
     vec2 tile=abs(fract((pt+.16)/1.18)-.5)*1.18;
     float edge=.59-max(tile.x,tile.y);
     float grout=(1.-smoothstep(.0,.003+aa,edge))*.003/(.003+aa);
     diffuseColor.rgb*=.95+grain*.06-.55*grout+.026*sin(pt.x*2.+sin(pt.y)*4.);
     diffuseColor.rgb*=.83+.16*smoothstep(.0,1.,abs(abs(pt.y)-5.0));
   `:key==='tread'?`
     diffuseColor.rgb*=.68+.28*cos(pt.y*390.)*exp(-80.*aa)+.08*grain;
   `:`diffuseColor.rgb*=.79+grain*.34;`;
   shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>','#include <color_fragment>\n'+start+grain+`
     float occ=texture2D(aoMap,pt/vec2(128.,64.)+.5).r;
     diffuseColor.rgb*=1.-.75*occ;
   `);
   if(polished)shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`
    if(floorScreen.x>1.){
    vec2 ruv=gl_FragCoord.xy/floorScreen;
    vec3 reflection=textureLod(reflected,vec2(ruv.x,1.-ruv.y)+vec2(0.,.0006*grain),1.7).rgb;
    float fres=pow(1.-abs(normalize(vViewPosition).z)*.2-abs(dot(normalize(vViewPosition),normal))*.75,3.);
    outgoingLight=mix(outgoingLight,reflection,.13+.35*fres);
    }
    #include <opaque_fragment>
   `);
 };
}
for(const obj of objs){
 const key=obj.name.split('_')[1],m=obj.material;
 if(['polished','asphalt','wool','tread','basalt'].includes(key))mapped(m,key);
 if(reflectionMaterials.has(key)){
   m.metalness=.63;m.roughness=.23;m.envMapIntensity=1.45;
 }
 if(key==='railglass'){m.transparent=true;m.opacity=.39;m.depthWrite=false}
 if(['lamp','sunstrip','lettering','gate','cove','green'].includes(key)){
    m.emissive.copy(m.color);m.emissiveIntensity=key==='lamp'||key==='sunstrip'?1.75:.61;
 }
 if(key==='sail'){m.emissive.set(0xfffbe8);m.emissiveIntensity=.24}
 if(key==='slat')m.emissive.set(0x45423e);
}
function selectView(i){
 preset=i;
 const [,x,y,a,b]=lookout[mode][i];
 px=x;py=y;turn=a;tilt=b;eye.fov=64;
 $('spots').querySelectorAll('button').forEach((btn,j)=>btn.setAttribute('aria-pressed',i===j));
 dirty=true;
}
function setNear(){
 held.clear();near=Object.hasOwn(lookout,mode);
 document.body.classList.toggle('near',near);
 $('spots').replaceChildren();
 scene.background=near?daylight:back;scene.environment=near?env:null;
 scene.environmentIntensity=mode==='pier'?.6:.45;
 scene.fog=near?new T.FogExp2(0xe6f2f7,mode==='pier'?.011:.006):null;
 ground.visible=!near;ambient.intensity=!near?hemi:mode==='pier'?1.62:1.46;
 sun.intensity=!near?direct:mode==='pier'?2.62:2.48;
 if(!near){
   floorScreen.set(1,1);
   for(const o of objs)if(o.material.envMap){
     o.material.envMap=null;o.material.needsUpdate=true;
   }
   return;
 }
 $('source').href='https://www.bilibili.com/video/BV1bBsw6HE96/?t='+(mode==='curb'?90:157);
 $('source').textContent=mode==='curb'?'对照原片　01:30 – 01:36 ↗':'对照原片　02:37 – 02:50 ↗';
 for(const [i,item] of lookout[mode].entries()){
  const btn=document.createElement('button');btn.textContent=item[0];btn.onclick=()=>selectView(i);$('spots').append(btn);
 }
 selectView(mode==='pier'?1:0);
}
function nearLayers(){
 const curb=mode==='curb';
 const allowed=curb?['Dropoff','Curb','Facade','Roof','Hall','Bus','TransitRoof','Transfer','Context']:['Pier','Baffles','Concourse','Context','Ground','Arrivals'];
 for(const obj of objs){
   obj.position.y=0;obj.visible=allowed.includes(obj.userData.layer);
   if(!curb&&obj.name==='Concourse_glazing')obj.visible=false;
 }
 const {origin:[x,y,h]}=frames[mode];
 const rad=curb?57:74;
 sun.target.position.copy(vec(x,y,h));sun.position.copy(vec(x-36,y-88,h+(curb?84:18)));
 Object.assign(sun.shadow.camera,{left:-rad,right:rad,top:rad,bottom:-rad,near:1,far:280});
 sun.shadow.camera.updateProjectionMatrix();sun.shadow.normalBias=.017;
 renderer.shadowMap.needsUpdate=true;glazing();dirty=true;
}
const move=(x,y)=>{
 const nx=clamp(px+x,mode==='pier'?-44:-50,mode==='pier'?43:50);
 const ny=clamp(py+y,mode==='pier'?-10.4:-8.15,mode==='pier'?4.4:-4.15);
 // Keep the camera in the central aisle, the viewing bays or the walkway.
 const allowed=(a,b)=>mode==='curb'?(a< -3.82||a> -2.78||b> -7.57):((b>=-4.45||(a>1&&a<24)||(a< -15&&a> -25))&&
    (a> -1.8||Math.abs(b)>2.12||(.36<Math.abs(b)&&Math.abs(b)<1.70)));
 if(allowed(nx,py))px=nx;
 if(allowed(px,ny))py=ny;
 dirty=true;
};
let previous=performance.now();
function step(){
 const t=performance.now(),dt=Math.min(.05,(t-previous)*.001);previous=t;
 if(!near||!held.size)return;
 const f=(held.has('w')||held.has('arrowup')?1:0)-(held.has('s')||held.has('arrowdown')?1:0);
 const r=(held.has('d')||held.has('arrowright')?1:0)-(held.has('a')||held.has('arrowleft')?1:0);
 const speed=dt*(held.has('shift')?6:2.4);
 move(speed*(f*Math.cos(turn)+r*Math.sin(turn)),speed*(f*Math.sin(turn)-r*Math.cos(turn)));
}
for(const button of document.querySelectorAll('[data-move]')){
 button.onpointerdown=e=>{button.setPointerCapture(e.pointerId);held.add(button.dataset.move)};
 button.onlostpointercapture=()=>held.delete(button.dataset.move);
}
addEventListener('keydown',e=>{
 if(near&&!e.metaKey&&!e.ctrlKey&&!e.altKey&&/^(w|a|s|d|shift|arrowup|arrowleft|arrowdown|arrowright)$/i.test(e.key)){
   e.preventDefault();held.add(e.key.toLowerCase());
 }
});
addEventListener('keyup',e=>held.delete(e.key.toLowerCase()));
addEventListener('blur',()=>held.clear());
function drawNear(){
 const {origin:[x,y,h],angle}=frames[mode],a=angle+turn,c=Math.cos(angle),s=Math.sin(angle);
 eye.aspect=innerWidth/innerHeight;eye.updateProjectionMatrix();
 eye.position.copy(vec(x+c*px-s*py,y+s*px+c*py,h+(mode==='curb'?1.8:1.66)));
 const dir=vec(Math.cos(a)*Math.cos(tilt),Math.sin(a)*Math.cos(tilt),Math.sin(tilt));
 eye.lookAt(eye.position.clone().add(dir));
 if(mode==='pier'){
   mirCam.copy(eye);mirCam.position.y=2*(h+.034)-eye.position.y;
   dir.y*=-1;mirCam.lookAt(mirCam.position.clone().add(dir));
   const floor=objs.find(o=>o.name==='Pier_polished');
   const slab=objs.find(o=>o.name==='Concourse_porcelain');
   for(const o of [floor,slab])o.visible=false;
   renderer.setRenderTarget(mirror);renderer.render(scene,mirCam);renderer.setRenderTarget(null);
   for(const o of [floor,slab])o.visible=true;
   renderer.getDrawingBufferSize(floorScreen);
 }
 renderer.render(scene,eye);dirty=false;
}
