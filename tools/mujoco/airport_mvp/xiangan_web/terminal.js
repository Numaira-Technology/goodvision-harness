const T=THREE, $=q=>document.querySelector(q), view=$('#view');
const renderer=new T.WebGLRenderer({canvas:view,antialias:true,powerPreference:'high-performance'});
const scene=new T.Scene(), camera=new T.PerspectiveCamera(68,1,.055,420);
const mirror=camera.clone(), reflection=new T.WebGLRenderTarget(1,1,{generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter});
const {PI,sin,cos,abs,max,min}=Math, TAU=2*PI;
const V=(...v)=>new T.Vector3(...v);
let seed=1907;
const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);

function paint(w,h,fn){
  const c=document.createElement('canvas');c.width=w;c.height=h;
  fn(c.getContext('2d'),w,h);
  const t=new T.CanvasTexture(c);t.anisotropy=4;t.wrapS=t.wrapT=T.RepeatWrapping;return t;
}
// Grain, polish and broad stone clouds at different world scales.
const grain=paint(1024,1024,(g,w,h)=>{
  const im=g.createImageData(w,h),d=im.data;
  for(let i=0;i<d.length;i+=4){
    d[i]=random()*255;d[i+1]=random()*255;d[i+2]=random()*255;d[i+3]=255;
  }
  g.putImageData(im,0,0);
});
const layout=clip.layout;
const byName=new Map(layout.parts.map(p=>[p.name,p]));
const floorPart=byName.get('floor');
const [originX,originY]=floorPart.pos,[halfWidth,halfDepth]=floorPart.size;
const boundsXY=new T.Vector4(originX-halfWidth,originY-halfDepth,2*halfWidth,2*halfDepth);
const blockers=[];
function block(x,y,w,d=w){blockers.push({x,y,w,d})}
function shadeMap(){
  return paint(4096,2048,g=>{
    g.fillStyle='white';g.fillRect(0,0,4096,2048);
    const sx=4096/boundsXY.z, sy=2048/boundsXY.w;
    g.setTransform(sx,0,0,-sy,-boundsXY.x*sx,2048+boundsXY.y*sy);
    for(const {x,y,w,d} of blockers){
      for(let i=1;i<=9;i++){
        const e=i*.12;
        g.fillStyle='rgba(0,0,0,'+(.145/i**.58)+')';
        g.beginPath();g.roundRect(x-w/2-e,y-d/2-e,w+2*e,d+2*e,e);g.fill();
      }
    }
  });
}
// Integrate recorded cone intensities on two planes in the hall. Red and
// green encode direct illuminance at floor and counter height. Blue keeps
// the contribution of the low fittings for warm bounce on nearby walls.
function spillMap(){
  const W=2048,H=1024,energy=new Float32Array(W*H*3);
  const sx=W/boundsXY.z,sy=H/boundsXY.w;
  for(const {pos:[x,y,z],aim:[ax,ay,az],cd,half} of layout.spots){
    const outer=cos(half*PI/180),inner=cos(half*PI/230);
    const reach=min(26,z*Math.tan(min(1.35,Math.acos(-az)+half*PI/180)));
    const X=(x-boundsXY.x)*sx-.5,Y=(y-boundsXY.y)*sy-.5;
    for(let j=max(0,Math.floor(Y-reach*sy));j<min(H,Y+reach*sy);j++){
      const dy=(j-Y)/sy;
      for(let i=max(0,Math.floor(X-reach*sx));i<min(W,X+reach*sx);i++){
        const dx=(i-X)/sx,k=3*(j*W+i),flat=dx*dx+dy*dy;
        for(let layer=0;layer<2;layer++){
          const height=z-1.12*layer;
          if(height<=0)continue;
          const d2=flat+height*height,d=Math.sqrt(d2);
          const angle=(ax*dx+ay*dy-az*height)/d;
          if(angle<=outer)continue;
          const t=min(1,(angle-outer)/(inner-outer));
          const value=cd*height/(d2*d)*t*t*(3-2*t);
          energy[k+layer]+=value;
          if(z<5&&layer===1)energy[k+2]+=value;
        }
      }
    }
  }
  const pixels=new Uint8Array(W*H*4);
  for(let i=0;i<W*H;i++){
    for(let k=0;k<3;k++)pixels[4*i+k]=Math.round(255*(1-Math.exp(-energy[3*i+k]/600)));
    pixels[4*i+3]=255;
  }
  const map=new T.DataTexture(pixels,W,H);
  map.magFilter=T.LinearFilter;map.minFilter=T.LinearMipmapLinearFilter;
  map.generateMipmaps=true;map.needsUpdate=true;
  return map;
}
const uniforms={
  panorama:{value:null},hasProbe:{value:false},
  boundsXY:{value:boundsXY},spill:{value:spillMap()},
  atriumY:{value:byName.get('boat_spine')?.pos[1]??originY},
  granite:{value:null},polish:{value:null},relief:{value:null},
  scaleUV:{value:new T.Vector2()},textured:{value:false},
  sunDir:{value:V(...clip.layout.daylight[1]).normalize()},
  sunPower:{value:clip.layout.daylight[0]/24800},
  bodyContact:{value:Array.from({length:5},()=>V())},grain:{value:grain},reflected:{value:null},contact:{value:null},
  viewport:{value:new T.Vector2()},sunDepth:{value:null},sunVP:{value:new T.Matrix4()}};
const vert=`
attribute vec2 screenU;
attribute vec2 finish;
uniform int kind;
varying vec3 p,n,base;
varying vec2 tex,optics;
void main(){
  mat4 m=modelMatrix;
  base=color;
  #ifdef USE_INSTANCING
    m=m*instanceMatrix;
    base*=instanceColor;
  #endif
  p=(m*vec4(position,1.)).xyz;
  n=normalize(transpose(inverse(mat3(m)))*normal);
  tex=uv; optics=finish;
  if(kind==5)tex=vec2(normal.y<-.99?mix(screenU.x,screenU.y,position.x+.5):screenU.x,position.z+.5);
  gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);
}`;
const frag=`
varying vec3 p,n,base;
varying vec2 tex,optics;
uniform sampler2D granite,polish,relief;
uniform bool textured;
uniform vec2 scaleUV;
uniform vec4 boundsXY;
uniform sampler2D spill;
uniform samplerCube panorama;
uniform bool hasProbe;
uniform float atriumY;
uniform vec3 sunDir;
uniform float sunPower;
uniform sampler2D grain,reflected,contact,sunDepth,imageMap;
uniform mat4 sunVP;
uniform vec2 viewport;
 uniform vec3 bodyContact[5];
uniform int kind;
uniform float gain;
float noise2(vec2 a){return texture2D(grain,a/1024.).r;}
float sunlight(){
  vec3 q=(sunVP*vec4(p,1.)).xyz*.5+.5;
  vec2 r=1./vec2(4096.,3072.);
  float s=0.;
  for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++){
    vec2 coord=q.xy+vec2(float(i),float(j))*r*1.45;
    vec2 f=fract(coord/r-.5);
    vec2 lo=(floor(coord/r-.5)+.5)*r;
    float a=texture2D(sunDepth,lo).x,b=texture2D(sunDepth,lo+vec2(r.x,0.)).x;
    float c=texture2D(sunDepth,lo+vec2(0.,r.y)).x,d=texture2D(sunDepth,lo+r).x;
    vec4 pass=step(vec4(q.z-.00092),vec4(a,b,c,d));
    s+=mix(mix(pass.x,pass.y,f.x),mix(pass.z,pass.w,f.x),f.y);

  }
  return s/9.;
}
float joint(vec2 u){
  vec2 a=abs(fract(u+.5)-.5)/max(fwidth(u),vec2(.00001));
  return 1.-smoothstep(.05,.74,min(a.x,a.y));
}
void main(){
  vec3 N=normalize(n), eye=normalize(cameraPosition-p),R=reflect(-eye,N);
  float nv=clamp(abs(dot(N,eye)),0.,1.);
  float dist=length(p-cameraPosition);
  vec3 sun=sunDir;
  float facing=max(0.,dot(N,sun));
  float light=facing>0.?sunlight()*facing*sunPower:0.;
  vec2 planUV=(p.xy-boundsXY.xy)/boundsXY.zw;
  float atrium=exp(-pow(abs(p.y-atriumY)*.061,2.));
  float curb=exp(-abs(p.y-boundsXY.y)*.105);
  vec3 direct=texture2D(spill,planUV).rgb;
  float strip=mix(direct.r,direct.g,smoothstep(.05,1.14,p.z));
  float well=smoothstep(12.,18.,p.z);
  float a=texture2D(contact,planUV).r;
  float ao=mix(.39+.61*a,1.,smoothstep(.0,.75,p.z));
  float edge=pow(1.-nv,4.);
  float hemi=.43+.21*N.z+.13*dot(N,normalize(vec3(-.35,-sign(p.y-atriumY),.2)));
  float indirect=clamp(.56+.42*sqrt(optics.x/730.),.60,1.55);
  float bounce=(.82+.39*atrium+.4*curb)*hemi*indirect;
  bounce*=.76+.24*smoothstep(.0,.52,p.z);
  bounce+=.18*atrium*well;
  vec3 albedo=base;
  vec2 uv=p.xy+p.z*vec2(.37,.93);
  float grit=noise2(uv*230.);
  float rough=optics.y;
  vec3 env=vec3(.19,.21,.24);
  if(hasProbe&&(kind<=3||kind==8)){
    vec3 spec=textureLod(panorama,R,clamp(rough*6.5,.15,5.)).rgb;
    env=spec*spec*1.45;
  }
  if(kind==1){
    float grainX=noise2(vec2((p.x+p.y)*210.+p.z*1.4,p.z*5.));
    float figure=noise2(vec2((p.x-p.y)*59.,p.z*1.7));
    albedo*=vec3(1.04,.94,.83)*(.69+.34*grainX+.27*figure);
  }
  if(kind==2)albedo*=.72+.29*grit+.2*noise2(uv*14.);
  float local=strip*(.18+.40*max(0.,N.z))*(1.-smoothstep(1.45,2.8,p.z));
  vec3 lighting=vec3(.88,.935,1.)*bounce+vec3(1.,.86,.69)*(.042+local);
  vec3 lit=albedo*(lighting*ao+vec3(1.,.91,.80)*light*1.28);
  float fresnel=.037+.55*edge;
  lit+=env*fresnel*(1.-rough*.78)*ao;
  if(kind==3){
    float brush=noise2(vec2(uv.x*14.,p.z*940.));
    vec3 reflectedLight=env*(.89+.18*brush);
    lit=base*(.088*lighting+reflectedLight)*ao;
    // Brushed metal attenuates the sharpest strip highlights.
    lit*=.985+.03*noise2(vec2(p.x+p.y,p.z*330.));
    lit+=vec3(.87,.94,1.)*pow(max(0.,dot(sun,R)),34.)*light*1.7;
    lit+=vec3(.98,.85,.65)*exp(-abs(R.z-.44)*24.)*.10;
  }
  if(kind==4)lit=base*gain*2.4;
  if(kind==5){
    vec3 sign=texture2D(imageMap,tex).rgb;
    lit=pow(sign,vec3(2.2))*gain+.009+edge*.035;
  }
  if(kind==6){
    float clouds=noise2(uv*.11)+.4*noise2(uv*.33);
    lit=mix(vec3(.72,1.64,3.1),vec3(2.3,2.45,2.6),smoothstep(.28,1.23,clouds))*(1.85+.4*abs(eye.z));
  }
  if(kind==7){
    lit*=.85+.15*well+.048*cos(p.y*.2);
    vec2 panels=p.xy/vec2(1.5,3.);
    float seam=joint(panels);
    lit*=1.-.12*seam;
    lit*=.965+.047*noise2(floor(panels));
    lit*=1.-.029*joint(p.xy/vec2(.10,.10));
    lit+=vec3(.08,.069,.045)*well*direct.r;

  }
  if(kind==8){
    lit=vec3(.065,.157,.17)+env*(.38+.52*edge);
    // Sunlit horizon beyond the landside road, anchored to the viewing ray.
    if(p.y<boundsXY.y+.1&&eye.y>0.){
      float az=atan(eye.x,eye.y);
      float elevation=-eye.z;
      float ridge=.035+.014*sin(az*16.)+.009*sin(az*37.)+.005*sin(az*89.);
      vec3 haze=vec3(2.6,3.,3.25);
      vec3 sky=mix(haze,vec3(.46,1.22,2.),smoothstep(.02,.32,elevation));
      vec3 farField=mix(vec3(.28,.36,.36),vec3(.65,.9,1.16),smoothstep(.0,.03,elevation));
      lit=mix(farField,sky,smoothstep(ridge-.002,ridge+.002,elevation));
      lit*=.84+.12*noise2(floor(p.xz/vec2(3.,4.)));
      lit=mix(lit,vec3(.2,.32,.35),.22*edge);
    }
  }
  if(kind==9){
    vec2 tile=p.xy/1.2;
    float fleck=noise2(p.xy*340.);
    float slabTone=noise2(floor(tile));
    float cloud=.93+noise2(p.xy*1.6)*.052+noise2(p.xy*13.)*.035;
    float v=.315*cloud+.09*(fleck-.5)+.031*(slabTone-.5);
    v*=1.-.18*joint(tile);
    vec3 stone=vec3(1.015,1.,.971)*v*(.48+.27*atrium+.27*strip+.36*curb+light*.62);
    stone+=vec3(.095,.125,.16)*exp(-abs(p.y)*.04);
    stone+=vec3(.046,.032,.019)*direct.b;
    vec2 st=vec2(gl_FragCoord.x/viewport.x,1.-gl_FragCoord.y/viewport.y);
    float roughness=.13;
    if(textured){
      vec2 coord=p.xy*scaleUV;
      vec3 diffuse=pow(texture2D(granite,coord).rgb,vec3(2.2));
      roughness=texture2D(polish,coord).r;
      vec2 normalXY=texture2D(relief,coord).xy*2.-1.;
      stone*=diffuse*1.78;
      st+=normalXY*.005;
    }
    vec2 ripple=texture2D(grain,p.xy*.004).rg-.5;
    float blur=clamp(.35+dist*.029+roughness*8.+fleck*.48,.5,3.9);
    vec3 refl=textureLod(reflected,st+ripple*.0014,blur).rgb;
    float fres=(.072+.49*pow(1.-nv,3.7))*(.86+.19*slabTone);
    for(int i=0;i<5;i++){vec3 q=bodyContact[i];vec2 diff=p.xy-q.xy;ao*=1.-.48*exp(-dot(diff,diff)/(.036+.16*q.z)-max(0.,q.z-.1)*4.);}
    vec3 c=mix(stone,refl*refl,fres)*ao;
    gl_FragColor=vec4(sqrt(max(c,vec3(0.))),1.);
    return;
  }
  float haze=1.-exp(-dist*.00125);
  lit=mix(lit,vec3(.62,.73,.89),haze);
  vec3 x=max(vec3(0.),lit);
  vec3 mapped=(x*(1.95*x+.085))/(x*(1.96*x+.73)+.175);
  gl_FragColor=vec4(sqrt(clamp(mapped,0.,1.)),kind==8?.32+.37*edge:1.);
}`;
function material(kind=0,gain=1,map=null){
  return new T.ShaderMaterial({vertexShader:vert,fragmentShader:frag,vertexColors:true,
    uniforms:{...uniforms,kind:{value:kind},gain:{value:gain},imageMap:{value:map}},
    side:kind===8?T.DoubleSide:T.FrontSide,transparent:kind===8,depthWrite:kind!==8});
}
const white=0xf4f2ed, ink=0x222830;
const mat=material(),wood=material(1),stone=material(2),metal=material(3),
  led=material(4,2.4),sky=material(6),ceiling=material(7),glass=material(8),floor=material(9);
const cube=new T.BoxGeometry(),cylinder=new T.CylinderGeometry(1,1,1,24).rotateX(PI/2),
  round=new T.CylinderGeometry(1,1,1,96).rotateX(PI/2),orb=new T.SphereGeometry(1,16,12);
const batches=new Map();
function add(geo,m,c,pos,scale,q=new T.Quaternion(),part=null){
  const key=geo.id+':'+m.id;
  if(!batches.has(key))batches.set(key,{geo,m,items:[]});
  batches.get(key).items.push([new T.Matrix4().compose(pos,q,scale),new T.Color(c),part]);
}
function submit(){
  for(const {geo,m,items} of batches.values()){
    if(!geo.hasAttribute('color'))geo.setAttribute('color',new T.BufferAttribute(new Float32Array(geo.attributes.position.count*3).fill(1),3));
    const g=geo.clone();
    g.setAttribute('screenU',new T.InstancedBufferAttribute(
      new Float32Array(items.flatMap(item=>item[2]?.u||[0,1])),2));
    g.setAttribute('finish',new T.InstancedBufferAttribute(
      new Float32Array(items.flatMap(([, ,p])=>[p?.indirect??510,p?layout.materials[p.material].roughness:.78])),2));
    const mesh=new T.InstancedMesh(g,m,items.length);
    mesh.userData.parts=items.map(item=>item[2]);
    items.forEach(([t,c],i)=>{mesh.setMatrixAt(i,t);mesh.setColorAt(i,c)});
    mesh.castShadow=![glass,sky,led,floor].includes(m);scene.add(mesh);
  }
  batches.clear();
}

function disc(x,y,z,r,h,c=white,m=mat){add(r>.3?round:cylinder,m,c,V(x,y,z),V(r,r,h))}
// Parametric strips. Rows share vertices for continuous curved highlights.
function surface(nx,ny,point,m,c=white,reverse=false){
  const v=[],uv=[],idx=[];
  for(let j=0;j<=ny;j++)for(let i=0;i<=nx;i++){
    v.push(...point(i/nx,j/ny));uv.push(i/nx,j/ny);
    if(j&&i){
      const a=j*(nx+1)+i,b=a-1,d=a-nx-1,e=d-1;
      idx.push(...(reverse?[e,b,d,b,a,d]:[e,d,b,b,d,a]));
    }
  }
  const geo=new T.BufferGeometry();
  geo.setAttribute('position',new T.Float32BufferAttribute(v,3));
  geo.setAttribute('uv',new T.Float32BufferAttribute(uv,2));geo.setIndex(idx);geo.computeVertexNormals();
  add(geo,m,c,V(),V(1,1,1));
}
// Import all static instances, including overhead parts outside the Go1 contact band.
// Camera, skeleton and geometry stay in the USD frame. No additional island positions.
const textures=new Map();
function texture(index){
  if(index===undefined)return null;
  if(!textures.has(index)){
    const img=document.getElementById('tex'+index);
    if(!img.naturalWidth)throw Error('Missing USD image '+index);
    const t=new T.Texture(img);
    t.wrapS=t.wrapT=T.RepeatWrapping;t.anisotropy=4;t.needsUpdate=true;
    textures.set(index,t);
  }
  return textures.get(index);
}
const granite=layout.materials[floorPart.material];
uniforms.granite.value=texture(granite.maps.diffuseColor);
uniforms.polish.value=texture(granite.maps.roughness);
uniforms.relief.value=texture(granite.maps.normal);
uniforms.scaleUV.value.set(...(granite.tiling||[1,1]));
uniforms.textured.value=!!uniforms.granite.value;
const screens=new Map();
function lookOf(part,look){
  if(part===floorPart)return floor;
  if(part.class==='skylight')return sky;
  if(look.opacity<1)return glass;
  if(look.maps.emissiveColor!==undefined){
    const key=look.maps.emissiveColor;
    if(!screens.has(key))screens.set(key,material(5,min(2.55,max(.78,look.screen_nits/435)),texture(key)));
    return screens.get(key);
  }
  if(Math.max(...look.glow)>0)return led;
  if(look.metallic>.5)return metal;
  if(part.class==='ceiling')return ceiling;
  if(/^(wood_slat|oak)/.test(part.material))return wood;
  if(/^(granite_wall|boulder|shrub)/.test(part.material))return stone;
  return mat;
}
const tileCache=new Map();
// A small edge radius gives the worktops and metal housings a real highlight.
function roundedBox(w,d,h){
  const r=min(.04,.26*min(w,d,h));
  const key=[w,d,h,r].join(':');
  if(!tileCache.has(key)){
    const geometry=new T.BoxGeometry(w,d,h,5,5,5);
    const point=geometry.attributes.position,normal=geometry.attributes.normal;
    const half=[w/2,d/2,h/2];
    for(let i=0;i<point.count;i++){
      const p=V().fromBufferAttribute(point,i);
      const core=V(),dir=V();
      for(let k=0;k<3;k++){
        const v=p.getComponent(k),u=abs(v)/half[k];
        core.setComponent(k,Math.sign(v)*(half[k]-r));
        dir.setComponent(k,Math.sign(v)*max(0,(u-.2)/.8));
      }
      dir.normalize();core.addScaledVector(dir,r);
      point.setXYZ(i,core.x,core.y,core.z);normal.setXYZ(i,dir.x,dir.y,dir.z);
    }
    tileCache.set(key,geometry);
  }
  return tileCache.get(key);
}
for(const part of layout.parts){
  const [x,y,z]=part.pos,[w,qx,qy,qz]=part.quat,[a,b,c]=part.size;
  const quat=new T.Quaternion(qx,qy,qz,w).normalize();
  const look=layout.materials[part.material];
  const shader=lookOf(part,look);
  let geo,scale;
  switch(part.shape){
    case 'box':geo=cube;scale=V(2*a,2*b,2*c);break;
    case 'cylinder':geo=a>.3?round:cylinder;scale=V(a,a,2*b);break;
    case 'sphere':geo=orb;scale=V(a,a,a);break;
    case 'ellipsoid':geo=orb;scale=V(a,b,c);break;
    default:throw Error(part.shape);
  }
  if(part.obstacle){
    const half=scale.clone();
    if(part.shape==='box')half.multiplyScalar(.5);
    if(part.shape==='cylinder')half.z=b;
    const basis=new T.Matrix4().makeRotationFromQuaternion(quat).elements;
    const extent=k=>abs(basis[k])*half.x+abs(basis[k+4])*half.y+abs(basis[k+8])*half.z;
    block(x,y,2*extent(0),2*extent(1));
  }
  if(geo===cube && shader===mat && ['checkin_counter','kiosk','monitor','luggage','partition','baggage_scale'].includes(part.class)){
    geo=roundedBox(scale.x,scale.y,scale.z);scale=V(1,1,1);
  }
  const rgb=new T.Color().fromArray(look.rgb);
  add(geo,shader,rgb,V(x,y,z),scale,quat,part);
}
submit();
uniforms.contact.value=shadeMap();
const depth=new T.WebGLRenderTarget(4096,3072);
depth.depthTexture=new T.DepthTexture(4096,3072);
const target=V(...floorPart.pos);
const reach=Math.hypot(...floorPart.size)+10;
const ortho=new T.OrthographicCamera(-reach,reach,reach,-reach,.1,reach*4);
ortho.up.set(0,1,0);
ortho.position.copy(target).addScaledVector(uniforms.sunDir.value,reach*2);
ortho.lookAt(target);
ortho.updateMatrixWorld();
uniforms.sunVP.value.multiplyMatrices(ortho.projectionMatrix,ortho.matrixWorldInverse);
scene.overrideMaterial=new T.MeshDepthMaterial({side:T.DoubleSide});
scene.children.forEach(o=>o.visible=o.castShadow);
renderer.setRenderTarget(depth);renderer.render(scene,ortho);renderer.setRenderTarget(null);
scene.overrideMaterial=null;scene.children.forEach(o=>o.visible=true);
uniforms.sunDepth.value=depth.depthTexture;
scene.background=new T.Color(0xd1dfec);
const slab=scene.children.find(o=>o.material===floor);
// Camera pass. Reconstruct metric view-space positions for ambient occlusion.
const frameTarget=new T.WebGLRenderTarget(1,1,{samples:4});
frameTarget.depthTexture=new T.DepthTexture(1,1);
const postScene=new T.Scene(),screenCam=new T.OrthographicCamera(-1,1,1,-1,0,1);
const grade=new T.ShaderMaterial({
  uniforms:{rgb:{value:frameTarget.texture},zMap:{value:frameTarget.depthTexture},
    invP:{value:camera.projectionMatrixInverse},size:uniforms.viewport},
  vertexShader:`varying vec2 st;void main(){st=uv;gl_Position=vec4(position.xy,0.,1.);}`,
  fragmentShader:`
  varying vec2 st;
  uniform sampler2D rgb,zMap;
  uniform mat4 invP;
  uniform vec2 size;
  vec3 positionAt(vec2 uv){
    float d=texture2D(zMap,uv).x;
    vec4 v=invP*vec4(uv*2.-1.,d*2.-1.,1.);
    return v.xyz/v.w;
  }
  void main(){
    vec3 p=positionAt(st);
    vec2 px=1./size;
    vec3 r=positionAt(st+vec2(px.x,0.))-p,l=p-positionAt(st-vec2(px.x,0.));
    vec3 t=positionAt(st+vec2(0.,px.y))-p,b=p-positionAt(st-vec2(0.,px.y));
    vec3 n=normalize(cross(abs(r.z)<abs(l.z)?r:l,abs(t.z)<abs(b.z)?t:b));
    float radius=clamp(.76/(-p.z*invP[1][1]),.014,.23);
    float occ=0.;
    vec3 halo=vec3(0.);
    float angle=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.005838))))*1.7;
    vec2 dir=vec2(cos(angle),sin(angle));
    for(int i=0;i<20;i++){
      dir=mat2(-.737,.676,-.676,-.737)*dir;
      float f=(float(i)+.5)/20.;
      vec2 axis=dir*vec2(size.y/size.x,1.);
      vec3 v=positionAt(st+axis*radius*(.05+.95*f*f))-p;
      float d=length(v);
      occ+=max(dot(v,n)/max(d,.0001)-.08,0.)*(1.-smoothstep(.15,1.55,d));
      vec3 nearby=texture2D(rgb,st+axis*(.002+.043*f*f)).rgb;
      halo+=max(nearby-.79,0.);
    }
    vec3 c=texture2D(rgb,st).rgb;
    c*=exp(-occ*.087);
    c+=halo*.024;
    c=(c-.45)*1.11+.46;
    c=mix(vec3(dot(c,vec3(.2126,.7152,.0722))),c,1.04);
    c*=vec3(1.014,1.,.983);
    c*=1.04-.33*dot(st-.5,st-.5);
    gl_FragColor=vec4(c,1.);
  }`
});
postScene.add(new T.Mesh(new T.PlaneGeometry(2,2),grade));


const flipZ=new T.Matrix4().makeScale(1,1,-1), flipY=new T.Matrix4().makeScale(1,-1,1);
// Capture a local reflection probe at rest. Refresh only after moving into
// a different bay, and never sample the target while it is being written.
const probeRT=new T.WebGLCubeRenderTarget(192,{generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter});
const probe=new T.CubeCamera(.10,420,probeRT);
function drawWorld(){
  camera.updateMatrixWorld();
  // Reflect both the eye and the basis, preserving Go1 roll. Floor shader flips screen Y.
  mirror.copy(camera);
  mirror.matrix.multiplyMatrices(flipZ,camera.matrixWorld).multiply(flipY);
  mirror.matrix.decompose(mirror.position,mirror.quaternion,mirror.scale);
  slab.visible=false;uniforms.reflected.value=null;
  if(!uniforms.hasProbe.value||probe.position.distanceTo(camera.position)>12){
    uniforms.hasProbe.value=false;uniforms.panorama.value=null;
    probe.position.copy(camera.position);probe.update(renderer,scene);
    uniforms.panorama.value=probeRT.texture;uniforms.hasProbe.value=true;
  }
  renderer.setRenderTarget(reflection);renderer.render(scene,mirror);
  slab.visible=true;uniforms.reflected.value=reflection.texture;
  renderer.setRenderTarget(frameTarget);renderer.render(scene,camera);
  renderer.setRenderTarget(null);renderer.render(postScene,screenCam);
}
