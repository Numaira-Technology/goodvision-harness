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
// Project the recorded luminaires onto a continuous spill map. No separate
// grid of hard-coded island locations, screen radii or room dimensions.
function spillMap(){
  return paint(2048,1024,g=>{
    g.fillStyle='black';g.fillRect(0,0,2048,1024);
    const sx=2048/boundsXY.z,sy=1024/boundsXY.w;
    g.setTransform(sx,0,0,-sy,-boundsXY.x*sx,1024+boundsXY.y*sy);
    g.globalCompositeOperation='lighter';
    for(const p of layout.parts){
      if(p.class!=='luminaire'||!layout.materials[p.material].glow.some(v=>v>0))continue;
      const [x,y,z]=p.pos,r=max(2,z*1.25);
      const gradient=g.createRadialGradient(x,y,0,x,y,r);
      gradient.addColorStop(0,z<6?'#404040':'#020202');
      gradient.addColorStop(1,'#000');
      g.fillStyle=gradient;g.fillRect(x-r,y-r,2*r,2*r);
    }
  });
}
const uniforms={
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
uniform int kind;
varying vec3 p,n,base;
varying vec2 tex;
void main(){
  mat4 m=modelMatrix;
  base=color;
  #ifdef USE_INSTANCING
    m=m*instanceMatrix;
    base*=instanceColor;
  #endif
  p=(m*vec4(position,1.)).xyz;
  n=normalize(transpose(inverse(mat3(m)))*normal);
  tex=uv;
  if(kind==5)tex=vec2(normal.y<-.99?mix(screenU.x,screenU.y,position.x+.5):screenU.x,position.z+.5);
  gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);
}`;
const frag=`
varying vec3 p,n,base;
varying vec2 tex;
uniform sampler2D granite,polish,relief;
uniform bool textured;
uniform vec2 scaleUV;
uniform vec4 boundsXY;
uniform sampler2D spill;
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
  float strip=texture2D(spill,planUV).r;
  float well=strip*smoothstep(12.,18.,p.z);
  float a=texture2D(contact,planUV).r;
  float ao=mix(.48+.52*a,1.,smoothstep(0.,1.3,p.z));
  float edge=pow(1.-nv,4.);
  float hemi=.48+.18*N.z+.22*dot(N,normalize(vec3(-.35,-sign(p.y-atriumY),.2)));
  float bounce=(.83+.56*atrium+.42*curb+.7*well)*hemi;
  bounce+=.82*strip*(1.-smoothstep(2.7,3.6,p.z));
  bounce*=.74+.26*smoothstep(.0,.55,p.z);
  bounce+=.69*atrium*smoothstep(9.,20.,p.z)*(.35+.65*facing);

  vec3 albedo=base;
  vec2 uv=p.xy+p.z*vec2(.37,.93);
  float grit=noise2(uv*230.);
  if(kind==1){
    float grainX=noise2(vec2(p.x*370.+p.z*4.,p.y*6.));
    albedo*=.72+.42*grainX;
  }
  if(kind==2)albedo*=.78+.24*grit+.14*noise2(uv*14.);
  vec3 lit=albedo*((vec3(.94,.965,1.)*bounce+vec3(1.,.82,.69)*.075)*ao+vec3(1.,.9,.76)*light*1.45);
  lit+=vec3(.05,.065,.08)*edge;
  if(kind==3){
    float env=smoothstep(-.25,.75,R.z);
    float brush=noise2(vec2(uv.x*12.,p.z*900.));
    float glint=pow(abs(sin(atan(R.y,R.x)*4.)),18.);
    lit=base*(.115+.34*env+.18*glint+.19*edge+.09*brush);
    lit+=vec3(.78,.84,.97)*pow(max(0.,dot(normalize(vec3(.32,-.72,.42)),R)),22.)*.67;
    lit+=vec3(.94,.82,.73)*exp(-abs(R.z-.44)*24.)*.18;
  }
  if(kind==4)lit=base*gain*2.4;
  if(kind==5)lit=pow(texture2D(imageMap,tex).rgb,vec3(2.2))*gain+.013;
  if(kind==6){
    float clouds=noise2(uv*.11)+.4*noise2(uv*.33);
    lit=mix(vec3(.72,1.64,3.1),vec3(2.3,2.45,2.6),smoothstep(.28,1.23,clouds))*(1.85+.4*abs(eye.z));
  }
  if(kind==7){
    lit*=.96+.21*well+.11*cos(p.y*.2);
    lit*=1.-.135*joint(p.xy/vec2(4.,6.));
    lit+=vec3(.17,.145,.11)*well;
  }
  if(kind==8){
    lit=vec3(.095,.225,.22)+vec3(.4,.45,.5)*(edge+.22*abs(R.z));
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
    float cloud=noise2(p.xy*1.6)*.09+noise2(p.xy*13.)*.075;
    float v=.29+cloud+.14*(fleck-.5)+.046*(noise2(floor(tile))-.5);
    v*=1.-.32*joint(tile);
    vec3 stone=vec3(1.02,1.,.99)*v*(.42+.31*atrium+.1*strip+.52*curb+light*.55);
    stone+=vec3(.12,.15,.18)*exp(-abs(p.y)*.03);
    vec2 ripple=texture2D(grain,p.xy*.012).rg-.5;
    vec2 st=vec2(gl_FragCoord.x/viewport.x,1.-gl_FragCoord.y/viewport.y);
    float rough=.1;
    if(textured){
      vec2 coord=p.xy*scaleUV;
      vec3 diffuse=pow(texture2D(granite,coord).rgb,vec3(2.2));
      rough=texture2D(polish,coord).r;
      vec2 normalXY=texture2D(relief,coord).xy*2.-1.;
      stone*=diffuse*1.94;
      st+=normalXY*.009;
    }
    float blur=clamp(.3+dist*.022+rough*6.+fleck*.3,.44,2.75);
    vec3 refl=textureLod(reflected,st+ripple*.0022,blur).rgb;
    float fres=.11+.55*pow(1.-nv,3.3);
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
    if(!screens.has(key))screens.set(key,material(5,1.38,texture(key)));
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
  if(geo===cube && shader===mat && ['checkin_counter','kiosk','monitor'].includes(part.class)){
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
      occ+=max(dot(v,n)/max(d,.0001)-.08,0.)*(1.-smoothstep(.15,1.85,d));
      vec3 nearby=texture2D(rgb,st+axis*(.002+.043*f*f)).rgb;
      halo+=max(nearby-.79,0.);
    }
    vec3 c=texture2D(rgb,st).rgb;
    c*=exp(-occ*.073);
    c+=halo*.042;
    c=(c-.45)*1.16+.46;
    c=mix(vec3(dot(c,vec3(.2126,.7152,.0722))),c,1.09);
    c*=vec3(1.014,1.,.983);
    c*=1.03-.34*dot(st-.5,st-.5);
    gl_FragColor=vec4(c,1.);
  }`
});
postScene.add(new T.Mesh(new T.PlaneGeometry(2,2),grade));


const flipZ=new T.Matrix4().makeScale(1,1,-1), flipY=new T.Matrix4().makeScale(1,-1,1);
function drawWorld(){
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
