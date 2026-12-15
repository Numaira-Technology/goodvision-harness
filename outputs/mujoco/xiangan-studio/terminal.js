// Independent architectural study. Metres, Z up. The central skylight follows X.
const T=THREE, $=q=>document.querySelector(q), view=$('#view'), map=$('#map');
const renderer=new T.WebGLRenderer({canvas:view,antialias:true,powerPreference:'high-performance'});
const scene=new T.Scene(), camera=new T.PerspectiveCamera(68,1,.055,420);
const mirror=camera.clone(), reflection=new T.WebGLRenderTarget(1,1,{generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter});
const {PI,sin,cos,abs,sqrt,pow,max,min}=Math, TAU=2*PI, rad=PI/180;
const V=(...v)=>new T.Vector3(...v);
let seed=1907;
const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
const sides=[-1,1], axes=[-80,-48,-16,16,48,80];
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
const blockers=[];
function block(x,y,w,d=w){blockers.push({x,y,w,d})}
function shadeMap(){
  return paint(4096,2048,g=>{
    g.fillStyle='white';g.fillRect(0,0,4096,2048);
    g.setTransform(16,0,0,-16,2048,640);
    for(const {x,y,w,d} of blockers){
      for(let i=1;i<=9;i++){
        const e=i*.12;
        g.fillStyle='rgba(0,0,0,'+(.145/i**.58)+')';
        g.beginPath();g.roundRect(x-w/2-e,y-d/2-e,w+2*e,d+2*e,e);g.fill();
      }
    }
  });
}
function stoneMap(name){
  const tex=new T.Texture(document.getElementById('stone-'+name));
  tex.wrapS=tex.wrapT=T.RepeatWrapping;tex.anisotropy=8;tex.needsUpdate=true;
  return {value:tex};
}
const uniforms={granite:stoneMap('rgb'),relief:stoneMap('normal'),polish:stoneMap('roughness'),grain:{value:grain},reflected:{value:null},contact:{value:null},
  viewport:{value:new T.Vector2()},sunDepth:{value:null},sunVP:{value:new T.Matrix4()}};
const vert=`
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
  gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);
}`;
const frag=`
varying vec3 p,n,base;
varying vec2 tex;
uniform sampler2D granite,relief,polish;
uniform sampler2D grain,reflected,contact,sunDepth,imageMap;
uniform mat4 sunVP;
uniform vec2 viewport;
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
  vec3 sun=normalize(vec3(-.42,.28,1.));
  float facing=max(0.,dot(N,sun));
  float light=facing>0.?sunlight()*facing:0.;
  float atrium=exp(-pow(abs(p.y)*.061,2.));
  float curb=exp(-abs(p.y+86.)*.105);
  float strip=exp(-pow(abs(mod(p.x+8.,16.)-8.)*.33,2.));
  float well=strip*smoothstep(12.,18.,p.z)*smoothstep(14.,28.,abs(p.y));
  float a=texture2D(contact,(p.xy+vec2(128.,88.))/vec2(256.,128.)).r;
  float ao=mix(a,1.,smoothstep(0.,1.3,p.z));
  float h=clamp(p.z*.05,0.,1.);
  float edge=pow(1.-nv,4.);
  float hemi=.46+.20*N.z+.27*dot(N,normalize(vec3(-.35,-sign(p.y),.2)));
  float bounce=(.69+.56*atrium+.42*curb+.7*well)*hemi;
  float centre=abs(mod(p.x,32.)-16.);
  float ring=length(vec2(centre,max(abs(p.y+54.)-10.,0.)));
  if(p.z<3.4){
    bounce+=.52*exp(-pow(abs(ring-5.6)*.56,2.))+.26*exp(-pow(abs(ring-2.75)*1.3,2.));
    bounce*=.74+.26*smoothstep(.0,.55,p.z);
  }
  bounce+=.69*atrium*smoothstep(9.,20.,p.z)*(.35+.65*facing);
  bounce*=1.-.44*smoothstep(24.,34.,p.y);
  if(p.y>24.&&p.z<5.65)bounce+=.48*exp(-abs(5.6-p.z)*.85)*pow(.5+.5*cos(p.x*1.57),2.);

  vec3 albedo=base;
  vec2 uv=p.xy+p.z*vec2(.37,.93);
  float grit=noise2(uv*230.);
  // Cooler diffuse light from the roof slots. Low-angle warm spill from the counters.
  float nose=length(vec2(centre,p.y+64.));
  float taskLight=exp(-pow((abs(ring-5.75)*.62),2.));
  float apron=1.-smoothstep(6.2,7.3,ring);
  float occlusion=apron*(1.-smoothstep(2.96,3.16,p.z));
  bounce*=1.-.40*occlusion;
  bounce+=occlusion*(.29*taskLight+.19*exp(-abs(nose-3.55)));
  bounce+=.18*max(0.,-N.z)*smoothstep(2.7,3.1,p.z)*(1.-smoothstep(3.1,3.4,p.z));
  if(p.z>4.6&&p.z<16.1&&N.z<-.95){
    float band=abs(mod(p.x+8.,16.)-8.);
    bounce+=.16*exp(-abs(band-2.)*1.65);
  }
  if(kind==1){
    float grainX=noise2(vec2(p.x*370.+p.z*4.,p.y*6.));
    float veins=noise2(vec2(p.x*34.+sin(uv.y*5.+uv.x)*.69,p.z*1.21+p.y*.33));
    albedo*=.72+.22*grainX+.23*veins;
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
  if(kind==5){
    vec2 unit=tex*vec2(textureSize(imageMap,0));
    float pixels=1.-smoothstep(.45,1.42,length(fwidth(unit)));
    lit=pow(texture2D(imageMap,tex).rgb,vec3(2.2))*gain+.007;
    lit*=1.-pixels*(.12*joint(unit)+.09*joint(unit/32.));
    lit+=edge*vec3(.06,.09,.12);
  }
  if(kind==6){
    float clouds=noise2(uv*.11)+.4*noise2(uv*.33);
    lit=mix(vec3(.72,1.64,3.1),vec3(2.3,2.45,2.6),smoothstep(.28,1.23,clouds))*(1.85+.4*abs(eye.z));
  }
  if(kind==6 && p.z<16.8){
    float az=abs(p.x)>115.?p.y:p.x;
    float ridge=2.8+1.9*sin(az*.123)+.58*sin(az*.26+1.)+.27*sin(az*.7)+noise2(uv*2.)*.15;
    lit=mix(vec3(.41,.59,.68),vec3(1.62,1.96,2.43),smoothstep(ridge-.04,ridge+.04,p.z));
    lit=mix(vec3(.24,.34,.36),lit,smoothstep(.85,1.18,p.z));
  }
  if(kind==7){
    lit*=.96+.21*well+.11*cos(p.y*.2);
    lit*=1.-.135*joint(p.xy/vec2(4.,6.));
    lit+=vec3(.17,.145,.11)*well;
  }
  if(kind==8){
    lit=vec3(.095,.225,.22)+vec3(.4,.45,.5)*(edge+.22*abs(R.z));
    if(abs(p.x)>103.||p.y< -87.)lit+=vec3(.25,.3,.38)*smoothstep(.04,.26,abs(R.z));
  }
  if(kind==9){
    vec2 tile=p.xy/1.2;
    vec2 coord=p.xy/4.8;
    vec3 mineral=pow(texture2D(granite,coord).rgb,vec3(2.2));
    vec2 normalXY=texture2D(relief,coord).rg*2.-1.;
    float rough=texture2D(polish,coord).r;
    float variation=noise2(floor(tile)*7.);
    float cloud=noise2(p.xy*.74)+.37*noise2(p.xy*6.);
    float v=.919+.066*cloud+.12*(variation-.5);
    v*=1.-.225*joint(tile);
    vec3 stone=mineral*v*(.288+.26*atrium+.084*strip+.48*curb+light*.6);
    stone*=1.-.28*apron;
    stone+=vec3(.025,.022,.018)*taskLight+vec3(.085,.098,.129)*exp(-abs(p.y+88.)*.063);
    vec2 ripple=texture2D(grain,p.xy*.015).rg-.5;
    vec2 st=vec2(gl_FragCoord.x/viewport.x,1.-gl_FragCoord.y/viewport.y);
    float blur=clamp(.3+dist*.022+rough*6.+.3*variation,.44,2.75);
    vec3 refl=textureLod(reflected,st+ripple*.0016+normalXY*.006,blur).rgb;
    float fres=.11+.55*pow(1.-nv,3.3);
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
const white=0xf4f2ed, ink=0x222830, silver=0xb6bdc2, brass=0xc69763;
const mat=material(),wood=material(1),stone=material(2),metal=material(3),
  led=material(4,2.4),sky=material(6),ceiling=material(7),glass=material(8),floor=material(9);
const cube=new T.BoxGeometry(),cylinder=new T.CylinderGeometry(1,1,1,24).rotateX(PI/2),
  round=new T.CylinderGeometry(1,1,1,96).rotateX(PI/2),orb=new T.SphereGeometry(1,10,8),plane=new T.PlaneGeometry();
const batches=new Map();
function add(geo,m,c,pos,scale,q=new T.Quaternion()){
  const key=geo.id+':'+m.id;
  if(!batches.has(key))batches.set(key,{geo,m,items:[]});
  batches.get(key).items.push([new T.Matrix4().compose(pos,q,scale),new T.Color(c)]);
}
function submit(){
  for(const {geo,m,items} of batches.values()){
    if(!geo.hasAttribute('color'))geo.setAttribute('color',new T.BufferAttribute(new Float32Array(geo.attributes.position.count*3).fill(1),3));
    const mesh=new T.InstancedMesh(geo,m,items.length);
    items.forEach(([t,c],i)=>{mesh.setMatrixAt(i,t);mesh.setColorAt(i,c)});
    mesh.castShadow=![glass,sky,led,floor].includes(m);scene.add(mesh);
  }
  batches.clear();
}
const Z=V(0,0,1),rot=a=>new T.Quaternion().setFromAxisAngle(Z,a);
function box(x,y,z,w,d,h,c=white,m=mat,yaw=0){add(cube,m,c,V(x,y,z),V(w,d,h),rot(yaw))}
function disc(x,y,z,r,h,c=white,m=mat){add(r>.3?round:cylinder,m,c,V(x,y,z),V(r,r,h))}
function span(a,b,w,d,c=white,m=mat,tube=false){
  const dir=b.clone().sub(a),len=dir.length();
  const q=new T.Quaternion().setFromUnitVectors(Z,dir.normalize());
  add(tube?cylinder:cube,m,c,a.clone().lerp(b,.5),V(w,d,len),q);
}
function rod(a,b,r,c=white,m=mat){span(a,b,r,r,c,m,true)}
function panel(x,y,z,w,h,m,yaw=0){
  const q=rot(yaw).multiply(new T.Quaternion().setFromAxisAngle(V(1,0,0),PI/2));
  add(plane,m,white,V(x,y,z),V(w,h,1),q);
}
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
// The gunwale dips at each branching column. A bowed section runs to the keel.
const rim=x=>11.1+3.15*cos(PI*x/16), width=x=>15.3-3.1*(x/105)**4;
function branch(x,y,side,dx,dy,z){
  const path=new T.CubicBezierCurve3(V(x,y,4.2),V(x,y,6.4),V(x+dx*.44,y+dy*.35,6.45),V(x+dx,y+dy,z));
  surface(18,18,(u,t)=>{
    const a=u*TAU, tangent=path.getTangent(t),r=.445-.24*t;
    const b=V(1,0,0).cross(tangent).normalize(),d=tangent.clone().cross(b);
    return path.getPoint(t).addScaledVector(b,r*cos(a)).addScaledVector(d,r*sin(a)).toArray()
  },mat,white);
}
function boat(){
  box(0,0,21.55,208,33,.09,white,sky);
  box(0,0,19.88,208,1.04,.8);
  for(let x=-104;x<=104;x+=2)box(x,0,21.23,.075,33,.23,silver,metal);
  for(let i=-10;i<=10;i++)box(0,i*1.6,21.2,208,.082,.22,silver,metal);
  for(let x=-100;x<=100;x+=4){
    box(x,0,19.458,1.34,.26,.055,0xffe5bc,led);
    for(const s of sides)span(V(x,0,19.58),V(x+3.2,s*5,20.85),.22,.23);
  }
  for(const s of sides){
    box(0,s*16,18.75,209,.24,5.5,white,ceiling);
    box(0,s*4.6,20.9,208,.35,.33);
    for(let i=0;i<301;i++){
      const x=(i-150)*.68, y=width(x),z=rim(x),tone=[0xc48747,0xd79e61,0xca8f50,0xe1aa6b][i%4];
      const point=t=>V(x,s*(4.55+(y-4.55)*t+1.2*sin(PI*t)),20.66+(z-20.66)*t-.48*sin(t*PI));
      for(let k=0;k<6;k++)span(point(k/6),point((k+1)/6),.165,.215,tone,wood);
      const a=point(1);
      disc(a.x,a.y,a.z-.055,.072,.08,0xffdc9b,led);
      if(i){
        const b=V(x-.68,s*width(x-.68),rim(x-.68));
        span(a,b,.14,.19,brass,wood);
      }
    }
    for(const x of axes){
      const y=s*(width(x)-.92);
      disc(x,y,2.56,.61,5.12);disc(x,y,.17,.635,.34,silver,metal);block(x,y,1.22);
      for(const t of sides){
        branch(x,y,s,t*6.8,-s*.51,rim(x+t*6.8)+.25);
        branch(x,y,s,t*3.6,-s*7.5,17.25);
        rod(V(x,y,5.5),V(x+t*4.2,s*4.6,20.86),.19);
      }
    }
    for(let i=-6;i<=6;i++){
      const x=i*16,end=s===1?36:88, middle=s*(end+16)/2, length=end-16;
      for(const t of sides){
        box(x+4.95*t,middle,16.15,6.1,length,.3,0xe4e1dd,ceiling);
        box(x+1.92*t,middle,16.39,.12,length,1.04,white);
        box(x+2.05*t,middle,15.95,.043,length,.05,0xffdfa9,led);
      }
      box(x,middle,17.03,3.9,length,.08,white,sky);
      box(x,middle,16.36,.083,length,.55);
      for(let y=16;y<end;y+=.54)box(x,s*y,16.22,3.84,.041,.31,0xdfe5e8);
      for(let y=19;y<end;y+=6){
        for(const t of sides){
          disc(x+5*t,s*y,15.97,.125,.06,ink);
          disc(x+5*t,s*y,15.932,.09,.021,0xffebcc,led);
        }
      }
    }
  }
  for(const x of axes)for(const y of [-78,-57,-36,28]){
    disc(x+.0,y,8,.47,16);disc(x,y,.16,.491,.32,silver,metal);block(x,y,.94);
    disc(x,y,15.88,.68,.2);
  }
}
function curtain(){
  for(const s of sides){
    box(s*104,0,18.8,.25,33,5.6,white,glass);
    box(s*104,-26,8,.25,124,16,white,glass);
    for(let y=-88;y<=36;y+=3)box(s*103.8,y,8,.24,.1,16);
    for(let z=1;z<=16;z+=2.5)box(s*103.8,-26,z,.2,124,.1);
    box(s*117,-25,9,1,180,55,0xd7e6fa,sky);
  }
  box(0,-88,8,208,.2,16,0x9cc2cb,glass);
  for(let x=-104;x<=104;x+=2.6)box(x,-87.8,8,.095,.27,16);
  for(let z=0;z<=16;z+=2.65)box(0,-87.8,z,208,.27,.095);
  box(0,-104,9,260,.5,57,white,sky);
  // The kerb canopy, parapet, glazing fins and distance beyond the curtain wall.
  for(let a=-108;a<=108;a+=8){
    disc(a,-98,4,.23,8);box(a,-97,8,.22,17,.45,0xb2b9be,metal);
    for(const side of sides){
      box(side*111,a,3,.24,.22,6,0x9aa2a1,metal);
      box(side*111,a,5.9,13,.19,.31,silver,metal);
    }
  }
  box(0,-96,8.35,225,16,.17,0xdededa);
  for(const side of sides){
    box(side*110,-26,6.1,12,126,.18,0xd7d2cd);
    box(side*110,-26,-.1,12,126,.2,0xc6c5ba);
    box(side*115,-26,.61,.3,126,1.22,silver);
    for(let y=-88;y<37;y+=2.4)box(side*104.3,y,2.28,.07,.05,4.55,silver,metal);
  }
  box(0,-95,.01,240,16,.06,0x999b9e,stone);
  for(let x=-96;x<=96;x+=16){
    box(x,-86,3.8,7.7,3,.37,silver,metal);
    for(const s of sides)box(x+3.6*s,-86,1.9,.18,3,3.8,ink);
    for(let j=-2;j<=2;j++)box(x+1.6*j,-84.6,1.85,.092,.17,3.7,ink);
    box(x,-84.6,1.4,7.3,.1,.18,silver);
    block(x,-86,7.7,3);
  }
}
// Lit surfaces use original canvas artwork in real UV space.
function text(g,str,x,y,size,color='#fff',weight=600){
  g.font=weight+' '+size+'px "PingFang SC","Microsoft YaHei",sans-serif';g.fillStyle=color;
  g.textAlign='center';g.textBaseline='middle';g.fillText(str,x,y);
}
function sign(w,h,draw,gain=1){return material(5,gain,paint(w,h,draw))}
const banner=sign(2048,256,(g,w,h)=>{
  const sky=g.createLinearGradient(0,0,0,h);sky.addColorStop(0,'#e0f5ff');sky.addColorStop(1,'#7bbde6');
  g.fillStyle=sky;g.fillRect(0,0,w,h);
  for(let j=0;j<5;j++){
    g.fillStyle=['#c6e1f3','#9bd7ea','#5bafd6','#2789c1','#0e64b1'][j];g.beginPath();
    for(let i=0;i<=w;i+=4)g.lineTo(i,141+j*23+26*sin(i/152+j)+13*sin(i/77-j));
    g.lineTo(w,h);g.lineTo(0,h);g.fill();
  }
  text(g,'厦 门 翔 安 国 际 机 场',w/2,75,78,'#124b83');
  text(g,'X I A M E N    X I A N G ’ A N    I N T E R N A T I O N A L    A I R P O R T',w/2,141,23,'#104e80');
});
const flights=sign(512,720,(g,w,h)=>{
  g.fillStyle='#142331';g.fillRect(0,0,w,h);text(g,'出发航班   DEPARTURES',256,31,26,'#f3d385');
  for(let i=0;i<18;i++){
    if(i%2){g.fillStyle='#283b50';g.fillRect(0,58+i*36,w,36)}
    text(g,(10+i%6)+':'+(10+i*5%50)+'     MF '+(8180+i)+'      '+['北京','上海','香港','杭州','成都','深圳'][i%6]+'       '+String.fromCharCode(65+i%6)+(12+i)+'     值机中',256,75+i*36,19,'#c7e9ff');
  }
});
const guide=sign(1536,256,(g,w,h)=>{
  g.fillStyle='#0c191c';g.fillRect(0,0,w,h);
  for(const [i,t,en] of [[0,'国内出发','Domestic departures'],[1,'安检','Security check'],[2,'国际出发','International departures']]){
    text(g,['↖','↑','↗'][i],65+512*i,124,92,'#e1fb6e');
    text(g,t,306+i*512,91,58);text(g,en,306+i*512,173,27,'#d9e4e5');
  }
});
const kiosk=sign(512,384,(g,w,h)=>{
  g.fillStyle='#1e539d';g.fillRect(0,0,w,h);text(g,'自助值机',256,92,40);text(g,'SELF CHECK-IN',256,144,20);
  for(let i=0;i<3;i++){g.fillStyle='#d6f3ff';g.fillRect(25+i*158,209,145,95);text(g,['值机','行李','查询'][i],98+i*158,257,28,'#1554a1')}
});
const kit=makeIslandKit();
// Capsule perimeter, constant-speed around each semicircle for continuous LED text.
function island(x,letter){
  const r=6.55,front=-64,back=-44,len=back-front,total=2*(len+PI*r);
  function path(t,R){
    let u=((t+PI*r/(2*total)-1/16)%1)*total;
    if(u<PI*r)return [x-R*cos(u/r),front-R*sin(u/r)];
    u-=PI*r;if(u<len)return [x+R,front+u];
    u-=len;if(u<PI*r)return [x+R*cos(u/r),back+R*sin(u/r)];
    return [x-R,back-(u-PI*r)];
  }
  function wrap(R,z,h,m,c){surface(320,1,(u,v)=>[...path(u,R),z+h*v],m,c)}
  function lip(z,r0,r1,m,c){surface(320,1,(u,v)=>[...path(u,r0+v*(r1-r0)),z],m,c)}
  wrap(r,3.38,.94,kit.artwork(letter));wrap(r+.025,4.32,.215,metal,0x757981);
  wrap(r+.048,3.30,.08,metal,ink);wrap(r+.072,3.03,.27,mat,white);
  wrap(r+.074,3.094,.021,metal,0x666565);
  wrap(r+.049,3.228,.021,led,0xffe7c2);
  wrap(r+.031,4.483,.052,mat,white);
  wrap(r+.033,4.338,.032,metal,ink);
  lip(3.03,.02,r+.072,mat,white);
  wrap(5.82,3.02,.015,metal,0xbdbcbc);
  lip(3.018,5.78,5.82,metal,0xa4a7ab);
  lip(4.54,r+.04,.02,metal,silver);
  for(let i=0;i<56;i++){
    const [a,b]=path(i/56,6.08);
    disc(a,b,3.013,.096,.036,ink);disc(a,b,2.992,.069,.018,0xffeacb,led);
    if(i%2===0){
      const [u,v]=path(i/56,4.8);
      disc(u,v,3.016,.21,.03,0xbfc1be,metal);
      disc(u,v,3.002,.179,.02,0xfff1d9,led);
    }
    const [u,v]=path(i/56,6.582);
    const [l,k]=path((i+.8)/56,6.582);
    span(V(u,v,4.41),V(l,k,4.41),.031,.089,ink,metal);
  }
  const tag=sign(256,256,(g,w,h)=>{g.fillStyle='#091013';g.fillRect(0,0,w,h);text(g,letter,128,138,199,'#beff56')});
  box(x,-68.9,5.36,1.65,1.65,1.65,ink);
  for(let i=0;i<4;i++)panel(x+.829*sin(i*PI/2),-68.9-.829*cos(i*PI/2),5.36,1.62,1.62,tag,i*PI/2);
  for(const y of [-64,-50,-42]){
    disc(x,y,10.22,.235,11.39);disc(x,y,4.56,.273,.12,silver,metal);
  }
  kit.desk(x,front,letter);
  for(const s of sides){
    const count=s===1?11:12;
    for(let j=0;j<count;j++)kit.counter(x,-60.25+1.97*j,s,j+(s===1?13:1),letter);
    for(let j=0;j<4;j++)kit.terminal(x+s*(5.66+1.13*j),-63.1);
    for(let k=0;k<3;k++){
      const a=x+s*(5.1+k*1.65);
      for(let j=0;j<7;j++){
        const y=-60+j*3;
        disc(a,y,.032,.17,.064,silver,metal);disc(a,y,.48,.032,.92,silver,metal);disc(a,y,.91,.05,.16,ink);
        if(j<6)box(a,y+1.5,.92,.025,3,.06,0x173961);
      }
      block(a,-51,.07,18);
    }
    const post=x+s*9.76;
    box(post,-63.15,1.31,.79,.19,2.62,ink);panel(post,-63.251,1.42,.73,1.94,flights);
    box(post,-63.15,.036,.96,.63,.072,0x686966,metal);block(post,-63.15,.94,.6);
  }
  block(x,-49.28,8.68,23.65);
}
function garden(x,y){
  disc(x,y,.21,2.2,.42);disc(x,y,.438,2.13,.03,0x564339);block(x,y,4.35);
  for(let j=0;j<54;j++){
    const a=random()*TAU,r=sqrt(random())*1.9;
    const pos=V(x+r*cos(a),y+r*sin(a),.43);
    const l=.26+random()*.42;
    add(orb,stone,[0x47642d,0x47642f,0x24492a,0x628138][j%4],pos,V(.31,.32,l),rot(a));
  }
  for(let j=0;j<3;j++){
    const root=V(x+.84*cos(j*2.1),y+.84*sin(j*2.1),.3),tip=root.clone().add(V(.3*cos(j*2),.3*sin(j*2),2.4+random()*2));
    rod(root,tip,.085,0x735432,wood);
    for(let k=0;k<12;k++){
      const a=k*2.4+j,reach=1+random(),lift=.55+random(),direction=V(cos(a),sin(a),0);
      const point=t=>tip.clone().addScaledVector(direction,t*reach).addScaledVector(Z,lift*sin(2.45*t)-t*.5);
      for(let n=0;n<6;n++)rod(point(n/6),point((n+1)/6),.013,0x5e7a3a);
      for(let n=1;n<=14;n++)for(const s of sides){
        const start=point(n/15),end=start.clone().addScaledVector(direction,.28).addScaledVector(V(-sin(a),cos(a),-.64),.34*sin(PI*n/17)*s).addScaledVector(Z,-.26);
        span(start,end,.049,.012,[0x38622a,0x598437,0x325521][n%3]);
      }
    }
  }
}
function gallery(){
  box(0,36,8,208,.5,16,0x716351,stone);
  for(const s of sides)box(57.46*s,26.06,2.73,93.01,.11,5.46,0xa69988,stone);
  for(const s of sides)box(10.51*s,26.35,2.75,1.08,.82,5.5,0xb4a997,stone);
  box(0,35,.94,21,.15,1.88,0x253340);
  box(0,28.2,3.42,23,6,.27,0x423c33);
  for(let i=-5;i<=5;i++){
    box(i*1.9,28,3.26,.08,5.6,.055,0xffefc9,led);
    box(i*1.9,28,1.42,1.87,.046,2.8,0x8bcbde,glass);
    box(i*1.9,27.91,1.35,1.88,.042,.13,silver,metal);
    box(i*1.9,24.64,1.18,.29,.27,.38,ink);
    box(i*1.9,24.49,1.18,.16,.025,.17,0x94ffd7,led);
    box(i*1.9,24.08,.46,.18,.02,.43,ink);
  }
  box(0,31,5.7,208,10,.54,0xdecab5,stone);
  for(let i=-103;i<=103;i+=2)for(let j=0;j<9;j++){
    let x=i+(j%2),y=26.363;
    if(abs(x)<11)continue;
    if(abs(x)===11)x+=Math.sign(x)*.02;
    box(x,y,.302+j*.605,1.99,.75,.596,[0xcabca6,0xd0c4ae,0xb7a890,0xd7cbb9][Math.floor(random()*4)],stone);
  }
  for(let x=-104;x<=104;x+=2)box(x,26,6.56,.045,.045,1.24,silver,metal);
  box(0,25.88,5.79,208,.16,.093,0xffe3ac,led);box(0,26,6.56,208,.045,1.17,0x92bdc4,glass);box(0,26,7.19,208,.08,.09,silver,metal);
  for(let i=-6;i<=6;i++){
    const x=i*16;
    box(x,31,7.74,14,.3,3.48,0x453325);box(x,29,9.66,14.8,5.2,.31,0x4a3d38);
    box(x,26.4,9.57,14.8,.12,.083,0xffdaa0,led);
    box(x,26.37,9.77,14.8,.16,.1,brass,wood);
    for(const s of sides)box(x+6.6*s,27,7.75,.23,.24,3.5,brass,wood);
    for(let k=-2;k<=2;k++)box(x+k*2.65,29,9.47,.14,4.9,.14,brass,wood);
    for(let j=-6;j<=6;j++){
      box(x+j,30.75,7.72,.09,.18,3.49,brass,wood);
      box(x+j,30.68,9,.7,.045,.08,0xffd48a,led);
    }
  }
  box(0,25.9,5.25,23,.48,3.14,ink);panel(0,25.645,5.25,22.86,3.016,banner);
  for(let i=-5;i<=5;i++){
    const x=i*1.9;
    box(x,27,1.6,.16,1,3.2,ink);box(x,25,.51,.32,1.8,1.02,silver,metal);block(x,25,.32,1.8);
    box(x,24.08,.91,.21,.05,.064,0x58ffb2,led);
  }
  for(const s of sides){
    const x=24*s,y=19;
    box(x,y,4.1,3.8,3.8,8.2,0x6ba9b7,glass);
    for(const t of sides){
      box(x+t*1.37,y,4,.14,.22,8,ink);
      box(x+t*.56,y-1.9,1.41,1.09,.12,2.82,silver,metal);
      box(x+t*.56,y-1.97,1.56,.8,.04,1.46,ink);
    }
    for(let j=-3;j<=3;j++)disc(x+j*.17,y,6,.013,4,ink);
    box(x,y,2,2.76,2.77,3.7,0x87aab3,glass);box(x,y-1.96,3.26,2.37,.1,.46,ink);
    box(x,y-2.02,3.27,.3,.03,.12,0x87ffc3,led);block(x,y,3.8);
    for(const a of sides)for(const b of sides)box(x+a*1.9,y+b*1.9,4.1,.16,.16,8.2,silver,metal);
    for(let z=0;z<=8;z+=2)box(x,y,z,3.94,3.94,.13,silver,metal);
    garden(16*s,21);garden(48*s,-36);garden(16*s,-77);
  }
  for(let x=-64;x<=64;x+=32){
    box(x,-34,4.1,7.2,.21,1.29,ink);
    panel(x,-34.109,4.1,7.07,1.18,guide);
    for(const s of sides)disc(x+2.54*s,-34,10.36,.028,11.4,ink);
  }
}
function layer(name,build){
  const offset=scene.children.length;build();submit();
  for(const mesh of scene.children.slice(offset))mesh.userData.section=name;
}
layer('Skylight',boat);layer('Facade',curtain);
axes.forEach((x,i)=>layer('CheckIn_'+ 'ABCDEF'[i],()=>island(x,'ABCDEF'[i])));
layer('Gallery',gallery);
box(0,-26,-.11,208,124,.22,white,floor);
submit();uniforms.contact.value=shadeMap();
// One static directional depth pass for all sun patches, including the slatted roof.
const depth=new T.WebGLRenderTarget(4096,3072);
depth.depthTexture=new T.DepthTexture(4096,3072);
const ortho=new T.OrthographicCamera(-116,116,109,-109,1,360);
ortho.up.copy(Z);ortho.position.set(-65,-26+43.4,155);ortho.lookAt(0,-26,0);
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

const views=[
  ['龙舟天窗',0,-30,0,10,66],
  ['树形柱',-28,-6,81,18,74],
  ['值机大厅',2,-80,10,7,65],
  ['F 值机岛',70,-77,30,6,54],
  ['中央景观',-9,3,17,8,68],
  ['服务台',80,-76.8,0,3,56],
  ['柜台细节',87.35,-61.85,-44,-1,57]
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
  return abs(a)<103.3&&b>-87.4&&b<25.55&&!blockers.some(o=>abs(a-o.x)<o.w*.5+.24&&abs(b-o.y)<o.d*.5+.24);
}
function plan(){
  const g=map.getContext('2d');g.setTransform(1,0,0,1,0,0);g.clearRect(0,0,620,306);
  g.setTransform(2.5,0,0,-2.5,310,72);
  g.fillStyle='#fff2';g.fillRect(-104,-87,208,113);
  g.fillStyle='#f9bb6155';g.fillRect(-103,-14,206,28);
  axes.forEach(a=>{g.fillStyle='#eee';g.beginPath();g.roundRect(a-6.5,-70,13,32,6.5);g.fill()});
  g.translate(x,y);g.rotate(-yaw);g.fillStyle='#a2f2ff66';g.beginPath();g.moveTo(0,0);g.lineTo(-14,18);g.lineTo(14,18);g.fill();
  g.fillStyle='#7defff';g.beginPath();g.arc(0,0,3,0,TAU);g.fill();
}
map.onclick=e=>{
  const a=(e.offsetX/map.clientWidth*620-310)/2.5,b=(72-e.offsetY/map.clientHeight*306)/2.5;
  if(valid(a,b)){x=a;y=b;dirty=true;nav.querySelector('.active')?.classList.remove('active')}
};
let eyeHeight=1.63;
function changeHeight(){
  eyeHeight=eyeHeight===1.63?.62:1.63;
  $('#height').textContent=eyeHeight.toFixed(2)+' m';dirty=true;
}
$('#height').onclick=changeHeight;
function draw(){
  camera.updateProjectionMatrix();camera.up.copy(Z);camera.position.set(x,y,eyeHeight);
  const dx=sin(yaw)*cos(pitch),dy=cos(yaw)*cos(pitch);
  camera.lookAt(x+dx,y+dy,eyeHeight+sin(pitch));
  mirror.copy(camera);mirror.position.z=-eyeHeight;mirror.lookAt(x+dx,y+dy,-eyeHeight-sin(pitch));
  slab.visible=false;uniforms.reflected.value=null;renderer.setRenderTarget(reflection);renderer.render(scene,mirror);
  slab.visible=true;uniforms.reflected.value=reflection.texture;renderer.setRenderTarget(frameTarget);renderer.render(scene,camera);
  renderer.setRenderTarget(null);renderer.render(postScene,screenCam);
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
draw();loading.hidden=true;requestAnimationFrame(frame);
