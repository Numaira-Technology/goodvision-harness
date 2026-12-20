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
// The USD records the outer roof. The interior study replaces only its
// landside projection, leaving the original instances and robot IDs intact.
// A recorded court and gallery share a single pitched junction.
// Earlier layouts keep the step from the horizontal public roof.
const galleryJoint=layout.court_returns?.[1]?.outer;
const joinedRoof=galleryJoint!=null&&galleryJoint===layout.court_portal?.upper?.start;
function interiorRoof(source,liner){
  if(!liner)return source;
  const parts=[];
  // Span the last metre to the outside roof.
  const deck=source.find(p=>/^ceiling_\d+$/.test(p.name)&&!p.quat[1]&&
    p.pos[1]-p.size[1]<liner.depth&&p.pos[1]+p.size[1]>liner.depth);
  const court=layout.court_returns;
  const spineY=court&&source.find(p=>p.name==='boat_spine')?.pos[1];
  const join=court?court[0].outer-liner.depth:deck?1:0,edge=liner.depth+join;
  for(const p of source){
    const [x,y,z]=p.pos;
    if(court&&z>14&&y>80&&y<126.5&&/^(roof_|vent_)/.test(p.name))continue;
    if(court&&/^ceiling_\d+$/.test(p.name)){
      // The return and the pitched soffit now cover the entire span.
      if(joinedRoof)continue;
      const far=y+p.size[1],start=court[1].outer;
      if(p.quat[1]||far<=start)continue;
      if(y-p.size[1]<start){
        parts.push({...p,pos:[x,(far+start)/2,z],size:[p.size[0],(far-start)/2,p.size[2]]});
        continue;
      }
    }
    // The front court return continues the liner to the timber rim.
    // Its predecessor's infill and end caps otherwise hang below that slope.
    if(spineY!=null&&y>0&&y<spineY&&z>liner.height&&p.name.startsWith('ceiling_oar_'))continue;
    const shoulder=p.name.startsWith('ceiling_oar_')&&p.class==='ceiling'&&
      !p.quat[3]&&p.size[1]>1&&y+p.size[1]>edge;
    if((/^ceiling_\d+$/.test(p.name)||p.name==='skylight_glazing'||shoulder)&&
       !p.quat[1]&&y>0&&y-p.size[1]<edge){
      // A long infill panel can straddle the junction. Keep its far end.
      const far=y+p.size[1];
      if(far>edge+.001)parts.push({...p,pos:[x,(far+edge)/2,z],
        size:[p.size[0],(far-edge)/2,p.size[2]]});
      continue;
    }
    if(z>liner.height&&y>0&&y<liner.depth&&/^(ceiling_oar_|apron_|roof_|vent_)/.test(p.name))continue;
    parts.push(p);
  }
  const tones={'Aluminium aerofoil':liner.aluminium,'Silver edge':[.43,.45,.47],
    'Well cheek':[.21,.228,.243],'Shadow line':[.075,.075,.072],'Shadow reveal':[.091,.092,.097],
    'Pearl':[.621,.588,.56],ceiling:[.856,.826,.791]};
  liner.boxes.forEach(([label,pos,dims,finish,tilt],i)=>{
    const panel=['Apron liner','Apron bead','Apron seam','Recess'].includes(label),pane=label==='Clerestory glass'||label==='Entrance glazing';
    const well=panel?null:liner.wells.find(w=>abs(w.x-pos[0])<=w.half+.01);
    const material='liner_'+finish;
    layout.materials[material]??={rgb:tones[finish]??[1,1,1],opacity:pane ? .2 : 1,
      glow:[0,0,0],maps:{},roughness:.32,metallic:0};
    parts.push({id:'liner-'+i,name:label,material,pos,shape:'box',obstacle:false,
      class:pane?'skylight':panel?'ceiling':'ceiling_slat',size:dims.map(v=>v/2),
      quat:[cos(tilt/2),sin(tilt/2),0,0],liner:true,u:well?[well.x,well.half]:undefined});
  });
  if(deck&&!court){
    const slabs=parts.filter(p=>p.liner&&p.class==='ceiling');
    const start=min(...slabs.map(p=>p.pos[0]-p.size[0]));
    const end=max(...slabs.map(p=>p.pos[0]+p.size[0]));
    parts.push({...slabs[0],name:'Court return',id:'liner-return',
      pos:[(start+end)/2,edge-join/2,liner.height+.1],size:[(end-start)/2,join/2,.1],
      joinHeight:deck.pos[2]-deck.size[2]-liner.height});
  }
  return parts;
}
const visualParts=interiorRoof(layout.parts,layout.apron_liner);
const floorPart=byName.get('floor');
const floorSlabs=layout.parts.filter(p=>p===floorPart||p.name.startsWith('floor_apron_'));
const boundsXY=new T.Vector4(...(layout.floor_bounds??[
  floorPart.pos[0]-floorPart.size[0],floorPart.pos[1]-floorPart.size[1],
  2*floorPart.size[0],2*floorPart.size[1]
]));
const halfWidth=boundsXY.z/2,halfDepth=boundsXY.w/2,
  originX=boundsXY.x+halfWidth,originY=boundsXY.y+halfDepth;
// Oriented slabs (the arched bridge) are tested by their world-axis extent, so
// neighbouring pitched boxes overlap and walking across them never drops off.
const deckBounds=floorSlabs.map(s=>{
  const [w,x,y,z]=s.quat,[a,b,c]=s.size;
  const m=new T.Matrix4().makeRotationFromQuaternion(new T.Quaternion(x,y,z,w).normalize()).elements;
  return [s.pos[0],s.pos[1],abs(m[0])*a+abs(m[4])*b+abs(m[8])*c,abs(m[1])*a+abs(m[5])*b+abs(m[9])*c];
});
function onDeck(x,y){
  return deckBounds.some(([cx,cy,ex,ey])=>abs(x-cx)<=ex&&abs(y-cy)<=ey);
}
const blockers=[];
function block(x,y,w,d=w){blockers.push({x,y,w,d})}
function shadeMap(){
  return paint(4096,2048,g=>{
    g.fillStyle='white';g.fillRect(0,0,4096,2048);
    const sx=4096/boundsXY.z, sy=2048/boundsXY.w;
    g.setTransform(sx,0,0,-sy,-boundsXY.x*sx,2048+boundsXY.y*sy);
    // One footprint per radius. Overlapping pieces of a single fixture
    // block the same ambient light, including posts inside the lift glass.
    for(let i=1;i<=9;i++){
      const e=.052*i+.007*i*i;
      g.fillStyle='rgba(0,0,0,'+(.231/i**.75)+')';
      g.beginPath();
      for(const {x,y,w,d} of blockers)g.roundRect(x-w/2-e,y-d/2-e,w+2*e,d+2*e,e);
      g.fill();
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
// Project glazing through the actual ceiling openings (oars and central
// atrium). Blur at two scales in metres, independent of the camera. Red is
// the reveal around an opening, green is diffuse skylight across the bay.
function roofLight(){
  const density=min(5,2048/max(boundsXY.z,boundsXY.w));
  const W=Math.ceil(boundsXY.z*density),H=Math.ceil(boundsXY.w*density);
  const mask=document.createElement('canvas');mask.width=W;mask.height=H;
  const g=mask.getContext('2d');
  g.setTransform(W/boundsXY.z,0,0,H/boundsXY.w,-boundsXY.x*W/boundsXY.z,-boundsXY.y*H/boundsXY.w);
  for(const kind of ['skylight','ceiling']){
    g.fillStyle=kind==='skylight'?'white':'black';
    for(const part of visualParts){
      if(part.class!==kind||part.shape!=='box')continue;
      const [x,y]=part.pos,[w,h]=part.size,[qw,qx,qy,qz]=part.quat;
      g.save();g.translate(x,y);
      g.rotate(Math.atan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz)));
      // Slightly overlap the opaque panels to seal subpixel seams.
      const pad=kind==='ceiling' ? .45/density : 0;
      g.fillRect(-w-pad,-h-pad,2*(w+pad),2*(h+pad));g.restore();
    }
  }
  for(const [i,panel] of (layout.court_returns||[]).entries()){
    const outer=i?(joinedRoof?layout.court_portal.upper.edge:126.52):layout.apron_liner.depth;
    g.fillStyle='black';g.beginPath();g.moveTo(panel.rows[0][0],outer);
    for(const [x,h,y] of panel.rows)g.lineTo(x,y);
    g.lineTo(panel.rows[panel.rows.length-1][0],outer);g.closePath();g.fill();
  }
  const temp=document.createElement('canvas');temp.width=W;temp.height=H;
  const ctx=temp.getContext('2d',{willReadFrequently:true});
  const rgba=new Uint8Array(4*W*H);
  for(const [channel,radius] of [1.35,6.5].entries()){
    ctx.clearRect(0,0,W,H);
    ctx.filter='blur('+radius*density+'px)';
    ctx.drawImage(mask,0,0);
    const data=ctx.getImageData(0,0,W,H).data;
    for(let i=0;i<data.length;i+=4)rgba[i+channel]=Math.round(data[i]*data[i+3]/255);
  }
  const map=new T.DataTexture(rgba,W,H);
  map.magFilter=map.minFilter=T.LinearFilter;map.needsUpdate=true;
  return map;
}
// The hall records one CCT for all fittings. Use the same approximation
// as Cycles, including when a variation changes the recorded temperature.
const warmth=max(0,min(1,(6500-(layout.spots[0]?.temp??4000))/3000));
// The flat colour field uses the same floor bounds and +Y row order as spillMap.
const wash=layout.ceiling_spill;
const ceilingTint=new T.DataTexture(
  wash?new Uint8Array(wash.rgba):new Uint8Array(4),wash?.width??1,wash?.height??1);
ceilingTint.magFilter=ceilingTint.minFilter=T.LinearFilter;
ceilingTint.needsUpdate=true;
const frontGlass=byName.get('facade_landside')??layout.parts.find(p=>p.class==='glass_facade');
// Cache a filtered occupancy field from the scene solids. Daylight arriving
// from an opening can be screened by the ring, lift, columns or gallery,
// including those behind the camera. No glass, people or reflected images
// are baked into this field. The small contact map handles the last few cm.
function shelterField(){
  const gl=renderer.getContext(),limit=gl.getParameter(gl.MAX_3D_TEXTURE_SIZE);
  const w=min(limit,1024),h=min(limit,512),depth=64;
  const data=new Uint8Array(w*h*depth);
  const dx=boundsXY.z/w,dy=boundsXY.w/h,dz=20/depth;
  const half=.5*max(dx,dy,dz),firstX=boundsXY.x+.5*dx,firstY=boundsXY.y+.5*dy;
  const basis=new T.Matrix4(),rotation=new T.Quaternion();
  const omitted=new Set(['floor','ground','glass_facade','skylight','luminaire','queue_belt','plant']);
  for(const part of visualParts){
    if(omitted.has(part.class)||layout.materials[part.material].opacity<.7)continue;
    const [x,y,z]=part.pos,[rw,rx,ry,rz]=part.quat;
    const cyl=part.shape==='cylinder';
    let [a,b,c]=part.size;
    if(cyl){c=b;b=a}
    if(part.shape==='sphere')b=c=a;
    if(a*b*c<.00063)continue;
    const m=basis.makeRotationFromQuaternion(rotation.set(rx,ry,rz,rw)).elements;
    const span=i=>abs(m[i])*a+abs(m[i+4])*b+abs(m[i+8])*c+half;
    const ex=span(0),ey=span(1),ez=span(2);
    const left=max(0,Math.ceil((x-ex-firstX)/dx)),right=min(w-1,Math.floor((x+ex-firstX)/dx));
    const near=max(0,Math.ceil((y-ey-firstY)/dy)),far=min(h-1,Math.floor((y+ey-firstY)/dy));
    const bottom=max(0,Math.ceil((z-ez)/dz-.5)),top=min(depth-1,Math.floor((z+ez)/dz-.5));
    // A thin continuous soffit is still opaque to the sky. Reduce
    // coverage for details narrower than a voxel in two dimensions.
    const fill=255*min(1.,(a+b+c-max(a,b,c)-min(a,b,c))/half);
    for(let k=bottom;k<=top;k++){
      const r=(k+.5)*dz-z;
      for(let j=near;j<=far;j++){
        const t=firstY+j*dy-y;
        const A=t*m[1]+r*m[2],B=t*m[5]+r*m[6],C=t*m[9]+r*m[10];
        const row=(k*h+j)*w;
        for(let i=left;i<=right;i++){
          const s=firstX+i*dx-x;
          const u=A+s*m[0],v=B+s*m[4],q=C+s*m[8];
          const edge=cyl?Math.sqrt(u*u+v*v)-a:max(abs(u)-a,abs(v)-b);
          const d=max(edge,abs(q)-c);
          if(d>=half)continue;
          data[row+i]=max(data[row+i],fill*min(1.,(half-d)/(half*1.09)));
        }
      }
    }
  }
  const field=new T.Data3DTexture(data,w,h,depth);
  field.format=T.RedFormat;
  field.magFilter=T.LinearFilter;field.minFilter=T.LinearMipmapLinearFilter;
  field.generateMipmaps=true;field.needsUpdate=true;
  return field;
}
const uniforms={
  shelter:{value:shelterField()},
  glassHeight:{value:frontGlass?2*frontGlass.size[2]:0},
  inStoneMirror:{value:false},inLanding:{value:false},landing:{value:new T.Vector4()},landingWeight:{value:0},
  landingImage:{value:null},landingVP:{value:new T.Matrix4()},
  sidePanel:{value:new T.Vector4()},sideWeight:{value:0},sideVP:{value:new T.Matrix4()},
  passengerContact:{value:null},passengerVP:{value:new T.Matrix4()},hasTravellers:{value:false},
  ceilingTint:{value:ceilingTint},roof:{value:roofLight()},
  soffitHeight:{value:layout.apron_liner?.height??18},
  skyPower:{value:max(0,layout.daylight[2]/15000)},
  horizonFill:{value:layout.exterior?.horizon_fill??0},
  paneGain:{value:((layout.exterior?.pane_transmission??.744)/.744)**2},
  stoneTone:{value:layout.exterior?.stone_tone??0},
  roofNeutrality:{value:layout.exterior?.roof_neutrality??0},
  stoneContrast:{value:layout.exterior?.stone_contrast??1},
  stoneRelief:{value:layout.exterior?.stone_relief??1},
  soffitPaint:{value:layout.exterior?.soffit_paint??0},
  daylightReturn:{value:layout.exterior?.daylight_return??0},
  stoneBody:{value:layout.exterior?.stone_body??1},
  stoneIOR:{value:layout.exterior?.stone_ior??1.345},
  lampTint:{value:V(1,1-.19*warmth,1-.38*warmth)},
  panorama:{value:null},hallProbe:{value:null},probeRange:{value:new T.Vector2()},hasProbe:{value:false},
  galleryProbe:{value:null},gallerySpan:{value:new T.Vector4()},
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
attribute float transmittance;
varying float paneAlpha;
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
  tex=uv; optics=finish; paneAlpha=1.-sqrt(transmittance);
  if(kind==5)tex=vec2(normal.y<-.99?mix(screenU.x,screenU.y,position.x+.5):screenU.x,position.z+.5);

  gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);
}`;
const frag=`
varying float paneAlpha;
varying vec3 p,n,base;
varying vec2 tex,optics;
uniform sampler2D granite,polish,relief;
uniform bool inLanding,inStoneMirror;
uniform vec4 landing;
uniform mat4 landingVP;
uniform sampler2D landingImage;
uniform float landingWeight,sideWeight;
uniform mat4 sideVP;
uniform vec4 sidePanel;
uniform sampler2D passengerContact;
uniform mat4 passengerVP;
uniform bool hasTravellers;
float groundShade(){
  if(!hasTravellers)return 1.;
  vec2 st=.5+.5*(passengerVP*vec4(p,1.)).xy;
  float reach=min(min(st.x,st.y),min(1.-st.x,1.-st.y));
  if(reach<.0)return 1.;
  float pin=textureLod(passengerContact,st,.67).r;
  float near=textureLod(passengerContact,st,2.76).g;
  float ambient=textureLod(passengerContact,st,4.38).b;
  float far=textureLod(passengerContact,st,5.12).b;
  // A shoe touching the floor produces a tight dark rim. Occlusion
  // of the luminous entrance extends a softer shadow into the hall.
  vec2 towardGlass=(passengerVP*vec4(0.,-.31,0.,0.)).xy*.5;
  float side=textureLod(passengerContact,st+towardGlass,4.7).b;
  float obscured=1.09*pin+.64*near+.71*ambient+.67*far+.62*side;
  return mix(1.,exp(-obscured),smoothstep(.0,.024,reach));
}
// A traveller also occludes the sky seen from the counter fascia.
// Sample the half-space in front of the receiver at two distances.
// The blue channel includes raised objects, unlike the footprint mask.
float counterShade(vec3 normal){
  if(!hasTravellers||p.z>1.84||abs(normal.z)>.98)return 1.;
  vec2 st=.5+.5*(passengerVP*vec4(p,1.)).xy;
  vec2 stepUV=.5*(passengerVP*vec4(normal.xy,0.,0.)).xy;
  float rim=min(min(st.x,st.y),min(1.-st.x,1.-st.y));
  if(rim<.0)return 1.;
  float front=textureLod(passengerContact,st+.27*stepUV,3.88).b;
  float far=textureLod(passengerContact,st+.55*stepUV,4.94).b;
  float weight=smoothstep(.0,.021,rim)*(1.-smoothstep(1.13,1.84,p.z));
  return exp(-weight*(.73*front+.48*far));
}
uniform bool textured;
uniform vec2 scaleUV;
uniform vec4 boundsXY;
uniform sampler2D spill,ceilingTint,roof;
uniform float skyPower,glassHeight,soffitHeight;
uniform float roofNeutrality,stoneContrast,stoneRelief,soffitPaint,daylightReturn;
uniform float horizonFill,paneGain,stoneTone,stoneBody,stoneIOR;
uniform vec3 lampTint;
uniform samplerCube panorama,hallProbe,galleryProbe;
uniform vec4 gallerySpan;
uniform vec2 probeRange;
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
float sunlight(float incidence){
  vec3 q=(sunVP*vec4(p,1.)).xyz*.5+.5;
  vec2 r=1./vec2(4096.,3072.);
  // For a finite solar disc, the occluders at the skylight cast
  // sharper shadows on column heads than on the distant floor.
  float spread=mix(mix(.83,1.45,smoothstep(14.,18.,soffitHeight)),.48,smoothstep(5.,17.8,p.z));
  float bias=mix(.00062,.00013,smoothstep(.02,.72,incidence));
  float s=0.;
  for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++){
    vec2 coord=q.xy+vec2(float(i),float(j))*r*spread;
    vec2 f=fract(coord/r-.5);
    vec2 lo=(floor(coord/r-.5)+.5)*r;
    float a=texture2D(sunDepth,lo).x,b=texture2D(sunDepth,lo+vec2(r.x,0.)).x;
    float c=texture2D(sunDepth,lo+vec2(0.,r.y)).x,d=texture2D(sunDepth,lo+r).x;
    vec4 pass=step(vec4(q.z-bias),vec4(a,b,c,d));
    s+=mix(mix(pass.x,pass.y,f.x),mix(pass.z,pass.w,f.x),f.y);

  }
  return s/9.;
}
uniform highp sampler3D shelter;
float cover(vec3 start,vec3 stepDir){
  // Widen the sampling footprint with distance from the receiver.
  // Sample the same scene in the camera, floor and lift passes.
  vec3 invExtent=vec3(1./boundsXY.zw,.05);
  vec3 origin=(start-vec3(boundsXY.xy,0.))*invExtent;
  vec3 axis=stepDir*invExtent;
  float near=textureLod(shelter,origin+axis*.45,.31).r;
  float mid=textureLod(shelter,origin+axis*1.04,1.24).r;
  float far=textureLod(shelter,origin+axis*2.15,2.10).r;
  float high=textureLod(shelter,origin+axis*4.1,3.05).r;
  return min(1.,near*.68+mid*.86+far*1.26+high*1.48);
}
vec2 enclosure(vec3 N){
  vec3 start=p+N*.12;
  // Cosine-weighted directions in an orthonormal frame around the
  // receiving face. The second component is light from the upper hall.
  vec3 X=normalize(cross(N,abs(N.z)>.85?vec3(.0,1.,.0):vec3(.0,.0,1.)));
  vec3 Y=cross(N,X);
  vec3 w=.56*N;
  float total=cover(start,N)*.22;
  total+=.13*(cover(start,w+.83*X)+cover(start,w-.83*X));
  total+=.13*(cover(start,w+.415*X+.719*Y)+cover(start,w-.415*X-.719*Y));
  total+=.13*(cover(start,w+.415*X-.719*Y)+cover(start,w-.415*X+.719*Y));
  float above=0.;
  if(N.z>-.01)above=cover(start,normalize(vec3(0.,0.,1.)+N*.31));
  return vec2(total,above);
}
float joint(vec2 u){
  vec2 a=abs(fract(u+.5)-.5)/max(fwidth(u),vec2(.00001));
  return 1.-smoothstep(.05,.74,min(a.x,a.y));
}
void main(){
  // The reflected eye is under the slab. In this pass only, clip
  // everything below the reflection plane (soffit, shafts, lower level).
  // Keep it all in the direct and shadow passes, including through voids.
  if(inStoneMirror&&p.z<0.)discard;
  vec3 N=normalize(n), eye=normalize(cameraPosition-p),R=reflect(-eye,N);
  float nv=clamp(abs(dot(N,eye)),0.,1.);
  float dist=length(p-cameraPosition);
  vec3 sun=sunDir;
  float facing=max(0.,dot(N,sun));
  float light=facing>0.?sunlight(facing)*facing*sunPower:0.;
  vec2 planUV=(p.xy-boundsXY.xy)/boundsXY.zw;
  float atrium=exp(-pow(abs(p.y-atriumY)*.061,2.));
  float curb=exp(-abs(p.y-boundsXY.y)*.105);
  vec2 opening=texture2D(roof,planUV).rg;
  float distanceToGlass=max(.15,p.y-boundsXY.y);
  float heightAtGlass=max(.01,glassHeight-p.z);
  float projected=length(vec2(distanceToGlass,heightAtGlass));
  float viewFactor=.5*heightAtGlass*heightAtGlass/(projected*(projected+distanceToGlass));
  // Approximate the low-angle sky and paving seen through two pane faces.
  // Keep the direct beam, LED programs and ceiling lamps independent.
  float sideGain=sqrt(paneGain*(1.+1.9*horizonFill));
  float facade=smoothstep(0.,1.,glassHeight)*viewFactor*sideGain;
  vec3 windowDir=normalize(vec3(.0,-distanceToGlass,glassHeight*.56-p.z));
  vec3 screenBounce=texture2D(ceilingTint,planUV).rgb;
  float day=skyPower/(skyPower+.22);
  float skyLevel=sqrt(skyPower);
  vec3 direct=texture2D(spill,planUV).rgb;
  float strip=mix(direct.r,direct.g,smoothstep(.05,1.14,p.z));
  float well=smoothstep(soffitHeight-6.,soffitHeight,p.z);
  float a=texture2D(contact,planUV).r;
  float ao=mix(.39+.61*a,1.,smoothstep(.0,.75,p.z));
  vec2 shade=vec2(0.);
  if(kind!=4&&kind!=5&&kind!=6&&kind!=8&&kind!=17){
    shade=enclosure(N);
    ao*=exp(-shade.x*.61);
  }
  float edge=pow(1.-nv,4.);
  float hemi=.43+.21*N.z+.13*dot(N,normalize(vec3(-.35,-sign(p.y-atriumY),.2)));
  float indirect=clamp(.56+.42*sqrt(optics.x/730.),.60,1.55);
  float bounce=(.67+.39*atrium+.23*curb)*hemi*indirect;
  bounce*=.76+.24*smoothstep(.0,.52,p.z);
  bounce+=.18*atrium*well;
  // Return from the glazing and the light-coloured floor. It vanishes at night.
  bounce+=daylightReturn*skyLevel*(.085+.12*sqrt(facade))*hemi*indirect;
  bounce+=skyLevel*(.10*curb+.66*opening.g+.033)*hemi;
  // Side light on vertical faces and a weak cool return off the floor.
  vec3 fill=skyLevel*vec3(.79,.947,1.09)*sqrt(facade)*(.059+.56*max(0.,dot(N,windowDir)));
  bounce+=skyLevel*.60*opening.r*well;
  vec3 albedo=base;
  vec2 uv=p.xy+p.z*vec2(.37,.93);
  float grit=noise2(uv*230.);
  float rough=optics.y;
  vec3 env=vec3(.19,.21,.24);
  if(hasProbe&&(kind<=3||kind==8||kind==11||kind==12||kind==15)){
    vec3 spec=textureLod(panorama,R,clamp(rough*6.5,.15,5.)).rgb;
    if(probeRange.y>probeRange.x){
      vec3 next=textureLod(hallProbe,R,clamp(rough*6.5,.15,5.)).rgb;
      spec=mix(spec,next,smoothstep(probeRange.x,probeRange.y,p.y));
      // The approach probe is next to the green check-in sign. On the
      // far side of the aisle the storefront reflects F and its columns.
      if(gallerySpan.w>0.){
        vec2 outboard=abs(p.xy-gallerySpan.xy)-gallerySpan.zw;
        float west=1.-smoothstep(0.,6.,max(outboard.x,outboard.y));
        spec=mix(spec,textureLod(galleryProbe,R,clamp(rough*6.5,.15,5.)).rgb,west);
      }
    }
    env=spec*spec*1.45;
    // The polished floor is excluded from cube captures to avoid feedback.
    // Supply a diffuse return from below the horizon instead of black metal.
    env+=vec3(.09,.081,.073)*skyLevel*smoothstep(.0,.45,-R.z);
  }
  if((landingWeight>0.||sideWeight>0.)&&(kind==3||kind==8||kind==15)){
    bool side=abs(dot(N,sidePanel.xyz))>.97;
    vec4 plane=side?sidePanel:landing;
    float gap=abs(dot(plane,vec4(p,1.)));
    float alignment=abs(dot(N,plane.xyz));
    float strength=side?sideWeight:landingWeight;
    if(gap<.09&&alignment>.97&&strength>0.){
      vec4 projected=(side?sideVP:landingVP)*vec4(p,1.);
      vec2 st=projected.xy/projected.w*.5+.5;
      vec2 edgeDist=min(st,1.-st);
      float weight=smoothstep(.001,.035,min(edgeDist.x,edgeDist.y))*strength;
      st.y=.5*clamp(st.y,.011,.989)+(side?.5:0.);
      float lod=kind==8?.35:rough*4.3;
      vec3 image=textureLod(landingImage,st,lod).rgb;
      env=mix(env,image*image*1.32,weight*(kind==8?.92:.83));
    }
  }
  if(kind==1){
    float grainX=noise2(vec2((p.x+p.y)*210.+p.z*1.4,p.z*5.));
    float figure=noise2(vec2((p.x-p.y)*59.,p.z*1.7));
    albedo*=vec3(1.04,.94,.83)*(.69+.34*grainX+.27*figure);
    // The sides of a batten see the adjacent slats. Only the upper face
    // has an unobstructed view of the sky. Leave the oak desks untouched.
    float slats=atrium*smoothstep(4.6,7.9,p.z);
    float exposure=.094+.401*smoothstep(-.47,.96,N.z);
    light*=1.-.63*slats;
    albedo*=mix(vec3(1.),vec3(.95,.823,.758)*exposure,slats);
  }
  if(kind==2){
    float mineral=.55*noise2(uv*2.7)+.29*noise2(uv*9.)+.16*grit;
    // The dock consists of individually coursed blocks. Fine, pale
    // inclusions stay subordinate to the recessed mortar joints.
    float mortar=joint(tex);
    albedo*=vec3(1.13,1.092,1.014)*(.91+.18*smoothstep(.2,.8,mineral))*(1.-.22*mortar);
    albedo*=.84+.16*smoothstep(.05,1.45,p.z);
  }
  if(kind==16){
    float pits=noise2(uv*14.);
    float veins=noise2(uv*vec2(.98,1.6)+pits*.11);
    albedo*=vec3(1.13,1.092,1.014)*(.85+.225*veins+.102*pits);
    albedo*=.69+.31*smoothstep(.01,.22,p.z);
  }
  float local=strip*(.18+.40*max(0.,N.z))*(1.-smoothstep(1.45,2.8,p.z));
  // Blur the irradiance of low fittings over a few metres to approximate
  // their first bounce on vertical surfaces and the underside of the canopy.
  // Use the existing mip chain, so the effect follows the actual light plan.
  float nearby=textureLod(spill,planUV,4.).b;
  float returnLight=nearby*smoothstep(.12,1.1,p.z)*(1.-smoothstep(3.,4.1,p.z));
  returnLight*=.29-.14*N.z;
  float daylightGain=exp(-.52*shade.y*day);
  vec3 lighting=(vec3(.97,.966,.947)*bounce+fill)*daylightGain+lampTint*(.034+local+returnLight)*(1.-.31*day);
  lighting+=screenBounce*(.014+.025*smoothstep(.84,2.94,p.z));
  vec3 lit=albedo*(lighting*ao+vec3(1.,.94,.87)*light*3.98);
  float fresnel=.037+.55*edge;
  lit+=env*fresnel*(1.-rough*.78)*ao;
  if(kind==11){
    // Low canopy fittings and daylight reaching the satin counter face.
    float front=1.-abs(N.z);
    float under=smoothstep(.09,1.05,p.z);
    float close=textureLod(spill,planUV+N.xy*.93/boundsXY.zw,1.32).b;
    vec3 wash=vec3(1.,.94,.86)*(direct.b*(.26+.09*front)+front*under*close*.31);
    lit+=base*(wash+.14*bounce)*mix(ao,1.,.45);
    lit+=env*(.025+.065*edge);
    lit*=counterShade(N);
  }
  if(kind==12){
    // Brushed toe kick retains a diffuse component even at grazing angles.
    float brushing=noise2(vec2((p.x+p.y)*9.,p.z*820.));
    lit=base*(.33*lighting+env*(.67+.12*brushing)+.13*direct.b)*mix(.45,1.,ao);
  }
  if(kind==17){
    // Leaves transmit light on the side facing away from the opening.
    lit=lit*.61+base*(.138+.19*max(0.,-N.z)+.32*opening.g);
  }
  if(kind==15){
    // Painted lift members are dielectric, unlike the bare door leaves.
    lit=base*(lighting*.81+vec3(.92,.86,.8)*light*.46)*ao;
    // The glazed shaft shades the return faces. Bright reflections on
    // the narrow arris separate the box sections from the adjacent glass.
    float fall=clamp(.68-.34*N.x+.12*N.y+.38*N.z,.37,1.08);
    lit*=fall*1.15;
    lit+=vec3(.051,.127,.104)*skyLevel*(.36+.64*fall);
    lit+=env*(.06+.23*edge)+.042*skyLevel*max(0.,dot(N,windowDir));
  }
  if(kind==3){
    float brush=noise2(vec2(uv.x*14.,p.z*940.));
    vec3 reflectedLight=env*(.89+.18*brush);
    lit=base*(.088*lighting+reflectedLight)*ao;
    // Brushed metal attenuates the sharpest strip highlights.
    lit*=.985+.03*noise2(vec2(p.x+p.y,p.z*330.));
    lit+=vec3(.87,.94,1.)*pow(max(0.,dot(sun,R)),34.)*light*1.7;
    lit+=vec3(.98,.85,.65)*exp(-abs(R.z-.44)*24.)*.10;
  }
  // Preserve the recorded difference between an exposed lens and a display.
  if(kind==4)lit=base*gain/(1.+skyPower*mix(.25,1.2,well));
  #ifndef STONE_FLOOR
  if(kind==5){
    vec3 sign=texture2D(imageMap,tex).rgb;
    lit=pow(sign,vec3(2.2))*gain+.009+edge*.035;
  }
  #endif
  if(kind==6){
    // Fritted glazing viewed almost edge-on behind the boat reflects
    // the darker hall. The narrow oars are seen much closer to normal.
    float skyAngle=smoothstep(.20,.88,abs(eye.z));
    float clouds=noise2(uv*.058)+.32*noise2(uv*.21);
    vec3 zenith=mix(vec3(.52,1.14,2.28),vec3(2.3,2.45,2.61),smoothstep(.33,1.21,clouds));
    // The long clerestory above the timber ribs is seen through
    // frit at a shallow angle. Retain blue sky between sunlit slats.
    float frit=atrium*(1.-smoothstep(.19,.53,abs(eye.z)));
    zenith=mix(zenith,vec3(.31,.59,.91)+.30*clouds,frit);
    float luminance=dot(zenith,vec3(.2126,.7152,.0722));
    zenith=mix(zenith,vec3(.92,1.,1.06)*luminance,roofNeutrality*.74);
    lit=zenith*mix(.48,2.83,skyAngle)*skyPower*gain;
  }
  if(kind==20||kind==21){
    // Centred on the actual slot. The side glass diffuses a smaller
    // fraction of the sky. Both terms disappear with the exterior light.
    float across=abs(p.x-tex.x)/tex.y;
    float clear=1.-smoothstep(gain-.04,gain+.04,across);
    if(kind==20){
      lit=mix(vec3(.32,.38,.45),vec3(2.3,2.7,3.2),clear)*skyPower;
    }else{
      float face=1.-abs(N.z);
      float sky=(.35+.54*face)*(.68+1.15*(1.-across)+.92*clear);
      lit=base*(vec3(.96,1.,1.06)*skyLevel*sky+lampTint*.028);
      lit+=vec3(.23,.245,.265)*pow(max(0.,R.z),2.2)*skyLevel*(.18+clear);
    }
  }
  if(kind==7){
    // The soffit faces away from downlights. Its broad light comes from
    // the facade and daylight returned from the floor, not the spot map.
    // A long, warm floor return at the entrance and high, cooler
    // shafts beneath the roof. Reduce the return deep in the hall.
    float apron=glassHeight/length(vec2(glassHeight,distanceToGlass*1.18));
    float daylight=skyLevel*(.083+.276*apron*sqrt(sideGain)+.077*atrium+.645*opening.g+.257*opening.r);
    daylight+=skyLevel*daylightReturn*apron*(.36+.15*opening.g);
    vec3 paint=albedo*mix(vec3(1.),vec3(1.30,1.26,1.22),soffitPaint);
    vec3 diffuse=paint*(mix(vec3(1.038,1.,.985),vec3(1.071,1.026,.98),apron)*daylight+lampTint*.024);
    lit=mix(lit,diffuse,smoothstep(.45,.95,-N.z)*well);
    vec2 panels=p.xy/vec2(1.5,3.);
    float seam=joint(panels);
    lit*=1.-.032*seam;
    lit*=.99+.016*noise2(floor(panels));
    lit*=1.-.029*joint(p.xy/vec2(.10,.10));
    // Keep a faint screen cast under overcast daylight, stronger at dusk.
    lit+=screenBounce*(.152/(1.+1.5*skyPower));
  }
  if(kind==18){
    // The louvres catch skylight along their vertical faces and a
    // softer, warmer return along the narrow undersides (L04, L06).
    float upright=1.-abs(N.z);
    float centre=smoothstep(.27,.76,opening.r);
    float skylight=(.21+.86*centre)*(.43+.81*upright)+.19*opening.g;
    lit=base*(skyLevel*vec3(.995,1.,1.024)*skylight+lampTint*.022)*(.65+.35*ao);
    lit+=vec3(.38,.40,.42)*pow(max(0.,R.z),2.6)*skyLevel*centre;
  }
  if(kind==19){
    // The underside of the opaque island receives floor return and
    // screen spill. A downward-facing lens cannot light its own recess.
    float facingFloor=smoothstep(.28,.88,-N.z);
    vec3 bounced=vec3(1.108,1.023,.943)*skyLevel*(.151+.098*opening.g+.181*sqrt(facade));
    bounced+=vec3(.069,.053,.041)*nearby+screenBounce*.029;
    lit=mix(lit,base*bounced*ao,facingFloor);
  }
  if(kind==13){
    // Painted columns take broad light from the curtain wall and skylights.
    // Use the slope of the opening map to light the side facing each well.
    vec2 du=vec2(2.8)/boundsXY.zw;
    vec2 slope=vec2(texture2D(roof,planUV+vec2(du.x,0.)).g-texture2D(roof,planUV-vec2(du.x,0.)).g,
                     texture2D(roof,planUV+vec2(0.,du.y)).g-texture2D(roof,planUV-vec2(0.,du.y)).g);
    float wrap=clamp(.5-.46*N.y+.32*dot(slope,N.xy),0.,1.);
    float low=exp(-max(p.z,0.)*.63);
    lit*=.565+.51*wrap+.14*opening.g;
    lit+=vec3(1.,.94,.87)*albedo*light*3.2;
    lit+=albedo*(vec3(.211,.23,.249)*skyLevel*wrap*wrap+vec3(.07,.062,.05)*low);
    lit*=1.-.36*exp(-abs(p.z)*4.)-.16*smoothstep(16.9,18.,p.z);
    lit+=vec3(.044,.05,.055)*pow(max(0.,-R.y),5.)*skyLevel;
  }
  if(kind==22){
    // Backlit curtain wall sections face the room in shade. Reflection of
    // bright exterior sky stays on the outside face, away from the viewer.
    float back=smoothstep(-.4,.8,-N.y);
    lit=base*(vec3(.075,.095,.116)*skyLevel+lampTint*.018);
    lit+=vec3(.32,.38,.41)*skyLevel*back;
  }
  if(kind==14){
    // A quiet panel finish on the model's end walls. No invented openings.
    vec2 panels=vec2(dot(p.xy,abs(N.yx))/2.4,p.z/1.5);
    float joints=joint(panels);
    float band=smoothstep(.0,1.,p.z)*(1.-smoothstep(13.,18.,p.z));
    float soft=.49+.22*band+.18*curb+.10*atrium;
    lit*=soft*(.975+.042*noise2(floor(panels)))*(1.-.125*joints);
    lit+=vec3(.055,.068,.081)*skyLevel*opening.g;
    lit*=mix(.46,1.,smoothstep(.19,.22,p.z));
  }
  if(kind==8){
    lit=vec3(.054,.097,.078)+env*(.35+.55*edge);
    // Oblique sky view through the clerestory between the west balconies.
    if(p.x<boundsXY.x&&eye.x>0.){
      float skyView=smoothstep(-.14,.35,-eye.z);
      vec3 west=mix(vec3(2.5,2.59,2.66),vec3(.86,1.68,2.66),skyView);
      lit=mix(west*skyPower,lit,.12+.46*edge);
    }
    // Sunlit horizon beyond the landside road, anchored to the viewing ray.
    if(p.y<boundsXY.y+.1&&eye.y>0.){
      float az=atan(eye.x,eye.y);
      float elevation=-eye.z;
      float ridge=.035+.014*sin(az*16.)+.009*sin(az*37.)+.005*sin(az*89.);
      vec3 haze=vec3(2.6,3.,3.25);
      vec3 sky=mix(haze,vec3(.46,1.22,2.),smoothstep(.02,.32,elevation));
      vec3 farField=mix(vec3(.28,.36,.36),vec3(.65,.9,1.16),smoothstep(.0,.03,elevation));
      lit=mix(farField,sky,smoothstep(ridge-.002,ridge+.002,elevation));
      float lowSky=1.-clamp(elevation,0.,1.);
      lit*=sqrt(paneGain*(1.+horizonFill*(elevation<0.?1.9:.13+2.37*lowSky*lowSky)));
      lit*=.84+.12*noise2(floor(p.xz/vec2(3.,4.)));
      lit=mix(lit,vec3(.2,.32,.35),.22*edge)*skyPower;
      lit+=env*.12*edge;
    }
  }
  #ifndef STONE_FLOOR
  if(kind==10){
    // A single metric texture across the ends and straight run. The carpet
    // receives light and contact shadows, never the granite reflection pass.
    vec3 yarn=gain>0.?pow(texture2D(imageMap,p.xy*gain).rgb,vec3(2.2)):base;
    // The woven surface reflects light diffusely at shallow angles.
    vec3 fill=vec3(.10,.078,.065)*skyLevel;
    lit=yarn*(lighting+fill+vec3(1.,.94,.87)*light*3.98)*ao;
    lit*=.96+.08*grit;
    lit+=vec3(.032,.023,.024)*edge*ao;
    lit*=groundShade();
  }
  #else
  {
    vec2 tile=p.xy/1.2;
    float fleck=noise2(p.xy*340.);
    // Each slab has its own polish and a very small difference in plane.
    // Keep both stable in hall coordinates in the floor and doorway passes.
    vec3 slab=textureLod(grain,(floor(tile)+.5)/1024.,0.).rgb;
    float slabTone=slab.r;
    float resolved=1.-smoothstep(.12,.54,length(fwidth(tile)));
    float wash=texture2D(grain,p.xy*vec2(.00069,.00116)).g;
    float gloss=resolved*(.68*(slab.b-.5)+.71*(wash-.5));
    float cloud=.90+noise2(p.xy*1.6)*.091+noise2(p.xy*13.)*.062;
    float v=.315*cloud+.16*stoneContrast*(fleck-.5)+.035*resolved*(slabTone-.5);
    // Flecks of quartz and mica are resolved near the camera, fading to
    // aggregate colour with the projected pixel footprint.
    vec2 mineral=p.xy*93.;
    float grains=textureLod(grain,mineral/1024.,0.).r;
    float resolve=1.-smoothstep(.6,3.2,length(fwidth(mineral)));
    v+=resolve*(.111*smoothstep(.63,.86,grains)-.117*smoothstep(.60,.80,1.-grains));
    v*=1.-.195*joint(tile)*resolved;
    vec3 stone=vec3(1.106,1.027,.896)*v*(.363+.24*atrium+.19*strip+light*1.63);
    stone*=mix(vec3(1.),vec3(1.10/1.022,1.135/.984,1.142/.967),stoneTone);
    stone+=vec3(.65,.708,.766)*facade*skyLevel;
    stone+=screenBounce*.013;
    stone+=vec3(.88,.95,1.)*v*opening.g*.54*skyLevel;
    stone+=vec3(.046,.032,.019)*direct.b;
    vec2 st=vec2(gl_FragCoord.x/viewport.x,1.-gl_FragCoord.y/viewport.y);
    float roughness=.13;
    if(textured){
      vec2 coord=p.xy*scaleUV;
      vec3 diffuse=pow(texture2D(granite,coord).rgb,vec3(2.2));
      roughness=texture2D(polish,coord).r;
      vec2 normalXY=texture2D(relief,coord).xy*2.-1.;
      stone*=mix(vec3(.52),diffuse,.48+.52*stoneContrast)*1.81;
      // Slight polish variation within each 1.2 m slab bends long
      // highlights. Keep the distortion fixed to the stone under motion.
      vec2 drift=texture2D(grain,p.xy*.0012).rg-.5;
      st+=normalXY*.0021*stoneRelief*stoneRelief+drift*.00155*stoneRelief*min(1.,dist*.22);
    }
    // A slight crown curves long reflections close to a joint. Project
    // its slope into the reflected camera, so it turns with the viewer.
    vec2 edgePos=fract(tile)*2.-1.;
    vec2 slope=.0015*(slab.rg-.5)+.00128*edgePos*edgePos*edgePos;
    vec3 bend=mat3(viewMatrix)*vec3(slope,0.);
    st+=vec2(bend.x,-bend.y)*stoneRelief*resolved*(.76+.24*nv);
    vec2 ripple=texture2D(grain,p.xy*.004).rg-.5;
    float blur=clamp(.10+dist*.016+roughness*4.2+fleck*.22,.16,3.6);
    // Micro-roughness broadens the reflected image more along the grazing axis.
    float spread=(.001+.0065*roughness)*(1.-nv);
    vec2 axis=vec2(.0001,spread);
    vec3 refl=.50*textureLod(reflected,st+ripple*.0005,blur).rgb;
    refl+=.25*textureLod(reflected,st-axis,blur+.35).rgb;
    refl+=.25*textureLod(reflected,st+axis,blur+.35).rgb;
    // Shift normal incidence reflectance relative to the original slab.
    // Add the same effective thin polish used by the studio material.
    float r=(stoneIOR-1.)/(stoneIOR+1.);
    float dr=r*r-.021645+.64*(stoneIOR-1.345)*.04;
    float fres=(.091+.54*pow(1.-nv,4.65))*(.96+.30*gloss)*(1.-.044*stoneTone);
    fres+=dr*(1.-pow(1.-nv,4.65));
    for(int i=0;i<5;i++){vec3 q=bodyContact[i];vec2 diff=p.xy-q.xy;ao*=1.-.48*exp(-dot(diff,diff)/(.036+.16*q.z)-max(0.,q.z-.1)*4.);}
    // The door pass has a different view projection. Only use the diffuse
    // component there; the floor's planar pass belongs to the main camera.
    // Projected light from the glazed slots also reaches the polished
    // apron through the broad half of the roof visibility map.
    stone*=daylightGain*(.99-.135*gloss);
    stone+=vec3(.118,.123,.129)*skyLevel*opening.g*daylightGain;
    stone+=skyLevel*daylightReturn*vec3(.048,.044,.039)*(.57+sqrt(facade));
    stone*=mix(vec3(1.),vec3(1.10,1.,.88),roofNeutrality*opening.g);
    // Tint diffuse stone independently of the moving planar reflection.
    stone*=stoneBody*(vec3(1.)-max(0.,1.-stoneBody)*vec3(0.,.21,.27));
    vec3 c=mix(stone,refl*refl,inLanding?0.:fres)*ao*groundShade();
    gl_FragColor=vec4(sqrt(max(c,vec3(0.))),1.);
    return;
  }
  #endif
  // Light from above falls off under the apron. A warm diffuse return
  // from the lower finish stays attached to the room as the camera moves.
  float below=smoothstep(.3,5.9,-p.z);
  lit*=mix(vec3(1.),vec3(.65,.58,.48),below);
  float haze=1.-exp(-dist*.00079);
  lit=mix(lit,vec3(.54,.658,.806),haze);
  vec3 x=max(vec3(0.),lit);
  vec3 mapped=(x*(1.95*x+.085))/(x*(1.96*x+.73)+.175);
  gl_FragColor=vec4(sqrt(clamp(mapped,0.,1.)),kind==8?paneAlpha+(1.-paneAlpha)*.54*edge:1.);
}`;
function material(kind=0,gain=1,map=null){
  return new T.ShaderMaterial({vertexShader:vert,fragmentShader:frag,vertexColors:true,
    defines:kind===9?{STONE_FLOOR:1}:{},
    uniforms:{...uniforms,kind:{value:kind},gain:{value:gain},imageMap:{value:map}},
    side:kind===8?T.DoubleSide:T.FrontSide,transparent:kind===8,depthWrite:kind!==8});
}
const white=0xf4f2ed, ink=0x222830;
const mat=material(),wood=material(1),stone=material(2),metal=material(3),
  led=material(4,1),sky=material(6),ceiling=material(7),glass=material(8),floor=material(9),
  solidSurface=material(11),champagne=material(12),columnPaint=material(13),endWall=material(14),enamel=material(15),
  weathered=material(16),foliage=material(17),fin=material(18),soffit=material(19);
const facadeFrame=material(22),courtFrit=material(6,.56);
const linerGlass=material(20,layout.apron_liner?.centre??0),linerFin=material(21,layout.apron_liner?.centre??0);
const cube=new T.BoxGeometry(),cylinder=new T.CylinderGeometry(1,1,1,24).rotateX(PI/2),
  round=new T.CylinderGeometry(1,1,1,96).rotateX(PI/2),orb=new T.SphereGeometry(1,16,12);
const batches=new Map();
function add(geo,m,c,pos,scale,q=new T.Quaternion(),part=null){
  const key=geo.id+':'+m.id;
  if(!batches.has(key))batches.set(key,{geo,m,items:[]});
  batches.get(key).items.push([new T.Matrix4().compose(pos,q,scale),new T.Color(c),part]);
}
function submit(){
  for(const {geo,m,items,roofFaces} of batches.values()){
    if(!geo.hasAttribute('color'))geo.setAttribute('color',new T.BufferAttribute(new Float32Array(geo.attributes.position.count*3).fill(1),3));
    const g=geo.clone();
    g.setAttribute('transmittance',new T.InstancedBufferAttribute(
      new Float32Array(items.map(([, ,p])=>{
        if(!p)return 1;
        const clear=1.-layout.materials[p.material].opacity;
        const scatter=layout.exterior?.shaft_haze??.154;
        if(m!==glass||!p.name.startsWith('court_'))return clear;
        // The shaft is a single proxy volume. Both of its surfaces are
        // drawn, while the physical shaft has four glass interfaces.
        if(p.name.endsWith('_shaft'))return Math.min(.84,clear*((1-scatter)/.846)**4);
        return clear+(1.-clear)*.56*Math.max(0,1.-scatter/.154);
      })),1));
    g.setAttribute('screenU',new T.InstancedBufferAttribute(
      new Float32Array(items.flatMap(item=>item[2]?.u||[0,1])),2));
    g.setAttribute('finish',new T.InstancedBufferAttribute(
      new Float32Array(items.flatMap(([, ,p])=>[p?.indirect??510,p?layout.materials[p.material].roughness:.78])),2));
    const mesh=new T.InstancedMesh(g,m,items.length);
    mesh.userData.parts=items.map(item=>item[2]);
    if(roofFaces)mesh.userData.roofFaces=roofFaces;
    items.forEach(([t,c],i)=>{mesh.setMatrixAt(i,t);mesh.setColorAt(i,c)});
    mesh.castShadow=![glass,sky,courtFrit,linerGlass,led,floor].includes(m);scene.add(mesh);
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
const screens=new Map(),touchScreens=new Map();
const rug=layout.materials.island_carpet;
const carpet=rug?material(10,rug.maps.diffuseColor===undefined?0:rug.tiling[0],texture(rug.maps.diffuseColor)):null;
if(carpet){
  carpet.polygonOffset=true;
  carpet.polygonOffsetUnits=-2;
}
// Older captures give the entrance monitor a plain blue fallback. Share
// the recorded departure texture with the island, preserving its UV range.
const departures=layout.parts.find(o=>o.name.endsWith('_pod_screen_0')&&o.u);
function lookOf(part,look){
  if(part.name.startsWith("facade_mullion_"))return facadeFrame;
  if(part.liner)return part.class==='skylight'?linerGlass:part.class==='ceiling'?ceiling:linerFin;
  if(departures&&part.name==='entrance_fids_0'&&!part.u){
    look=layout.materials[departures.material];
  }
  if(floorSlabs.includes(part))return floor;
  if(look===rug)return carpet;
  if(part.class==='skylight')return sky;
  if(look.opacity<1)return glass;
  if(look.maps.emissiveColor!==undefined){
    const key=look.maps.emissiveColor;
    if(!screens.has(key))screens.set(key,material(5,min(2.55,max(.78,look.screen_nits/435)),texture(key)));
    if(clip.passengers&&part.class==='kiosk'){
      const screen=material(5,screens.get(key).uniforms.gain.value,texture(key));
      touchScreens.set(part,screen);
      return screen;
    }
    return screens.get(key);
  }
  if(Math.max(...look.glow)>0)return led;
  if(part.class==='ceiling_slat'&&part.name.startsWith('ceiling_oar_'))return fin;
  if(part.class==='bulkhead'&&part.material==='plaster')return soffit;
  if(part.material==='solid_surface')return solidSurface;
  if(part.material==='champagne')return champagne;
  if(part.class==='elevator'&&/^lift_\d+_(post_|beam_|header_|girder_|brace_)/.test(part.name))return enamel;
  if(look.metallic>.5)return metal;
  if(part.class==='column')return columnPaint;
  if(part.material==='wall')return endWall;
  if(part.class==='ceiling')return ceiling;
  if(/^(wood_slat|oak)/.test(part.material))return wood;
  if(part.material.startsWith('granite_wall'))return stone;
  if(part.material.startsWith('boulder'))return weathered;
  if(part.material.startsWith('shrub'))return foliage;
  return mat;
}
const tileCache=new Map();
// A small edge radius gives the worktops and metal housings a real highlight.
function roundedBox(w,d,h,limit=.04){
  const r=min(limit,.26*min(w,d,h));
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
// Tessellate the existing stone and shrub envelopes in local coordinates.
// Each variant is shared by all its instances, including reflection passes.
const outcrops=[],sprays=[];
function stoneRelief(seed){
  if(outcrops[seed])return outcrops[seed];
  const g=new T.BoxGeometry(1,1,1,10,5,7),v=g.attributes.position;
  const radius=.12+.028*seed;
  for(let i=0;i<v.count;i++){
    const p=V().fromBufferAttribute(v,i),c=p.clone().clampScalar(radius-.5,.5-radius);
    const x=p.x,y=p.y,z=p.z;
    const irregular=.013*sin(x*11+z*7+seed)+.021*cos(y*13+z*8-x*6+seed)+.007*sin(48*x+19*y-32*z);
    const normal=p.sub(c).normalize();
    c.addScaledVector(normal,radius-.021+irregular);
    c.x*=1.-(.09+.035*seed)*(z+.5);
    c.z-=max(0,z)*(.1+.04*seed)*abs(x);
    v.setXYZ(i,c.x,c.y,c.z);
  }
  g.computeVertexNormals();
  return outcrops[seed]=g;
}
// The beds use the recorded crown radii and species. Use folded blades
// rather than opaque cores so sight lines survive the near approach.
const gardenMeshes=new Map();
function gardenSpray(kind,seed){
  const key=kind+seed;
  if(gardenMeshes.has(key))return gardenMeshes.get(key);
  const points=[],tones=[],index=[];
  let state=1711+seed;
  const rand=()=>((state=(state*16807)%2147483647)/2147483647);
  function blade(start,end,axis,w,arch,tone){
    const k=points.length/3;
    const heart=start.clone().lerp(end,.57);
    heart.z+=arch;
    const crease=heart.clone();
    crease.z-=.032;
    for(const [p,f] of [[start,.39],[heart.clone().addScaledVector(axis,w),.79],
                         [crease,.84],[heart.clone().addScaledVector(axis,-w),.96],[end,1.1]]){
      points.push(p.x,p.y,p.z);
      tones.push(f*tone,f*tone,f*tone);
    }
    index.push(k,k+2,k+1,k,k+3,k+2,k+1,k+2,k+4,k+2,k+3,k+4);
  }
  const count=kind==='pine'?138:kind==='fern'?62:24;
  for(let i=0;i<count;i++){
    const angle=i*2.39996+rand()*.24;
    const u=V(cos(angle),sin(angle),0),v=V(-u.y,u.x,rand()-.5);
    const r=Math.sqrt(i/count),z=Math.sqrt(1-r*r);
    const tone=.36+1.25*rand();
    const p=u.clone().multiplyScalar(r);
    if(kind==='fern'){
      p.z=1.74*z-.66;
      blade(V(0,0,-.72),p,v,.079+.091*rand(),.43*r,tone);
    }else if(kind==='pine'){
      p.z=z*(.34+.86*rand())-.28;
      blade(p.clone().multiplyScalar(.21),p,v,.135,.082,tone*.7);
      for(const j of [-1,0,1]){
        const end=p.clone().addScaledVector(u,.13).addScaledVector(v,.099*j);
        end.z+=.035+.32*rand();
        blade(p.clone().multiplyScalar(.81),end,v,.049,.043,tone);
      }
    }else{
      p.z=.87*z-.22;
      for(let j=0;j<5;j++){
        const a=angle+2*PI*j/5;
        blade(p,p.clone().add(V(.15*cos(a),.15*sin(a),.15)),V(-sin(a),cos(a),0),.083,.054,tone);
      }
    }
  }
  const mesh=new T.BufferGeometry();
  mesh.setAttribute('position',new T.Float32BufferAttribute(points,3));
  mesh.setAttribute('color',new T.Float32BufferAttribute(tones,3));
  mesh.setIndex(index);
  mesh.computeVertexNormals();
  gardenMeshes.set(key,mesh);
  return mesh;
}
function shrubSpray(seed){
  if(sprays[seed])return sprays[seed];
  const vertices=[],rgb=[],indices=[];
  let state=371+seed;
  function rand(){state=(state*16807)%2147483647;return state/2147483647}
  // A darker heart and radial sprays. At the tip each blade dips and
  // narrows, so oblique views retain a broken silhouette.
  for(let i=0;i<46;i++){
    const a=i*2.39996+seed,r=.56+.42*rand(),tilt=rand()*1.56-.51;
    const u=V(cos(a),sin(a),0),v=V(-u.y,u.x,0);
    const base=V(0,0,-.83+.71*rand()),reach=r*cos(tilt);
    const w=.119+rand()*.171;
    const tone=.58+rand()*.95;
    for(let j=0;j<4;j++){
      const t=j/3;
      const p=base.clone().addScaledVector(u,reach*t);
      p.z+=t*(.73+.64*sin(tilt))+.66*t*(1.-t)-.35*t*t*r;
      for(const side of [-1,1]){
        const point=p.clone().addScaledVector(v,side*w*[.23,.93,.72,.009][j]);
        point.z+=side*w*.39;
        vertices.push(...point.toArray());
        const l=tone*(.39+.82*t);
        rgb.push(.88*l,l,.83*l);
      }
      if(j){
        const k=vertices.length/3-4;
        indices.push(k,k+2,k+1,k+1,k+2,k+3);
      }
    }
  }
  const g=new T.BufferGeometry();
  g.setAttribute('position',new T.Float32BufferAttribute(vertices,3));
  g.setAttribute('color',new T.Float32BufferAttribute(rgb,3));
  g.setIndex(indices);g.computeVertexNormals();
  return sprays[seed]=g;
}
// Cut each physical face on the shared roof planes before raising it. A
// straight interpolation between the ends of a long rail would float across
// the crease. The depth pass and the reflected scene use this same mesh.
function foldedRoof(liner){
  const {ridges,limits,cuts}=liner;
  const plane=(q,p)=>q[0]*p.x+q[1]*p.y+q[2];
  const [flat,limit,drop]=liner.datum||[0,1,0];
  const slope=liner.transition;
  const fall=y=>slope?(y-slope[0])/(slope[1]-slope[0]):1;
  const rise=p=>max(0,min(max(...ridges.map(q=>plane(q,p))),...limits.map(q=>plane(q,p))))
    -drop*max(0,min(1,fall(p.y),(limit-abs(p.x))/(limit-flat)));
  // Ring strips share Blender's square curb, circular opening and roof fold.
  for(const rings of liner.sockets||[]){
    const n=rings[0].length;
    for(let j=0;j<rings.length;j++){
      surface(n,1,(u,v)=>{
        const [x,y,z]=rings[(j+v)%rings.length][Math.round(u*n)%n];
        return [x,y,z+rise({x,y})];
      },mat,j===0||j===5?0x52575b:0xe6e6e4);
    }
  }
  function split(poly,q){
    const d=poly.map(p=>plane(q,p));
    if(min(...d)>=-1e-6||max(...d)<=1e-6)return [poly];
    const left=[],right=[];
    for(let i=0;i<poly.length;i++){
      const j=(i+1)%poly.length;
      if(d[i]<=0)left.push(poly[i]);
      if(d[i]>=0)right.push(poly[i]);
      if(d[i]*d[j]<0){
        const v=poly[i].clone().lerp(poly[j],d[i]/(d[i]-d[j]));
        left.push(v);right.push(v);
      }
    }
    return [left,right];
  }
  const groups=new Map();
  const groupOf=p=>{
    const look=layout.materials[p.material],shader=lookOf(p,look);
    if(!groups.has(shader))groups.set(shader,{positions:[],colors:[],uv:[],members:[]});
    return [groups.get(shader),look];
  };
  // Triangulate convex polygons into a group, raising each vertex on the roof folds.
  const emit=(g,look,p,faces)=>{
    for(const poly of faces){
      for(let j=2;j<poly.length;j++){
        for(const v of [poly[0],poly[j-1],poly[j]]){
          const dz=p.joinHeight!==undefined&&v.y>liner.depth+.001?p.joinHeight:rise(v);
          g.positions.push(v.x,v.y,v.z+dz);g.colors.push(...look.rgb);g.uv.push(...(p.u||[0,1]));
        }
        g.members.push(p);
      }
    }
  };
  for(const p of visualParts){
    if(!p.liner)continue;
    const [g,look]=groupOf(p);
    const [a,b,c]=p.size,[w,x,y,z]=p.quat;
    const spin=new T.Quaternion(x,y,z,w),centre=V(...p.pos);
    const corners=Array.from({length:8},(_,i)=>V(i&1?a:-a,i&2?b:-b,i&4?c:-c).applyQuaternion(spin).add(centre));
    let faces=[[0,4,6,2],[1,3,7,5],[0,1,5,4],[2,6,7,3],[0,2,3,1],[4,5,7,6]].map(f=>f.map(i=>corners[i]));
    for(const q of cuts){
      const extent=a*abs(q[0])+(b+c)*abs(q[1]);
      if(abs(plane(q,centre))<extent)faces=faces.flatMap(poly=>split(poly,q));
    }
    emit(g,look,p,faces);
  }
  // Pressed trim strips: rows run across the profile, successive rows along the
  // outline. A quad (across, then along) faces down, so keep its vertex order.
  // The finish follows the liner ceiling panel.
  const panel=visualParts.find(p=>p.liner&&p.class==='ceiling');
  if(panel){
    const [g,look]=groupOf(panel);
    for(const rows of liner.returns||[]){
      for(let r=0;r+1<rows.length;r++){
        for(let i=0;i+1<rows[r].length;i++){
          let faces=[[rows[r][i],rows[r][i+1],rows[r+1][i+1],rows[r+1][i]].map(v=>V(...v))];
          for(const q of cuts)faces=faces.flatMap(poly=>split(poly,q));
          emit(g,look,panel,faces);
        }
      }
    }
  }
  for(const [shader,g] of groups){
    const geo=new T.BufferGeometry();
    geo.setAttribute('position',new T.Float32BufferAttribute(g.positions,3));
    geo.setAttribute('color',new T.Float32BufferAttribute(g.colors,3));
    geo.setAttribute('uv',new T.Float32BufferAttribute(g.uv,2));
    geo.computeVertexNormals();
    add(geo,shader,0xffffff,V(),V(1,1,1),new T.Quaternion(),g.members[0]);
    batches.get(geo.id+':'+shader.id).roofFaces=g.members;
  }
}
if(layout.apron_liner)foldedRoof(layout.apron_liner);
// Match the scalloped edge to the common ridge. The last narrow strip
// joins the rear service deck, still simplified in the interactive view.
// The strips continue the aperture edges in world coordinates beyond the folded liner.
for(const rows of layout.court_tracks||[]){
  const nx=rows[0].length-1,ny=rows.length-1;
  surface(nx,ny,(u,v)=>rows[Math.round(v*ny)][Math.round(u*nx)],ceiling,0xebeae6);
}
for(const [rear,panel] of (layout.court_returns||[]).entries()){
  // The same clipped spans and truss seats as the offline renderer.
  // Batch all bars by material, then draw a single sky mesh per bank.
  if(panel.clerestory){
    const {frames,panes}=panel.clerestory;
    for(const [a,b,w,d] of frames){
      const start=V(...a),end=V(...b),y=end.clone().sub(start);
      const length=y.length();
      y.normalize();
      const x=Math.abs(y.z)>.99999?V(1,0,0):y.clone().cross(V(0,0,1)).normalize();
      const z=x.clone().cross(y);
      const q=new T.Quaternion().setFromRotationMatrix(new T.Matrix4().makeBasis(x,y,z));
      add(cube,metal,0xadaeac,start.lerp(end,.5),V(w,length,d),q);
    }
    const g=new T.BufferGeometry(),pos=[],tex=[],index=[];
    for(const quad of panes){
      const n=pos.length/3;
      for(const point of quad)pos.push(...point);
      tex.push(0,0,1,0,1,1,0,1);
      index.push(...(rear?[n,n+1,n+2,n,n+2,n+3]:[n,n+2,n+1,n,n+3,n+2]));
    }
    g.setAttribute('position',new T.Float32BufferAttribute(pos,3));
    g.setAttribute('uv',new T.Float32BufferAttribute(tex,2));
    g.setIndex(index);g.computeVertexNormals();
    add(g,courtFrit,white,V(),V(1,1,1));
  }
  const stations=panel.rows.map(([x,h,y,z,lip])=>[
    [x,rear?(joinedRoof?panel.outer:126.52):layout.apron_liner.depth,rear?18:h],
    [x,panel.outer,h],[x,y,z],[x,y,lip],[x,panel.outer,h+.23]
  ]);
  const n=stations.length-1;
  // Close the gap between the sloping rear fold and the old end walls.
  if(rear)for(const i of [0,n]){
    surface(2,1,(u,v)=>{
      const [x,y,z]=stations[i][2-u*2];
      return [x,y,v?z:Math.min(z,17.97)];
    },endWall,0xd7d9dc,i===n);
  }
  for(let j=rear&&joinedRoof?1:0;j<4;j++){
    surface(n,1,(u,v)=>stations[Math.round(u*n)][j+v],ceiling,
      j===2?0xd7d7d4:0xebeae6,!rear);
  }
}
// The departure stone receives sunlight. Its underside also needs to
// screen the lower storey in the shadow pass. Keep the reflector separate.
if(byName.has('court_lower')){
  const profile=layout.bridge_soffit;
  const links=floorSlabs.filter(p=>p.name.startsWith('floor_apron_link_')).sort((a,b)=>a.pos[0]-b.pos[0]);
  // The arched bridge brings its own rails, ties and supports as bridge_*
  // parts, so the USD haunch and piers under link_2 would duplicate them.
  const arched=byName.has('floor_apron_bridge_00');
  for(const p of floorSlabs){
    const [x,y,z]=p.pos,[a,b,c]=p.size,[qw,qx,qy,qz]=p.quat;
    if(y+b<byName.get('court_lower').pos[1]-byName.get('court_lower').size[1])continue;
    // Follow the box orientation, so a pitched deck keeps its underside flush.
    const turn=new T.Quaternion(qx,qy,qz,qw).normalize();
    add(cube,mat,0xd2cfc7,V(0,0,-c-.012).applyQuaternion(turn).add(V(x,y,z)),V(2*a,2*b,.023),turn);
    if(!profile||!links.slice(1,-1).includes(p)||(arched&&p.name==='floor_apron_link_2'))continue;
    const n=profile.length-1;
    for(const side of [-1,1]){
      for(const edge of [false,true]){
        surface(n,1,(u,v)=>{
          const [t,h]=profile[Math.round(n*u)];
          return [x+side*(a+(edge ? .025 : .066)),y+b*(2*t-1),edge?h+.012-.093*v:v?h:-.052];
        },mat,edge?0x393b3e:0xeeeae3,side===1);
      }
      const base=byName.get('court_lower');
      const low=base.pos[2]+base.size[2],ry=y+side*(b-.85);
      disc(x,ry,(low-2.57)/2,.36,-2.57-low,0xd9d6ce,columnPaint);
      for(const dx of [-1,1]){
        const start=V(x,ry,-3.16),delta=V(dx*1.476,-side*1.61,1.936);
        add(cylinder,columnPaint,0xd9d6ce,start.addScaledVector(delta,.5),V(.214,.214,delta.length()),
          new T.Quaternion().setFromUnitVectors(V(0,0,1),delta.normalize()));
      }
    }
  }
}
// H08. Connect the collar to the slot in the same frame as the Blender mast.
// The hidden lower section is inside the desk. Keep its existing USD collider.
const carrier=layout.apron_liner?.suspension,collar=byName.get('enquiry_collar');
if(carrier&&collar){
  const [foot,head,radius]=carrier.mast;
  const bottom=collar.pos[2]+collar.size[1];
  disc(foot[0],foot[1],(bottom+head[2])/2,radius,head[2]-bottom,0xecece9,columnPaint);
  for(const [a,b,r] of carrier.stays){
    const delta=V(...b).sub(V(...a));
    const center=V(...a).addScaledVector(delta,.5);
    const scale=V(r,r,delta.length());
    const q=new T.Quaternion().setFromUnitVectors(V(0,0,1),delta.normalize());
    add(cylinder,metal,0xbabfc3,center,scale,q);
  }
}
// The stop is still a navigation boundary. Its visual replacement and the
// low contact envelopes come from the same assembly as the Cycles study.
function addPortal(portal){
  const finishes={
    'Graphite metal':[metal,0x383c40], 'Silver edge':[metal,0xa2a7a8],
    'Frosted return':[mat,0x67767b], 'Distant pane':[mat,0x6f818a],
    'Passage diffuser':[led,0xfff3dc], 'Court horizon':[led,0xdcf3ff],
    'Lift bronze':[metal,0x967345], 'Lift glazing':[glass,0x63797a],
    'stone_floor':[stone,0xb6b2ae], wall:[endWall,0xbebbb6]
  };
  // Keep the upper room enclosed past the public slab. Approximate the
  // same pitched reveals here. Cycles adds the individual louvres.
  const {end,start,lift,boxes,piers,edge,width,soffit=14.85,pier_radius=.416}=portal.upper;
  for(const [,pos,dims] of boxes)add(cube,mat,0xa39d95,V(...pos),V(...dims));
  const pitch=Math.atan2(lift,end-start);
  const rise=y=>lift*(end-y)/(end-start);
  const slope=new T.Quaternion().setFromAxisAngle(V(1,0,0),-pitch);
  const near=joinedRoof?start:edge;
  const slab=(left,right,a,b,z,h,tint)=>{
    if(right<=left||b<=a)return;
    const y=(a+b)/2;
    add(cube,mat,tint,V((left+right)/2,y,soffit+rise(y)+z+h/2),
      V(right-left,(b-a)/cos(pitch),h),slope);
  };
  const centre=portal.banner[0][0];
  let cursor=centre-width/2;
  for(const {x,first,last,half} of [...(portal.upper.wells??[])].sort((a,b)=>a.x-b.x)){
    const a=Math.max(first,near),b=Math.min(last,end),l=x-half,r=x+half;
    slab(cursor,l,near,end,0,.26,0xb0aca4);
    slab(l,r,near,a,0,.26,0xb0aca4);
    slab(l,r,b,end,0,.26,0xb0aca4);
    slab(l,r,a,b,.56,.09,0xd9d9d6);
    for(const side of [l,r])slab(side-.046,side+.046,a,b,-.04,.67,0xbcbab7);
    for(const cut of [a,b])slab(l,r,cut-.045,cut+.045,-.04,.67,0xbcbab7);
    cursor=r;
  }
  slab(cursor,centre+width/2,near,end,0,.26,0xb0aca4);
  // Close the step from the recorded flat ceiling to the raised rear roof.
  if(!joinedRoof){
    const head=soffit+rise(edge)+.1;
    add(cube,mat,0xb0aca4,V(centre,edge,(head+14.25)/2),V(width,.22,head-14.25));
  }
  for(const [x,py] of piers){
    const h=soffit+.524+rise(py)-5;
    add(cylinder,columnPaint,0xd2cbc1,V(x,py,5+h/2),V(pier_radius,pier_radius,h));
  }
  const shades=[0xc5beb6,0xb7b0a9,0xc3bbb1,0xd1c8bd,0xbcb7af];
  shades.forEach((c,i)=>{finishes['Quay '+i]=[stone,c]});
  for(const [,pos,dims,finish] of portal.boxes){
    const [shader,tint]=finishes[finish];
    add(cube,shader,tint,V(...pos),V(...dims));
  }
  for(const [[x,y],[w,d]] of portal.contacts)block(x,y,w,d);
  const banner=byName.get('security_banner'),look=layout.materials[banner.material];
  function panel([[x,y,z],[w,d,h]],small){
    // Resample only the bound programme. Each surface keeps its own crop.
    let shader=lookOf(banner,look);
    const key=look.maps.emissiveColor;
    if(key!==undefined){
      const img=texture(key).image, sx=small ? .539 : .681;
      const sy=small?1.53:sx*img.width/img.height*h/w;
      const map=paint(1536,Math.round(1536*h/w),(g,W,H)=>{
        const left=(W-W/sx)/2,top=(H-H/sy)/2;
        g.drawImage(img,left,top,W/sx,H/sy);
        if(top>0){
          g.drawImage(img,0,0,img.width,1,left,0,W/sx,top+1);
          g.drawImage(img,0,img.height-1,img.width,1,left,H-top-1,W/sx,top+1);
        }
        g.globalCompositeOperation='multiply';
        for(const [scale,offset,amp,base,color] of [
          [5.84,.14,.116,.223,'#86d7fe'],[5.97,-.44,.106,.15,'#309efc'],[6.492,.551,.074,.087,'#1b83eb']]){
          g.fillStyle=color;g.beginPath();g.moveTo(0,H);
          for(let u=0;u<=256;u++)g.lineTo(W*u/256,H*(1-base-amp*cos(offset+u/256*scale)));
          g.lineTo(W,H);g.fill();
        }
      });
      map.wrapS=map.wrapT=T.ClampToEdgeWrapping;
      shader=material(5,shader.uniforms.gain.value*(small ? .554 : 1),map);
    }
    add(cube,metal,0x272f37,V(x,y+.07,z),V(w+.14,d+.09,h+.14));
    add(cube,shader,new T.Color().fromArray(look.rgb),V(x,y,z),V(w,d,h),undefined,banner);
  }
  panel(portal.banner,false);
  for(const spec of portal.flanks)panel(spec,true);
}
const portal=layout.court_portal;
if(portal)addPortal(portal);
// The plinth and panel share an edge reconstructed from USD station heights.
// Cache the unit box so copies of each island can still be instanced.
const deskProfiles=new Map();
function deskProfile([face,left,right],height){
  const key=[face,left,right,height].join('/');
  if(!deskProfiles.has(key)){
    const geo=cube.clone(),p=geo.attributes.position;
    for(let i=0;i<p.count;i++){
      if(p.getZ(i)*face>0)p.setZ(i,p.getZ(i)+(p.getX(i)<0?left:right)/height);
    }
    geo.computeVertexNormals();
    deskProfiles.set(key,geo);
  }
  return deskProfiles.get(key);
}
for(const part of visualParts){
  if(part.liner)continue;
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
  if(layout.court_returns&&part.name.startsWith('boat_batten_')){
    // Inner end faces the spine. Size the cap from its recorded section.
    const side=part.name.startsWith('boat_batten_l_')?1:-1;
    const seat=delta=>V(0,side*(b+delta),0).applyQuaternion(quat).add(V(x,y,z));
    add(cube,metal,0x907659,seat(.009),V(2.03*a,.089,2.04*c),quat);
    add(cube,led,0xffedcc,seat(.058),V(1.46*a,.022,1.53*c),quat);
  }
  if(part.name.startsWith('centre_cabinet_grille_')){
    // Fins are visual relief on a shared contact envelope.
    for(let k=-11;k<=11;k++)
      add(cube,metal,0x828487,V(x,y,z+k*.076),V(.916,.016,.042));
  }
  if(geo===cube&&shader===weathered)geo=stoneRelief(Math.floor(abs(x*13))%5);
  const garden=part.name.startsWith('garden_');
  if(geo===orb&&shader===foliage){
    const seed=Math.floor(abs(x*41))%5;
    geo=garden?gardenSpray(part.name.split('_')[2],seed):shrubSpray(seed);
  }
  if(garden&&geo===orb&&shader===weathered){
    geo=stoneRelief(Math.floor(abs(x*13))%5);
    scale.multiplyScalar(1.64);
  }
  if(part.obstacle){
    const half=scale.clone();
    if(part.shape==='box')half.multiplyScalar(.5);
    if(part.shape==='cylinder')half.z=b;
    const basis=new T.Matrix4().makeRotationFromQuaternion(quat).elements;
    const extent=k=>abs(basis[k])*half.x+abs(basis[k+4])*half.y+abs(basis[k+8])*half.z;
    block(x,y,2*extent(0),2*extent(1));
  }
  if(portal?.replace.includes(part.name))continue;
  if(part.join_z)geo=deskProfile(part.join_z,scale.z);
  if(part.join_y){
    const [side,low,high]=part.join_y;
    geo=cube.clone();
    const p=geo.attributes.position;
    for(let i=0;i<p.count;i++){
      if(p.getY(i)*side>0)p.setY(i,(p.getZ(i)<0?low:high)/scale.y);
    }
    geo.computeVertexNormals();
  }
  if(geo===cube && shader===enamel){
    geo=roundedBox(scale.x,scale.y,scale.z,.008);scale=V(1,1,1);
  }
  if(geo===cube && shader===mat && ['checkin_counter','kiosk','monitor','luggage','partition','baggage_scale'].includes(part.class)){
    geo=roundedBox(scale.x,scale.y,scale.z);scale=V(1,1,1);
  }
  const rgb=new T.Color().fromArray(look.rgb);
  if(shader===led)rgb.fromArray(look.glow).multiplyScalar(1/610);
  if(shader===foliage&&!garden){
    add(orb,shader,rgb.clone().multiplyScalar(.54),V(x,y,z-.07*c),V(a*.68,b*.69,c*.77),quat,part);
  }
  add(geo,shader,rgb,V(x,y,z),scale,quat,part);
}
submit();
uniforms.contact.value=shadeMap();
const depth=new T.WebGLRenderTarget(4096,3072);
depth.depthTexture=new T.DepthTexture(4096,3072);
const target=V(originX,originY,floorPart.pos[2]);
const reach=Math.hypot(halfWidth,halfDepth,floorPart.size[2])+10;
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
scene.background=new T.Color(0xd1dfec).multiplyScalar(min(1,uniforms.skyPower.value));
const finishes=scene.children.filter(o=>o.material===floor||o.material===carpet);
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
    c+=halo*.012;
    c=(c-.45)*1.098+.482;
    c=mix(vec3(dot(c,vec3(.2126,.7152,.0722))),c,.978);
    c*=vec3(1.003,1.,1.006);
    c*=1.04-.33*dot(st-.5,st-.5);
    // Compress the top of the response before writing the display buffer.
    // This keeps a bright window and its mullions from clipping together.
    vec3 high=max(c-.83,vec3(0.));
    c=min(c,vec3(.83))+.17*(1.-exp(-high/.17));
    gl_FragColor=vec4(c,1.);
  }`
});
postScene.add(new T.Mesh(new T.PlaneGeometry(2,2),grade));


const flipZ=new T.Matrix4().makeScale(1,1,-1), flipY=new T.Matrix4().makeScale(1,-1,1);
// Capture a local reflection probe at rest. Refresh only after moving into
// a different bay, and never sample the target while it is being written.
const probeRT=new T.WebGLCubeRenderTarget(192,{generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter});
const probe=new T.CubeCamera(.10,420,probeRT);
// A moving camera must not drag reflections across stationary surfaces.
// For the F film capture architecture only, before adding animated meshes.
// The weight is computed at the surface, including in the planar mirror.
function captureConcourse(fx,fy){
  const hallRT=new T.WebGLCubeRenderTarget(192,{generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter});
  const second=new T.CubeCamera(.10,420,hallRT);
  for(const o of finishes)o.visible=false;
  probe.position.set(fx-11,fy-29,2.2);
  second.position.set(fx-11,fy-2,2.2);
  probe.update(renderer,scene);
  second.update(renderer,scene);
  const gallery=byName.get('west_gallery_valance');
  if(gallery){
    const [x,y]=gallery.pos;
    const west=new T.WebGLCubeRenderTarget(192,{generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter});
    const wing=new T.CubeCamera(.10,420,west);
    wing.position.set(x+2.,y,2.15);
    wing.update(renderer,scene);
    uniforms.gallerySpan.value.set(x,y,5.2,gallery.size[0]);
    uniforms.galleryProbe.value=west.texture;
  }
  for(const o of finishes)o.visible=true;
  uniforms.panorama.value=probeRT.texture;
  uniforms.hallProbe.value=hallRT.texture;
  uniforms.probeRange.value.set(probe.position.y,second.position.y);
  uniforms.hasProbe.value=true;
}
// The landing has a coplanar run of glazing and brushed steel. Locate the
// reflecting plane from the glazing in the USD, including its orientation.
// The ordinary environment probes remain the fallback outside its frustum.
function elevationMirror(pane,side,target){
  if(!pane)return ()=>0;
  const [w,x,y,z]=pane.quat,rotation=new T.Quaternion(x,y,z,w);
  const axis=side?0:1;
  const n=(side?V(1,0,0):V(0,-1,0)).applyQuaternion(rotation);
  const centre=V(...pane.pos).addScaledVector(n,pane.size[axis]);
  const plane=new T.Plane().setFromNormalAndCoplanarPoint(n,centre);
  const descriptor=side?uniforms.sidePanel:uniforms.landing;
  descriptor.value.set(n.x,n.y,n.z,plane.constant);
  const flipX=new T.Matrix4().makeScale(-1,1,1);
  const flip=new T.Matrix4().makeRotationFromQuaternion(rotation)
    .multiply(new T.Matrix4().makeScale(side?-1:1,side?1:-1,1))
    .multiply(new T.Matrix4().makeRotationFromQuaternion(rotation.clone().invert()));
  flip.setPosition(n.clone().multiplyScalar(-2*plane.constant));
  const virtual=camera.clone();
  const reflectedVP=side?uniforms.sideVP.value:uniforms.landingVP.value;
  const area=new T.Box3();
  for(let i of [-1,1])for(let j of [-1,1]){
    const edge=(side?V(j*.17,i*pane.size[1],0):V(i*pane.size[0],j*.17,0))
      .applyQuaternion(rotation).add(centre);
    area.expandByPoint(edge.clone().setZ(0));
    area.expandByPoint(edge.clone().setZ(pane.pos[2]+pane.size[2]));
  }
  const frustum=new T.Frustum(),vp=new T.Matrix4();
  return ()=>{
    const dist=plane.distanceToPoint(camera.position);
    if(dist<=.06||dist>=19)return 0;
    vp.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
    if(!frustum.setFromProjectionMatrix(vp).intersectsBox(area))return 0;
    virtual.copy(camera);
    virtual.matrix.multiplyMatrices(flip,camera.matrixWorld).multiply(flipX);
    virtual.matrix.decompose(virtual.position,virtual.quaternion,virtual.scale);
    virtual.updateMatrixWorld();
    // Replace the near plane with the landing plane. This prevents the
    // shaft's interior or a second copy of the door appearing in the metal.
    const clip=plane.clone();
    clip.constant-=.069;
    clip.applyMatrix4(virtual.matrixWorldInverse);
    const q=new T.Vector4(Math.sign(clip.normal.x),Math.sign(clip.normal.y),1,1)
      .applyMatrix4(virtual.projectionMatrixInverse);
    const c=new T.Vector4(clip.normal.x,clip.normal.y,clip.normal.z,clip.constant);
    if(c.dot(q)<.001)return 0;
    c.multiplyScalar(2/c.dot(q));
    const e=virtual.projectionMatrix.elements;
    e[2]=c.x;e[6]=c.y;e[10]=c.z+1;e[14]=c.w;
    virtual.projectionMatrixInverse.copy(virtual.projectionMatrix).invert();
    reflectedVP.multiplyMatrices(virtual.projectionMatrix,virtual.matrixWorldInverse);
    target.viewport.set(0,side?720:0,1280,720);
    target.scissor.copy(target.viewport);
    renderer.setRenderTarget(target);
    renderer.render(scene,virtual);
    return T.MathUtils.smoothstep(dist,.06,.35)*(1-T.MathUtils.smoothstep(dist,11,19));
  };
}
// Two perpendicular planes need different reflected cameras. Keep both
// views in a scissored atlas to stay inside the WebGL sampler budget.
function landingReflection(){
  const door=layout.parts.find(p=>/^lift_\d+_door_0_0$/.test(p.name));
  if(!door)return ()=>{};
  const skin=i=>byName.get(door.name.replace(/door_0_0$/,'glass_'+i));
  const target=new T.WebGLRenderTarget(1280,1440,{generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter});
  target.scissorTest=true;
  const front=elevationMirror(skin(3),false,target);
  const flank=elevationMirror(skin(2),true,target);
  return ()=>{
    uniforms.inLanding.value=true;
    const a=front(),b=flank();
    uniforms.inLanding.value=false;
    uniforms.landingImage.value=target.texture;
    uniforms.landingWeight.value=a;
    uniforms.sideWeight.value=b;
  };
}
const renderLanding=landingReflection();
function drawWorld(){
  uniforms.landingImage.value=null;
  uniforms.landingWeight.value=0;
  uniforms.sideWeight.value=0;
  camera.updateMatrixWorld();
  // Reflect both the eye and the basis, preserving Go1 roll. Floor shader flips screen Y.
  mirror.copy(camera);
  mirror.matrix.multiplyMatrices(flipZ,camera.matrixWorld).multiply(flipY);
  mirror.matrix.decompose(mirror.position,mirror.quaternion,mirror.scale);
  for(const o of finishes)o.visible=false;
  uniforms.reflected.value=null;
  if(!uniforms.hasProbe.value||(!uniforms.hallProbe.value&&probe.position.distanceTo(camera.position)>12)){
    uniforms.hasProbe.value=false;uniforms.panorama.value=null;
    probe.position.copy(camera.position);probe.update(renderer,scene);
    uniforms.panorama.value=probeRT.texture;uniforms.hasProbe.value=true;
  }
  uniforms.inStoneMirror.value=true;
  renderer.setRenderTarget(reflection);renderer.render(scene,mirror);
  uniforms.inStoneMirror.value=false;
  for(const o of finishes)o.visible=true;
  uniforms.reflected.value=reflection.texture;
  renderLanding();
  renderer.setRenderTarget(frameTarget);renderer.render(scene,camera);
  renderer.setRenderTarget(null);renderer.render(postScene,screenCam);
}
