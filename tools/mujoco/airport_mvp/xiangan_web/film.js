// Offline fixed-step camera and passenger pass, sharing terminal.js with roam.
const height=width*9/16;
renderer.setSize(width,height,false);
renderer.getDrawingBufferSize(uniforms.viewport.value);
frameTarget.setSize(width,height);
reflection.setSize(width*.75,height*.75);
camera.aspect=width/height;camera.up.set(0,0,1);
const hemi=new T.HemisphereLight(0xfafcff,0xe2d4c8,2.39);
hemi.position.set(0,0,1);
const key=new T.DirectionalLight(0xfff7ef,1.44);
key.position.set(-5,-6,9);
const curtainLight=new T.DirectionalLight(0xdcf0ff,.84);
curtainLight.position.set(0,-22,5.4);
const overhead=new T.DirectionalLight(0xffecd9,.83);
overhead.position.set(.2,5,8);
scene.add(hemi,key,curtainLight,overhead);

const cloth={},loader=new T.TextureLoader(),maps={};
// The broad indoor key still comes from the hall. Short-range visibility
// is carried by the articulated vertices, including across UV seams.
function shadeFace(shader,cornea=false){
  shader.uniforms.faceCurb=uniforms.panorama;
  shader.uniforms.faceHall=uniforms.hallProbe;
  shader.uniforms.faceRange=uniforms.probeRange;
  shader.vertexShader='attribute vec2 localLight; varying vec2 faceLight;\n'+shader.vertexShader
    .replace('#include <begin_vertex>','#include <begin_vertex>\nfaceLight=localLight;');
  shader.fragmentShader='uniform samplerCube faceCurb,faceHall; uniform vec2 faceRange; varying vec2 faceLight;\n'+shader.fragmentShader
    .replace('#include <lights_phong_fragment>',`#include <lights_phong_fragment>
      float eye=smoothstep(.15,.75,faceLight.y);
      float shade=(1.-faceLight.x)*(1.-.57*eye);
      // Skin retains a little more red light in the penumbra. The wet
      // ocular surface catches a tighter highlight than the cheek.
      material.diffuseColor*=1.-shade*vec3(.49,.56,.57);
      // Model light from the suspended roof separately from the warmer
      // upward diffuse return. The face orientation is in world space.
      vec3 normalWorld=inverseTransformDirection(normal,viewMatrix);
      float skylit=clamp(normalWorld.z*.75-.33*normalWorld.y,-1.,1.);
      material.diffuseColor*=vec3(.987,.982,.971)+vec3(.071,.092,.119)*skylit;
      material.specularColor=mix(specular,vec3(.095,.10,.106),eye)*(1.-.64*shade);
      material.specularShininess=mix(28.,112.,eye);`)
    .replace('#include <opaque_fragment>',`
      // Darken the clear rim of the globe under the upper lid. Sample
      // an environment highlight from both sides of the hall. Use the
      // same cubemaps as the luggage, but keep window edges in the eye.
      vec3 look=inverseTransformDirection(reflect(-normalize(vViewPosition),normal),viewMatrix);
      float positionY=cameraPosition.y-(vViewPosition*mat3(viewMatrix)).y;
      float region=smoothstep(faceRange.x,faceRange.y,positionY);
      float lod=mix(3.1,1.24,eye);
      vec3 room=mix(textureLod(faceCurb,look,lod).rgb,textureLod(faceHall,look,lod).rgb,region);
      float grazing=pow(1.-clamp(dot(normal,normalize(vViewPosition)),0.,1.),3.);
      float wet=eye*(${cornea?'(.083+.143*grazing)*(1.-.57*lid)':'(.157+.16*grazing)'});
      outgoingLight*=1.-.07*eye;
      outgoingLight+=room*room*(wet+(.014+.063*grazing)*(1.-shade));
      #include <opaque_fragment>`);
}
// Stubble follows M01's facial UV island, away from the separate eyes,
// lips, scalp and ears. Match the footprint of the grain to the pixel
// so the fine hair does not sparkle as the performer moves.
function shavedJaw(shader){
  shadeFace(shader,true);
  shader.uniforms.pores={value:grain};
  shader.fragmentShader='uniform sampler2D pores;\n'+shader.fragmentShader.replace(
    '#include <map_fragment>',`#include <map_fragment>
      vec2 st=vec2(vMapUv.x-.5,1.-vMapUv.y);
      float x=abs(st.x),y=st.y;
      vec2 growth=texture2D(pores,st*1.85).rg;
      float variation=texture2D(pores,st*.051).b;
      float mottling=texture2D(pores,st*.015).b;
      float wisps=texture2D(pores,st*.23).r;
      // M002 uses a single radial UV chart on both eyes. Tint the
      // iris below the reflecting cornea. The lid shadow grades over
      // the upper sclera and remains visible through the specular pass.
      vec2 cornea=vec2(st.x+.237,st.y-.932);
      float radius=length(cornea);
      float iris=1.-smoothstep(.016,.0195,radius);
      float pupil=1.-smoothstep(.0053,.0078,radius);
      float lid=smoothstep(-.001,.019,-cornea.y)*(1.-smoothstep(.046,.060,radius));
      diffuseColor.rgb*=mix(vec3(1.),vec3(.67,.439,.257),iris);
      diffuseColor.rgb*=1.-.53*pupil-.26*lid;
      float cheek=.413+.024*variation-.121*pow(smoothstep(.036,.217,x),1.31);
      float jaw=smoothstep(cheek-.066,cheek+.054,y)*
        (1.-smoothstep(.475,.562,y))*(1.-smoothstep(.165,.237,x));
      float above=smoothstep(.36,.391,y)*(1.-smoothstep(.05,.082,x));
      float lips=1.-smoothstep(.049,.067,length(vec2(x,(y-.407)*2.7)));
      float temple=smoothstep(.137,.175,x)*(1.-smoothstep(.195,.219,x));
      float sideburn=temple*smoothstep(.274,.306,y)*(1.-smoothstep(.356,.408,y));
      float beard=max(max(jaw,above*.84),sideburn)*(1.-lips);
      float coverage=texture2D(pores,st*vec2(.47,.201)).r;
      float density=.16+.226*growth.r+.34*variation+.164*wisps+.062*mottling;
      density+=.23*(coverage-.5);
      float chin=1.-smoothstep(.016,.055,x);
      beard*=1.-chin*.41*(1.-smoothstep(.0,.019,abs(y-.436)));
      diffuseColor.rgb*=1.-beard*vec3(.764,.79,.807)*density;
      diffuseColor.rgb*=.963+.055*growth.g+.018*variation;
      float cheekbone=smoothstep(.047,.113,x)*(1.-smoothstep(.142,.208,x));
      float blush=cheekbone*(1.-smoothstep(.012,.066,abs(y-.337)));
      diffuseColor.rgb*=1.+vec3(.021,-.041,-.045)*blush;
      // Two shallow hollows on the same face chart as the original
      // eyelids, plus a hint of colour at the side of each nostril.
      // The soft border follows the orbital ridge in the atlas.
      float browLine=.245+.013*smoothstep(.074,.117,x)+.004*st.x;
      float brow=1.-smoothstep(.003,.017,abs(y-browLine));
      brow*=smoothstep(.022,.048,x)*(1.-smoothstep(.091,.125,x));
      diffuseColor.rgb*=1.-brow*.23;
      float upper=abs(y-(.267+.011*smoothstep(.041,.107,x)));
      float rim=1.-smoothstep(.003,.012,upper);
      rim*=smoothstep(.02,.055,x)*(1.-smoothstep(.088,.115,x));
      diffuseColor.rgb*=1.-vec3(.105,.121,.117)*rim;
      float lipsTone=smoothstep(.032,.044,x)*(1.-smoothstep(.054,.065,x));
      diffuseColor.rgb*=1.-.185*lipsTone*(1.-smoothstep(.002,.008,abs(y-.409)));
      float orbit=length(vec2((x-.07)*.54,y-.293));
      float socket=(1.-smoothstep(.009,.031,orbit))*smoothstep(.284,.299,y);
      float fold=abs(x-.045-.52*(y-.359));
      float smile=1.-smoothstep(.001,.012,fold);
      smile*=smoothstep(.346,.372,y)*(1.-smoothstep(.378,.42,y));
      diffuseColor.rgb*=1.-vec3(.106,.143,.151)*(socket+1.05*smile);
      diffuseColor.rgb*=1.+(.034*variation+.02*mottling+.032*wisps-.043)*blush;
    `);
}
await Promise.all(Object.entries(textures).map(async ([name,url])=>{
  const map=maps[name]=await loader.loadAsync(url);
  map.anisotropy=4;map.wrapS=map.wrapT=T.RepeatWrapping;
}));
for(const [name,map] of Object.entries(maps)){
  if(name.endsWith('_normal'))continue;
  const mask=name.endsWith('_opacity'),head=name.endsWith('_head');
  const normalMap=maps[name+'_normal']||null;
  cloth[name]=new T.MeshPhongMaterial({
    map,normalMap,normalScale:new T.Vector2(.44,.44),
    shininess:mask?15:head?19:9,specular:new T.Color().setRGB(...(mask?[.014,.011,.009]:head?[.032,.021,.016]:[.009,.009,.009])),
    alphaTest:mask ? .68 : 0,side:mask?T.DoubleSide:T.FrontSide
  });
  if(head)cloth[name].onBeforeCompile=shader=>shadeFace(shader);
  if(name==='m002_head')cloth[name].onBeforeCompile=shavedJaw;
  if(name==='m006_head')cloth[name].onBeforeCompile=shader=>{
    shadeFace(shader,true);
    // The curved M006 cornea uses its own circular atlas patch.
    // Reduce the reflected sky under the upper lid in downward gaze.
    shader.fragmentShader=shader.fragmentShader.replace('#include <map_fragment>',
      `#include <map_fragment>
        vec2 irisUV=vec2(vMapUv.x-.263,.068-vMapUv.y);
        float eyeDisk=1.-smoothstep(.045,.063,length(irisUV));
        float lid=eyeDisk*(1.-smoothstep(-.016,.012,irisUV.y));
        diffuseColor.rgb*=1.-.48*lid-.26*eyeDisk;
      `);
  };
}
function unpack(text,type){
  const bytes=atob(text),data=new Uint8Array(bytes.length);
  for(let i=0;i<data.length;i++)data[i]=bytes.charCodeAt(i);
  return new type(data.buffer);
}
for(const a of Object.values(cast)){
  const geo=new T.BufferGeometry();
  geo.setIndex(new T.BufferAttribute(unpack(a.indices,Uint16Array),1));
  geo.setAttribute('uv',new T.BufferAttribute(unpack(a.uv,Float32Array),2));
  let start=0;
  a.sizes.forEach((size,i)=>{geo.addGroup(start,size,i);start+=size});
  a.geo=geo;a.xyz=unpack(a.xyz,Int16Array);a.face=unpack(a.face,Float32Array);
  a.neck=unpack(a.neck,Float32Array);
  a.jaw=unpack(a.jaw,Float32Array);
  const visibility=unpack(a.visibility,Uint8Array),localLight=new Uint8Array(visibility.length*2);
  for(let i=0;i<visibility.length;i++)localLight[2*i]=visibility[i];
  for(let i=0;i<a.face.length;i+=8){
    if(a.face[i+6]>0)localLight[a.face[i]*2+1]=255;
  }
  geo.setAttribute('localLight',new T.BufferAttribute(localLight,2,true));
  // UV seams duplicate a vertex. Track those pairs once at load time,
  // keeping separate materials and sharp clothing creases independent.
  // The opacity atlas includes overlapping cards on tangential planes.
  // Share the shading direction around the skull, leaving the underlying
  // triangles and their coverage untouched.
  const slot=a.names.findIndex(name=>name.endsWith('_opacity'));
  a.fibres=[];
  if(slot>=0){
    const {start,count}=geo.groups[slot];
    const active=new Set();
    for(let i=start;i<start+count;i++)active.add(geo.index.getX(i)*3);
    a.fibres=[...active];
  }
  a.seams=[];
  for(const {start,count} of geo.groups){
    const seen=new Map(),visited=new Set();
    for(let j=start;j<start+count;j++){
      const k=geo.index.getX(j)*3;
      if(visited.has(k))continue;
      visited.add(k);
      const key=a.xyz[k]*4294967296+a.xyz[k+1]*65536+a.xyz[k+2];
      if(seen.has(key))a.seams.push([k,seen.get(key)]);
      else seen.set(key,k);
    }
  }
}
const rubber=new T.MeshPhongMaterial({color:0x505156,shininess:18}),alloy=new T.MeshPhongMaterial({color:0xbac3ce});
const gripTrim=new T.MeshPhongMaterial({color:0x676974,shininess:17});
const shells=[0x62687a,0x778faf,0xc2b9b4,0xab6b6b,0x86aba7,0xc69b70].map(color=>
  new T.MeshPhongMaterial({color,shininess:32}));
// Coloured ABS over a clear coat. Sample the same architectural probes
// as the floor, blending in world space as luggage crosses the concourse.
for(const finish of [...shells,alloy,gripTrim]){
  const brushed=finish===alloy;
  finish.onBeforeCompile=shader=>{
    Object.assign(shader.uniforms,{
      baggageCurb:uniforms.panorama,baggageHall:uniforms.hallProbe,
      baggageRange:uniforms.probeRange,baggagePolish:{value:brushed?.29:finish===gripTrim?.055:.11}
    });
    shader.fragmentShader=`uniform samplerCube baggageCurb,baggageHall;
      uniform vec2 baggageRange;
      uniform float baggagePolish;
    `+shader.fragmentShader.replace('#include <opaque_fragment>',`
      vec3 ray=inverseTransformDirection(reflect(-normalize(vViewPosition),normal),viewMatrix);
      float y=cameraPosition.y-(vViewPosition*mat3(viewMatrix)).y;
      float bay=smoothstep(baggageRange.x,baggageRange.y,y);
      vec3 env=mix(textureLod(baggageCurb,ray,2.05).rgb,textureLod(baggageHall,ray,2.05).rgb,bay);
      float grazing=pow(1.-clamp(dot(normalize(vViewPosition),normal),0.,1.),4.);
      outgoingLight=mix(outgoingLight,env,baggagePolish+grazing*.29);
      #include <opaque_fragment>`);
  };
  finish.customProgramCacheKey=()=>'concourse-shell';
}
const wheel=new T.CylinderGeometry(.032,.032,.029,18);
const hub=new T.CylinderGeometry(.013,.013,.032,14);
const trim=new T.MeshPhongMaterial({color:0x73757c,shininess:22});
const fit=new T.MeshPhongMaterial({color:0x57565c,shininess:12});
const badge=new T.MeshPhongMaterial({color:0x98999d,shininess:48});
function piece(parent,mat,x,y,z,w,d,h,bevel=false){
  const o=new T.Mesh(bevel?roundedBox(w,d,h):cube,mat);
  if(!bevel)o.scale.set(w,d,h);
  parent.add(o);o.position.set(x,y,z);
  return o;
}
// Keep bag details independent of gait phase. The walking streams use
// phase increments of seven, which cancel sequential indices modulo 8.
function caseStyle(index){
  let n=Math.imul(index+71,0x9e3779b1);
  n=Math.imul(n^(n>>>16),0x7feb352d);
  return (n^(n>>>15))>>>0;
}
const tagStock=new T.MeshPhongMaterial({color:0xe9e4df,shininess:4});
const caseBands=[0x88595a,0x57585b,0x456772].map(color=>new T.MeshPhongMaterial({color,shininess:5}));
function luggage(parent,tone,[hx,hy,hz],style){
  const group=new T.Group(),shell=shells[tone],h=[.56,.49,.63,.53,.58,.46][tone],z=h/2+.071;
  parent.add(group);group.position.set(hx,hy+.096,0);
  // Two moulded halves, recessed expansion band and zip pulls.
  const w=[.37,.35,.405,.345,.38,.33][tone],r=w/2;
  for(const side of [-1,1]){
    piece(group,shell,0,side*.063,z,w,.119,h,true);
    const frame=(style>>>12)%5===0;
    const ribs=frame?5:style%5===1?2:3+(tone+style)%3;
    const horizontal=frame||tone===5||(style>>>5)%7<3;
    const wide=!frame&&(style>>>13)%3===1;
    const depth=wide?.014:.01;
    if(frame){
      piece(group,alloy,0,side*.014,z,w+.002,.007,h+.002);
      piece(group,gripTrim,side*(r+.003),0,z+.071,.013,.047,.062,true);
      piece(group,trim,side*(r+.01),0,z+.071,.005,.03,.038);
    }
    for(let j=-ribs;j<=ribs;j++){
      const offset=j/(ribs+.7);
      if(horizontal)piece(group,shell,0,side*.122,z+offset*(h/2-.044),w-.085,depth,wide?.034:.017,true);
      else piece(group,shell,offset*(r-.037),side*.122,z,wide?.027:.017,depth,h-.099,true);
    }
    const xBadge=frame?-r*.51:style%3===2?r*.51:0;
    piece(group,fit,xBadge,side*.127,z+h/2-.076,.08,.007,.024,true);
    piece(group,badge,xBadge,side*.131,z+h/2-.076,.053,.002,.009);
    if(tone!==5&&(style+tone)%5===0){
      // A webbing strap around a subset of the cases.
      const band=caseBands[(style>>>4)%3];
      piece(group,trim,0,.135*side,z-.012,w-.035,.003,.003);
      piece(group,band,0,.131*side,z-.026,w-.014,.006,.042,true);
      piece(group,band,(r-.003)*side,0,z-.026,.007,.262,.042,true);
      if(side>0){
        piece(group,rubber,-.045,.135,z-.026,.061,.012,.045,true);
        piece(group,trim,-.045,.141,z-.026,.027,.006,.03,true);
      }
    }
    for(const end of [-1,1]){
      const x=side*(r-.048),y=end*.079;
      piece(group,rubber,x,y,.069,.057,.06,.035,true);
      for(const [shape,finish] of [[wheel,rubber],[hub,trim]]){
        const o=new T.Mesh(shape,finish);
        group.add(o);o.rotation.z=PI/2;o.position.set(x,y,.032);
      }
    }
    piece(group,alloy,side*.061,-.096,(hz+h+.066)/2,.016,.018,hz-.066-h);
    piece(group,fit,side*.061,-.096,h+.076,.029,.032,.015,true);
    piece(group,trim,side*.061,-.096,(hz+h+.074)/2,.021,.022,.014);
    piece(group,rubber,side*.061,0,h+.079,.028,.046,.018,true);
  }
  // A side carry grip anchored into the rear shell, and zip hardware
  // on the opening side. Do not alter the trolley grip or wheelbase.
  if((style>>>7)%3!==1){
    for(const end of [-1,1])
      piece(group,fit,-r-.002,.048,z+end*.065,.015,.032,.032,true);
    piece(group,rubber,-r-.012,.048,z,.015,.028,.138,true);
  }
  piece(group,rubber,0,0,z,w-.012,.043,h-.012,true);
  piece(group,trim,0,0,z,w-.009,.005,h-.009);
  piece(group,rubber,0,0,h+.095,.142,.032,.019,true);
  for(const dy of [-.009,.009])
    piece(group,badge,r-.003,dy,z+h*.29,.006,.011,.049,true);
  if((style>>>16)%5===0 && tone!==1){
    // A folded label around the fixed carry handle. Keep the short tail
    // against the outer shell, clear of the hand and telescoping rails.
    const x=(style>>>19)%2?.04:-.04;
    piece(group,tagStock,x,.054,h+.105,.042,.146,.003);
    piece(group,tagStock,x,-.018,h+.088,.042,.004,.036);
    piece(group,tagStock,x,.128,h+.06,.042,.004,.094);
    for(const [i,width] of [.002,.004,.002,.006,.003].entries())
      piece(group,fit,x,.1305,h+.053-i*.006,.028,.001,width);
  }
  piece(group,rubber,0,-.096,hz,.17,.033,.029,true);
  for(const side of [-1,1]){
    piece(group,gripTrim,side*.073,-.096,hz-.002,.026,.035,.029,true);
    piece(group,trim,side*.061,-.096,hz-.017,.019,.023,.009,true);
  }
  piece(group,gripTrim,0,-.096,hz+.014,.044,.018,.004,true);
}
const screen=new T.MeshBasicMaterial({map:paint(96,192,g=>{
  g.fillStyle='#def1f6';g.fillRect(0,0,96,192);
  g.fillStyle='#197bbf';g.fillRect(0,0,96,55);g.fillRect(8,159,80,22);
  for(let i=0;i<6;i++)g.fillRect(8,67+i*13,i%2?64:43,4);
})});
function phone(parent){
  const o=new T.Group();parent.add(o);
  piece(o,rubber,0,0,0,.078,.154,.013,true);
  const display=new T.Mesh(new T.PlaneGeometry(.07,.142),screen);
  display.position.z=.007;o.add(display);
  // Rear camera glass and raised rim. Position and orientation come
  // from the same pose samples as the passenger's hand.
  piece(o,fit,.017,-.055,-.007,.031,.033,.003,true);
  for(const x of [.011,.023])piece(o,rubber,x,-.061,-.009,.010,.010,.002,true);
  return o;
}
// The body atlas includes hands, neck and shoes. Only tint fabric islands.
// A variant is assigned once per rig across all of its poses and all aisles.
const palette=[
  [.29,.39,.50],[.72,.74,.72],[.26,.31,.30],[.46,.32,.27],
  [.52,.59,.67],[.27,.26,.32],[.63,.56,.42],[.27,.43,.45],
  [.84,.81,.76],[.60,.41,.43],[.37,.39,.45]
];
const fabric={
  f01:[1.42,'smoothstep(.028,.10,c.r-c.g)*(1.-smoothstep(.01,.06,c.g-c.b))'],
  f02:[1.31,'max(step(dx,.156)*step(atlas.y,.76),step(.296,atlas.y)*step(atlas.y,.49))'],
  f03:[2.51,'smoothstep(.025,.15,c.b-c.g)'],
  f04:[3.18,'step(atlas.y,.55)*step(c.r,.50)*step(c.b,c.r)'],
  f05:[1.35,'max(step(dx,.16)*step(atlas.y,.77),step(.303,atlas.y)*step(atlas.y,.47))'],
  f07:[3.25,'step(atlas.y,.54)*step(c.r,.47)*step(c.b,c.r)'],
  f08:[1.40,'step(dx,.158)*step(atlas.y,.77)'],
  f09:[2.08,'max(step(dx,.158),step(.298,atlas.y)*step(atlas.y,.45))*step(l,.59)'],
  f11:[3.18,'step(.03,l)*step(l,.45)*step(atlas.y,.60)'],
  f12:[3.95,'step(c.r-c.g,.04)*step(c.b-c.r,.04)*step(l,.33)'],
  m01:[1.45,'max(step(dx,.177),step(.430,atlas.y)*step(atlas.y,.617)*step(c.r-c.b,.111))'],
  m02:[1.56,'step(atlas.y,.81)*smoothstep(.20,.43,l)'],
  m03:[2.36,'step(atlas.y,.81)*smoothstep(.07,.23,l)'],
  m04:[2.74,'step(atlas.y,.74)*step(c.r-c.b,.012)*step(c.b-c.r,.09)'],
  m05:[1.19,'step(dx,.22)*smoothstep(.05,.18,c.r-c.b)*smoothstep(.28,.54,l)'],
  m06:[2.58,'smoothstep(.045,.19,c.r-c.g)*(1.-smoothstep(.015,.08,c.g-c.b))'],
  m07:[1.93,'step(atlas.y,.82)*step(c.r-c.b,.038)*step(c.b-c.r,.04)'],
  m08:[1.52,'step(atlas.y,.76)*smoothstep(.25,.53,l)'],
  m09:[3.8,'step(atlas.y,.84)*step(dx,.174)'],
  m10:[2.83,'step(atlas.y,.84)*smoothstep(.03,.12,c.r-c.g)'],
  m11:[3.45,'step(dx,.16)*step(atlas.y,.84)'],
  m12:[2.12,'step(atlas.y,.83)*max(step(dx,.162),step(.45,atlas.y))']
};
const copies=new Map();
// The calf of the tall boot and the tucked cargo hem share a ring on
// F04. On the straight denim variant carry the fabric over the boot,
// preserving its sole and the animated ankle. Work on both UV duplicates.
function trouserHem(a){
  const legs=[[],[]],xyz=a.xyz;
  for(let i=0;i<a.geo.attributes.uv.count*3;i+=3){
    const z=xyz[i+2]*.0001;
    if(z<.095||z>.40)continue;
    const amount=T.MathUtils.smoothstep(z,.096,.146)*(1-T.MathUtils.smoothstep(z,.16,.40));
    legs[Number(xyz[i]>0)].push([i,amount]);
  }
  return pos=>{
    for(const leg of legs){
      let x=0,y=0;
      for(const [i] of leg){x+=pos[i];y+=pos[i+1]}
      x/=leg.length;y/=leg.length;
      for(const [i,w] of leg){
        const u=pos[i]-x,v=pos[i+1]-y;
        const scale=w*.019/max(.028,Math.hypot(u,v));
        pos[i]+=scale*u;pos[i+1]+=scale*v;
      }
    }
  };
}
const overBoots=(rig,instance)=>rig==='f04'&&instance>0&&instance%3===0;
function outfit(actor,a,yaw){
  const rig=actor.split('_')[0],instance=copies.get(rig)||0;
  copies.set(rig,instance+1);
  const materials=a.names.map(n=>cloth[n]);
  const body=a.names.findIndex(n=>n.endsWith('_body'));
  if(body<0||!fabric[rig])return materials;
  const k=(instance*7+Number(rig.slice(1))*3+(rig.startsWith('f')?3:0))%palette.length;
  const [scale,mask]=fabric[rig],variant=instance>0;
  const top=materials[body].clone();
  // A single wardrobe can appear in several lanes. Independently style
  // the cargo panels, denim, piping and shoe inserts.
  // Work only inside known UV islands to keep skin and tattoos intact.
  const details=rig==='f09'?`
    // A cardigan has a separate placket, lining, lapel and pockets.
    // The cuff never shares UVs with the hands above the shoe panels.
    float back=step(dx,.16)*step(atlas.y,.459);
    float front=step(dx,.187)*step(.445,atlas.y)*step(atlas.y,.909);
    float sleeve=step(.29,atlas.y)*step(atlas.y,.484);
    float opening=1.-smoothstep(.016,.048,dx+abs(atlas.y-.537)*.46);
    float button=1.-smoothstep(.008,.021,length(atlas-vec2(.504,.673)));
    float lining=(1.-step(.062,dx))*step(.598,atlas.y);
    float jeans=step(.206,dx)*step(.549,atlas.y);
    c=mix(c,shortDye*min(.93,l*5.4+.062),jeans*mixDye);
    mask=max(max(back,front),sleeve)*(1.-max(opening,max(button,lining)));
    l=.049+min(.55,l*2.72);
  `:rig==='m10'?`
    // The tracksuit atlas stores sleeves below the trouser legs.
    // Reconstruct unstriped sleeves from the adjacent fold on either
    // side of the piping. Keep the reflective zip down the centre.
    float sleeves=step(.182,dx)*step(.436,atlas.y)*step(atlas.y,.837);
    float torso=step(dx,.177)*step(atlas.y,.81);
    float stripe=max(sleeves,(1.-smoothstep(.011,.021,abs(atlas.y-.46)))*torso);
    float band=stripe*smoothstep(.18,.31,c.g)*mixDye;
    float fold=texture2D(map,vMapUv+vec2(.059*sign(atlas.x-.5),.041)).r;
    l=mix(l,.053+.18*min(.4,fold),band);
    mask=max(sleeves,torso*(1.-smoothstep(.21,.37,c.g)*(1.-stripe)));
    float legs=step(.188,dx)*step(atlas.y,.427);
    float shoes=step(.857,atlas.y)*step(dx,.211);
    c=mix(c,shortDye*min(1.,.16+l*2.5),legs*mixDye);
    c=mix(c,vec3(.22,.18,.16)*l,shoes*mixDye);
    l=.018+l*1.23;
  `:rig==='m04'?`
    float denim=step(.208,dx)*step(atlas.y,.42);
    float jacket=max(step(dx,.168)*step(atlas.y,.797),
      step(.445,atlas.y)*step(atlas.y,.827)*step(.19,dx));
    float tee=smoothstep(.016,.053,c.b-c.r);
    mask=jacket*(1.-tee)*(1.-smoothstep(.22,.35,l));
    c=mix(c,shortDye*(.035+min(.82,l*3.0)),denim*mixDye);
    c=mix(c,trimDye*(.12+min(.84,l*2.3)),jacket*tee*mixDye);
    l=.012+min(.248,l*1.52);
  `:rig==='f11'?`
    // This dress atlas puts both skirt panels at the ends of the
    // centre strip. Keep the V-neck, belt and hands in the base colour.
    float panel=step(dx,.166)*step(.294,atlas.y)*step(atlas.y,.745);
    float sleeve=step(.404,atlas.y)*step(atlas.y,.600);
    float collar=1.-smoothstep(.023,.062,abs(atlas.y-.55)+dx*.94);
    mask=max(panel,sleeve)*(1.-collar);
    float hose=step(.19,dx)*step(.612,atlas.y)*step(atlas.y,.866);
    c=mix(c,c*vec3(.25,.225,.23),hose*plain);
    float skirt=step(dx,.164)*max(step(atlas.y,.281),step(.755,atlas.y));
    c=mix(c,vec3(.65,.82,1.35)*l,skirt*plain);
    l=.124+min(.225,l*2.45);
  `:rig==='f04'?`
    float pants=step(.199,dx)*step(.565,atlas.y)*step(atlas.y,.898);
    float boots=step(.186,dx)*step(.902,atlas.y);
    c=mix(c,shortDye*min(1.3,l*2.30),pants*mixDye);
    c=mix(c,shortDye*min(.63,l*2.15),boots*mixDye);
    // Continue denim across the former leather border. The shoe and
    // stiletto occupy separate UV islands at the top of this atlas.
    float cuff=step(.19,dx)*smoothstep(.863,.90,atlas.y)*plain;
    float fold=texture2D(map,vec2(vMapUv.x,.14+(.91-atlas.y)*.66)).g;
    c=mix(c,shortDye*(.31+.73*fold+.31*l),cuff);
    mask*=1.-max(pants,boots);
  `:rig==='m11'?`
    // M001 stores its sleeves under the two denim panels. Use the
    // seam above the forearm to keep both cuffs free of skin colour.
    float jeans=step(.187,dx)*step(atlas.y,.429);
    float sleeve=step(.18,dx)*step(.445,atlas.y)*step(atlas.y,.587)*
      (1.-smoothstep(.09,.27,c.r-c.b));
    c=mix(c,shortDye*min(1.35,l*2.05),jeans*mixDye);
    c=mix(c,shortDye*.36*l,step(.88,atlas.y)*step(dx,.271)*mixDye);
    mask=max(mask,sleeve);
  `:rig==='f08'?`
    // The centre strip is the tee. Replace the old crest with knit
    // sampled from the back, leaving the watch and forearms untouched.
    float crest=(1.-smoothstep(.055,.078,dx))*
      (1.-smoothstep(.057,.083,abs(atlas.y-.55)));
    vec3 knit=texture2D(map,vec2(vMapUv.x,vMapUv.y+.427)).rgb;
    float thread=dot(knit,vec3(.25,.63,.12));
    l=mix(l,.032+thread,crest*mixDye);
    // Bleached denim islands below the arms and boot leather between
    // the hands. Preserve the belt, the hem and the highlight of each fold.
    float jeans=step(.177,dx)*step(.634,atlas.y);
    float leather=step(.208,dx)*step(dx,.315)*step(atlas.y,.288);
    c=mix(c,vec3(.094,.115,.139)*(.13+min(1.55,l*3.8)),jeans*mixDye);
    c=mix(c,vec3(.30,.32,.34)*l,leather*mixDye);
  `:rig==='f12'?`
    float denim=step(.184,dx)*step(.499,atlas.y)*step(atlas.y,.745);
    float cuff=step(.184,dx)*step(.742,atlas.y)*step(atlas.y,.768);
    float piping=smoothstep(.06,.18,c.g-max(c.r,c.b));
    float lime=max(max(piping,cuff),step(.16,dx)*step(dx,.353)*step(atlas.y,.089));
    c=mix(c,shortDye*min(1.14,l*3.06),mixDye*denim);
    c=mix(c,trimDye*(.32+.51*l),lime*mixDye);
    mask=max(mask,step(.294,atlas.y)*step(atlas.y,.49)*step(.175,dx));
    mask*=1.-max(max(cuff,denim),piping);
  `:'';

  const service=actor.endsWith('_service');
  const buttonDown=rig==='m11'&&a.walk;
  const shirt=buttonDown?(instance%2?V(.126,.246,.348):V(.427,.455,.363)):V(...palette[k]);
  top.onBeforeCompile=shader=>{
    shader.vertexShader='attribute vec2 localLight; varying float clothLight;\n'+shader.vertexShader
      .replace('#include <begin_vertex>','#include <begin_vertex>\nclothLight=localLight.x;');
    const blouse=!a.walk?shirt:yaw===-90?V(.64,.677,.638):V(.353,.135,.160);
    const shell=service?V(.61,.756,.852):actor==='m04_phone'?V(.21,.305,.31):shirt;
    shader.uniforms.dye={value:rig==='f08'?V(.51,.186,.156):rig==='f11'?blouse:shell};
    shader.uniforms.mixDye={value:(rig==='f11'?a.walk||instance%4!==1:variant)?.95:0};
    const shorts=palette[(instance*3+4)%palette.length];
    shader.uniforms.trimDye={value:V(...palette[(instance*5+1)%palette.length])};
    shader.uniforms.shortDye={value:buttonDown?
      (instance%2?V(.533,.466,.366):V(.166,.226,.292)):V(...shorts).multiplyScalar(rig==='m11'?.63:1)};
    shader.uniforms.plain={value:(rig==='f04'?overBoots(rig,instance):
      rig==='f11'?(a.walk?yaw===-90:instance%2===0):instance%3===2)?1:0};
    shader.fragmentShader='varying float clothLight; uniform vec3 trimDye,shortDye; uniform float plain; uniform vec3 dye;\nuniform float mixDye;\n'+shader.fragmentShader.replace(
      '#include <map_fragment>',`#include <map_fragment>
      vec2 atlas=vec2(vMapUv.x,1.-vMapUv.y);
      float dx=abs(atlas.x-.5);
      vec3 c=diffuseColor.rgb;
      float l=dot(c,vec3(.25,.63,.12));
      float mask=${mask};
      ${details}
      float yarn=min(1.35,l*${scale.toFixed(3)});
      ${rig==='m01'?`
        // This atlas has two trouser panels above the arms. Tone the
        // panels separately and reduce the print on some of the polos.
        float legs=step(.19,dx)*step(atlas.y,.247);
        c=mix(c,shortDye*min(1.2,l*1.76),legs*mixDye);
        yarn=mix(yarn,.62+.35*yarn,plain);
      `:''}
      diffuseColor.rgb=mix(c,dye*yarn,mask*mixDye)*mix(.51,1.,clothLight);
    `);
  };
  top.customProgramCacheKey=()=>rig;
  materials[body]=top;
  if(variant){
    const hair=a.names.findIndex(n=>n.endsWith('_opacity'));
    if(hair>=0){
      materials[hair]=materials[hair].clone();
      const level=[.42,1.17,.77,.65,1.0][instance%5];
      materials[hair].color.setRGB(level,level*.94,level*.89);
    }
  }
  // The short auburn crop is painted on the head mesh. Separate its
  // pigmentation from the forehead and ears for alternate travellers.
  if(rig==='m11'&&instance%2){
    const i=a.names.findIndex(n=>n.endsWith('_head'));
    const face=materials[i]=materials[i].clone();
    face.onBeforeCompile=shader=>{
      shadeFace(shader);
      shader.fragmentShader=shader.fragmentShader.replace(
        '#include <map_fragment>',`#include <map_fragment>
        vec2 st=vec2(abs(vMapUv.x-.5),1.-vMapUv.y);
        // M001 has lighter eyebrows and clear irises in the base
        // texture. Give them the same pigmentation as the darker crop.
        vec2 arc=vec2(st.x-.069,(st.y-.247)*2.87);
        float brow=(1.-smoothstep(.012,.058,length(arc)))*
          (1.-smoothstep(.37,.63,diffuseColor.g));
        float iris=1.-smoothstep(.014,.019,length(st-vec2(.237,.932)));
        diffuseColor.rgb*=1.-brow*.34;
        diffuseColor.rgb*=mix(vec3(1.),vec3(.54,.39,.29),iris);
        float scalp=max(1.-smoothstep(.085,.16,st.y),
           smoothstep(.123,.204,st.x)*(1.-smoothstep(.29,.446,st.y)));
        float hair=scalp*(1.-smoothstep(.48,.73,diffuseColor.r));
        diffuseColor.rgb*=mix(vec3(1.),vec3(.31,.426,.47),hair);`);
    };
    face.customProgramCacheKey=()=>'auburn';
  }
  // On the chignon mesh the opaque hair base is part of the head atlas.
  // Match the alpha cards to the scalp, retaining the brows and face.
  if(rig==='f04'&&variant){
    const i=a.names.findIndex(n=>n.endsWith('_head'));
    const j=a.names.findIndex(n=>n.endsWith('_opacity'));
    const tint=[V(.45,.34,.25),V(.21,.15,.128),V(.55,.45,.34),V(.80,.67,.55)][instance%4];
    const face=materials[i]=materials[i].clone();
    face.onBeforeCompile=shader=>{
      shadeFace(shader);
      shader.uniforms.roots={value:tint};
      shader.fragmentShader='uniform vec3 roots;\n'+shader.fragmentShader.replace(
        '#include <map_fragment>',`#include <map_fragment>
        vec2 uvHead=vec2(vMapUv.x,1.-vMapUv.y);
        float u=abs(uvHead.x-.5),v=uvHead.y;
        float fringe=1.-smoothstep(.076,.124,v);
        float temple=smoothstep(.159,.228,u)*(1.-smoothstep(.205,.375,v));
        float bun=smoothstep(.636,.685,uvHead.x)*step(.64,v);
        diffuseColor.rgb*=mix(vec3(1.),roots,max(bun,max(fringe,temple)));`);
    };
    face.customProgramCacheKey=()=>'chignon';
    if(j>=0)materials[j].color.setRGB(tint.x,tint.y,tint.z);
  }
  return materials;
}
// Follow the upper spine instead of fixing the bag to the passenger's root.
// An approximate cross section through the dressed shoulders seats the straps.
function shoulderPath(a,side){
  const t=a.torso[0],inv=new T.Quaternion().fromArray(t,3).invert();
  const count=a.geo.attributes.uv.count*3,points=[],v=V();
  const small=a.names[0][0]==='f';
  const x=side*(small?.102:.12);
  // Intersect the clothed mesh with the strap centre plane. Loose
  // vertices near the collar or cuff would push the whole strap away.
  const local=new Float32Array(count);
  for(let i=0;i<count;i+=3){
    v.set(a.xyz[i]*.0001-t[0],a.xyz[i+1]*.0001-t[1],a.xyz[i+2]*.0001-t[2]).applyQuaternion(inv);
    v.toArray(local,i);
  }
  const ids=a.geo.index.array;
  const slot=a.names.findIndex(n=>n.endsWith('_body'));
  const tri=a.geo.groups[slot];
  for(let i=tri.start;i<tri.start+tri.count;i+=3){
    for(let j=0;j<3;j++){
      const A=ids[i+j]*3,B=ids[i+(j+1)%3]*3;
      for(const sx of [x,-x]){
        if((local[A]>sx)===(local[B]>sx))continue;
        const u=(sx-local[A])/(local[B]-local[A]);
        const y=local[A+1]*(1-u)+local[B+1]*u;
        const z=local[A+2]*(1-u)+local[B+2]*u;
        if(z<.03&&z>-.294&&y<.13&&y>-.179)points.push([sx,y,z]);
      }
    }
  }
  const support=(ny,nz,s)=>{
    let score=-Infinity,near;
    for(const [x0,y,z] of points){
      if(x0*s<=0)continue;
      const d=y*ny+z*nz;
      if(d>score){near=V(x,y+ny*.014,z+nz*.014);score=d}
    }
    return {score,near};
  };
  const path=[V(x,.113,-.096)];
  for(let j=0;j<=22;j++){
    const theta=-.76+j*.106,ny=-sin(theta),nz=cos(theta);
    const l=support(ny,nz,side),r=support(ny,nz,-side);
    const p=l.score>r.score+.019?r.near:l.near;
    if(p){p.z-=.009*max(0,nz);p.y-=(ny>0?.012:.005)*ny}
    if(p&&p.distanceTo(path[path.length-1])>.012)path.push(p);
  }
  // The padded part ends at the buckle. Narrow webbing then sweeps
  // outwards under the arm before it joins the lower gusset.
  const chest=Math.min(.174,Math.max(.104,-path.at(-1).y))-(a.walk?.021:.002);
  while(path.length>2&&path.at(-1).z<-.214)path.pop();
  const width=small?.137:.178;
  path.push(V(x*1.07,-chest-.007,-.245),V(x*(small?1.19:1.27),-chest+.014,-.302),
    V(side*width,-chest*.61,-.345),V(side*width,.008,-.374),
    V(side*(small?.116:.138),.153,-.403));
  return new T.CatmullRomCurve3(path);
}
// Colours go into the same display-referred intermediate as the cast.
const weave=paint(512,512,(g,w,h)=>{
  const image=g.createImageData(w,h);
  for(let y=0,i=0;y<h;y++)for(let x=0;x<w;x++,i+=4){
    const thread=sin(TAU*(x+y)/4)*.65+sin(TAU*(x-y)/8)*.35;
    const f=214+thread*22+18*(random()-.5)+7*sin(TAU*y/32)*sin(TAU*x/128);
    image.data[i]=image.data[i+1]=image.data[i+2]=f;
    image.data[i+3]=255;
  }
  g.putImageData(image,0,0);
});
const canvasCloth=[0x536379,0x43525a,0xa28f74,0x77796c,0x96543f,0x36373b].map(color=>
  new T.MeshPhongMaterial({map:weave,color:new T.Color(color).convertLinearToSRGB(),
    shininess:7,specular:0x2c2d2f}));
const webbing=new T.MeshPhongMaterial({map:weave,color:0x85868a,shininess:10,specular:0x414142});
const webEdge=new T.MeshPhongMaterial({color:0x666769,shininess:8});
function daypack(parent,a,roll){
  const bag=new T.Group(),fabric=canvasCloth[roll%canvasCloth.length];
  parent.add(bag);
  const harness=new T.Group();
  bag.add(harness);
  function piping(path,mat,r){
    const curve=new T.CatmullRomCurve3(path.map(p=>V(...p)));
    bag.add(new T.Mesh(new T.TubeGeometry(curve,26,r,7,false),mat));
  }
  // Horizontal superelliptic sections for a soft, gusseted shell.
  function pouch(x,y,z,w,d,h,mat){
    const geo=new T.BufferGeometry(),pos=[],idx=[],uv=[];
    const signed=(x,p)=>Math.sign(x)*abs(x)**p;
    for(let row=0;row<=18;row++){
      const lat=PI*(row/18-.5),radius=Math.pow(max(0,cos(lat)),.43);
      const level=signed(sin(lat),.56);
      for(let j=0;j<=32;j++){
        uv.push(j/32*2,row/18);
        const t=TAU*j/32;
        pos.push(x+.5*w*radius*signed(cos(t),.55)*(1-.045*level),
          y+.5*d*radius*signed(sin(t),.55)-.011*level,z+.5*h*level);
        if(row&&j<32){
          const a=(row-1)*33+j,b=a+1;
          idx.push(a,b,a+33,b,b+33,a+33);
        }
      }
    }
    geo.setAttribute('position',new T.Float32BufferAttribute(pos,3));
    geo.setAttribute('uv',new T.Float32BufferAttribute(uv,2));
    geo.setIndex(idx);geo.computeVertexNormals();
    // The duplicated UV seam must shade as one continuous surface.
    const normals=geo.attributes.normal;
    for(let i=0;i<pos.length/3;i+=33){
      const v=V().fromBufferAttribute(normals,i).add(V().fromBufferAttribute(normals,i+32)).normalize();
      normals.setXYZ(i,v.x,v.y,v.z);normals.setXYZ(i+32,v.x,v.y,v.z);
    }
    const mesh=new T.Mesh(geo,mat);

    bag.add(mesh);
  }
  pouch(0,.145,-.267,.31,.108,.408,webbing);
  pouch(0,.201,-.265,.334,.174,.436,fabric);
  pouch(0,.274,-.332,.277,.103,.238,fabric);
  piping([[-.163,.224,-.346],[-.163,.222,-.164],[-.133,.214,-.076],
    [0,.210,-.049],[.133,.214,-.076],[.163,.222,-.164],[.163,.224,-.346]],rubber,.004);
  piping([[-.122,.311,-.296],[0,.322,-.283],[.122,.311,-.296]],rubber,.004);
  piping([[-.048,.165,-.073],[-.043,.154,-.028],[0,.154,-.021],
    [.043,.154,-.028],[.048,.165,-.073]],rubber,.009);
  piece(bag,trim,.078,.322,-.304,.009,.007,.037,true);
  piece(bag,rubber,0,.291,-.159,.062,.007,.023,true);
  piece(bag,badge,0,.295,-.159,.032,.002,.005);
  for(const side of [-1,1]){
    const path=shoulderPath(a,side);
    const buckle=.60;
    const point=(t,across,rise)=>{
      const axis=path.getTangentAt(t),centre=path.getPointAt(t);
      const wide=V(1,0,0).addScaledVector(axis,-axis.x).normalize();
      const normal=axis.clone().cross(wide);
      return centre.addScaledVector(wide,across).addScaledVector(normal,rise);
    };
    const band=new T.BoxGeometry(1,1,1,5,2,64),p=band.attributes.position;
    for(let i=0;i<p.count;i++){
      const t=p.getZ(i)+.5,u=T.MathUtils.smoothstep(t,buckle-.06,buckle);
      const q=point(t,p.getX(i)*(.058-.031*u),p.getY(i)*(.018-.012*u));
      p.setXYZ(i,q.x,q.y,q.z);
    }
    band.computeVertexNormals();
    harness.add(new T.Mesh(band,webbing));
    for(const edge of [-1,1]){
      const line=Array.from({length:23},(_,j)=>point(j*.024,edge*.027,.007));
      harness.add(new T.Mesh(new T.TubeGeometry(new T.CatmullRomCurve3(line),32,.0024,6,false),webEdge));
    }
    const buckleGroup=new T.Group();
    harness.add(buckleGroup);
    buckleGroup.position.copy(point(buckle,0,.003));
    const axis=path.getTangentAt(buckle),wide=V(1,0,0).addScaledVector(axis,-axis.x).normalize();
    buckleGroup.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(wide,axis.clone().cross(wide),axis));
    for(const k of [-1,1]){
      piece(buckleGroup,trim,k*.017,0,0,.005,.013,.034,true);
      piece(buckleGroup,fit,0,.003,k*.013,.036,.011,.006,true);
    }
    pouch(side*.161,.186,-.387,.044,.122,.151,webbing);
  }
  const compact=a.names[0][0]==='f'||roll%3===1;
  if(compact){bag.scale.set(.90,.92,.91);harness.scale.set(1/.90,1/.92,1/.91)}
  return bag;
}
// Touch feedback shares the actual screen mesh and its UVs, including the
// reflection pass. Only the display in reach gets an independent material.
const passport=paint(600,442,(g,w,h)=>{
  const grad=g.createLinearGradient(0,0,w,0);
  grad.addColorStop(0,'#0046a0');grad.addColorStop(1,'#1478d2');
  g.fillStyle=grad;g.fillRect(0,0,w,h);
  g.fillStyle='#f5f8fc';g.fillRect(0,0,w,71);
  g.fillStyle='#004ca0';g.font='bold 38px sans-serif';
  g.fillText('自助值机 Self Check-in',30,51);
  g.textAlign='center';g.fillStyle='#fff';g.font='bold 40px sans-serif';
  g.fillText('请扫描护照',w/2,148);
  g.font='26px sans-serif';g.fillText('Scan your passport',w/2,188);
  g.fillStyle='#cae8fa';g.beginPath();g.roundRect(220,229,160,111,12);g.fill();
  g.fillStyle='#155390';g.fillRect(237,244,45,51);
  for(let i=0;i<3;i++)g.fillRect(294,248+i*18,68,6);
  g.fillRect(236,310,126,7);
  g.fillStyle='#57eaa9';g.fillRect(207,334,186,7);
  g.fillStyle='#fff';g.font='21px sans-serif';g.fillText('返回  Back',w/2,402);
});
function useKiosk(p){
  const panel=[...touchScreens.keys()].find(o=>abs(o.pos[0]-p.x)<.01&&o.pos[1]>p.y&&o.pos[1]-p.y<1);
  if(!panel)throw Error('Missing touch panel for '+p.actor);
  const shader=touchScreens.get(panel),map=shader.uniforms.imageMap,home=map.value;
  const [w,x,y,z]=panel.quat,inverse=new T.Quaternion(x,y,z,w).invert();
  // Transform the articulated fingertips into the tilted screen's frame.
  // The three passengers face +Y and stand at the screen centreline.
  const a=cast[p.actor],count=a.geo.attributes.uv.count*3,height=p.height||0;
  const v=V(),[hw,hd,hh]=panel.size;
  let gap=Infinity,hit=-1;
  for(let i=0;i<a.xyz.length;i+=3){
    const front=-a.xyz[i+1]*.0001;
    if(front<.32)continue;
    v.set(-a.xyz[i]*.0001,front+p.y-panel.pos[1],a.xyz[i+2]*.0001+height-panel.pos[2]).applyQuaternion(inverse);
    if(abs(v.x)>hw||abs(v.z)>hh)continue;
    const dist=-v.y-hd;
    if(dist<gap){gap=dist;hit=Math.floor(i/count)}
  }
  const cosine=V(0,1,0).applyQuaternion(inverse).y;
  if(hit<0||cosine<.9||abs(gap)>.12)throw Error('Kiosk out of reach');
  p.y+=gap/cosine;
  // Fixed-step export can seek in either direction. Derive state from the
  // last contact rather than relying on playback history or a wall clock.
  return (seconds,n)=>{
    const cycle=10+.13*(p.phase%4);
    const elapsed=(seconds+cycle-.46+.49*(p.phase%8))%cycle;
    // One forward press, then time to read the next page. During the
    // dwell interpolate the idle tail only, without replaying a tap.
    const f=2*elapsed;
    map.value=f>=hit&&elapsed<cycle-1.2?passport:home;
    if(f<n-2)return f;
    const u=(elapsed-(n-2)*.5)/(cycle-(n-2)*.5);
    return n-2+2*u;
  };
}
// Read the overhead board as it enters a comfortable viewing angle.
// The cue and line of sight follow the sign in the layout, independent of
// camera position, film duration and the loop phase of the walk.
function wayfinding(a,station,group){
  // On the return trip the departures board faces away. Read the
  // elevator header on the other side of the aisle instead.
  const outbound=station.yaw===-90;
  const sign=byName.get(outbound?'lift_90_sign_0':'entrance_sign_0');
  if(!sign||!a.walk)return null;
  const signCentre=V().fromArray(sign.pos);
  const forward=V(),pivot=V(),relative=V(),vertex=V(),tmp=V();
  const rotation=new T.Quaternion(),pitch=new T.Quaternion();
  const toLocal=new T.Quaternion(),zAxis=V(0,0,1),xAxis=V(1,0,0);
  const start=(station.yaw===90?15.96:outbound?9.91:8.77)+.39*sin(station.phase*3.47);
  // The eastbound stream is posed first. Track its leading walker briefly
  // when the two lanes approach each other, independent of the camera.
  const oncoming=station.yaw===180&&travellers.find(p=>p.walk&&p.yaw===0);
  return (vertices,k,target,u,head,centre)=>{
    const gaze={yaw:0,lift:0,release:0,fixation:0,returning:0};
    forward.set(0,-1,0).applyQuaternion(group.quaternion);
    relative.copy(signCentre).sub(group.position);
    let t=(start-relative.dot(forward))/.94;
    const crossing=oncoming&&t>2.04;
    if(crossing){
      relative.copy(oncoming.group.position).sub(group.position);
      relative.z+=1.38*oncoming.group.scale.x;
      t=(4.37-relative.dot(forward))/2.16;
    }
    if(t<-.84||t>2.04)return gaze;
    relative.applyQuaternion(toLocal.copy(group.quaternion).invert())
      .multiplyScalar(1/group.scale.x).sub(centre);
    const az=Math.atan2(relative.x,-relative.y);
    const elev=Math.atan2(relative.z,Math.hypot(relative.x,relative.y));
    const attention=1-T.MathUtils.smoothstep(abs(az),crossing?.68:.41,.94);
    const end=t-.086*sin(station.phase*1.9);
    const engage=delay=>attention*T.MathUtils.smoothstep(t,-.84+delay,-.32+delay)*
      (1-T.MathUtils.smoothstep(end,.26+delay,.64+delay));
    const fraction=engage(.15);
    // Break fixation with a short lid closure before turning away.
    // A passenger's approach to the board supplies the timing.
    gaze.release=attention*T.MathUtils.smoothstep(end,.31,.413)*
      (1-T.MathUtils.smoothstep(end,.44,.618));
    gaze.fixation=fraction;
    // Eyes lead the neck on acquisition and on release.
    gaze.yaw=az*(engage(0)-.72*fraction);
    gaze.lift=elev*(engage(0)-.73*fraction);
    // As the eyes leave the board the neck follows, briefly checking
    // floor clearance a few paces ahead. Let the eyes lead the head.
    const ahead=delay=>attention*T.MathUtils.smoothstep(end,.38+delay,.65+delay)*
      (1-T.MathUtils.smoothstep(end,1.11+delay,1.78+delay));
    const chin=(crossing?.043:.123)*ahead(.11);
    gaze.returning=ahead(.035)*(1-ahead(.6));
    gaze.lift+=chin-(crossing?.082:.229)*ahead(0);
    if(fraction===0&&chin===0)return gaze;
    rotation.setFromAxisAngle(zAxis,.72*az*fraction)
      .multiply(pitch.setFromAxisAngle(xAxis,chin-.73*elev*fraction));
    pivot.fromArray(a.pivot[k]).lerp(tmp.fromArray(a.pivot[target]),u);
    for(let i=0;i<a.neck.length;i+=2){
      const j=a.neck[i]*3,amount=a.neck[i+1];
      vertex.fromArray(vertices,j).sub(pivot);
      vertex.lerp(tmp.copy(vertex).applyQuaternion(rotation),amount).add(pivot).toArray(vertices,j);
    }
    head.premultiply(rotation);
    centre.sub(pivot).applyQuaternion(rotation).add(pivot);
    return gaze;
  };
}
// The eyelids use their Rocketbox skin weights. Evaluate over real seconds
// instead of the long-spaced idle keys, keeping blinks independent of gait.
function expression(a,seed,station,group){
  const q=new T.Quaternion(),next=new T.Quaternion(),delta=V();
  const duration=3.35+1.26*(.5+.5*sin(seed*4.53)),shift=(seed*.847)%duration;
  const weights=a.face,look=wayfinding(a,station,group);
  const centre=V(),focus=V(),temp=V();
  const pose={head:q,centre};
  // On F04 the bun straddles the scalp mesh and hair cards. Move the
  // knot around the occiput in head coordinates, keeping its roots seated.
  const knot=station.actor.startsWith('f04')?station.phase%3:
    station.actor==='f11_walk'&&station.yaw===-90?2:
    station.actor==='f11'&&station.yaw>90?1:0;
  const lowBun=station.actor.startsWith('f11');
  const knotTurn=new T.Quaternion().setFromAxisAngle(V(1,0,0),lowBun?-.655:knot===2?-.83:-.39);
  const skull=V(0,.083,.002);
  return (vertices,k,target,u,time)=>{
    const clock=(time+shift)%duration;
    let blink=T.MathUtils.smoothstep(clock,.03,.124)*(1-T.MathUtils.smoothstep(clock,.146,.288));
    // Alternate fixation with short saccades, not a continuous eye sweep.
    q.fromArray(a.head[k]).slerp(next.fromArray(a.head[target]),u);
    centre.fromArray(a.eyes[k]).lerp(temp.fromArray(a.eyes[target]),u);
    const glance=look?.(vertices,k,target,u,q,centre);
    if(glance)blink=max(blink,glance.release);
    if(knot){
      next.copy(q).invert();
      for(let i=0;i<a.neck.length;i+=2){
        const j=a.neck[i]*3;
        temp.fromArray(vertices,j).sub(centre).applyQuaternion(next);
        const factor=lowBun?T.MathUtils.smoothstep(temp.y,.136,.19):
          T.MathUtils.smoothstep(temp.y,.128,.199)*T.MathUtils.smoothstep(temp.z,-.008,.071);
        if(!factor)continue;
        focus.copy(temp).sub(skull).applyQuaternion(knotTurn).add(skull);
        temp.lerp(focus,factor).applyQuaternion(q).add(centre).toArray(vertices,j);
      }
    }
    let gaze=.075*(T.MathUtils.smoothstep(clock,.58,.653)-T.MathUtils.smoothstep(clock,1.74,1.81))*
      cos(seed+Math.floor((time+shift)/duration)*1.764);
    const lift=.0019*(glance?.fixation||0)+.0019*Math.exp(-(((clock-1.16)/.57)**2));
    const mouth=.0015*sin(time*1.72+seed)+.0011*cos(seed*1.3);
    const settle=glance?.fixation||0;
    const stubble=station.actor.startsWith('m01');
    // Release the small muscles around the brow and mouth just after
    // the eyes leave a high target. Jaw closure trails the eye saccade.
    const returning=stubble?(glance?.returning||0):0;
    const reader=station.actor==='m04_phone';
    const relax=stubble?1-.56*settle:reader?.63:0;
    // Millimetres of jaw movement around the anatomical hinge. Small
    // variations between breaths keep the lips from pulsing in lockstep.
    const breath=time*(1.46+.19*sin(seed))+seed*1.13+.27*sin(.72*time+seed);
    const exhale=.5+.5*cos(breath);
    const purse=stubble?Math.pow(1-exhale,3)*(1-.7*settle):0;
    const opening=.002+.021*exhale**2+(stubble?.024:.012)*settle+.011*returning;
    for(let i=0;i<a.jaw.length;i+=4){
      const j=a.jaw[i]*3;
      delta.fromArray(a.jaw,i+1).applyQuaternion(q).multiplyScalar(opening);
      vertices[j]+=delta.x;vertices[j+1]+=delta.y;vertices[j+2]+=delta.z;
    }
    // A passenger reading a phone tracks below the head axis. The lids
    // follow the globe partway down; release on the upward glance.
    const reading=a.phone.length ? 1-.86*Math.exp(-((((k+u)/(a.phone.length-1)-.65)/.19)**2)) : 0;
    let down=0;
    if(reading){
      focus.fromArray(a.phone[k]).lerp(temp.fromArray(a.phone[target]),u).sub(centre)
        .applyQuaternion(next.copy(q).invert());
      const angle=Math.atan2(-focus.z,Math.hypot(focus.x,focus.y));
      // Read successive lines with a quick return to the top. Both
      // excursions are bounded by the apparent size of the display.
      const cycle=(time*.72+seed)%1;
      const line=T.MathUtils.smoothstep(cycle,.16,.24)+T.MathUtils.smoothstep(cycle,.52,.61)-
        2*T.MathUtils.smoothstep(cycle,.88,.99);
      down=reading*T.MathUtils.clamp(angle+.064*(line-.8),-.14,.44);
      gaze=gaze*.58+reading*T.MathUtils.clamp(Math.atan2(focus.x,-focus.y),-.24,.24);
    }else if(glance){
      gaze+=glance.yaw;
      down=.043*(1.-settle)-glance.lift;
    }
    const narrow=stubble?.207+.097*returning:station.actor.startsWith('m11')?.177:
      station.actor==='m05'?.158:reader?.194:.016;
    const rest=T.MathUtils.clamp(.155+narrow+down*.92+.032*sin(seed+time*2.13),.05,reader?.74:.56)*(1-blink);
    for(let i=0;i<weights.length;i+=8){
      const j=weights[i]*3;
      const upper=weights[i+1],lower=weights[i+2];
      // Separate the two mouth corners and brows in head coordinates.
      // The asymmetry is released as the jaw closes after a glance.
      let ease=0,draw=0;
      if(relax&&(weights[i+5]||weights[i+4])){
        temp.fromArray(vertices,j).sub(centre).applyQuaternion(next.copy(q).invert());
        const soft=T.MathUtils.smoothstep(temp.x,-.016,.016);
        const corner=.0061+.0029*soft+.0022*sin(breath-1.4*soft);
        ease=relax*(weights[i+5]*corner+weights[i+4]*(.0011-.0023*soft));
        draw=(2*soft-1)*weights[i+5]*(.0016*settle-.0027*purse);
      }
      // Lower lids rise slightly as the cheeks engage. Carry the
      // expression through the return instead of lifting only the lips.
      const soften=returning*(.0018*weights[i+3]+.0006*weights[i+4]+.0013*weights[i+5]+.0027*lower);
      const z=ease+soften+.00145*lower*settle+(lower*.0064-upper*.0119)*blink-.0119*upper*rest-down*weights[i+6]+lift*(weights[i+3]+.73*weights[i+4])+mouth*weights[i+5];
      const y=-blink*(.003*upper+.002*lower)+gaze*weights[i+7]-.0016*purse*weights[i+5];
      delta.set(gaze*weights[i+6]+draw,y,z).applyQuaternion(q);
      vertices[j]+=delta.x;vertices[j+1]+=delta.y;vertices[j+2]+=delta.z;
    }
    return pose;
  };
}
// Rig M01 uses the M002 atlas plus sparse cards at the hairline. Grow
// short tapered locks on the actual painted scalp. Position them in the
// moving head frame, using the same rig pivot as the eyes and jaw.
function sweptHair(a){
  if(a.locks)return a.locks.clone();
  const slot=a.names.findIndex(n=>n.endsWith('_head'));
  const img=maps[a.names[slot]].image,canvas=document.createElement('canvas');
  canvas.width=img.width;canvas.height=img.height;
  const g=canvas.getContext('2d');
  g.drawImage(img,0,0);
  const rgba=g.getImageData(0,0,img.width,img.height).data;
  const idx=a.geo.index.array,uv=a.geo.attributes.uv;
  const {start,count}=a.geo.groups[slot];
  const origin=V().fromArray(a.eyes[0]),back=new T.Quaternion().fromArray(a.head[0]).invert();
  const point=i=>V().fromArray(a.xyz,i*3).multiplyScalar(.0001).sub(origin).applyQuaternion(back);
  let state=4084;
  const rand=()=>((state=Math.imul(state,1664525)+1013904223>>>0)/4294967296);
  const pos=[],color=[],normals=[],indices=[];
  const bulb=V(0,.086,.013),tri=new T.Triangle();
  for(let i=start;i<start+count;i+=3){
    const j=idx[i],k=idx[i+1],l=idx[i+2];
    tri.set(point(j),point(k),point(l));
    const n=Math.floor(tri.getArea()*167000+rand());
    for(let s=0;s<n;s++){
      const r=Math.sqrt(rand()),p=1-r,q=r*rand(),t=r-q;
      const u=uv.getX(j)*p+uv.getX(k)*q+uv.getX(l)*t;
      const v=1-uv.getY(j)*p-uv.getY(k)*q-uv.getY(l)*t;
      const dx=abs(u-.5);
      if(v>.40||(v>.15&&dx<.143))continue;
      const pixel=4*(Math.floor(v*img.height)*img.width+Math.floor(u*img.width));
      if(!(rgba[pixel]<152&&rgba[pixel+1]<114))continue;
      const root=tri.a.clone().multiplyScalar(p).addScaledVector(tri.b,q).addScaledVector(tri.c,t);
      if(root.z<-.05||root.y<.014&&root.z<.032)continue;
      const N=root.clone().sub(bulb).normalize();
      const crest=T.MathUtils.smoothstep(root.z,.023,.081);
      const part=T.MathUtils.smoothstep(root.x,-.033,-.006);
      const axis=V(crest*(1.77*part-.83)+.34*(rand()-.5),.55+.26*rand(),crest*1.55-.93);
      axis.addScaledVector(N,-axis.dot(N)).normalize();
      const width=V().crossVectors(axis,N).normalize();
      const length=(.008+rand()*.009)*(.43+.95*crest);
      const height=(.0026+rand()*.0045)*(.42+crest);
      const tone=.66+.46*rand();
      const index=pos.length/3;
      for(const [x,y,z] of [[-.00094,0,-.0011],[.00094,0,-.0011],
          [-.00063,.43,.84],[.00063,.43,.84],[0,1,1]]){
        const pt=root.clone().addScaledVector(width,x).addScaledVector(axis,y*length).addScaledVector(N,z*height);
        pos.push(pt.x,pt.y,pt.z);normals.push(N.x,N.y,N.z);
        for(let ch=0;ch<3;ch++)color.push(tone*(.91+.12*y)*rgba[pixel+ch]/255);
      }
      for(const v of [0,1,2,2,1,3,2,3,4])indices.push(index+v);
    }
  }
  const geo=new T.BufferGeometry();
  for(const [key,data] of Object.entries({position:pos,color,normal:normals})){
    geo.setAttribute(key,new T.Float32BufferAttribute(data,3));
  }
  geo.setIndex(indices);
  const fibre=new T.MeshPhongMaterial({side:T.DoubleSide,vertexColors:true,
    specular:new T.Color(.022,.016,.013),shininess:29});
  fibre.onBeforeCompile=shader=>{
    shader.fragmentShader=shader.fragmentShader.replace('#include <normal_fragment_begin>',
      '#include <normal_fragment_begin>\nnormal*=faceDirection;');
  };
  a.locks=new T.Mesh(geo,fibre);
  return a.locks.clone();
}
// Spectacle dimensions in metres about the midpoint of the eye pivots.
// The two temples curve around the skull, above the top of each ear.
// Transparent lenses use the same daylight probe as the eyes.
function spectacles(rig){
  const thin=rig==='m09',round=rig==='m05';
  const mount=new T.Group(),rim=new T.MeshPhongMaterial({
    color:thin?0x70604a:round?0x3c3229:0x273443,specular:0x786e65,shininess:63});
  const glass=new T.MeshPhongMaterial({color:0xe0f4ff,transparent:true,
    depthWrite:false,opacity:.085,side:T.DoubleSide,specular:0xe1e5ea,
    shininess:64,envMap:uniforms.hallProbe.value,reflectivity:.38,combine:T.MixOperation});
  glass.forceSinglePass=true;
  const pipe=(points,r,closed=false)=>{
    const curve=new T.CatmullRomCurve3(points,closed);
    mount.add(new T.Mesh(new T.TubeGeometry(curve,closed?32:12,r*(thin?.73:1),6,closed),rim));
  };
  pipe([V(-.011,-.026,.007),V(0,-.028,.009),V(.011,-.026,.007)],.0017);
  for(const sign of [-1,1]){
    const ring=[];
    for(let j=0;j<32;j++){
      const t=j*PI/16;
      const bend=v=>Math.sign(v)*abs(v)**(round?.87:thin?.82:.64);
      const x=.034+.025*bend(cos(t)),z=(round?.0187:thin?.0167:.0158)*bend(sin(t));
      ring.push(V(sign*x,-.027+.157*(x-.01)-.11*z,z-.001));
    }
    pipe(ring,.00165,true);
    pipe([V(sign*.058,-.019,.006),V(sign*.066,-.015,.006),
      V(sign*.071,.019,.008),V(sign*.081,.077,.009),V(sign*.078,.109,-.015)],.0019);
    // The saddle meets the bridge below eye level. Pad depth
    // follows the different bridge projections on all three heads.
    const back=round?-.016:thin?-.012:-.014;
    pipe([V(sign*.0094,-.026,-.003),V(sign*.010,-.021,-.003),V(sign*.011,back,-.006)],.00072);
    const pad=new T.Mesh(new T.SphereGeometry(1,8,6),glass);
    pad.position.set(sign*.011,back,-.006);pad.scale.set(.0029,.004,.0066);
    pad.rotation.y=-sign*.24;mount.add(pad);
    const points=[sign*.034,-.025,-.001],indices=[];
    for(let i=0;i<ring.length;i++){
      points.push(...ring[i].toArray());indices.push(0,i+1,(i+1)%ring.length+1);
    }
    const geo=new T.BufferGeometry();
    geo.setAttribute('position',new T.Float32BufferAttribute(points,3));
    geo.setIndex(indices);geo.computeVertexNormals();
    mount.add(new T.Mesh(geo,glass));
  }
  return mount;
}
const travellers=[];
function addPerson(p){
  const station={...p};
  const touch=p.actor.endsWith('_tap')?useKiosk(station):null;
  const {actor,x,y,yaw,scale,phase,tone}=station,a=cast[actor],angle=(yaw+90)*PI/180;
  // The outbound stream passes the F sign on its west side. A gentle
  // arc keeps the hand luggage clear and returns to the original aisle.
  const foot=byName.get('entrance_sign_foot');
  const skirt=a.walk&&yaw===-90&&foot&&abs(x-foot.pos[0])<.6;
  const group=new T.Group(),geo=a.geo.clone(),count=geo.attributes.uv.count*3;
  const pos=new T.BufferAttribute(new Float32Array(count),3).setUsage(T.DynamicDrawUsage);
  geo.setAttribute('position',pos);
  geo.boundingSphere=new T.Sphere(V(0,0,.94),1.28);
  const wardrobe=outfit(actor,a,yaw);
  // The dense core writes depth. Reuse the existing hair triangles for
  // the fine translucent strands, keeping the texture's coverage instead
  // of thresholding all wisps to a binary mask.
  const fringe=a.names.findIndex(name=>name.endsWith('_opacity'));
  if(fringe>=0){
    // The card winding has no bearing on which side of the skull faces
    // daylight. Three normally flips the normal on the reverse face.
    const hair=wardrobe[fringe];
    const wrap=shader=>{
      shader.fragmentShader=shader.fragmentShader.replace('#include <normal_fragment_begin>',
        `#include <normal_fragment_begin>
        if(!gl_FrontFacing)normal=-normal;`);
    };
    hair.onBeforeCompile=wrap;
    hair.customProgramCacheKey=()=>'hair-core';
    const extra=wardrobe[fringe].clone();
    extra.transparent=true;extra.depthWrite=false;extra.forceSinglePass=true;
    extra.alphaTest=.023;
    extra.onBeforeCompile=shader=>{
      wrap(shader);
      shader.fragmentShader=shader.fragmentShader.replace('#include <alphatest_fragment>',
        `#include <alphatest_fragment>
        if(diffuseColor.a>=.68)discard;
        diffuseColor.a=smoothstep(.025,.68,diffuseColor.a);`);
    };
    extra.customProgramCacheKey=()=>'hair-fringe';
    const {start,count}=geo.groups[fringe];
    geo.addGroup(start,count,wardrobe.length);
    wardrobe.push(extra);
  }
  group.add(new T.Mesh(geo,wardrobe));
  scene.add(group);group.rotation.z=angle;group.scale.setScalar(scale);
  if(tone!==null)luggage(group,tone,a.handle,caseStyle(travellers.length));
  const mobile=a.phone.length?phone(group):null;
  const rig=actor.split('_')[0];
  const version=copies.get(rig)-1;
  const wears=(rig==='m11'&&version%3===0)||(rig==='m09'&&a.walk)||(rig==='f11'&&a.walk&&yaw===-90)||
    (rig==='m05'&&version===0)||(rig==='f09'&&version%3===0&&!a.walk)||
    (rig==='m10'&&version%3===1&&!a.walk);
  const glasses=wears?spectacles(rig):null;
  if(glasses&&rig==='f11')glasses.scale.set(.963,.818,1);
  if(glasses)group.add(glasses);
  const cut=rig==='m01'?sweptHair(a):null;
  if(cut)group.add(cut);
  const hem=overBoots(rig,copies.get(rig)-1)?trouserHem(a):null;
  const carry=a.walk?['m05','m03','m06','m09','f05','f11'].includes(rig)||(rig==='f08'&&copies.get(rig)>1)
      :['m04','m06','f04','m08','f12'].includes(rig)&&phase%3!==0;
  const pack=carry?daypack(group,a,(phase+Number(rig.slice(1))+copies.get(rig))%6):null;
  const face=expression(a,phase+travellers.length*.317,station,group);
  const rot=(pack||mobile)?new T.Quaternion():null;
  const crown=V(),centre=V(),radial=V(),upHead=V();
  const n=a.distance.length-1,base=phase%n;
  // The lead traveller from the entrance crosses two opposing streams.
  // Ease the gait clock through the available gap. Advance displacement
  // and skeletal phase together, keeping the planted foot in place.
  const yieldsAtCrossing=p.yieldSeconds??0;
  travellers.push({group,actor,tone,walk:a.walk,yaw,pose(t){
    const travelTime=t-yieldsAtCrossing*T.MathUtils.smoothstep(t,21.,27.45);
    const speed=a.walk?24*p.rate:mobile?1.45+.09*(phase%5):
      actor.endsWith('_service')?1.87+.09*(phase%4):3.55+.16*(phase%7);
    const f=touch?touch(t,n):(travelTime-(p.anchor||0))*speed+base;
    const v=a.walk?f-Math.floor(f/n)*n:n-abs(f%(2*n)-n);
    const k=min(n-1,Math.floor(v)),u=v-k;
    // The last idle sample blends into the exact start pose so that
    // a second transaction never snaps the arm or shoulder on reset.
    const nextPose=touch&&k===n-1?0:k+1;
    const lerp=(a,b)=>a+(b-a)*u;
    const travel=a.walk?scale*(Math.floor(f/n)*a.distance[n]+lerp(a.distance[k],a.distance[k+1])-a.distance[base]):0;
    group.position.set(x+travel*sin(angle),y-travel*cos(angle),p.height||0);
    if(skirt){
      const dy=group.position.y-foot.pos[1],span=4.9;
      const shift=(foot.pos[0]-foot.size[0]-.72-x)*Math.exp(-((dy/span)**2));
      group.position.x+=shift;
      group.rotation.z=angle+Math.atan(2*dy*shift/(span*span));
    }
    if(pack){
      const h=a.torso[k],next=a.torso[nextPose];
      pack.position.set(lerp(h[0],next[0]),lerp(h[1],next[1]),lerp(h[2],next[2]));
      pack.quaternion.fromArray(h,3).slerp(rot.fromArray(next,3),u);
    }
    if(mobile){
      const h=a.phone[k],next=a.phone[nextPose];
      mobile.position.set(lerp(h[0],next[0]),lerp(h[1],next[1]),lerp(h[2],next[2]));
      mobile.quaternion.fromArray(h,3).slerp(rot.fromArray(next,3),u);
    }
    for(let i=0,j=k*count,l=nextPose*count;i<count;i++,j++,l++)pos.array[i]=lerp(a.xyz[j],a.xyz[l])*.0001;
    const pose=face(pos.array,k,nextPose,u,t);
    if(glasses){glasses.position.copy(pose.centre);glasses.quaternion.copy(pose.head)}
    if(cut){cut.position.copy(pose.centre);cut.quaternion.copy(pose.head)}
    if(hem)hem(pos.array);
    pos.needsUpdate=true;geo.computeVertexNormals();
    const norm=geo.attributes.normal.array;
    if(a.fibres.length&&a.eyes){
      crown.set(0,.078,.011).applyQuaternion(pose.head).add(pose.centre);
      upHead.set(0,0,1).applyQuaternion(pose.head);
      for(const i of a.fibres){
        radial.fromArray(pos.array,i).sub(crown);
        // Seat short cards slightly into the hair base. Preserve the
        // original brow, lash and ponytail silhouette below the hairline.
        const depth=T.MathUtils.smoothstep(radial.dot(upHead),.014,.056);
        const seat=depth*.0034*(1-T.MathUtils.smoothstep(radial.length(),.157,.19));
        radial.normalize();
        if(seat>0)centre.fromArray(pos.array,i).addScaledVector(radial,-seat).toArray(pos.array,i);
        centre.fromArray(norm,i).multiplyScalar(.14);
        if(radial.dot(centre)<0)centre.negate();
        radial.add(centre).normalize().toArray(norm,i);
      }
    }
    for(const [a0,b0] of a.seams){
      const dot=norm[a0]*norm[b0]+norm[a0+1]*norm[b0+1]+norm[a0+2]*norm[b0+2];
      if(dot<.54)continue;
      const w=1/Math.sqrt(2+2*dot);
      for(let i=0;i<3;i++)norm[a0+i]=norm[b0+i]=(norm[a0+i]+norm[b0+i])*w;
    }
  }});
}
const [fx,fy]=(byName.get('column_0_2')||byName.get('island_5_pod_wall')).pos;
captureConcourse(fx,fy);
for(const p of clip.passengers){
  if(p.actor.endsWith('_service'))continue;
  p.actor=p.actor.replace(/_read$/,'_phone');
  if(cast[p.actor].walk)continue;
  if(p.y>fy-.2&&p.y<fy+.1&&cast[p.actor+'_tap']){
    p.actor+='_tap';p.y=fy+.02;p.yaw=90;p.scale=1;
  }
  addPerson(p);
}
// E is visible behind the head of F. Populate a sparse, staggered subset
// of its counter positions using the same local spacing and floor offsets.
const adjacent=byName.get('column_1_2')||byName.get('island_4_pod_wall');
if(adjacent){
  const [ex,ey]=adjacent.pos;
  clip.passengers.forEach((p,i)=>{
    if(p.actor.endsWith('_service')||cast[p.actor].walk||p.x>fx+1||p.x<fx-10||p.y<fy-2||i%5>1)return;
    addPerson({...p,x:p.x+ex-fx,y:p.y+ey-fy,phase:p.phase+13,
      tone:p.tone===null?null:(p.tone+2)%6});
  });
}
// Pick each crossing's reference point at the time the camera reaches that aisle.
// All motion marks use the local frame of the service pod.
function stream(x,y,yaw,anchor,actors,space,rate=1,delays=[]){
  actors.split(' ').forEach((actor,i)=>{
    const d=i*space,rad=yaw*PI/180;
    addPerson({actor,x:fx+x+d*cos(rad),y:fy+y+d*sin(rad),yaw,anchor,rate,yieldSeconds:delays[i],
      phase:7*i+5,scale:.96+.018*(i%5),tone:cast[actor].pull?(i+2+(yaw===180?2:0))%6:null});
  });
}
stream(-16,-11,0,16.4,'m05 f07 f08 m06_walk m10_walk f01',5.9);
stream(8.4,-9,180,17.4,'m03_walk m02_walk f03_walk m01_walk f09_walk f11_walk',4.8);
stream(-15.4,-7,0,18.3,'f05_walk m08_walk m11_walk f12_walk f01',5.3);
stream(-13,2,-90,22,'m12_walk f03_walk m11_walk f08',-5.5);
stream(-14.7,-22,-90,9,'m05 f11_walk m09 f09_walk',6);
stream(-9.2,-42.6,90,0,'f02_walk f07 m05',5.1,.95,[0,0,1.67]);
addPerson({actor:'m04_phone',x:fx-6.48,y:fy-4.86,yaw:174,phase:1,scale:1,tone:0});
// Load the staff after the walking streams so a desk assignment cannot
// change the clothing, blink or bag phase of any existing traveller.
for(const p of clip.passengers)if(p.actor.endsWith('_service'))addPerson(p);
const path=new T.CatmullRomCurve3([[-12,-48],[-11.2,-36],[-11.1,-24.2],[-8.5,-15],[-7.75,-7],[-7.96,-1.55]].map(([x,y])=>V(fx+x,fy+y,1.63)));
// Look up through the floor at just the articulated actors and luggage.
// The nearest surface in each column determines contact strength. Each
// mip level averages blocked area before filtering over a larger radius.
// Include the entrance crossing at F - 42.6 m and the E-side queue.
// Keep 48 samples per metre at both ends of the two camera tracks.
const groundView=new T.OrthographicCamera(-36,36,42,-42,.01,3.21);
groundView.position.set(fx+6,fy-9,-.15);
groundView.up.set(0,1,0);
groundView.lookAt(fx+6,fy-9,0);groundView.layers.set(1);
groundView.updateMatrixWorld();
uniforms.passengerVP.value.multiplyMatrices(groundView.projectionMatrix,groundView.matrixWorldInverse);
const feetTarget=new T.WebGLRenderTarget(3456,4032,{
  minFilter:T.LinearMipmapLinearFilter,generateMipmaps:true
});
const heights=new T.ShaderMaterial({
  side:T.DoubleSide,
  vertexShader:`varying float clearance;
  void main(){
    vec4 point=modelMatrix*vec4(position,1.);
    clearance=max(point.z-.008,0.);
    gl_Position=projectionMatrix*viewMatrix*point;
  }`,
  fragmentShader:`varying float clearance;
  void main(){
    gl_FragColor=vec4(exp(-clearance*vec3(28.,4.6,1.24)),1.);
  }`
});
const unlit=new T.Color(0);
// The skylight and occupancy textures belong to the hall. Query them
// in world coordinates on the animated meshes too. Using the vertex
// positions keeps a moving reflection in the same light as its subject.
const passengerMaterials=new Set();
for(const {group} of travellers)group.traverse(o=>{
  if(!o.isMesh)return;
  o.layers.enable(1);
  for(const material of [o.material].flat()){
    if(material.isMeshPhongMaterial)passengerMaterials.add(material);
  }
});
for(const material of passengerMaterials){
  const customize=material.onBeforeCompile.bind(material);
  const key=material.customProgramCacheKey();
  material.customProgramCacheKey=()=>key+'-hall';
  material.onBeforeCompile=(shader,renderer)=>{
    customize(shader,renderer);
    for(const name of ['shelter','roof','boundsXY'])shader.uniforms[name]=uniforms[name];
    shader.vertexShader=`
      uniform highp sampler3D shelter;
      uniform sampler2D roof;
      uniform vec4 boundsXY;
      varying vec3 skyLight;
    `+shader.vertexShader.replace('#include <project_vertex>',`#include <project_vertex>
      vec3 world=(modelMatrix*vec4(transformed,1.)).xyz;
      vec3 st=vec3((world.xy-boundsXY.xy)/boundsXY.zw,world.z*.05);
      vec3 towardEntry=vec3(0.,-1./boundsXY.w,.035);
      float openRoof=textureLod(roof,st.xy,0.).g;
      float above=textureLod(shelter,st+vec3(0.,0.,.068),1.39).r;
      above+=1.39*textureLod(shelter,st+vec3(0.,0.,.144),2.29).r;
      float wall=textureLod(shelter,st+towardEntry*1.7,1.71).r;
      wall+=1.47*textureLod(shelter,st+towardEntry*3.69,2.83).r;
      skyLight=vec3(.97,.974,.98)+vec3(.16,.205,.25)*openRoof;
      skyLight*=1.-vec3(.135,.168,.186)*min(1.,above)-.116*min(1.,wall);
    `);
    shader.fragmentShader='varying vec3 skyLight;\n'+shader.fragmentShader.replace(
      '#include <opaque_fragment>','outgoingLight*=skyLight;\n#include <opaque_fragment>');
  };
}
function projectFeet(){
  const background=scene.background;
  scene.background=unlit;
  scene.overrideMaterial=heights;
  renderer.setRenderTarget(feetTarget);
  renderer.render(scene,groundView);
  scene.overrideMaterial=null;
  scene.background=background;
  uniforms.passengerContact.value=feetTarget.texture;
  uniforms.hasTravellers.value=true;
  renderer.setRenderTarget(null);
}
// Only the camera varies for an inspection take. Store controls in
// metres relative to F so both routes use the same scene registration.
const inspection=window.inspectionRoute?.map(({path,target,fov},shot)=>({
  path:new T.CatmullRomCurve3(path.map(([x,y])=>V(fx+x,fy+y,shot?clip.eyeHeight:1.63))),
  target:new T.CatmullRomCurve3(target.map(([x,y,z])=>V(fx+x,fy+y,z))),
  fov
}));
function lens(t){
  if(inspection){
    const low=t>=clip.cut;
    const u=low?(t-clip.cut)/(30-clip.cut):t/clip.cut;
    const view=inspection[low?1:0];
    camera.position.copy(view.path.getPointAt(u));
    camera.position.z+=low?.009*sin(14*(t-clip.cut)):.012*sin(t*10);
    camera.fov=view.fov;
    camera.lookAt(view.target.getPointAt(u));
    camera.updateProjectionMatrix();
    return;
  }
  if(t<clip.cut){
    const u=t/clip.cut,eye=path.getPointAt(1.12*u-.12*u**9);
    const pan=T.MathUtils.smoothstep(t,13.7,21.6);
    camera.position.copy(eye);camera.position.z+=.012*sin(t*10);
    camera.fov=54+5*pan;
    camera.lookAt(fx-1-6.9*pan,fy-1+2*pan,4.1-2.62*pan);
  }else{
    const dt=t-clip.cut,y=fy+2.3+dt*1.32;
    camera.position.set(fx-11.62+.12*sin(.74*dt),y,clip.eyeHeight+.009*sin(14*dt));
    camera.fov=66;
    camera.lookAt(fx-7.72,y+5.35,1.46);
  }
  camera.updateProjectionMatrix();
}
window.filmFrame=number=>{
  const t=number/clip.fps;lens(t);
  for(const p of travellers){
    p.pose(t);
    if(!p.group.visible)throw Error('Passenger disabled: '+p.actor+' at '+number);
  }
  if(!onDeck(camera.position.x,camera.position.y))throw Error('No floor at '+number);
  if(blockers.some(o=>abs(camera.position.x-o.x)<o.w/2+.16&&abs(camera.position.y-o.y)<o.d/2+.16))
    throw Error('Camera intersects fixture at '+number);
  const near=travellers.find(p=>p.group.visible&&Math.hypot(p.group.position.x-camera.position.x,p.group.position.y-camera.position.y)<.55);
  if(near)throw Error('Camera intersects '+near.actor+' at '+number);
  if(!renderer.getContext().isContextLost()){projectFeet();drawWorld()}
  else throw Error('Lost WebGL context at '+number);
  return view.toDataURL('image/jpeg',.97).split(',')[1];
};
return {people:travellers.length,bags:travellers.filter(p=>p.tone!==null).length,width,height};
