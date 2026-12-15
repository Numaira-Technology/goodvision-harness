// X across the hall, +Y towards departures, Z up. Front desk centred on (x,-64).
function makeIslandKit(){
  const tileCache=new Map();
  // A small edge radius gives the worktops and metal housings a real highlight.
  function soft(x,y,z,w,d,h,r,c=white,m=mat,yaw=0,tilt=0){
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
    add(tileCache.get(key),m,c,V(x,y,z),V(1,1,1),rot(yaw).multiply(new T.Quaternion().setFromAxisAngle(V(1,0,0),tilt)));
  }
  const accessible=sign(192,192,(g,w,h)=>{
    g.fillStyle='#ae3026';g.fillRect(0,0,w,h);
    g.fillStyle=g.strokeStyle='white';g.lineWidth=10;g.lineCap='round';
    g.beginPath();g.arc(85,36,13,0,TAU);g.fill();
    g.beginPath();g.moveTo(85,60);g.lineTo(90,105);g.lineTo(128,105);g.lineTo(147,143);g.lineTo(160,138);
    g.moveTo(90,79);g.lineTo(120,79);g.stroke();
    g.beginPath();g.arc(80,121,38,.29,4.25);g.stroke();
  });
  const timetable=letter=>sign(1536,624,(g,w,h)=>{
    g.fillStyle='#0a1b2c';g.fillRect(0,0,w,h);
    for(let j=0;j<2;j++){
      const dx=j*768;
      g.fillStyle='#172e4b';g.fillRect(dx+6,4,756,68);
      text(g,'出发航班    Departures',dx+193,39,32,'#f4f8ff');
      text(g,'厦 门    XMN',dx+628,39,28,'#f1cc78');
      for(let i=0;i<12;i++){
        const k=i+12*j,y=101+44*i;
        if(i%2===0){g.fillStyle='#132b42';g.fillRect(dx+5,y-21,758,42)}
        const c=['#9cd8ff','#f5b7a0','#c5d9fe'][k%3];
        text(g,(11+Math.floor(k/6))+':'+String(5+8*(k%6)).padStart(2,'0'),dx+70,y,25,'#f6e2ae');
        text(g,['MF','CZ','MU'][k%3]+' '+(8038+k*3),dx+216,y,26,c);
        text(g,['南京','上海虹桥','深圳','重庆','大连','青岛','杭州','北京首都','昆明','成都天府','天津','武汉'][i],dx+384,y,25);
        text(g,letter+String(1+k%23).padStart(2,'0'),dx+538,y,25);
        text(g,i>9?'计划':'值机中',dx+670,y,24,i>9?'#c1d0ec':'#a9eccb');
      }
    }
  },1.12);
  function artwork(letter){
    const blue=letter==='F'||letter==='C',phase=letter.charCodeAt(0);
    return sign(8192,128,(g,w,h)=>{
      // Centre the first panel on the rounded nose. The seam is along the side.
      for(let i=0;i<8;i++){
        const x=i*1024,mid=x+512;
        const light=blue?(i%3!==1):i%4===3;
        const grad=g.createLinearGradient(x,0,x+1024,138);
        const colors=light?['#b6cbef','#f1faff','#c7d7ff']:i%3===2?['#ad2544','#e55c51','#da4234']:['#123888','#057ed2','#0455b8'];
        colors.forEach((c,j)=>grad.addColorStop(j/2,c));
        g.fillStyle=grad;g.fillRect(x,0,1024,h);
        g.save();g.beginPath();g.rect(x,0,1024,h);g.clip();
        for(let k=0;k<4;k++){
          g.beginPath();g.moveTo(x,128);
          for(let j=0;j<=1024;j+=4)g.lineTo(x+j,105+k*9+11*sin(j/61+k+phase)+4*cos(j/18));
          g.lineTo(x+1024,128);g.fillStyle=light?'#219bc32b':'#68dafa2b';g.fill();
        }
        const fg=light?'#004794':'#ffffff';
        if(i===0&&!blue){
          text(g,'厦 门 翔 安 国 际 机 场 欢 迎 您',mid,57,52,fg);
          text(g,'WELCOME  TO  XIAMEN  XIANG’AN  INTERNATIONAL  AIRPORT',mid,101,16,fg);
        }else if(light||i%2===0){
          text(g,'厦门航空',mid-204,63,68,fg);
          g.save();g.translate(mid+155,66);g.transform(1,0,-.17,1,0,0);
          text(g,'XIAMENAIR',0,0,70,fg,550);g.restore();
        }else{
          text(g,letter+'   '+(i<4?'13 – 23':'01 – 12')+'     经济舱   Economy Class',mid,58,49,fg);
          text(g,'值机与行李托运     CHECK-IN  &  BAG DROP',mid,101,19,fg);
        }
        g.restore();
      }
    },1.38);
  }
  // Swept counter with a recessed lowered centre. The surface is continuous around both returns.
  function desk(x,y,letter){
    const a0=-PI*.63,a1=PI*.63;
    const angle=u=>a0+(a1-a0)*u;
    const at=(u,r,z)=>[x+r*sin(angle(u)),y-r*cos(angle(u)),z];
    const lower=u=>max(0,min(1,(.256-abs(angle(u)))*21));
    const ht=u=>1.118-.333*lower(u);
    function strip(r,z,R,Z,c,m){
      surface(224,1,(u,v)=>at(u,v?R:r,(v?Z:z)(u)),m,c);
    }
    strip(4.39,()=>0,4.39,()=>.133,0xb59a6e,metal);
    strip(4.39,()=>.132,4.47,()=>.152,0x82684c,metal);
    strip(4.47,()=>.152,4.47,u=>ht(u)-.028,0xf7f6f3,mat);
    strip(4.47,u=>ht(u)-.028,4.449,ht,0xfefdf7,mat);
    strip(4.449,ht,3.85,ht,0xfffefc,mat);
    strip(3.85,ht,3.85,()=>0,0xa9a29a,mat);
    for(const s of sides){
      const a=s*a1;
      box(x+4.16*sin(a),y-4.16*cos(a),.56,.029,.61,1.11,white,mat,a-PI/2);
      // Mount both screens on the curved worktop, tangent to the desk.
      const angle=s*.38, dx=x+4.09*sin(angle),dy=y-4.09*cos(angle);
      soft(dx,dy,1.137,.34,.21,.038,.014,ink,metal,angle);
      disc(dx,dy,1.227,.033,.17,silver,metal);
      soft(dx,dy,1.434,.51,.062,.318,.021,ink,mat,angle);
      panel(dx+.033*sin(angle),dy-.033*cos(angle),1.434,.477,.279,welcome,angle);
      // Flush brass edge and panel joints, clear of the lowered accessible section.
      for(let j=0;j<7;j++){
        const u=s*(.30+.254*j);
        box(x+4.47*sin(u),y-4.47*cos(u),.62,.005,.004,.932,0xbdb7ac,mat,u);
      }
      const u=s*.65;
      panel(x+4.485*sin(u),y-4.485*cos(u),.67,.69,.24,service,u);
    }
    panel(x,y-4.478,.46,.30,.30,accessible);
    block(x,y-.48,7.9,6.2);block(x,y-3.86,4.66,1.07);
    for(const s of sides)block(x+s*4,y,.69,3.4);
    disc(x,y,1.47,2.52,2.94,0xe7e4df);
    disc(x,y,2.89,2.54,.17,0x2b3036,metal);
    disc(x,y,2.786,2.54,.034,0xffe3b3,led);
    for(let i=0;i<18;i++){
      const a=i*TAU/18;
      box(x+2.521*sin(a),y-2.521*cos(a),1.799,.009,.01,1.95,0x8f877e,mat,a);
    }
    const arc=(r,z,h,m,c)=>surface(100,1,(u,v)=>{
      const a=(u-.5)*1.66;return [x+r*sin(a),y-r*cos(a),z+v*h];
    },m,c);
    arc(2.57,.978,1.766,metal,ink);
    arc(2.575,1.028,1.658,timetable(letter),white);
    for(let i=0;i<12;i++)disc(x,y,.71+i*.021,2.526,.012,0xa49888,metal);
  }
  const welcome=sign(512,288,(g,w,h)=>{
    const sky=g.createLinearGradient(0,0,w,h);
    sky.addColorStop(0,'#102846');sky.addColorStop(1,'#167a91');
    g.fillStyle=sky;g.fillRect(0,0,w,h);
    text(g,'欢迎来到厦门',256,109,51);
    text(g,'WELCOME TO XIAMEN',256,177,25,'#c9edf7');
    g.fillStyle='#e1bc84';g.fillRect(204,234,104,5);
  },.96);
  const service=sign(600,208,(g,w,h)=>{
    g.fillStyle='#243746';g.fillRect(0,0,w,h);
    text(g,'综合服务',300,74,71,'#ffebcb');
    text(g,'INFORMATION',300,154,35);
  },.85);
  // One atlas per island keeps all 23 overhead displays in a single draw call.
  const displays=new Map(),tiles=[];
  function display(letter){
    if(!displays.has(letter))displays.set(letter,sign(2560,1440,(g,w,h)=>{
      for(let id=1;id<=23;id++){
        const x=(id-1)%5*512,y=Math.floor((id-1)/5)*288;
        const grad=g.createLinearGradient(x,y,x+440,y+240);
        grad.addColorStop(0,'#092b5c');grad.addColorStop(1,'#076ca8');
        g.fillStyle=grad;g.fillRect(x,y,512,288);
        g.fillStyle='#101e32';g.fillRect(x,y,512,72);
        text(g,'厦门航空  XIAMENAIR',x+153,y+37,25);
        text(g,letter+String(id).padStart(2,'0'),x+431,y+38,45,'#e3f591');
        text(g,'经济舱',x+256,y+138,59);
        text(g,'ECONOMY CLASS',x+256,y+196,29,'#d5f1ff');
        g.fillStyle='#032750';g.fillRect(x,y+235,512,53);
        text(g,'值机与行李托运    CHECK-IN & BAG DROP',x+256,y+262,20,'#ddf5ff');
      }
    },1.14));
    return displays.get(letter);
  }
  function counter(x,y,s,id,letter){
    const a=x+3.1*s,side=s*PI/2;
    box(a,y,.039,1.99,1.18,.078,0x514a43,metal);
    soft(a,y,.563,2.04,1.23,1.058,.042,0xf3f0e9);
    soft(a,y,1.106,2.13,1.32,.065,.02,0xfefbf6);
    box(a+1.022*s,y,.25,.032,1.19,.31,0xc7a279,wood);
    box(a+1.036*s,y,.066,.041,1.21,.103,brass,metal);
    box(a-.71*s,y,2.08,.27,.53,1.90,0xd8b387,wood);
    box(a-.39*s,y,2.37,.70,.19,.105,ink,metal);
    soft(a+.1*s,y,2.37,.12,1.09,.66,.042,ink);
    if(!tiles[id]){
      const geo=plane.clone(),uv=geo.attributes.uv;
      for(let k=0;k<uv.count;k++)uv.setXY(k,((id-1)%5+.007+.986*uv.getX(k))/5,
        (4-Math.floor((id-1)/5)+.012+.976*uv.getY(k))/5);
      tiles[id]=geo;
    }
    add(tiles[id],display(letter),white,V(a+.162*s,y,2.37),V(1.022,.579,1),
        rot(side).multiply(new T.Quaternion().setFromAxisAngle(V(1,0,0),PI/2)));
    soft(a+.43*s,y,1.36,.093,.52,.35,.023,ink);
    panel(a+.478*s,y,1.36,.48,.301,welcome,side);
    disc(a+.43*s,y,1.21,.037,.18,silver,metal);
    box(a+.43*s,y,1.15,.19,.265,.023,ink,metal);
    const by=y+.99;
    box(a,by,.1475,2.43,.69,.295,0x847764,metal);
    box(a,by,.325,2.42,.623,.066,0x262931);
    for(const t of sides)box(a,by+t*.33,.413,2.48,.046,.23,silver,metal);
    box(a+1.221*s,by,.167,.018,.57,.165,ink);
    box(a+1.232*s,by,.167,.008,.245,.023,0x47ddaf,led);
    for(let i=0;i<3;i++)rod(V(a+(1.16-i*.09)*s,by-.29,.367),V(a+(1.16-i*.09)*s,by+.29,.367),.035,silver,metal);
  }
  function terminal(a,y){
    disc(a,y,.039,.312,.078,silver,metal);
    soft(a,y,.49,.415,.394,.88,.046,0xe7e5df);
    soft(a,y,1.202,.596,.44,.715,.065,0xfaf8f5,mat,0,-.17);
    soft(a,y-.205,1.304,.522,.045,.402,.019,ink,mat,0,-.17);
    add(plane,kiosk,white,V(a,y-.229,1.308),V(.483,.355,1),new T.Quaternion().setFromAxisAngle(V(1,0,0),PI/2-.17));
    soft(a,y-.15,.89,.604,.6,.055,.024,silver,metal);
    box(a,y-.263,1.003,.31,.048,.043,ink);
    box(a,y-.257,1.051,.27,.04,.009,0x74ffc6,led);
    box(a,y-.198,.428,.32,.012,.571,0xb4b8b8);
    box(a,y-.21,.63,.302,.02,.063,ink);
    block(a,y,.58,.49);
  }
  return {desk,artwork,counter,terminal};
}
