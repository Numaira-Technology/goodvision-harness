"""Build a self-checking copy. Open smoke.html in Chrome and inspect the page title."""
from pack import build, root

check = """
try {
  function verify(ok,msg){if(!ok)throw Error(msg)}
  for(let i=0;i<views.length;i++){
    jump(i);
    verify(valid(x,y),'invalid preset '+(i+1));
    verify(nav.querySelectorAll('button.active').length===1,'selection');
  }
  verify(!valid(16,-64)&&!valid(0,28)&&!valid(16,14.38),'collision');
  verify(!valid(80,-78)&&!valid(83.1,-60.25)&&!valid(80,-68.25),'F island blockers');
  jump(0);
  const startY=y;
  onkeydown({code:'KeyW',key:'w'});frame(last+60);onkeyup({code:'KeyW'});
  verify(y>startY,'keyboard');
  onkeydown({code:'Digit4',key:'4'});onkeyup({code:'Digit4'});
  verify(x===70&&y===-77,'shortcut');
  $('#mapBtn').click();
  map.onclick({offsetX:map.clientWidth*.5,offsetY:map.clientHeight*.5});
  verify(x===0&&y<-30,'map');
  view.onwheel({deltaY:60});verify(camera.fov>54,'zoom');
  nav.children[5].click();changeHeight();draw();
  verify(camera.position.z===.62&&mirror.position.z===-.62,'low reflection');
  nav.children[6].click();changeHeight();draw();
  verify(camera.position.z===1.63&&mirror.position.z===-1.63,'high reflection');
  verify(renderer.getContext().getError()===0,'GL');
  document.title='CHECKS PASSED';
} catch(e){document.title='FAILED '+e.message}
"""
if __name__ == "__main__":
    (root / "smoke.html").write_text(build(check))
