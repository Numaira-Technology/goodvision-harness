const all = [...document.querySelectorAll('video')], lead = all[0];
const FRAME = 1 / 16;
const time = document.querySelector('#time'), play = document.querySelector('#play');
function seek(t) { for (const v of all) v.currentTime = t; }
function run(on) { for (const v of all) on ? v.play() : v.pause(); play.textContent = on ? '暂停' : '播放'; }
play.onclick = () => run(lead.paused);
document.querySelector('#slow').onclick = e => {
  const slow = lead.playbackRate === 1; for (const v of all) v.playbackRate = slow ? 0.25 : 1;
  e.target.textContent = slow ? '恢复原速' : '四分之一速';
};
document.querySelector('#back').onclick = () => { run(false); seek(Math.max(0, lead.currentTime - FRAME)); };
document.querySelector('#next').onclick = () => { run(false); seek(Math.min(lead.duration - FRAME, lead.currentTime + FRAME)); };
lead.addEventListener('ended', () => { seek(0); run(true); });
(function tick() {
  time.textContent = lead.currentTime.toFixed(2) + ' 秒，第 ' + Math.floor(lead.currentTime / FRAME + 1e-3) + ' 帧';
  if (!lead.paused) for (const v of all) if (Math.abs(v.currentTime - lead.currentTime) > 0.08) v.currentTime = lead.currentTime;
  requestAnimationFrame(tick);
})();
for (const v of all) v.ondblclick = () => v.requestFullscreen();
