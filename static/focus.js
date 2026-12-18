'use strict';
const $=id=>document.getElementById(id);
const W=2048,H=2448, pref='v2.focus.1.';
function read(name,fallback){
  try{return JSON.parse(localStorage.getItem(pref+name))??fallback}catch{return fallback}
}
function store(name,value){try{localStorage.setItem(pref+name,JSON.stringify(value))}catch{}}
for(const name of ['exposure','gain','size'])$(name).value=read(name,$(name).value);
const applied={exposure:+$('exposure').value,gain:+$('gain').value,size:+$('size').value};
function params(){return applied}
function message(s,warn=false){$('tip').textContent=s;$('tip').classList.toggle('warn',warn)}
function draw(c,t=performance.now()){
  const canvas=c.el('canvas'),w=canvas.clientWidth,h=canvas.clientHeight,d=window.devicePixelRatio||1;
  canvas.width=w*d;canvas.height=h*d;
  const g=canvas.getContext('2d');g.scale(d,d);
  const v=c.points.filter(a=>a.v!=null).map(a=>a.v);
  if(c.best!=null)v.push(c.best);
  let low=0,high=100;
  if(v.length){
    low=Math.max(0,Math.floor((Math.min(...v)-5)/5)*5);
    high=Math.min(100,Math.ceil((Math.max(...v)+5)/5)*5);
  }
  const Y=a=>h-12-(a-low)/(high-low)*(h-24);
  const span=Math.max(10,Math.min(60,Math.ceil((t-(c.points[0]?.t??t))/10000)*10));
  c.el('.window').textContent='最近 '+span+' 秒';
  const X=a=>w-6-(t-a)/(span*1000)*(w-40);
  g.font='11px monospace';
  for(let k=0;k<3;k++){
    let a=low+k*(high-low)/2,y=Y(a);
    g.fillStyle='#94a5bc';g.fillText(String(a),0,y+4);
    g.strokeStyle='#2b394c';g.beginPath();g.moveTo(32,y);g.lineTo(w-4,y);g.stroke();
  }
  if(c.best!=null){
    g.strokeStyle='#f6c370';g.setLineDash([5,5]);g.beginPath();
    g.moveTo(32,Y(c.best));g.lineTo(w-4,Y(c.best));g.stroke();g.setLineDash([]);
  }
  g.strokeStyle=getComputedStyle(c.root).getPropertyValue('--accent').trim();g.lineWidth=2;
  let prev=null;g.beginPath();
  for(const p of c.points){
    if(p.v==null){prev=null;continue}
    const x=X(p.t),y=Y(p.v);
    if(prev&&p.t-prev.t<1400)g.lineTo(x,y);else g.moveTo(x,y);
    prev=p;
  }
  g.stroke();
  if(prev){g.fillStyle=g.strokeStyle;g.beginPath();g.arc(X(prev.t),Y(prev.v),3.5,0,Math.PI*2);g.fill()}
}
function score(c,v){
  c.el('.now').textContent=v==null?'—':v.toFixed(2);
  c.el('.best').textContent=c.best==null?'—':c.best.toFixed(2);
  c.el('.ratio').textContent=v==null||!c.best?'—':(100*v/c.best).toFixed(2)+'%';
}
function reset(c,erase=false){
  c.rev++;c.points=[];c.recent=[];
  c.key=JSON.stringify([c.x,c.y,params()]);
  const old=read(c.side+'Peak',null);
  c.best=!erase&&old?.key===c.key&&Number.isFinite(old.best)?old.best:null;
  store(c.side+'Peak',{key:c.key,best:c.best});
  score(c,null);draw(c);
  c.el('.tile img').removeAttribute('src');
  c.el('.signal').textContent='等待图像';
  c.el('.signal').classList.remove('warn');
}
function position(c,x,y){
  const n=params().size;
  c.x=Math.max(n/2,Math.min(W-n/2,Math.round(x)));
  c.y=Math.max(n/2,Math.min(H-n/2,Math.round(y)));
  store(c.side+'Pos',[c.x,c.y]);
  c.el('.position').textContent=c.x+' × '+c.y;
  Object.assign(c.el('i').style,{left:100*(c.x-n/2)/W+'%',top:100*(c.y-n/2)/H+'%',
    width:100*n/W+'%',height:100*n/H+'%'});
  reset(c);
}
function camera(side,tag,name,x,y){
  const root=$('camera').content.firstElementChild.cloneNode(true);
  $('cameras').append(root);root.id=side;
  const c={side,root,el:q=>root.querySelector(q),rev:0};
  c.el('.channel').textContent=tag;c.el('h2').textContent=name;
  const wide=c.el('.wide');
  wide.setAttribute('aria-label',name+'全景，点击选择对焦区域或按方向键微调');
  c.el('canvas').setAttribute('aria-label',name+'清晰度历史曲线');
  wide.onclick=e=>{
    const b=wide.getBoundingClientRect();
    position(c,(e.clientX-b.left)*W/b.width,(e.clientY-b.top)*H/b.height);
  };
  wide.onkeydown=e=>{
    const delta={ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]}[e.key];
    if(delta){e.preventDefault();const step=e.shiftKey?20:2;position(c,c.x+step*delta[0],c.y+step*delta[1])}
  };
  c.el('.zoom').onchange=()=>{c.el('.tile img').style.transform='scale('+c.el('.zoom').value+')'};
  c.el('.zoom').onchange();
  c.el('.reset').onclick=()=>reset(c,true);
  position(c,...read(side+'Pos',[x,y]));
  return c;
}
const cams=[camera('left','L','左目',1196,1285),camera('right','R','右目',1084,1282)];
function render(c,data,block,t){
  c.el('.wide img').src='data:image/jpeg;base64,'+data.preview;
  c.el('.tile img').src='data:image/png;base64,'+data.detail;
  c.el('.block').textContent='帧号 '+block;
  c.el('.brightness').textContent='平均灰度 '+data.gray.toFixed(0);
  c.el('.clip').textContent='高光占比 '+data.clipped.toFixed(1)+'%';
  let v=null;
  if(data.score!=null){
    c.recent.push(data.score);if(c.recent.length>3)c.recent.shift();
    if(c.recent.length===3)v=[...c.recent].sort((a,b)=>a-b)[1];
  }else c.recent=[];
  if(v!=null&&(c.best==null||v>c.best)){
    c.best=v;store(c.side+'Peak',{key:c.key,best:v});
  }
  c.el('.signal').textContent=data.reason||(v==null?'采样中':c.points.length<12?'实时测量':v>=c.best*.98?'接近峰值':'实时测量');
  c.el('.signal').classList.toggle('warn',!!data.reason);
  score(c,v);c.points.push({t,v});c.points=c.points.filter(a=>a.t>t-60000);draw(c,t);
}
$('center').onclick=()=>cams.forEach(c=>position(c,W/2,H/2));
$('clear').onclick=()=>cams.forEach(c=>reset(c,true));
for(const id of ['exposure','gain','size']){
  $(id).onchange=()=>{
    if(!$(id).reportValidity()||!$(id).value){$(id).value=applied[id];return}
    applied[id]=+$(id).value;
    store(id,$(id).value);cams.forEach(c=>position(c,c.x,c.y));
  };
}
let active=null,closing=false;
async function post(op,body,leave=false){
  const r=await fetch('/api/v2/focus/'+op,{method:'POST',headers:{'X-Scanner':'v2','Content-Type':'application/json'},
    body:JSON.stringify(body),keepalive:leave,signal:leave?undefined:AbortSignal.timeout(10000)});
  const d=await r.json();if(!d.ok)throw Error(d.error||'请求失败');return d;
}
function setStatus(text,on=false){
  $('status').textContent=text;$('status').classList.toggle('on',on);
  $('start').disabled=!!active||closing;$('stop').disabled=!active;
}
async function stop(error='',leave=false){
  const job=active;if(!job)return;
  active=null;closing=true;setStatus('释放中');$('fps').textContent='— FPS';
  if(job.token){
    try{await post('stop',{token:job.token},leave)}
    catch{error=error||'连接中断，设备将在无请求约 8 秒后释放'}
  }
  closing=false;setStatus(error?'已中断':'已停止');
  cams.forEach(c=>c.el('.signal').textContent='已停止');
  message(error||'已停止取图。保留最后画面和峰值供对照。',!!error);
}
async function start(){
  if(active||closing)return;
  const job=active={};setStatus('连接中');message('正在连接左右相机并检查关光状态…');
  cams.forEach(c=>{
    reset(c);c.el('.wide img').removeAttribute('src');
    c.el('.block').textContent='帧号 —';c.el('.brightness').textContent='平均灰度 —';c.el('.clip').textContent='高光占比 —';
  });
  let times=[];
  try{
    job.token=(await post('start',{})).token;
    if(active!==job){await post('stop',{token:job.token});return}
    while(active===job){
      const rev=cams.map(c=>c.rev);
      const cfg=params(),body={token:job.token,exposure:cfg.exposure,gain:cfg.gain};
      for(const c of cams)body[c.side]={x:c.x,y:c.y,size:cfg.size};
      const frame=await post('frame',body);
      if(active!==job)return;
      const t=performance.now();
      if(!times.length){
        setStatus('同步预览',true);
        message('点击全景选择评分区域，方向键微调。左右分别缓慢转动对焦环，越过峰值后回调到最高分附近。');
      }
      times.push(t);if(times.length>12)times.shift();
      if(times.length>1)$('fps').textContent=((times.length-1)*1000/(t-times[0])).toFixed(1)+' FPS';
      cams.forEach((c,i)=>{if(c.rev===rev[i])render(c,frame[c.side],frame.block,t)});
      await new Promise(r=>setTimeout(r,10));
    }
  }catch(e){if(active===job)await stop(e.message)}
}
$('start').onclick=start;$('stop').onclick=()=>stop();
window.addEventListener('pagehide',()=>stop('',true));
window.addEventListener('resize',()=>cams.forEach(c=>draw(c,c.points.at(-1)?.t)));

