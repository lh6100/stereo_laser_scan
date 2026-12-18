(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const dialog = el('storageDialog');
  const api = '/api/v2/storage';
  const hints = {
    research: '保留左右原图、测量及结果点云、日志和参数。',
    standard: '重建后移除原图，保留测量及结果点云、日志和参数。无法回放原图。',
    features: '保留左右亚像素候选、匹配、原始三维点和日志。成功后移除原图，可重新匹配，无法重新提取条纹。',
    compact: '只保留最终点云、参数和质量摘要。无法回放原图、分析逐帧日志或参与测量点云融合。'
  };
  const names = {research:'科研',standard:'标准',features:'亚像素特征',compact:'精简',legacy:'历史',recovered:'部分恢复'};
  const size = n => n >= 2**30 ? (n / 2**30).toFixed(2)+' GiB' :
    n >= 2**20 ? (n / 2**20).toFixed(1)+' MiB' : Math.ceil(n/1024)+' KiB';
  let seq=0, timer, rows=[], visible=[], working=false;
  const selected=new Set();
  const sum=(items,key)=>items.reduce((n,r)=>n+r[key],0);
  function showSpace(disk) {
    const label='可用 '+size(disk.free)+' / '+size(disk.total);
    el('diskPanel').classList.toggle('low',disk.low);
    el('diskSpace').classList.toggle('disk-warning',disk.low);
    el('diskSpace').textContent=label+(disk.low?' · 低于 20%':'');
    el('diskBar').style.width=(100*(1-disk.free/disk.total)).toFixed(2)+'%';
  }
  async function get(url,opts) {
    const response=await fetch(url,{cache:'no-store',...opts});
    const data=await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || '读取失败');
    return data;
  }
  async function refresh() {
    const ticket=++seq;
    if(!el('save_mode').value) el('save_mode').value='research';
    const mode=el('save_mode').value;
    el('modeHint').textContent=hints[mode];
    el('modeHint').classList.toggle('disk-warning',mode!=='research');
    const q=new URLSearchParams();
    for (const key of ['scan_video','save_mode','camera_mode','trigger_mode','exposure_us','left_deg','right_deg','speed_rad_s','step_deg','center_mode'])
      q.set(key,el(key).value);
    try {
      const {disk,estimate:e,auto}=await get(api+'?'+q);
      if(ticket!==seq)return;
      showSpace(disk);
      const insufficient=e.required && disk.free<=e.required;
      const text=e.required ? (insufficient?'临时空间不足 · ':'')+
        '启动需 '+size(e.required)+' · 预计每次 '+size(e.expected)+' · 约可扫 '+e.runs+' 次' : '设置有效扫描参数后显示容量估算';
      el('diskEstimate').textContent=text+(auto?' · 自动清理已开启':'');
      el('diskEstimate').classList.toggle('disk-warning',!!insufficient);
    } catch(e) {
      if(ticket===seq){el('diskSpace').textContent='空间读取失败';el('diskEstimate').textContent=e.message;}
    }
  }
  function message(text,warn=false) {
    el('diskMessage').textContent=text;
    el('diskMessage').classList.toggle('disk-warning',warn);
  }
  const chosen=()=>visible.filter(r=>selected.has(r.id));
  function controls(){
    const items=chosen(), none=!items.length, anyLocked=items.some(r=>r.locked);
    for (const box of el('diskRows').querySelectorAll('input'))
      box.disabled=working||(!box.checked&&items.length>=100);
    el('diskCount').textContent=visible.length+' 条 · 选中 '+items.length+' 条 / '+size(sum(items,'size'));
    el('diskAll').checked=!none&&items.length===Math.min(100,visible.length);
    el('diskAll').indeterminate=!none&&!el('diskAll').checked;
    el('diskAll').disabled=working||!visible.length;
    el('diskDownload').disabled=working||none;
    el('diskDiag').disabled=working||items.length!==1;
    el('diskRecover').disabled=working||items.length!==1||!items[0].recoverable;
    if(working||items.length!==1||items[0].id!==el('diagBox').dataset.id)el('diagBox').hidden=true;
    el('diskLock').disabled=working||none||items.every(r=>r.locked);
    el('diskUnlock').disabled=working||!anyLocked;
    el('diskImages').disabled=working||none||anyLocked||items.some(r=>!r.raw||!r.cloud||r.partial);
    el('diskPartial').disabled=working||none||anyLocked||items.some(r=>!r.partial);
    for(const id of ['diskAuto','diskReload','diskFilter'])el(id).disabled=working;
  }
  function render(){
    const filter=el('diskFilter').value;
    visible=rows.filter(r=>filter==='all'||!!r[filter]);
    const body=el('diskRows');
    body.replaceChildren();
    if(!visible.length){
      const td=body.insertRow().insertCell();
      td.colSpan=6;td.className='disk-empty';td.textContent='没有符合条件的 V2 任务';
    }
    for(const row of visible){
      const tr=body.insertRow(), input=document.createElement('input');
      input.type='checkbox'; input.checked=selected.has(row.id);
      input.setAttribute('aria-label',row.id);
      input.onchange=()=>{if(input.checked)selected.add(row.id);else selected.delete(row.id);controls();};
      tr.insertCell().append(input);
      for(const text of [row.id,row.partial?'中断':row.replay?'离线重建':names[row.mode]||'历史',
        row.raw?size(row.raw):'—',size(row.size),row.locked?'已锁定':'—'])tr.insertCell().textContent=text;
    }
    controls();
  }
  async function update(action,enabled) {
    if(working)return;
    working=true;controls();
    const ids=chosen().map(r=>r.id);
    message(action?'正在处理…':'正在读取任务…');
    try {
      const opts=action?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action,ids,enabled})}:{};
      const data=await get(api+'/tasks',opts);
      rows=data.rows;
      selected.clear();
      showSpace(data.disk);
      el('diskAuto').checked=data.auto;
      el('diskInfo').textContent='可用 '+size(data.disk.free)+' · V2 任务 '+size(sum(rows,'size'))+
        ' · 原图 '+size(sum(rows,'raw'))+' · 中断任务 '+size(sum(rows.filter(r=>r.partial),'size'));
      render();
      message(action?'存储设置或任务已更新。':'单次最多选择 100 条。下载时请等待完成再开始新任务。');
      if(data.recovered){
        const x=data.recovered;
        message('部分恢复 '+x.frames+' 帧，'+x.points+' 点。原目录保留。'+(x.issue||'')+'请在扫描列表复核 '+x.scan_id);
      }
      if(action) await loadScans();
    }catch(e){
      message(e.message,true);
      if(action==='auto')el('diskAuto').checked=!enabled;
    }finally{working=false;controls();}
  }
  el('diskOpen').onclick=()=>{rows=[];selected.clear();render();dialog.showModal();update();};
  el('diskClose').onclick=()=>dialog.close();
  el('diskReload').onclick=()=>update();
  el('diskFilter').onchange=()=>{selected.clear();render();};
  el('diskAll').onchange=()=>{
    selected.clear();
    if(el('diskAll').checked)visible.slice(0,100).forEach(r=>selected.add(r.id));
    render();
  };
  el('diskRecover').onclick=()=>{
    if(confirm('仅恢复有完整帧记录的连续点云，另存为部分结果。原始目录不变，恢复结果不能参与融合。继续？')) update('recover');
  };
  el('diskDiag').onclick=async()=>{
    const id=chosen()[0].id;
    working=true; controls();
    try{
      const {report:r}=await get(api+'/diagnostics?id='+encodeURIComponent(id));
      const cameras=r.cameras||{}, lines=[id+' · '+r.state,r.reason||''];
      const p=r.performance, a=p?.pipeline;
      if(a){
        const s=x=>Number.isFinite(x)?x.toFixed(3)+' s':'—';
        const route={ram:'内存',png:'异步 PNG',png_fallback:'内存不足，回退 PNG'};
        lines.push('任务耗时 '+s(p.total_s??p.to_metadata_s)+' · '+(route[p.raw_path]||'离线回放')+
          ' · 重建线程 '+a.workers+' · 保存线程 '+a.encoders);
        if(r.live)lines.push('准备 '+s(p.prepare_s)+' · 启动及暗场 '+s(a.start_s)+' · 运动 '+s(a.motion_s)+' · 队列收尾 '+s(a.drain_s),
          '双目首末帧间隔 '+s(a.capture_span_s)+' · 首帧至点云 '+s(a.first_result_s));
        lines.push('完整性核对 '+s(p.verify_s)+' · 极线估计 '+s(p.epipolar_s)+' · 补偿重算 '+s(p.realign?.wall_s)+
          (p.realign?.left_cache==='reuse'?'（复用左目）':'')+' · 导出 '+s(p.export_s)+' · 落盘整理 '+s(p.finalize_s),
          '队列峰值（含处理中）  重建 '+(a.recon_peak??'—')+' · 保存 '+(a.png_peak??'—')+' · 容量 '+a.slots+' 对',
          '原图写入 '+(a.png_pairs??0)+' 对 · 异常回存 '+(p.spill_pairs||0)+' 对',
          '首轮各线程累计（并行，不能相加）  重建 '+s(a.recon_sum_s)+' · PNG '+s(a.png_sum_s)+' · 读图 '+s(a.decode_sum_s));
        if(p.spill_error)lines.push('原图回存异常 '+p.spill_error);
      }
      for(const [key,name] of [['left','左目'],['right','右目']]){
        const c=cameras[key], l=r.links?.[key];
        lines.push(name+' '+(l?.ip||'')+' '+(l?.interface||'')+(c?
          '  完整 '+c.complete+' · 不完整 '+c.incomplete+' · 过期 '+c.stale+' · 超时 '+c.timeouts+
          ' · 末帧 '+c.block_id+' · 包 '+c.received_packets+'/'+c.expected_packets:'  无接收统计')+
          (Number.isFinite(r.udp?.[key]?.drops)?' · UDP 丢包 '+r.udp[key].drops:''));
      }
      if(r.epipolar)lines.push('极线估计 '+(r.epipolar.verified?'可信':'未核验')+' · '+r.epipolar.reason+
        (Number.isFinite(r.epipolar.raw_dy_px)?' · 实测 '+r.epipolar.raw_dy_px.toFixed(3)+' px':''));
      if(r.quality?.flags?.length) lines.push('需复核 · '+r.quality.flags.join(' / '));
      if(r.epipolar?.crosscheck) lines.push('独立抽帧复核 · '+
        (r.epipolar.crosscheck.verified?r.epipolar.crosscheck.raw_dy_px.toFixed(3)+' px':'低置信度')+
        (r.epipolar.reason==='inconsistent_subsets'?' · 未通过，保留初始补偿，禁止融合':''));
      if(r.recovery)lines.push('部分恢复 '+r.recovery.committed_frames+' 帧 · '+r.recovery.points+' 点');
      if(r.native_log_tail)lines.push(r.native_log_tail);
      el('diagText').textContent=lines.filter(Boolean).join('\n');
      el('diagBox').dataset.id=id; el('diagBox').hidden=false;
      el('diagExport').onclick=()=>{
        const a=document.createElement('a');
        a.href=URL.createObjectURL(new Blob([JSON.stringify(r,null,2)],{type:'application/json'}));
        a.download=id+'-diagnostics.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000);
      };
      message('收帧统计包含暗场。历史任务缺少的统计不会补填为零。');
    }catch(e){message(e.message,true);}finally{working=false;controls();}
  };
  el('diskLock').onclick=()=>update('lock');
  el('diskUnlock').onclick=()=>{if(confirm('解除所选任务的删除保护？'))update('unlock');};
  el('diskImages').onclick=()=>{
    const items=chosen();
    if(confirm('仅删除 '+items.length+' 条任务的左右原图与背景图，约 '+size(sum(items,'raw'))+
        '。点云、日志和参数保留。删除后不能再从这些原图重建，确认已备份？'))update('images');
  };
  el('diskPartial').onclick=()=>{
    if(confirm('永久删除 '+chosen().length+' 条中断任务的全部文件（含原图和诊断日志）？'))update('partial');
  };
  el('diskAuto').onchange=()=>{
    const enabled=el('diskAuto').checked;
    if(enabled&&!confirm('确定开启板端自动清理？可用空间低于 20% 时，新扫描成功后将自动删除旧科研任务的原图。保留最近 3 组原图和锁定任务。不会自动备份。')){
      el('diskAuto').checked=false;return;
    }
    update('auto',enabled);
  };
  el('diskDownload').onclick=()=>{
    const ids=chosen().map(r=>r.id);
    if(!ids.length||ids.length>100)return message('请选择 1 至 100 条任务。',true);
    const q=new URLSearchParams(ids.map(id=>['id',id]));
    const link=document.createElement('a');
    link.href=api+'/download?'+q;
    link.download='scans.zip';
    link.click();
    message('已请求下载。请检查浏览器下载状态并核对 ZIP 后再清理。');
  };
  window.v2Storage={refresh};
  document.querySelector('.sidebar').addEventListener('input',()=>{
    clearTimeout(timer); timer=setTimeout(refresh,240);
  });
  setInterval(()=>{if(!document.hidden)refresh();},15000);
  refresh();
})();
