(() => {
  const btn = document.getElementById('healthBtn'), panel = document.getElementById('healthPanel');
  const body = document.getElementById('healthBody');
  const reasons = {unknown:'首次记录', unclosed:'异常中断，原因未定', shutdown_requested:'已收到关机请求', watchdog_test:'受控看门狗测试'};
  const labels = {wdt:'硬件看门狗', online:'电源状态', web:'网页', engine:'引擎', gpio:'激光引脚',link:'网口链路',step:'电压突变',
    temperature:'温度', voltage:'输入电压', storage:'剩余空间', memory:'可用内存', ext4:'文件系统', rps:'相机网口配置'};
  const v = mv => (mv/1000).toFixed(2)+' V';
  let pending = false;
  async function refresh() {
    if (pending || (document.hidden && !panel.open)) return;
    pending=true;
    const ctrl = new AbortController(), timer = setTimeout(()=>ctrl.abort(),4000);
    try {
      const d = await (await fetch('/api/v2/health',{cache:'no-store',signal:ctrl.signal})).json();
      if (!d.ok) throw Error();
      const issues=d.issues.map(k=>labels[k]||k);
      const k=d.kernel, last=d.last;
      btn.textContent=issues.length?'系统告警 · '+issues.length:'系统健康 · '+d.temp.toFixed(0)+'°C';
      btn.style.color=issues.length?'#ffc478':'#78e6c2';
      body.textContent=[
        issues.length?'请检查 '+issues.join('、'):'当前指标正常',
        '硬件看门狗　'+(d.wdt?'运行中 '+(d.wdt_time||''):'未确认'),
        '输入电压　'+v(d.mv)+'　近 60 秒 '+v(d.min_mv)+' – '+v(d.max_mv),
        d.step?'最近电压突变　'+v(d.step.before)+' → '+v(d.step.after):'',
        '最高温度　'+d.temp+' °C　负载 '+d.load,
        '可用内存　'+d.ram_mb+' MiB　存储 '+(d.free_mb/1024).toFixed(1)+' GiB',
        '网口链路　'+d.links.map((s,i)=>['左','右','管理'][i]+(s==='1'?'在线':'未连接')).join(' / '),
        '引擎 '+(d.engine?(d.busy?'忙碌':'空闲'):'无响应')+'　网页 '+(d.web?'正常':'无响应'),
        '本次内核记录　软中断告警 '+(k.softirq||0)+'　GPU 超时 '+(k.gpu||0),
        '文件系统错误 '+d.fs_errors+'　近 15 分钟监测恢复请求 '+d.restarts_15m,
        '上次结束　'+reasons[d.previous],
        last.synced && last.utc ? '上次最后记录　'+new Date(last.utc).toLocaleString('zh-CN')+' '+(last.mv?v(last.mv):''):'',
        '已运行 '+Math.floor(d.up/3600)+' 小时 '+Math.floor(d.up/60%60)+' 分钟　采样于 '+d.age+' 秒前'
      ].filter(Boolean).join('\n');
    } catch {
      btn.textContent='系统健康 · 离线';btn.style.color='#ffc478';
      body.textContent='未取得有效监测数据，请检查网络和监测服务。';
    } finally { clearTimeout(timer);pending=false; }
  }
  btn.onclick=()=>{panel.showModal();refresh();};
  refresh();setInterval(refresh,5000);
})();
