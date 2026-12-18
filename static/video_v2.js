// H.264 fragmented MP4 over short HTTP reads. No long-lived Waitress worker.
(() => {
  const player = document.getElementById("scanPlayer");
  const panel = document.getElementById("scanLive");
  const label = document.getElementById("videoState");
  const mime = 'video/mp4; codecs="avc1.42C028"';
  let current = null;
  function close() {
    if (current) {
      current.abort.abort();
      clearTimeout(current.timer);
      player.pause();
      player.removeAttribute("src");
      player.load();
      if (current.url) URL.revokeObjectURL(current.url);
      current = null;
    }
    panel.hidden = true;
    document.getElementById("stillBox").style.display = "";
  }
  function open(sid) {
    const session = current = {sid, abort:new AbortController(), offset:0};
    panel.hidden = false;
    document.getElementById("stillBox").style.display = "none";
    label.textContent = "等待 H.264 首帧";
    if (!window.MediaSource || !MediaSource.isTypeSupported(mime)) {
      label.textContent = "此浏览器不支持 H.264 MSE，请使用 Chrome 或 Edge";
      return;
    }
    const media = new MediaSource();
    const opts = {signal:session.abort.signal};
    function fail() {
      if (session !== current) return;
      label.textContent = "预览中断，采集独立运行";
      session.abort.abort();
      clearTimeout(session.timer);
    }
    player.addEventListener("error", fail, opts);
    player.addEventListener("playing", () => label.textContent = "H.264 · 播放中", opts);
    media.addEventListener("sourceopen", () => {
      let buffer;
      try { buffer = media.addSourceBuffer(mime); }
      catch { fail(); return; }
      buffer.addEventListener("error", fail, opts);
      const later = ms => {session.timer = setTimeout(read, ms);};
      async function read() {
        if (opts.signal.aborted) return;
        if (buffer.updating) {later(20); return;}
        try {
          const res = await fetch("/api/v2/video/"+encodeURIComponent(sid)+"/preview?offset="+session.offset,
                                  {...opts, cache:"no-store"});
          if (!res.ok) throw Error("video");
          const body = await res.arrayBuffer();
          if (opts.signal.aborted) return;
          if (body.byteLength) {
            buffer.appendBuffer(body);
            session.offset += body.byteLength;
          }
          later(body.byteLength >= 524288 ? 5 : 90);
        } catch (e) {
          if (e.name === "InvalidStateError" || e.name === "QuotaExceededError") fail();
          else if (!opts.signal.aborted) later(300);
        }
      }
      buffer.addEventListener("updateend", () => {
        if (!buffer.buffered.length || opts.signal.aborted) return;
        const end = buffer.buffered.end(buffer.buffered.length-1);
        if (end-player.currentTime > .65) player.currentTime = Math.max(0,end-.22);
        if (player.paused) player.play().catch(() => {player.controls = true;});
        if (!buffer.updating && player.currentTime-buffer.buffered.start(0) > 10)
          buffer.remove(0, player.currentTime-5);
      }, opts);
      read();
    }, {...opts,once:true});
    session.url = URL.createObjectURL(media);
    player.src = session.url;
  }
  window.scanVideoStatus = s => {
    const sid = s.busy && ["preview","both"].includes(s.scan_video) &&
        ["scanning","reconstructing"].includes(s.phase) && s.active_scan_id;
    if (current && current.sid !== sid) close();
    if (sid && !current) open(sid);
  };
})();
