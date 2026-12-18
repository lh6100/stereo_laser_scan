"""Sequential V2 stress harness. Default uses synthetic GPIO, CAN, stereo and files."""
import argparse
import json
import os
from pathlib import Path
import signal
import tempfile
import time
import urllib.request
from ipc_v2 import BASE,RESULTS,request as rpc
import storage_v2 as storage

PERIOD=(.0175,.0225,.04125,.044)
HOST="http://127.0.0.1:8080"
PARAMS=dict(camera_mode="bin2_full",exposure_us=9000,gain_db=5.,speed_rad_s=.038,
    center_mode="limits",trigger_mode="time",dark_reference=True,one_way=True,
    min_intensity=18,min_contrast=12,z_min_m=1.2,z_max_m=8.,save_mode="research",
    control_mode="MIT_RT",motor_hz=1000)


def guard(ok,reason):
    if not ok:
        raise RuntimeError(reason)


def status():
    return json.load(urllib.request.urlopen(HOST+"/api/status",timeout=5))


def simulated(i):
    from tests.test_v2 import TestV2
    case=TestV2()
    period=PERIOD[(i-1)%len(PERIOD)]
    try:
        case.test_control_to_camera_to_storage("MIT_RT",timed=period,hz=1000)
        return dict(period_ms=period*1000,**case.sim_result)
    finally:
        case.doCleanups()


def live(i,row,expected,prev):
    s=status()
    guard(not s["busy"] and not s["calib_active"] and s["calib_ready"] and s["live_enabled"],"设备不可用")
    guard(s["laser"]["ok"] and not s["laser"]["on"],"无法确认关光")
    if prev:
        guard(prev==s.get("active_scan_id") and s["phase"]=="done","设备状态已变化")
    limits=s["limits"]
    guard(limits["ready"] and (limits["left_rad"],limits["right_rad"])==expected,"限位不匹配")
    disk=storage.capacity(RESULTS)
    est=storage.estimate(PARAMS,limits,disk["free"])
    guard(not disk["low"] and disk["free"]>est["required"],"空间不足或触发预警")
    guard(not storage.auto_enabled(RESULTS),"压力测试前请关闭历史清理")
    def motor():
        m=rpc("H",{"cmd":"motor_status"},timeout=6.)
        guard(m["ok"] and m["connected"] and m["status_code"]==0 and abs(m["vel_rad_s"])<.25,
              "电机未失能或状态异常")
        guard(15<=m["voltage_v"]<=30 and max(m["temp_mos"],m["temp_rotor"]) < 60 and
              expected[0]-.005<=m["pos_rad"]<=expected[1]+.005,"温度、电压或位置超限")
        return m
    row["before"]=motor()
    req=urllib.request.Request(HOST+"/api/scan/start",data=json.dumps(PARAMS).encode(),
          headers={"Content-Type":"application/json","X-Scanner":"v2"})
    r=json.load(urllib.request.urlopen(req,timeout=6))
    guard(r["ok"],"启动被拒绝")
    sid=row["sid"]=r["scan_id"]
    print("started",i,sid,flush=True)
    deadline=time.monotonic()+120
    try:
        while True:
            st=rpc("STATUS",timeout=3)
            guard(st.get("active_scan_id")==sid,"任务编号变化")
            if not st["busy"]:
                break
            guard(time.monotonic()<deadline,"任务超时")
            time.sleep(.4)
    except BaseException:
        st=rpc("STATUS",timeout=3)
        if st.get("active_scan_id")==sid and st["busy"]:
            rpc("STOP",timeout=6)
        raise
    s=status()
    guard(not s["busy"] and s["laser"]["ok"] and not s["laser"]["on"],"结束时未确认关光")
    row["after"]=motor()
    guard(st["phase"]=="done",st.get("message","中断"))
    folder=storage.folder(RESULTS,sid)
    d=storage.read_json(folder/"manifest.json")
    a=d["motor_native_timing"]
    t=d["trigger_stats"]
    cams=d["camera_diagnostics"]
    guard(d["integrity"]["ok"] and d["pairs_saved"]==d["triggers_fired"]==est["count"]
          and storage.has_cloud(folder),"触发、双目配对或点云异常")
    guard(all(cams[k]["complete"]==est["count"]+3 and not any(cams[k][key] for key in
          ("incomplete","stale","timeouts","invalid")) for k in ("left","right")),"收帧异常")
    guard(a["target_hz"]==1000 and a["cpu"]==7 and a["fifo"]==40 and t["cpu"]==6 and t["fifo"]==30,
          "调度与预期不符")
    return dict(pairs=d["pairs_saved"],missed=a["missed"],max_interval_ms=a["max_interval_ms"],
                sd_us=t["interval_sd_us"],max_error_us=t["max_error_us"],period_ms=t["period_s"]*1000,
                cameras=cams,epipolar=d["reconstruction"]["epipolar_diagnostics"],
                flags=d["reconstruction"]["quality"]["flags"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count",type=int,default=12)
    p.add_argument("--output",type=Path,required=True,help="new JSONL file")
    p.add_argument("--live",action="store_true",help="real motion and laser emission")
    p.add_argument("--limits-rad",nargs=2,type=float)
    p.add_argument("--attended",action="store_true",help="confirm operator, optical protection and E-stop")
    args=p.parse_args()
    if not 1<=args.count<=1000:p.error("count 1..1000")
    if args.live and not (args.attended and args.limits_rad):
        p.error("live operation requires --attended and --limits-rad")
    if not args.live:
        if tuple(os.getenv(k) for k in ("STEREO_TRIGGER_CPU","STEREO_TRIGGER_FIFO","STEREO_MOTOR_CPU","STEREO_MOTOR_FIFO"))!=("6","30","7","40"):
            p.error("set the verified real-time test environment first")
        if Path("/dev/shm").is_dir():tempfile.tempdir="/dev/shm"
    def stop(*_):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,stop)
    success=0
    previous=None
    with args.output.open("x",encoding="utf8") as log:
        for i in range(1,args.count+1):
            start=time.monotonic()
            row=dict(index=i,live=args.live,utc=time.strftime("%FT%TZ",time.gmtime()))
            try:
                result=live(i,row,tuple(args.limits_rad),previous) if args.live else simulated(i)
                row.update(result,ok=True)
                previous=row.get("sid")
                success+=1
            except (Exception,KeyboardInterrupt) as e:
                row.update(ok=False,error=type(e).__name__+": "+str(e))
            row.update(elapsed_s=round(time.monotonic()-start,3))
            text=json.dumps(row,ensure_ascii=False,allow_nan=False)
            log.write(text+"\n")
            log.flush()
            os.fsync(log.fileno())
            print(text,flush=True)
            if not row["ok"]:break
            if args.live and i<args.count:time.sleep(2)
    print(f"{success}/{args.count} completed")
    return int(success!=args.count)


if __name__=="__main__":
    raise SystemExit(main())

