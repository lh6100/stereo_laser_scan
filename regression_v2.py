"""Full archive regression using the running, replay-only daemon. No hardware calls."""
import csv
import json
import time
import sys
from ipc_v2 import ARCHIVE, RUN, RESULTS, request

def replay(name,bg=False):
    start=time.monotonic()
    r=request("R",dict(scan_id=name,background=bg,zero_dy=bg))
    if not r["ok"]:raise RuntimeError(r)
    sid=r["active_scan_id"]
    while True:
        time.sleep(.18)
        s=request("STATUS")
        assert sid==s["active_scan_id"],"job changed"
        if not s["busy"]:break
        if time.monotonic()-start>240:
            request("STOP")
            raise TimeoutError(name)
    b=json.loads((ARCHIVE/name/"reconstruct_summary.json").read_text())
    result=dict(source=name,variant="median0" if bg else "recorded",result=sid,phase=s["phase"],
                frames=s["pairs_saved"],seconds=round(time.monotonic()-start,3),peak=s.get("queue_peak",0),
                reference=b.get("raw_points"),points=s.get("points"),same_frame_counts=None,flags=s["message"])
    if s["phase"]=="done":
        now=json.loads((RESULTS/sid/"reconstruct_summary.json").read_text())
        result["same_frame_counts"]=now["frame_point_counts"]==b.get("frame_point_counts")
        result["flags"]=" | ".join(now["quality"]["flags"])
    return result

if __name__=="__main__":
    assert not request("CAPS")["live"]
    source_ids=[p.name for p in sorted(ARCHIVE.glob("scan_*"),reverse=True) if
                (p/"manifest.json").exists() and (p/"reconstruct_summary.json").exists()]
    with (RUN/("regression-"+str(time.time_ns())+".csv")).open("x",newline="",encoding="utf-8-sig") as out:
        writer=None
        for name,bg in [(p,False) for p in source_ids]+[
            ("scan_20261211_"+s,True) for s in ["060324","060352","060452","060553","020246"]]:
            row=replay(name,bg)
            if writer is None:
                writer=csv.DictWriter(out,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            print(row,flush=True)
