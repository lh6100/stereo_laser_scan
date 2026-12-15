"""Run only against the local replay service. Creates two independent replay jobs."""
import json
from pathlib import Path
import time
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from ipc_v2 import RESULTS,request

def call(path,body=None,code=200):
    req=Request("http://127.0.0.1:8082/api/"+path,headers={"Content-Type":"application/json","X-Scanner":"v2"},
                data=None if body is None else json.dumps(body).encode())
    try:r=urlopen(req,timeout=10)
    except HTTPError as e:r=e
    with r:
        value=json.load(r)
        assert r.status==code,(r.status,code,value)
        return value

def wait(sid,live=False):
    t=time.monotonic()
    preview=0
    while time.monotonic()-t<100:
        s=call("status")
        assert s["active_scan_id"]==sid
        if not s["busy"]:
            if live:assert preview>0
            return s
        if live and not preview and s["pairs_saved"]>0:
            preview=call("scans/live?scan_id="+sid)["total_points"]
        time.sleep(.2)
    raise TimeoutError(sid)

if __name__=="__main__":
    assert request("CAPS")=={"ok":True,"live":False}
    assert not request("STATUS")["busy"]
    assert not request("L",{})["ok"]
    call("scan/start",{},403)
    call("v2/replay",dict(scan_id="../../foo"),409)
    src=dict(scan_id="scan_20261211_020246")
    sid=call("v2/replay",src)["scan_id"]
    call("v2/replay",src,409)
    call("motor/stop",{})
    assert wait(sid)["phase"]=="cancelled"
    assert not (RESULTS/sid).exists()
    print("PASS offline isolation, busy, cancellation")
    failed=call("v2/replay",dict(scan_id="scan_20261210_093535"))["scan_id"]
    state=wait(failed)
    assert state["phase"]=="error" and not (RESULTS/failed).exists()
    print("PASS rejected incomplete original",state["message"])
    sid=call("v2/replay",src)["scan_id"]
    r=wait(sid,True)
    assert r["points"]==234040 and r["quality"]["allow_fusion"]
    assert (RESULTS/sid/"measured.ply").read_bytes()==(RESULTS/sid/"pointcloud.ply").read_bytes()
    print("PASS incremental preview, complete replay",sid,r["points"])
    sid2=call("v2/replay",dict(scan_id="scan_20261211_060352"))["scan_id"]
    s=wait(sid2,True)
    assert not s["quality"]["allow_fusion"] and s["points"]==160138
    res=call("scans/fuse",dict(scan_ids=[sid,sid2]),400)
    assert "质量" in res["error"],res
    print("PASS fusion rejected",sid2,res["error"])
