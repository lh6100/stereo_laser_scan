"""Regression checks, no hardware, no production data."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import stability_v2 as st
import storage_v2 as storage
import web_v2
import worker_v2
from reconstruct import StereoReconstructor
from tests.test_v2 import TestV2 as _Parent
import ctypes as ct
import socket
from tests.test_gige_protocol import _send_gvsp_frame


class Stability(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.src=self.root/".partial_scan_20261216_072406_235449100"
        self.src.mkdir()
        self.csv=self.src/"frames.csv"
        self.csv.write_text("trigger_index,points\n1,2\n2,1\n")
        np.ones((3,4),dtype="<f4").tofile(self.src/"stream.bin")

    def test_dy_confidence(self):
        def score(a,n=6):
            d={}
            value=StereoReconstructor._finalize_dy_scores(np.array(a,dtype=float),list(range(-4,5)),n,1,d)
            return value,d["verified"]
        good=[0,1,3,5,110,5,3,1,0]
        self.assertEqual(score(good),(0.,True))
        for a in [[1]*9, [120]*9, [0,120,1,1,1,2,120,1,0], [120]+[0]*8, [0]*9]:
            self.assertEqual(score(a),(0.,False))
        self.assertEqual(score(good,3),(0.,False))
        self.assertEqual(score(good,0),(0.,False))
        self.assertEqual(score([0,1,0,1,2,4,120,4,1]),(2.,True))

    def test_measured_offset_gate(self):
        a=dict(epipolar_dy_full_px=3.5626,measured_epipolar_dy_px=4.0296,
               epipolar_dy_verified=True,quality=dict(allow_fusion=True,flags=[]))
        self.assertFalse(st.quality_gate(a)["allow_fusion"])
        self.assertEqual(st.quality_gate(a)["flags"],["极线偏移告警"])
        a["measured_epipolar_dy_px"]=3.99
        self.assertTrue(st.quality_gate(a)["allow_fusion"])
        with patch.object(worker_v2,"RESULTS",self.root):
            worker_v2.write_dy_cache("test",3.56)
            worker_v2.write_dy_cache("test",4.0296)
            self.assertEqual(worker_v2.read_dy_cache("test"),3.56)

    def test_worker_does_not_verify_weak_result(self):
        task=worker_v2.Task(None,"scan_20261216_123456")
        task.cfg=worker_v2.LaserExtractConfig()
        task.roi={}
        with patch.object(worker_v2.cv2,"imread",return_value=np.zeros((5,5),np.uint8)), \
            patch.object(worker_v2,"StereoReconstructor") as cls:
            cls.return_value.estimate_epipolar_dy.return_value=0.
            self.assertIsNone(task._estimate_scan_dy(self.src,6))
        self.assertFalse(task.dy_verified)

    def test_recovery_preserves_source_and_blocks_duplicate(self):
        before={p.name:p.read_bytes() for p in self.src.iterdir()}
        r=st.recover(self.root,self.src.name)
        self.assertEqual((r["frames"],r["points"]),(2,3))
        p=self.root/r["scan_id"]
        self.assertTrue(storage.has_cloud(p))
        self.assertFalse(storage.read_json(p/"reconstruct_summary.json")["quality"]["allow_fusion"])
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.src.iterdir()})
        with self.assertRaises(ValueError):st.recover(self.root,self.src.name)

    def test_recover_prefix_only(self):
        self.csv.write_text("trigger_index,points\n1,2\n2,15\n3,1\n")
        r=st.recover(self.root,self.src.name)
        self.assertEqual((r["frames"],r["points"]),(1,2))
        self.assertIsNotNone(r["issue"])

    def test_corrupt(self):
        np.full((3,4),np.nan,dtype="<f4").tofile(self.src/"stream.bin")
        with self.assertRaises(ValueError):st.recover(self.root,self.src.name)
        (self.src/"trick").symlink_to(self.csv)
        with self.assertRaises(ValueError):st.recover(self.root,self.src.name)

    def test_busy_and_api(self):
        with patch.object(web_v2,"RESULTS",self.root),patch.dict(os.environ,{"STEREO_OPEN_WEB":"1"}),patch.object(web_v2,"rpc") as rpc:
            rpc.return_value={"busy":True}
            client=web_v2.application().test_client()
            kw=dict(headers={"X-Scanner":"v2"},json=dict(action="recover",ids=[self.src.name]))
            api="/api/v2/storage/"
            self.assertEqual(client.post(api+"tasks",**kw).status_code,409)
            rpc.return_value={"busy":False}
            self.assertEqual(client.get(api+"diagnostics?id=../x").status_code,400)
            self.assertTrue(client.get(api+"tasks").json["rows"][0]["recoverable"])
            r=client.post(api+"tasks",**kw)
            self.assertEqual(r.json["recovered"]["points"],3)
            self.assertFalse(any(x["recoverable"] for x in r.json["rows"]))
            self.assertEqual(client.get(api+"diagnostics?id="+r.json["recovered"]["scan_id"]).json["report"]["state"],"recovered")

    def test_failed_task_report(self):
        with patch.object(worker_v2,"RESULTS",self.root):
            task=worker_v2.Task(None,self.src.name[9:])
            task.diag={"state":"running","id":task.sid}
            task.checkpoint("capture")
            self.assertEqual(st.read_report(self.src)["state"],"interrupted")
            try:raise RuntimeError("right timeout")
            except RuntimeError as exc:task.checkpoint("error",exc)
            report=st.read_report(self.src)
            self.assertIn("right timeout",report["traceback"])
            self.assertEqual(report["files"]["stream.bin"]["bytes"],48)

    def test_camera_side_timeout(self):
        lib=worker_v2.library()
        for failed,label in enumerate(["左目","右目"]):
            case=_Parent()
            self.addCleanup(case.doCleanups)
            cams=[case.fake_cam(),case.fake_cam()]
            for c in cams:
                c.engine_consumer=True
                c.start_acquisition()
            j=worker_v2.Job(w=40,h=30,rw=30,rh=40,slots=4,workers=1,out=os.fsencode(self.root),
                    source=b"",step=.0015,min_dt=.02,first=-.01,last=.020,speed=.025,exposure=.001,dark_reference=1)
            j.left,j.right=[c._native_rx_handle for c in cams]
            with open(self.root/"pulse","w+b") as pulse,open(self.root/"laser","w+b") as laser:
                j.pulse,j.laser=pulse.fileno(),laser.fileno()
                with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
                    _send_gvsp_frame(sock,cams[1-failed]._rx_sock.getsockname()[1],40,30,464,
                                     np.zeros((30,40),np.uint8),1,100000)
                self.assertFalse(lib.engine_start(ct.byref(j)))
                self.assertIn(label,lib.engine_init_error().decode())
                stats=st.cameras(self.root)
                self.assertEqual(stats[("left","right")[failed]]["timeouts"],1)
                self.assertEqual(stats[("right","left")[failed]]["complete"],1)
                self.assertEqual(os.pread(laser.fileno(),1,0),b"0")


def load_tests(loader,tests,pattern):
    return loader.loadTestsFromTestCase(Stability)

