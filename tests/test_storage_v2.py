"""Temporary sessions, fake frame stream and mocked RPC only."""
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import storage_v2 as store
import web_v2
import worker_v2 as worker

HEADERS = {"X-Scanner": "v2"}
API = "/api/v2/storage"
SID = "scan_20261216_112233_123456789"


class StorageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calib = self.root / "test.npz"
        self.calib.write_bytes(b"snapshot")
        self.busy = False
        for cm in [patch.object(web_v2, "RESULTS", self.root), patch.object(worker, "RESULTS", self.root),
                   patch.object(worker, "CALIB", self.calib), patch.dict(os.environ, {"STEREO_OPEN_WEB": "1"}),
                   patch.object(web_v2, "rpc", lambda *a, **kw: {"busy": self.busy})]:
            cm.start()
            self.addCleanup(cm.stop)
        self.client = web_v2.application().test_client()

    def commit(self, mode, key=SID, count=2, ram=False):
        task = worker.Task(None, key)
        task.path.mkdir()
        task.send = lambda *a, **kw: None
        task.live = True
        task.save_mode = mode
        task.job = worker.Job(exposure=.009)
        task.cfg = worker.LaserExtractConfig()
        task.lib_hash = {}
        task.calib_hash = worker.sha(self.calib)
        task.extra["center_rad"] = 0
        task.stats[:] = [1, 1, 1]
        if ram:
            task.job.bank_frames=1
            task.bank_valid=1
            task.bank=np.full((2,2,20,30),19,np.uint8)
            task.has_dark=True
            task.diag={"id":key}
        for side in ("left", "right"):
            (task.path / side).mkdir()
            if ram:continue
            (task.path / side / "0001.png").write_bytes(b"image")
            (task.path / ("background_" + side + ".png")).write_bytes(b"background")
        (task.path / "frames.csv").write_text("trigger_index,points,motor_pos_rad,t_trigger_mono\n1,%d,0,2\n" % count)
        (task.path / "motor_cycles.csv").write_text("test")
        np.ones((count, 4), dtype="<f4").tofile(task.path / "stream.bin")
        task.commit()
        return task.final

    def action(self, act, ids=None, **kw):
        return self.client.post(API + "/tasks", json=dict(action=act, ids=ids or [SID], **kw), headers=HEADERS)

    def test_ram_commit_and_spill(self):
        for idx,mode in enumerate(("standard","compact")):
            p=self.commit(mode,SID+str(idx),ram=True)
            self.assertFalse(list(p.rglob("*.png")))
            diag=worker.read(p/"diagnostics.json")
            self.assertGreater(diag["performance"]["total_s"],0)
            self.assertTrue(store.has_cloud(p))
        p=self.commit("compact",count=0,ram=True)
        self.assertEqual(len(list(p.rglob("*.png"))),4)
        self.assertEqual(worker.read(p/"manifest.json")["save_mode"],"research")

    def test_budget(self):
        for mode,budget,route in [("research",64,"png"),("compact",64,"ram"),("standard",4,"png_fallback")]:
            t=worker.Task(None,SID)
            t.job=worker.Job(w=200,h=150,rh=200,workers=6)
            t.n=100
            t.cfg=worker.LaserExtractConfig()
            t.save_mode=mode
            with patch.object(worker,"buffer_budget",return_value=budget<<20):
                t.prepare_buffers()
            self.assertEqual(t.perf["raw_path"],route)
            self.assertEqual(t.job.encoders,0 if route=="ram" else 4)
            self.assertLessEqual(t.perf["raw_mib"],budget)
            self.assertEqual(t.job.cache_mode,int(budget>4))
        self.assertGreaterEqual(worker.buffer_budget(),0)

    def test_crosscheck_before_realign(self):
        for a,b,expected in [(14.25,3.,None),(3.,None,None),(3.,3.2,3.),(2.95,12.,2.95)]:
            t=worker.Task(None,SID)
            t.live=True
            t.dy=2.92 if a!=3. else 0.
            with patch.object(t,"_estimate_subset",side_effect=[a,b]) as estimate:
                self.assertEqual(t._estimate_scan_dy(self.root,306),expected)
                self.assertEqual(estimate.call_count,1 if a==2.95 else 2)
                if estimate.call_count==2:
                    first,second=[set(c.args[1]) for c in estimate.call_args_list]
                    self.assertFalse(first & second)
                    self.assertEqual(len(first|second),24)
                if expected is None:self.assertEqual(t.dy_info["reason"],"inconsistent_subsets")

    def test_mode_forwarding(self):
        calls = []
        def fake(cmd, params=None, **kw):
            if cmd == "STATUS":
                return {"busy":False}
            calls.append((cmd, params["save_mode"]))
            return {"ok":True, "active_scan_id":SID}
        with patch.object(web_v2, "rpc", fake):
            for mode in store.MODES:
                response = self.client.post("/api/scan/start", json={"save_mode":mode}, headers=HEADERS)
                self.assertEqual(response.status_code, 200)
            bad = self.client.post("/api/scan/start", json={"save_mode":"other"}, headers=HEADERS)
            self.assertFalse(bad.json["ok"])
            self.assertEqual(calls, [("L", m) for m in store.MODES])

    def test_commit(self):
        self.assertEqual(store.mode_of({}), "research")
        with self.assertRaises(ValueError):
            store.mode_of({"save_mode": "bad"})
        for i, mode in enumerate(store.MODES):
            path = self.commit(mode, SID + str(i))
            meta = store.read_json(path/"manifest.json")
            self.assertEqual(meta["save_mode"], mode)
            self.assertTrue(store.has_cloud(path))
            for key in ("left", "right", "background_left.png", "background_right.png"):
                self.assertEqual((path / key).exists(), mode == "research")
            for key in ("motor_cycles.csv", "frames.csv", "measured.ply"):
                self.assertEqual((path / key).exists(), mode != "compact")
            self.assertEqual("records" in meta, mode != "compact")
            self.assertFalse((path/"stream.bin").exists())
        self.assertEqual(len(store.inventory(self.root)), 3)

    def test_empty_and_partial(self):
        p = self.commit("compact", count=0)
        self.assertTrue((p / "left" / "0001.png").is_file())
        self.assertEqual(self.action("images").status_code, 400)
        part = self.root / (".partial_" + SID)
        part.mkdir()
        self.assertEqual(self.action("partial").status_code, 400)
        self.assertTrue(p.is_dir())
        self.assertEqual(self.action("partial", [part.name]).status_code, 200)
        self.assertFalse(part.exists())

    def test_incomplete_ply_preserves_entire_selection(self):
        p = self.commit("research")
        q = self.commit("research", SID + "2")
        cloud = q / "pointcloud.ply"
        cloud.write_bytes(cloud.read_bytes()[:-1])
        self.assertFalse(store.has_cloud(q))
        self.assertEqual(self.action("images", [p.name, q.name]).status_code, 400)
        for path in (p, q):
            self.assertTrue((path / "left" / "0001.png").exists())

    def test_lock_existing_delete_and_prune(self):
        p = self.commit("research")
        q = self.commit("research", SID + "2")
        self.assertEqual(self.action("lock").status_code, 200)
        self.assertEqual(self.client.delete("/api/scans/" + SID, headers=HEADERS).status_code, 400)
        self.assertEqual(self.client.post("/api/scans/batch_delete", json={"scan_ids":[q.name, SID]},
                                          headers=HEADERS).status_code, 400)
        self.assertTrue(q.is_dir())
        self.assertEqual(self.action("images").status_code, 400)
        self.assertEqual(self.action("unlock").status_code, 200)
        self.assertEqual(self.action("images").status_code, 200)
        self.assertFalse((p/"right").exists())
        self.assertTrue((p/"frames.csv").exists() and store.has_cloud(p))
        self.assertTrue((q/"left").exists())
        self.assertEqual(self.client.delete("/api/scans/" + SID, headers=HEADERS).status_code, 200)

    def test_protection_and_limits(self):
        self.assertFalse(store.auto_enabled(self.root))
        self.busy = True
        self.assertEqual(self.action("partial").status_code, 409)
        self.busy = False
        self.assertEqual(self.action("partial", ["../scans"]).status_code, 400)
        self.assertEqual(self.action("lock", [".calibration"]).status_code, 400)
        self.assertEqual(self.client.post(API+"/tasks", json={"action":"auto","enabled":True}).status_code, 403)
        p = self.commit("research")
        (p/"trick").symlink_to(self.calib)
        self.assertEqual(self.client.get(API+"/download?id="+SID).status_code, 400)
        self.assertEqual(self.action("images").status_code, 400)
        self.assertTrue(self.calib.exists())

    def test_stream(self):
        p = self.commit("research")
        q = self.commit("standard", SID+"2")
        with self.client.get(API+"/download?id="+p.name+"&id="+q.name) as r:
            self.assertEqual(r.status_code, 200)
            with zipfile.ZipFile(io.BytesIO(r.data)) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(z.read(SID+"/left/0001.png"), b"image")
                self.assertEqual(z.read(q.name+"/pointcloud.ply"), (q/"pointcloud.ply").read_bytes())
                self.assertEqual(len([k for k in z.namelist() if k.endswith(".npz")]), 1)
        self.assertEqual(self.client.get(API+"/tasks").status_code, 200)

    def test_aborted_download_unlocks_and_preserves_result(self):
        p = self.commit("research")
        download = self.client.get(API+"/download?id="+SID, buffered=False)
        self.assertEqual(self.action("images").status_code, 409)
        download.close()
        self.assertTrue((p/"left").exists())
        self.assertEqual(self.client.get(API+"/tasks").status_code, 200)

    def test_capacity_and_opt_in(self):
        r = self.client.get(API+"?camera_mode=bin2_full&trigger_mode=time&speed_rad_s=0.038&left_deg=-15&right_deg=15&exposure_us=9000")
        self.assertEqual(r.status_code, 200)
        self.assertGreater(r.json["estimate"]["required"], 1024**3)
        self.assertFalse(r.json["auto"])
        jobs = [self.commit("research", SID+str(i)) for i in range(5)]
        store.manage(self.root, {"action":"lock","ids":[jobs[0].name]})
        with patch.object(store, "capacity", lambda root: {"low":True}):
            self.assertEqual(store.auto_prune(self.root, jobs[-1]), 0)
            self.assertEqual(self.action("auto", enabled=True).status_code, 200)
            self.assertEqual(store.auto_prune(self.root, jobs[-1]), 1)
        self.assertEqual([(p/"left").exists() for p in jobs], [True,False,True,True,True])

