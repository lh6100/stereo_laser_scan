"""No physical outputs. CAN uses socketpair, GPIO regular files, GVSP localhost."""
import ctypes as ct
import os
from pathlib import Path
from types import SimpleNamespace
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from config import CameraConfig
from gige_camera import GigECamera
from motor_native import Config, _load_library, _run_thread
from reconstruct import _ReconConfigC
from tests.test_motor_native import MotorSimulator,DISABLED
from tests.test_gige_protocol import _send_gvsp_frame
from worker_v2 import Job,library,review
import web_v2

class TestV2(unittest.TestCase):
    def test_web_does_not_own_hardware(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(web_v2,"RESULTS",Path(temp)),patch.dict(os.environ,{"STEREO_WEB_KEY":"","STEREO_OPEN_WEB":"0"}):
            c=web_v2.application().test_client()
            with c.get("/") as response:
                self.assertIn(b"sourceV2",response.data)
            self.assertEqual(c.post("/api/scan/start",json={},headers={"X-Scanner":"v2"}).status_code,403)
            self.assertEqual(c.post("/api/v2/replay",json={}).status_code,403)
            self.assertEqual(c.get("/",base_url="http://external.example").status_code,403)
            self.assertEqual(c.get("/api/v2/sources").status_code,200)
        with tempfile.TemporaryDirectory() as temp,patch.object(web_v2,"RESULTS",Path(temp)),patch.dict(os.environ,{"STEREO_WEB_KEY":"","STEREO_OPEN_WEB":"1"}):
            c=web_v2.application().test_client()
            self.assertEqual(c.get("/",base_url="http://external.example").status_code,200)
            self.assertEqual(c.post("/api/v2/replay",json={}).status_code,403)
            self.assertEqual(c.post("/api/scans/scan_1/reconstruct",json={},headers={"X-Scanner":"v2"}).status_code,403)
            self.assertEqual(c.get("/api/v2/sources").status_code,200)

    def test_quality(self):
        a=np.array([[1.,2.,4.]])
        self.assertTrue(review(a,[1],0,0,0)["allow_fusion"])
        for data in [(a,[1],0,13,0),(a,[0,0,1],0,0,0),(a,[1],0,0,1),(a*2,[1],0,0,0)]:
            self.assertFalse(review(*data)["allow_fusion"])

    def fake_cam(self):
        cam=GigECamera("left","127.0.0.1",CameraConfig(left_host_ip="127.0.0.1"),packet_size=500)
        cam.width,cam.height=40,30
        cam._tick_freq=100_000_000
        cam._rx_sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        cam._rx_sock.bind(("127.0.0.1",0))
        cam.write_reg=lambda *_:None
        self.addCleanup(cam._rx_sock.close)
        self.addCleanup(cam.stop_acquisition)
        return cam

    def test_duplicate_does_not_hide_missing_packet(self):
        cam=self.fake_cam()
        cam.start_acquisition()
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
            class Replace:
                def sendto(self,pkt,addr):
                    if pkt[4]==3 and pkt[7]==2:pkt=pkt[:7]+b'\x01'+pkt[8:]
                    s.sendto(pkt,addr)
            _send_gvsp_frame(Replace(),cam._rx_sock.getsockname()[1],40,30,464,np.zeros((30,40),np.uint8),1,1000)
            f=cam.frames.get(timeout=1.0)
            self.assertFalse(f.complete)
            self.assertEqual(f.received_packets,2)

    def test_dark_bank(self):
        self.test_dark_reference(True)

    def test_dark_reference(self,bank=False):
        # Trigger the three reference pairs through the same receiver paths using loopback peers.
        lib=library()
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            cams=[self.fake_cam(),self.fake_cam()]
            for cam in cams:
                cam.engine_consumer=True
                cam.start_acquisition()
            j=Job(w=40,h=30,rw=30,rh=40,slots=4,workers=1,out=os.fsencode(root),source=b"",
                  step=.0015,min_dt=.02,first=-.01,last=.020,speed=.025,exposure=.001,dark_reference=1)
            j.left,j.right=[c._native_rx_handle for c in cams]
            if bank:
                raw=np.zeros((5,2,30,40),np.uint8)
                j.bank=raw.ctypes.data
                j.bank_frames=4
            def emit():
                with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
                    for i in [1,2,3]:
                        time.sleep(.05)
                        for cam in cams:
                            _send_gvsp_frame(sock,cam._rx_sock.getsockname()[1],40,30,464,np.full((30,40),i*10,np.uint8),i,i*100000)
            with open(root/"pulse","w+b") as pulse,open(root/"laser","w+b") as laser:
                j.pulse,j.laser=pulse.fileno(),laser.fileno()
                t=threading.Thread(target=emit)
                t.start()
                ptr=lib.engine_start(ct.byref(j))
                t.join()
                self.assertTrue(ptr)
                lib.engine_cancel(ptr)
                miss=ct.c_int()
                self.assertIsNotNone(lib.engine_finish(ptr,ct.byref(miss)))
                lib.engine_free(ptr)
                import cv2
                self.assertEqual(os.pread(j.laser,1,0),b'0')
                if bank:
                    self.assertTrue((raw[-1]==20).all())
                    self.assertFalse(list(root.glob("*.png")))
                    return
                for side in ("left","right"):
                    a=cv2.imread(str(root/("background_"+side+".png")),0)
                    self.assertTrue((a==20).all())
                self.assertEqual(os.pread(j.laser,1,0),b'0')

    def test_pos_vel_to_camera_to_storage(self):
        self.test_control_to_camera_to_storage(True)

    def test_mit_rt_to_camera_to_storage(self):
        self.test_control_to_camera_to_storage("MIT_RT")

    def test_mit_count_to_camera_to_storage(self):
        self.test_control_to_camera_to_storage("MIT_RT_COUNT")

    @unittest.skipUnless(os.getenv("STEREO_TEST_TIME_RT")=="1", "requires CPU 6 and FIFO 30")
    def test_timed_trigger(self):
        for period in (.0175,.0225,.04125,.044):
            for reverse in (False, True):
                with self.subTest(period=period,reverse=reverse):
                    self.test_control_to_camera_to_storage("MIT_RT",timed=period,reverse=reverse)

    def test_frequency_selection(self):
        from pos_vel import motor_period
        for mode,hz in [("MIT_RT",300), ("MIT_RT", "500"), ("MIT_RT_COUNT",250), ("POS_VEL",200)]:
            with self.assertRaises(ValueError):
                motor_period(mode,hz)

    @unittest.skipUnless(os.getenv("STEREO_TEST_TIME_RT")=="1", "requires CPU 6 and FIFO 30")
    def test_mit_frequency_sweep(self):
        for hz in (1000,500,250,200):
            with self.subTest(hz=hz):
                self.test_control_to_camera_to_storage("MIT_RT",timed=.04125,hz=hz)

    def test_memory_ring(self):
        self.test_control_to_camera_to_storage("MIT_RT",bank=True)

    def test_memory_and_async_png(self):
        self.test_control_to_camera_to_storage("MIT_RT",bank="png")

    def test_reverse_capture(self):
        for mode in ("MIT_RT","MIT_RT_COUNT",True):
            with self.subTest(mode=mode):
                self.test_control_to_camera_to_storage(mode,bank=True,reverse=True)

    def test_control_to_camera_to_storage(self,position=False,timed=False,hz=1000,bank=False,reverse=False):
        from pos_vel import motor_period
        from motor_driver import Telemetry
        lib=library()
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        for side in ["left","right"]:(root/side).mkdir()
        cams=[self.fake_cam(),self.fake_cam()]
        for cam in cams:
            cam.engine_consumer=True
            cam.start_acquisition()
        j=Job(w=40,h=30,rw=30,rh=40,slots=6,workers=2,out=os.fsencode(root),source=b"",
              step=.0015,min_dt=.02,first=-.01,last=.020,speed=.025,exposure=.001)
        if reverse:j.last=-.04
        raw=np.zeros((129,2,30,40),np.uint8)
        black=np.full((30,40),8,np.uint8)
        j.bg_l=j.bg_r=black.ctypes.data
        if bank:
            j.bank=raw.ctypes.data
            j.bank_frames=128
            if bank=="png":j.encoders=4
        else:j.encoders=2
        if timed:
            j.clocked=1
            j.min_dt=timed
            j.step=j.min_dt*j.speed
        j.left,j.right=[c._native_rx_handle for c in cams]
        maps=np.zeros((40,30,2),np.int16)
        flags=np.ones((40,30),np.uint8)
        q=np.eye(4)
        cfg=_ReconConfigC(20,12,6,3,.35,1,20,8,5,4,.5,8,(ct.c_float*5)(0,0,1,0,0))
        j.l1=j.r1=j.l2=j.r2=maps.ctypes.data
        j.vl=j.vr=flags.ctypes.data
        j.cfg=ct.addressof(cfg)
        j.q=q.ctypes.data
        client,peer=socket.socketpair(type=socket.SOCK_DGRAM)
        self.addCleanup(client.close)
        self.addCleanup(peer.close)
        sim=MotorSimulator(peer)
        end=threading.Event()
        with open(root/"pulse","w+b") as pulse,open(root/"laser","w+b") as laser:
            # Mirror GPIO initialization and allocate the fake output before timing edges.
            pulse.write(b"0")
            pulse.flush()
            j.pulse=pulse.fileno()
            j.laser=laser.fileno()
            ptr=lib.engine_start(ct.byref(j))
            self.assertTrue(ptr)
            path=SimpleNamespace(engine_hooks=lib.engine_hooks(ptr))
            stats=(ct.c_int*3)()
            def emit():
                idx=0
                t=time.monotonic()
                with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
                    while not end.wait(.0005):
                        lib.engine_progress(ptr,stats)
                        if idx>=stats[0]:continue
                        idx+=1
                        tick=int((time.monotonic()-t)*1e8)
                        for cam in cams:
                            _send_gvsp_frame(sock,cam._rx_sock.getsockname()[1],40,30,464,np.full((30,40),idx,np.uint8),idx,tick)
            ts=[threading.Thread(target=f) for f in (emit,sim.emulate)]
            for t in ts:t.start()
            try:
                conf=Config(j.first,j.last,j.speed,.3,.05,4,motor_period(position,hz),240,4.2,12.5,50,10,1,-.1,.1,1,True)
                initial=Telemetry(1,0,1,"enabled",-.01,-.01,0,0,30,30,time.monotonic(),1)
                if position:
                    from motor_native import Trace,Cycle
                    path.pos_vel=position is True
                    path.mit_rt=not path.pos_vel
                    path.fixed_count=position=="MIT_RT_COUNT"
                    path.trace=Trace((Cycle*4100)(),4100,0)
                try:
                    _run_thread(_load_library(),client,conf,initial,path,lambda:False,None,0)
                except RuntimeError as exc:
                    if lib.engine_progress(ptr,stats):
                        detail = lib.engine_finish(ptr,ct.byref(ct.c_int()))
                        raise RuntimeError(f"{exc} / {detail!r}") from exc
                    raise
                if position:
                    from pos_vel import dump_cycles
                    dump_cycles(root/"cycles.csv",path.trace)
                    self.assertEqual(path.trace.count,path.native_timing["ticks"])
                    self.assertEqual(set(sim.ids),{0x101 if path.pos_vel else 1})
                    self.assertEqual(path.trace.count+1,len((root/"cycles.csv").read_text().splitlines()))
                    rows=path.trace.rows[:path.trace.count]
                    if path.mit_rt:
                        wire=[int.from_bytes(data[:2],"big") for _, data in sim.commands if data!=DISABLED]
                        self.assertEqual(wire,[round((r.target_rad+12.5)*65535/25) for r in rows])
                        if path.fixed_count:
                            codes=[p for p,r in zip(wire,rows) if r.cruise]
                            self.assertEqual(set(b-a for a,b in zip(codes,codes[1:])),{0,-1 if reverse else 1})
                    self.assertEqual(sum(r.skipped for r in rows),path.native_timing["missed"])
                    self.assertTrue(all(r.sent and r.send_end_ns>=r.send_start_ns>=r.wake_ns for r in rows))
                self.assertEqual(path.native_timing['target_hz'],hz)
                self.assertGreater(path.native_timing['ticks'],hz)
                self.assertLess(path.native_timing['ticks'],2*hz)
                miss=ct.c_int()
                err=lib.engine_finish(ptr,ct.byref(miss))
                self.assertIsNone(err)
                self.assertFalse(lib.engine_progress(ptr,stats))
                self.assertGreater(stats[0],10)
                self.assertEqual(stats[0],stats[1])
                if reverse:
                    goals=np.genfromtxt(root/"frames.csv",names=True,delimiter=",")["target_rad"]
                    self.assertTrue(np.all(np.diff(goals)<0))
                if timed:
                    rows=np.genfromtxt(root/"frames.csv",names=True,delimiter=",")
                    self.assertEqual(len(rows),1+int((.85-.0045-.001)/timed))
                    self.assertEqual(miss.value,0)
                    np.testing.assert_allclose(np.diff(rows["trigger_deadline_mono"]),timed,atol=1e-8)
                    edges=rows["t_trigger_mono"]
                    scheduled=rows["trigger_deadline_mono"]
                    expected_wait=np.maximum(0,edges[:-1]+timed-.0002-scheduled[1:])*1e6
                    np.testing.assert_allclose(rows["spacing_wait_us"][1:],expected_wait,atol=.002)
                    self.assertTrue(np.all(rows["gpio_write_us"]>=0))
                    self.assertGreaterEqual(np.min(np.diff(edges)),timed-.00020001)
                    self.assertLess(np.max(np.abs(np.diff(edges)-timed)),.0005)
                import cv2
                metrics=(ct.c_double*10)()
                lib.engine_metrics(ptr,metrics)
                self.assertEqual(metrics[0],stats[0])
                self.assertEqual(metrics[1],0 if bank is True else stats[0])
                self.assertTrue(0<metrics[3]<=j.slots)
                for k,side in enumerate(("left","right")):
                    self.assertEqual(metrics[1],len(list((root/side).glob("*.png"))))
                    for i in range(stats[0]):
                        im=raw[i,k] if bank is True else cv2.imread(str(root/side/f"{i+1:04d}.png"),0)
                        self.assertTrue((im==i+1).all())
                self.assertEqual(sim.commands[-1][1],DISABLED)
                self.assertEqual(os.pread(j.laser,1,0),b"0")
                self.assertEqual(os.pread(j.pulse,1,0),b"0")
            finally:
                end.set();sim.done.set()
                for t in ts:t.join(1)
                lib.engine_free(ptr)
            from stability_v2 import cameras
            for side,diag in cameras(root).items():
                self.assertEqual(diag["complete"],stats[0],side)
                self.assertEqual(diag["timeouts"]+diag["invalid"],0,side)
            self.assertEqual(len(cameras(root)),2)
            self.sim_result = dict(pairs=int(stats[0]), missed=path.native_timing['missed'],
                                   max_interval_ms=path.native_timing['max_interval_ms'])
            if timed:
                self.sim_result.update(sd_us=float(np.std(np.diff(edges))*1e6),
                    max_error_us=float(np.max(np.abs(np.diff(edges)-timed))*1e6))
