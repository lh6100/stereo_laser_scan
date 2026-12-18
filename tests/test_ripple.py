"""Socketpair only. No motor controller or GPIO required."""
import ctypes as ct
import json
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from motor_native import Config, Cycle, Trace, _load_library, _run_thread
from pos_vel import load_ripple
from tests.test_motor_native import MotorSimulator, DISABLED


class RippleTest(unittest.TestCase):
    def test_profile_gate_before_camera_or_motor_access(self):
        import worker_v2 as worker
        p=dict(camera_mode=worker.droi.MODE,control_mode="MIT_RT",mit_profile="combined",
               speed_rad_s=.038,center_mode="limits",trigger_mode="time")
        with patch.object(worker.subprocess,"run",return_value=SimpleNamespace(stdout=b"inactive")), \
             patch("config.camera_config_from_params",side_effect=LookupError("gate passed")):
            with self.assertRaisesRegex(LookupError,"gate passed"):
                worker.Task.capture(None,p)
            for key,bad in [('motor_hz',500),('control_mode','POS_VEL'),('speed_rad_s',.032),
                            ('center_mode','absolute'),('trigger_mode','angle'),('mit_profile','custom')]:
                with self.subTest(key=key),self.assertRaisesRegex(ValueError,"MIT_RT"):
                    worker.Task.capture(None,{**p,key:bad})

    def test_limits(self):
        for values in ([0]*2048, [.11]*2049, [0]*2048+[.07], [float('nan')]*2049):
            with self.assertRaises(ValueError):
                load_ripple(json.dumps(values))

    def test_bounded_sweep(self):
        self.run_sweep(1.2)

    def test_combined(self):
        self.run_sweep(1.6)

    def run_sweep(self,kd):
        ff=load_ripple(Path(__file__).resolve().parents[1].joinpath('mit_ripple.json').read_bytes())
        conf=Config(-.54,-.478,.038,.05,.15,4,.001,400,kd,12.5,50,10,1,
                    -.897803,-.372511,1,True,3,.35)
        path=SimpleNamespace(mit_rt=True,fixed_count=False,trace=Trace((Cycle*4100)(),4100,0),
                             ripple=ff,ripple_log=(ct.c_double*4100)())
        client,server=socket.socketpair(type=socket.SOCK_DGRAM)
        with client,server:
            sim=MotorSimulator(server)
            thread=threading.Thread(target=sim.emulate)
            thread.start()
            try:
                state=SimpleNamespace(pos=-.54,unwrapped_pos=-.54,vel=0,torq=0,received_at=time.monotonic(),
                                      seq=1,status_code=1,t_mos=25,t_rotor=25)
                _run_thread(_load_library(),client,conf,state,path,lambda:False,None,0)
                thread.join(1.)
                self.assertEqual(sim.commands[-1][1],DISABLED)
                values=path.ripple_log[:path.trace.count]
                self.assertTrue(.01<max(map(abs,values))<=.10)
                for i,v in enumerate(values):
                    if not path.trace.rows[i].cruise:self.assertEqual(v,0.)
                    self.assertLess(abs(v-values[i-1]),.025)
            finally:
                sim.done.set()
                thread.join(1.)
