"""POS_VEL lifecycle tests using fake register, bus and supervisor calls."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch
import tempfile

from pos_vel import run_position, select_sweep


class TestSweep(TestCase):
    def test_select_from_feedback(self):
        lo,hi=-.897803,-.372511
        for p,mode in [(lo,"forward"),(hi,"reverse"),(-.45,"reverse"),((lo+hi)/2,"forward")]:
            self.assertEqual(select_sweep("auto",p,lo,hi)[2],mode)
            self.assertEqual(select_sweep("reverse",p,lo,hi),(hi,lo,"reverse"))
            self.assertEqual(select_sweep("forward",p,lo,hi),(lo,hi,"forward"))
        for args in [("both",lo,lo,hi),("auto",float("nan"),lo,hi),("reverse",hi,hi,lo)]:
            with self.assertRaises(ValueError):select_sweep(*args)


class TestPosition(TestCase):
    def setUp(self):
        self.d = d = MagicMock()
        d.vmax, d.tmax, d.pmax = 50., 10., 12.5
        d.channel, d.motor_id, d.feedback_id = "can0", 1, 0
        d.read_voltage.return_value = 24
        d.read_register_fresh.side_effect = {10:1, 9:0}.__getitem__
        self.status = dict(pos=-.4,unwrapped_pos=-.4,vel=0.,torq=0.,t_mos=22,t_rotor=22)
        d.poll_status.return_value = SimpleNamespace(status_code=0, **self.status)
        d.enable_and_wait.return_value = SimpleNamespace(status_code=1, **self.status)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)/"cycles.csv"

    def invoke(self, native, mode="POS_VEL"):
        bus=MagicMock()
        bus.__enter__.return_value.recv.side_effect=BlockingIOError()
        with patch("pos_vel.performance",return_value=nullcontext()), \
             patch("pos_vel.socket.socket",return_value=bus), \
             patch("pos_vel._load_library"), patch("pos_vel._run_thread",side_effect=native), \
             patch.dict("os.environ",STEREO_MOTOR_CPU="7",STEREO_MOTOR_FIFO="40"):
            run_position(self.d,-.5,-.4,.038,(-.55,-.35),6,self.out,lambda:False,control_mode=mode)

    def test_stop_and_restore_on_loop_failure(self):
        with self.assertRaisesRegex(RuntimeError,"fault"):
            self.invoke(RuntimeError("fault"))
        self.assertEqual(self.d.enable_and_wait.call_args.kwargs["control_mode"],2)
        self.d.stop.assert_called_once()
        self.d.send_pos_vel_command.assert_called_once_with(-.4,0.)
        self.assertEqual([c.args for c in self.d.write_register_verified.call_args_list],
                         [(9,4000),(10,2),(10,1),(9,0)])

    def test_mit_fault_disables_before_restoring_pos_vel(self):
        self.d.read_register_fresh.side_effect = {10:2, 9:0}.__getitem__
        with self.assertRaisesRegex(RuntimeError,"fault"):
            self.invoke(RuntimeError("fault"),"MIT_RT_COUNT")
        self.d.send_mit_servo.assert_called_once_with(-.4,0.,400.,1.2)
        self.d.send_pos_vel_command.assert_not_called()
        self.assertEqual(self.d.enable_and_wait.call_args.kwargs["control_mode"],1)
        self.d.stop.assert_called_once()
        self.assertEqual([c.args for c in self.d.write_register_verified.call_args_list],
                         [(9,4000),(10,1),(10,2),(9,0)])

    def test_reject_register_like_status_before_enable(self):
        fb=self.d.poll_status.return_value
        self.d.poll_status.side_effect=[fb,fb,SimpleNamespace(status_code=0, **dict(self.status,pos=-12.4))]
        with self.assertRaisesRegex(RuntimeError,"Unexpected position"):
            self.invoke(None)
        self.d.enable_and_wait.assert_not_called()
        self.assertEqual(self.d.write_register_verified.call_args.args,(9,0))
