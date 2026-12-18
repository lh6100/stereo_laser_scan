"""No hardware access: deterministic confidence and pairing checks."""
import unittest
import numpy as np
import dual_v2 as dual


def rays(x,z,c):
    return dict(key=np.rint(np.array(x)*1024).astype(np.int64),
                xyz=np.array([[u/1000,0,depth,90] for u,depth in zip(x,z)],np.float32),
                conf=np.array(c,np.float32))


class DualTest(unittest.TestCase):
    def test_bad_return_camera(self):
        from dynamic_roi import CALIB_SHA
        cam=dict(complete=820,background_pairs=12,incomplete=0,stale=0,timeouts=0,invalid=0)
        m=dict(camera_config=dict(exposure_us=9000,gain_db=0),scan_direction="reverse",
               integrity=dict(ok=True),pairs_saved=808,triggers_fired=808,records=[{}]*808,
               camera_diagnostics=dict(left=cam,right=cam.copy()),motor_native_timing=dict(missed=0),
               roi_stats=dict(switches=3),control_mode="MIT_RT",motor_hz=1000,speed_rad_s=.038,
               trigger_mode="time",background="dark_mean_3",calibration_sha256=CALIB_SHA,
               reconstruction=dict(raw_points=100))
        dual.check_leg(m,"reverse",9000)
        m["camera_diagnostics"]["right"]["timeouts"]=1
        with self.assertRaisesRegex(ValueError,"right"):
            dual.check_leg(m,"reverse",9000)

    def test_coverage_and_common_area(self):
        from dual_compare import coverage,shared_area
        uv=np.array([[0,0],[2,0],[6,0]])
        c=coverage(dict(short=uv[:2],long=uv[1:],dual=uv),4)
        self.assertEqual(c["pct"],dict(short=50,long=100,dual=100))
        xyz=np.array([[x/100,y/100,2.] for x in range(5) for y in range(5)])
        p=shared_area(dict(short=xyz,dual=np.vstack((xyz,[[1,1,2.1]]))))
        self.assertEqual(p["dual"]["shared_cells"],25)
        self.assertLess(p["dual"]["weighted_rms_mm"],1e-6)

    def test_fixed_recipe(self):
        for dark in (False,True):
            p=dual.settings(dark)
            dual.validate_request(p)
            for bad in (dict(roi_dark=0),dict(gain_db=5),dict(zero_dy=True),dict(speed_rad_s=.06),
                        dict(scan_video="both"),dict(subpixel_method="legacy"),dict(dual_exposure=False)):
                with self.assertRaises(ValueError):
                    dual.validate_request(dict(p,**bad))

    def test_weights_conflicts_and_unsupported_fill(self):
        a=rays(range(20),[2]*20,[.5]*20)
        b=rays(list(reversed(range(20)))+[23,26],[3]+[2.001]*19+[2,2],[1]*21+[.05])
        f,r,idx=dual.merge(a,b)
        self.assertEqual((r["matched"],r["depth_conflicts"],r["long_only"]),(19,1,1))
        self.assertAlmostEqual(float(idx["long_weight"][0]),.8,6)
        self.assertAlmostEqual(float(f[0,2]),2.0008,5)
        self.assertEqual(f[19,2],2)
        self.assertEqual(len(f),21)

    def test_no_cross_row_or_moving_plane(self):
        a=rays(range(20),[2]*20,[.6]*20)
        b=rays(range(20),[2]*20,[.6]*20)
        b["key"]+=4194304
        with self.assertRaises(ValueError):dual.merge(a,b)
        b["key"]-=4194304
        b["xyz"][:,2]+=.1
        with self.assertRaises(ValueError):dual.merge(a,b)

    def test_abort(self):
        def abort():raise InterruptedError
        a=rays(range(20),[2]*20,[.6]*20)
        with self.assertRaises(InterruptedError):dual.merge(a,a,abort)
