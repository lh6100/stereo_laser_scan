import unittest
import math
import numpy as np
import dynamic_roi as roi
from config import camera_config_from_params

class TestDynamicRoi(unittest.TestCase):
    def test_plan(self):
        cam,dt=camera_config_from_params(dict(camera_mode=roi.MODE))
        self.assertEqual(cam.resolve_roi(2448,2048)[:2],(2448,512))
        self.assertAlmostEqual(dt,1/60)
        for s,(angle,l,r,x) in enumerate(roi.PLAN):
            self.assertEqual(roi.initial(angle),s)
            if s:self.assertEqual(roi.initial(angle-1e-5),s-1)
            self.assertTrue(0<=x<=1024)
            for y in (l,r):self.assertTrue(0<=y<=1536 and y%2==0)
        for angle in (-1.,0.,float('nan')):
            with self.assertRaises(ValueError):roi.initial(angle)

    def test_replay_and_jitter(self):
        seq=[]
        for i,s in enumerate([0,0,1,1,2,2,3,3]):
            angle,l,r,_=roi.PLAN[s]
            t=i/60+(0.00001 if i==2 else 0.)
            seq.append(dict(roi_stage=s,left_offset_y=l,right_offset_y=r,motor_pos_rad=angle,
                t_trigger_mono=t,left_ts_ns=round(t*1e9),right_ts_ns=round(t*1e9)+4321))
        stats=roi.statistics(seq)
        self.assertEqual([v["frame"] for v in stats["transitions"]],[3,5,7])
        self.assertAlmostEqual(stats["t_trigger_mono"]["switch"]["max_error_us"],10.)
        self.assertEqual(stats["left_ts_ns"],stats["right_ts_ns"])
        with self.assertRaises(ValueError):roi.sequence(seq[::-1])
        reverse=[dict(r,roi_stage=s["roi_stage"],left_offset_y=s["left_offset_y"],
                      right_offset_y=s["right_offset_y"]) for r,s in zip(seq,seq[::-1])]
        self.assertEqual([t["stage"] for t in roi.statistics(reverse,"reverse")["transitions"]],[2,1,0])
        with self.assertRaises(ValueError):roi.sequence(seq,"reverse")
        with self.assertRaises(ValueError):roi.sequence(reverse[:2]+reverse[4:],"reverse")
        seq[2]['right_offset_y']+=2
        with self.assertRaises(ValueError):roi.sequence(seq)

    def test_map_shift(self):
        b=dict(Q=np.eye(4))
        for side,key in [('l',''),('r','_eff')]:
            b['raw_'+side+'1'+key]=np.ones((3,2048,2),np.int16)*1100
            b['raw_'+side+'2'+key]=np.zeros((3,2048),np.uint16)
            b['valid_'+side+'_u8']=np.ones((3,2048),np.uint8)
        _,keep=roi.maps(b)
        for i,(_,l,r,x) in enumerate(roi.PLAN):
            q,ml,_,vl,mr,_,vr=keep[7*i:7*i+7]
            self.assertTrue(np.array_equal(q@[20,30,100,1],[20+x,30,100,1]))
            self.assertEqual(ml[0,0,1],1100-l)
            self.assertEqual(mr[0,0,1],1100-r)
            self.assertEqual(vl[0,0],int(4<=1100-l<507))
            self.assertEqual(vr[0,0],int(4<=1100-r<507))
