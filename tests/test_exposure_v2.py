"""No devices or GPIO. Use known synthetic sensor samples."""
import unittest
from pathlib import Path
import numpy as np
from exposure_v2 import recommend,stripe_columns,advice


class ExposureTests(unittest.TestCase):
    def test_saturation_and_dark(self):
        dark=np.full((70,120),40,np.uint8)
        im=dark.copy()
        im[14:17,:]=[ [170],[255],[145] ]
        im[33,4]=255
        a,n=stripe_columns(im,dark)
        self.assertEqual((n,len(a)),(30,30))
        self.assertTrue(np.all(a[:,0]==255))
        self.assertTrue(np.all(a[:,1]==215))
        self.assertEqual(len(stripe_columns(dark,dark)[0]),0)
        im[:]=40
        im[25]=255
        self.assertEqual(len(stripe_columns(im,dark)[0]),0)

    def test_scene_response(self):
        def fake(mid,clip=.02,weak=.05):
            return dict(count=600,coverage=.5,peak=[42,mid,245,255],weak=weak,clipped=clip)
        def scene(**kw):
            return dict(left=fake(**kw),right=fake(**kw))
        high=recommend(scene(mid=255,clip=.65),9000,5.)
        self.assertEqual((high["exposure_us"],high["gain_db"]),(6000,0.))
        self.assertEqual(recommend(scene(mid=157,clip=.39),6000,0.)["reason"],"hold")
        self.assertLess(recommend(scene(mid=157,clip=.39),6000,0.,"highlights")["exposure_us"],6000)
        self.assertEqual(recommend(scene(mid=157,clip=.39,weak=.27),6000,0.)["reason"],"mixed")
        self.assertEqual(recommend(scene(mid=75),2000,0.)["gain_db"],0.)
        low=recommend(scene(mid=50),9000,0.)
        self.assertEqual((low["exposure_us"],low["gain_db"]),(9000,2.))
        self.assertFalse(recommend(dict(left=fake(50),right=fake(200)),6000,0.)["usable"])
        self.assertFalse(recommend(dict(left=dict(count=0),right=fake(200)),6000,0.)["usable"])

    def test_bank_measurement_does_not_mutate_raw(self):
        bank=np.full((10,2,72,256),10,np.uint8)
        bank[:-1,:,25:28,:]=254
        orig=bank.copy()
        meta=dict(camera_config=dict(exposure_us=6000,gain_db=0.),records=[{} for _ in range(9)])
        r=advice(Path("."),meta,"roi",bank,True)
        self.assertEqual(r["eyes"]["left"]["clipped"],0.)
        self.assertEqual(r["eyes"]["right"]["coverage"],1.)
        self.assertEqual(r["eyes"]["left"]["peak"][1],254)
        np.testing.assert_array_equal(orig,bank)
