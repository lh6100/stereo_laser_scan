"""No physical camera or motor dependencies during testing."""
import base64
import threading
import unittest
from unittest.mock import Mock,patch
import cv2
import numpy as np

import focus_v2 as f
import web_v2


class FocusTests(unittest.TestCase):
    def test_gradient_and_exposure(self):
        patch=np.indices((160,160))//20
        data=((patch.sum(axis=0)%2)*144+24).astype(np.uint8)
        scores=[f.sharpness(cv2.GaussianBlur(data,(0,0),s))['score'] for s in (.55,1.2,2.1,3.2)]
        self.assertTrue(all(a>b for a,b in zip(scores,scores[1:])),scores)
        for g in (0,80,255):
            self.assertIsNone(f.sharpness(np.full_like(data,g))['score'])

    def test_crop_and_rotation(self):
        rng=np.random.default_rng(53)
        im=rng.integers(10,200,(2048,2448),np.uint8)
        for name,mode in [('left',cv2.ROTATE_90_CLOCKWISE),('right',cv2.ROTATE_90_COUNTERCLOCKWISE)]:
            x,y,n=f.region(dict(x=10,y=2440,size=160))
            self.assertEqual((x,y),(0,2288))
            result=f.analyze(im,name,(x,y,n))
            tile=cv2.imdecode(np.frombuffer(base64.b64decode(result['detail']),np.uint8),0)
            np.testing.assert_array_equal(tile,cv2.rotate(im,mode)[y:y+n,x:x+n])

    def test_laser_guard_and_bad_frames(self):
        job=f.Focus()
        job.current=(60000,6)
        job.laser=Mock()
        job.trigger=Mock()
        job.rig=Mock()
        opts=dict(x=50,y=60,size=96)
        body=dict(exposure=60000,gain=6,left=opts,right=opts)
        stop=threading.Event()
        with self.assertRaisesRegex(RuntimeError,"激光"):job.frame(body,stop)
        job.trigger.pulse.assert_not_called()
        job.laser.is_on.return_value=False
        job.rig.get_pair.return_value=(Mock(complete=False),Mock())
        with self.assertRaisesRegex(RuntimeError,"双目"):job.frame(body,stop)
        stop.set()
        with self.assertRaisesRegex(RuntimeError,"停止"):job.frame(body,stop)
        job.trigger.pulse.assert_called_once()

    def test_validation(self):
        for key,val in [('exposure',0),('gain',float('nan')),('gain',15),('exposure',199999)]:
            body=dict(exposure=10000,gain=2)
            body[key]=val
            with self.assertRaises(ValueError):f.settings(body)
        with self.assertRaises(ValueError):f.region(dict(x=0,y=0,size=0))

    def test_busy_and_permissions(self):
        client=web_v2.application().test_client()
        base='/api/v2/focus/'
        with patch.object(web_v2,'rpc',return_value={'busy':True}),patch.object(web_v2,'calib_request') as req:
            req.return_value=dict(ok=True)
            headers={'X-Scanner':'v2'}
            self.assertEqual(client.post(base+'start',json={},headers=headers).status_code,409)
            self.assertEqual(client.post(base+'frame',json={}).status_code,403)
            self.assertEqual(client.post(base+'frame',json={},headers=headers).status_code,400)
            self.assertEqual(client.post(base+'stop',json={'token':'a'*32},headers=headers).status_code,200)
            self.assertTrue(req.call_args.kwargs['focus'])
            self.assertEqual(req.call_args.args[0]['op'],'stop')

    def test_brief_status_query(self):
        client=web_v2.application().test_client()
        replies=[dict(busy=False),dict(live=True),dict(ok=False,error='engine busy'),
                 dict(busy=False),dict(ok=True),dict(phase='focusing')]
        with patch.object(web_v2,'rpc',side_effect=replies),patch.object(web_v2,'RUN'):
            r=client.post('/api/v2/focus/start',json={},headers={'X-Scanner':'v2'})
            self.assertEqual(r.status_code,200)
            self.assertEqual(len(r.json['token']),32)

