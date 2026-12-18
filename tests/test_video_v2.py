import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import storage_v2
import video_v2
import web_v2


class TestVideo(unittest.TestCase):
    def test_mode(self):
        self.assertEqual(storage_v2.video_mode({}), "off")
        with self.assertRaises(ValueError):
            storage_v2.video_mode({"scan_video":"invalid"})
        self.assertGreater(storage_v2.required_bytes(100, 2448, 512, True),
                           storage_v2.required_bytes(100, 2448, 512))

    def test_no_bank(self):
        video = video_v2.ScanVideo(None, "", None, "both", 60)
        video.start()
        self.assertIn("error", video.finish(3))

    def test_mpp_input(self):
        for preview,encoder in ((True,"mpph264enc"),(False,"mpph265enc")):
            cmd = video_v2.command("test.mp4",2448,512,60,preview)
            self.assertIn(encoder,cmd)
            self.assertIn("format=nv12",cmd)
            self.assertNotIn("videoconvert",cmd)
        with self.assertRaises(ValueError):
            video_v2.command("test.mp4",2447,511,60,False)

    def test_encoder_failure_isolated(self):
        with tempfile.TemporaryDirectory() as td, patch.object(video_v2.subprocess,"Popen",side_effect=OSError("test")):
            bank = np.ones((2,2,16,16),np.uint8)
            video = video_v2.ScanVideo(Path(td),"",bank,"record",60)
            video.start()
            result = video.finish(2)
            self.assertFalse(result["recording_ok"])
            self.assertIn("error",result["streams"]["left"])
            self.assertTrue(np.all(bank==1))

    def test_partial_pair_never_published(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = video_v2.ScanVideo(root,"",None,"record",60)
            for i,side in enumerate(("left","right")):
                video.result["streams"][side] = dict(frames=3-i,width=2448,height=512)
                (root/(side+".part.mp4")).write_bytes(b"temporary")
            with patch.object(video_v2,"verify",return_value=9):
                self.assertFalse(video.finish(3)["recording_ok"])
            self.assertEqual(list(root.iterdir()),[])

    def test_download_and_preview(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ,{"STEREO_WEB_KEY":""}), \
                patch.object(web_v2,"RESULTS",Path(td)):
            client = web_v2.application().test_client()
            sid = "scan_20261218_000000_345"
            d = Path(td)/sid
            d.mkdir()
            (d/"left.mp4").write_bytes(b"abcdef")
            (d/"right.mp4").symlink_to(d/"left.mp4")
            uri = "/api/v2/video/"+sid+"/"
            with client.get(uri+"left") as r:
                self.assertEqual(r.data,b"abcdef")
            self.assertEqual(client.get(uri+"right").status_code,404)
            self.assertEqual(client.get(uri+"random").status_code,404)
            self.assertEqual(client.get("/api/v2/video/wrong/left").status_code,404)
            with patch.object(web_v2,"preview_path",return_value=d/"left.mp4"):
                self.assertEqual(client.get(uri+"preview?offset=2").data,b"cdef")
                self.assertEqual(client.get(uri+"preview?offset=-1").status_code,400)
                self.assertEqual(client.get(uri+"preview?offset=6").status_code,204)
