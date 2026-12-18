"""No scanner hardware needed. Exercise the same append-only stream as V2."""
import base64
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import web_v2


class Preview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sid = "scan_123"
        self.file = self.root / (".partial_" + self.sid) / "stream.bin"
        self.file.parent.mkdir()
        for p in (patch.object(web_v2, "RESULTS", self.root),
                  patch.object(web_v2, "rpc", return_value=dict(active_scan_id=self.sid, busy=True))):
            p.start()
            self.addCleanup(p.stop)
        self.service = web_v2.Service()

    def append(self, start, end):
        data = np.ones((end-start, 4), dtype="<f4")
        data[:, 0] = np.arange(start, end)
        with self.file.open("ab") as f:
            data.tofile(f)

    def get(self, cursor=0, gen=-1):
        d = self.service.get_live_cloud(self.sid, cursor=cursor, gen=gen)
        xyz = np.frombuffer(base64.b64decode(d["xyz_b64"]), dtype="<f4").reshape(-1, 3)
        self.assertEqual(len(xyz), d["delta_points"])
        self.assertEqual(len(base64.b64decode(d["rgb_b64"])), len(xyz)*3)
        return d, xyz[:, 0]

    def test_paging_multi_client_and_new_file(self):
        self.append(0, 179991)
        d, x = self.get()
        self.assertEqual(len(x), 120000)
        self.append(179991, 699271)
        chunks = [x]
        while d["next_cursor"] < 699271:
            d, x = self.get(d["next_cursor"], d["gen"])
            self.assertGreater(len(x), 0)
            self.assertLessEqual(len(x), 120000)
            chunks.append(x)
        np.testing.assert_array_equal(np.concatenate(chunks), np.arange(699271))
        other, x = self.get()
        self.assertEqual(other["next_cursor"], 120000)
        self.assertEqual(other["gen"], d["gen"])
        self.assertEqual(self.get(699271, d["gen"])[0]["delta_points"], 0)
        self.file.rename(self.file.with_suffix(".old"))
        self.append(400, 409)
        reset, x = self.get(699271, d["gen"])
        self.assertTrue(reset["reset"])
        np.testing.assert_array_equal(x, np.arange(400, 409))

    def test_preview_stride_continues_to_grow(self):
        self.service._live_cloud.max_display_points = 10
        self.append(0, 10)
        d, _ = self.get()
        self.append(10, 13)
        d, x = self.get(10, d["gen"])
        self.assertTrue(d["reset"])
        self.assertEqual(d["stride"], 2)
        np.testing.assert_array_equal(x, np.arange(0, 13, 2))
        self.append(13, 20)
        d, x = self.get(d["next_cursor"], d["gen"])
        self.assertFalse(d["reset"])
        np.testing.assert_array_equal(x, [14, 16, 18])
        self.append(20, 33)
        d, x = self.get(d["next_cursor"], d["gen"])
        self.assertTrue(d["reset"])
        self.assertEqual(d["source_points"], 33)
        np.testing.assert_array_equal(x, np.arange(0, 33, 4))
