"""Exercise V2 algorithms on synthetic inputs without physical cameras."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import reconstruct
from subpixel_v2 import PEAK

ROOT=Path(__file__).resolve().parents[1]


class ProfileTests(unittest.TestCase):
    def test_configuration(self):
        self.assertEqual(PEAK.itemsize,44)
        c=reconstruct.LaserExtractConfig()
        self.assertEqual(c.subpixel_method,"legacy")
        self.assertFalse(c.quality_matching)
        for fields in (dict(subpixel_method="unknown"),dict(quality_matching="false")):
            with self.assertRaises(ValueError):
                reconstruct.LaserExtractConfig(**fields)

    @unittest.skipUnless(shutil.which("g++") and (ROOT/"libstereo_reconstruct.so").exists(),"Native Linux build needed")
    def test_native_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Test environments can put TMPDIR on a noexec filesystem.
            with tempfile.TemporaryDirectory(dir=ROOT) as bindir:
                binary=Path(bindir)/"profiles"
                subprocess.run(["g++","-std=c++17",str(ROOT/"tests/profile_native.cpp"),"-o",str(binary),
                                "-L"+str(ROOT),"-Wl,-rpath,"+str(ROOT),"-lstereo_reconstruct"],check=True,cwd=tmp)
                subprocess.run([str(binary)],check=True,cwd=tmp)
