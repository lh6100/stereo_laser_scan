"""Unit tests for config resolution and sysfs GPIO trigger / TTL laser control."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CameraConfig, camera_config_from_params
from trigger_gpio import GpioTrigger, LaserTtlController


class _FakeSysfsController(LaserTtlController):
    """LaserTtlController redirected to an isolated temporary directory instead of /sys/class/gpio."""

    def __init__(self, base_dir: Path, gpio_num: int = 129) -> None:
        super().__init__(gpio_num=gpio_num)
        self._gpio_dir = str(base_dir / f"gpio{gpio_num}")
        self._dir_path = str(Path(self._gpio_dir) / "direction")
        self._value_path = str(Path(self._gpio_dir) / "value")


class TestConfigAndGpio(unittest.TestCase):
    def test_timed_presets_match_web_and_hardware(self):
        import re
        from config import ROI_PRESETS, timed_period_s, check_timed_roi
        page=(ROOT/"static"/"v2.html").read_text(encoding="utf-8")
        periods=dict(re.findall(r'<option value="([^"]+)" data-period-ms="([0-9.]+)"',page))
        self.assertEqual(set(periods),set(ROI_PRESETS))
        for key,cfg in ROI_PRESETS.items():
            with self.subTest(key=key):
                ms=float(periods[key])
                self.assertAlmostEqual(ms/1000,timed_period_s(key))
                b=cfg["binning"]
                cam=dict(width=cfg["roi_width"] or 2448//b,height=cfg["roi_height"] or 2048//b,
                         resulting_fps=1000/ms+1)
                roi=dict(binning=b,left=cam.copy(),right=cam.copy())
                check_timed_roi(key,roi)
                with self.assertRaises(ValueError):
                    check_timed_roi(key,dict(roi,right=dict(cam,resulting_fps=10)))
                with self.assertRaises(ValueError):
                    check_timed_roi(key,dict(roi,left=dict(cam,height=256)))

    def test_camera_link_profile_adaptation(self) -> None:
        cfg_bin2 = CameraConfig(binning=2)
        self.assertEqual(cfg_bin2.resolve_packet_size("left", "eth0"), 8192)
        self.assertEqual(cfg_bin2.resolve_packet_delay("left", "eth0", 8192), 100)
        self.assertEqual(cfg_bin2.resolve_packet_size("right", "eth1"), 8192)
        self.assertEqual(cfg_bin2.resolve_packet_delay("right", "eth1", 8192), 100)

        # Non-jumbo fallback interface uses 1500B with C++ RX packet delay
        self.assertEqual(cfg_bin2.resolve_packet_size("right", "eth_nonjumbo"), 1500)
        self.assertEqual(cfg_bin2.resolve_packet_delay("right", "eth_nonjumbo", 1500), 200)

        cfg_bin1 = CameraConfig(binning=1)
        self.assertEqual(cfg_bin1.resolve_packet_delay("left", "eth1", 8192), 100)
        self.assertEqual(cfg_bin1.resolve_packet_delay("left", "eth_nonjumbo", 1500), 300)
        self.assertAlmostEqual(cfg_bin1.recommended_min_interval_s(), 0.044, places=3)

        cfg_override = CameraConfig(binning=2, left_packet_size=1500, left_packet_delay_ticks=1200)
        self.assertEqual(cfg_override.resolve_packet_size("left", "eth0"), 1500)
        self.assertEqual(cfg_override.resolve_packet_delay("left", "eth0"), 1200)

        # If Linux NIC MTU is dropped to 1500, automatically downgrade even for listed jumbo_ifaces
        with patch("config._read_iface_mtu", return_value=1500):
            self.assertEqual(cfg_bin1.resolve_packet_size("left", "eth1"), 1500)
            self.assertEqual(cfg_bin1.resolve_packet_delay("left", "eth1"), 300)

    def test_camera_roi_resolution_delay_and_presets(self) -> None:
        cfg_roi, rec_int = camera_config_from_params({"camera_mode": "roi_1224x1024"})
        self.assertEqual(cfg_roi.binning, 1)
        self.assertEqual(cfg_roi.roi_width, 1224)
        self.assertEqual(cfg_roi.roi_height, 1024)
        self.assertAlmostEqual(rec_int, 0.0225, places=4)
        self.assertEqual(cfg_roi.resolve_roi(2448, 2048), (1224, 1024, 612, 512))
        self.assertEqual(cfg_roi.resolve_packet_delay("left", "eth1", 8192), 100)

        cfg_wide, rec_wide = camera_config_from_params({"camera_mode": "roi_2448x1024"})
        self.assertEqual((cfg_wide.roi_width, cfg_wide.roi_height), (2448, 1024))
        self.assertAlmostEqual(rec_wide, 0.0225, places=4)

        cfg_fast, rec_fast = camera_config_from_params({"camera_mode": "roi_1224x768"})
        self.assertAlmostEqual(rec_fast, 0.0175, places=4)
        self.assertEqual(cfg_fast.resolve_roi(2448, 2048), (1224, 768, 612, 640))
        self.assertEqual(cfg_fast.resolve_packet_delay("left", "eth1", 1500), 200)

        cfg_full, rec_full = camera_config_from_params({"camera_mode": "full_res"})
        self.assertAlmostEqual(rec_full, 0.044, places=3)

        cfg_custom, _ = camera_config_from_params({
            "camera_mode": "custom",
            "binning": 1,
            "roi_width": 1003,
            "roi_height": 777,
            "roi_offset_x": 103,
            "roi_offset_y": 51,
        })
        self.assertEqual(cfg_custom.resolve_roi(2448, 2048, 4, 2), (1000, 776, 100, 50))

    def test_gpio_trigger_lifecycle_on_temp_node(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            val_file = Path(td) / "value"
            val_file.write_text("1", encoding="ascii")
            trig = GpioTrigger(gpio_num=128, pulse_width_s=0.001)
            trig._value_path = str(val_file)

            with trig:
                self.assertEqual(val_file.read_text(encoding="ascii"), "0")
                trig.set_high()
                self.assertEqual(val_file.read_text(encoding="ascii"), "1")
                t = trig.pulse(width_s=0.001)
                self.assertGreater(t, 0.0)
                self.assertEqual(val_file.read_text(encoding="ascii"), "0")
            self.assertEqual(val_file.read_text(encoding="ascii"), "0")

    def test_laser_ttl_controller_states_and_context(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gdir = Path(td) / "gpio129"
            gdir.mkdir()
            (gdir / "direction").write_text("in\n", encoding="ascii")
            (gdir / "value").write_text("0\n", encoding="ascii")

            ctl = _FakeSysfsController(Path(td), gpio_num=129)
            self.assertFalse(ctl.is_on())
            self.assertEqual((gdir / "direction").read_text(encoding="ascii"), "out")

            self.assertTrue(ctl.set_state(True))
            st = ctl.status()
            self.assertTrue(st["ok"] and st["on"] and st["voltage"] == "3.3V")

            # Preview mode (force_off_on_exit=False): keeps manual ON state intact
            with ctl.active(warmup_s=0.0, force_off_on_exit=False):
                self.assertTrue(ctl.is_on())
            self.assertTrue(ctl.is_on())

            # Scan mode (force_off_on_exit=True): always forces OFF even on exception
            with self.assertRaises(RuntimeError):
                with ctl.active(warmup_s=0.0, force_off_on_exit=True):
                    self.assertTrue(ctl.is_on())
                    raise RuntimeError("abort")
            self.assertFalse(ctl.is_on())
            self.assertEqual(ctl.status()["voltage"], "0V")

            # Preview mode starting OFF: flashes ON then returns OFF
            with ctl.active(warmup_s=0.0, force_off_on_exit=False):
                self.assertTrue(ctl.is_on())
            self.assertFalse(ctl.is_on())


if __name__ == "__main__":
    unittest.main()
