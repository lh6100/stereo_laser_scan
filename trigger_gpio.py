"""Hardware GPIO trigger pulse and TTL level output via Linux sysfs."""
from __future__ import annotations

from contextlib import contextmanager
import os
import threading
import time
from typing import Any, Dict, Iterator


class GpioTrigger:
    """Controls a single sysfs GPIO pin to emit hardware trigger pulses."""

    def __init__(self, gpio_num: int = 128, pulse_width_s: float = 0.001) -> None:
        self.gpio_num = gpio_num
        self.pulse_width_s = pulse_width_s
        self._value_path = f"/sys/class/gpio/gpio{gpio_num}/value"
        self._fd: int | None = None

    def open(self) -> None:
        """Verify sysfs GPIO node is ready and initialize output LOW."""
        if not os.path.exists(self._value_path):
            raise RuntimeError(
                f"{self._value_path} 不存在，请确认 gpio{self.gpio_num} 已导出且服务 gpio128-trigger 已启用"
            )
        self._fd = os.open(self._value_path, os.O_WRONLY)
        self.set_low()

    def set_low(self) -> None:
        """Drive trigger output LOW."""
        if self._fd is not None:
            os.pwrite(self._fd, b"0", 0)

    def set_high(self) -> None:
        """Drive trigger output HIGH."""
        if self._fd is not None:
            os.pwrite(self._fd, b"1", 0)

    def pulse(self, width_s: float | None = None) -> float:
        """Emit a single rising-edge pulse and return monotonic timestamp of rising edge."""
        if self._fd is None:
            raise RuntimeError("GpioTrigger 未打开")
        w = self.pulse_width_s if width_s is None else width_s
        t_rise = time.monotonic()
        os.pwrite(self._fd, b"1", 0)
        time.sleep(w)
        os.pwrite(self._fd, b"0", 0)
        return t_rise

    def close(self) -> None:
        """Ensure LOW state and close file descriptor."""
        if self._fd is not None:
            try:
                os.pwrite(self._fd, b"0", 0)
            finally:
                os.close(self._fd)
                self._fd = None

    def __enter__(self) -> "GpioTrigger":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class LaserTtlController:
    """Controls a sysfs GPIO pin driving line-laser TTL enable (HIGH=3.3V ON, LOW=0V OFF)."""

    def __init__(self, gpio_num: int = 129, pin_label: str = "Pin 11 (GPIO4_A1)") -> None:
        self.gpio_num = int(gpio_num)
        self.pin_label = pin_label
        self._gpio_dir = f"/sys/class/gpio/gpio{self.gpio_num}"
        self._dir_path = f"{self._gpio_dir}/direction"
        self._value_path = f"{self._gpio_dir}/value"
        self._lock = threading.Lock()

    def _ensure_ready_locked(self) -> None:
        """Export GPIO if absent, wait briefly for udev permissions, and ensure output mode."""
        if not os.path.exists(self._value_path):
            export_path = "/sys/class/gpio/export"
            if not os.path.exists(export_path):
                raise RuntimeError("/sys/class/gpio/export 不存在，当前环境不支持 sysfs GPIO")
            try:
                with open(export_path, "w", encoding="ascii") as f:
                    f.write(str(self.gpio_num))
            except OSError as exc:
                if not os.path.exists(self._value_path):
                    raise RuntimeError(f"导出 gpio{self.gpio_num} ({self.pin_label}) 失败: {exc}") from exc

            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if os.path.exists(self._dir_path) and os.access(self._dir_path, os.W_OK) and os.access(self._value_path, os.W_OK):
                    break
                time.sleep(0.03)

        if not os.path.exists(self._value_path) or not os.access(self._value_path, os.W_OK):
            raise RuntimeError(
                f"{self._value_path} 不可写，请检查 {self.pin_label} / gpio128-trigger.service 权限"
            )

        with open(self._dir_path, "r", encoding="ascii") as f:
            cur_dir = f.read().strip()
        if cur_dir != "out":
            with open(self._dir_path, "w", encoding="ascii") as f:
                f.write("out")
            with open(self._value_path, "w", encoding="ascii") as f:
                f.write("0")

    def is_on(self) -> bool:
        """Return True if GPIO value reads HIGH ('1')."""
        with self._lock:
            self._ensure_ready_locked()
            with open(self._value_path, "r", encoding="ascii") as f:
                return f.read().strip() == "1"

    def set_state(self, on: bool) -> bool:
        """Drive TTL pin HIGH (3.3V ON) or LOW (0V OFF) and verify readback."""
        with self._lock:
            self._ensure_ready_locked()
            with open(self._value_path, "w", encoding="ascii") as f:
                f.write("1" if on else "0")
            with open(self._value_path, "r", encoding="ascii") as f:
                return f.read().strip() == "1"

    @contextmanager
    def active(self, warmup_s: float = 0.05, force_off_on_exit: bool = True) -> Iterator[None]:
        """Turn laser ON for a block and safely turn OFF (or restore prior state) on exit."""
        was_on = self.is_on()
        if not was_on:
            self.set_state(True)
            if warmup_s > 0:
                time.sleep(warmup_s)
        try:
            yield
        finally:
            if force_off_on_exit or not was_on:
                try:
                    self.set_state(False)
                except Exception:
                    pass

    def status(self) -> Dict[str, Any]:
        """Return safe status payload for Web UI polling (never raises on hardware error)."""
        try:
            on = self.is_on()
            return {
                "ok": True,
                "gpio_num": self.gpio_num,
                "pin_label": self.pin_label,
                "on": on,
                "voltage": "3.3V" if on else "0V",
            }
        except Exception as exc:
            return {
                "ok": False,
                "gpio_num": self.gpio_num,
                "pin_label": self.pin_label,
                "on": False,
                "voltage": "未知",
                "error": str(exc),
            }
