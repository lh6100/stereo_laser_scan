"""Management plane. The HTTP process never opens GPIO, camera, or CAN."""
import json
import os
import re
import secrets
import storage_v2 as storage
from reconstruct import validate_profile
import stability_v2 as stability
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from flask import jsonify, request, Response, abort, send_file
from video_v2 import preview_path
from waitress import serve
from ipc_v2 import ARCHIVE, BASE, CALIB, RESULTS, RUN, calib_request, request as rpc, source
from scanner import load_motor_limits
from web_app import ScannerWebService, create_app, DEFAULT_DM_REPO


def open_web():
    return os.getenv("STEREO_OPEN_WEB", "1") != "0"


class NoHardware:
    def status(self):
        return {"ok": False, "on": False, "error": "由扫描引擎管理"}


class CalibProxy:
    """Routes /api/calib/* strictly through stereo-engine's isolated worker_calib_v2."""

    def __init__(self, svc):
        self._svc = svc
        self._lock = threading.Lock()
        self._pending_params = {}

    def is_active(self):
        try:
            return bool(rpc("STATUS").get("calib_active", False))
        except (OSError, ValueError):
            return False

    def _idle_state(self, since_frame=None):
        snap_path = RUN / "calib_last_state.json"
        if snap_path.is_file():
            try:
                st = json.loads(snap_path.read_text(encoding="utf-8"))
                st.update(running=False, computing=False, preview_b64=None)
            except Exception:
                st = self._svc._fallback_calib.get_state(since_frame=since_frame)
        else:
            st = self._svc._fallback_calib.get_state(since_frame=since_frame)
        with self._lock:
            for k in ("exposure_us", "gain_db_left", "gain_db_right", "link_gain", "focus_aid", "auto_capture", "target_pairs"):
                if k in self._pending_params:
                    st[k] = self._pending_params[k]
        try:
            st["busy_external"] = bool(rpc("STATUS").get("busy", False))
        except (OSError, ValueError):
            st["busy_external"] = False
        return st

    def get_state(self, *, since_frame=None):
        if (RUN / "calib.sock").exists():
            try:
                return calib_request({"op": "state", "since_frame": since_frame}, timeout=3.0)
            except (OSError, ValueError, EOFError):
                pass
        return self._idle_state(since_frame=since_frame)

    def start(self, body=None):
        params = dict(body or {})
        params.pop("_focus_token",None)
        with self._lock:
            merged = dict(self._pending_params)
            merged.update(params)
            self._pending_params = dict(merged)

        if (RUN / "calib.sock").exists():
            try:
                return calib_request({"op": "start", "params": merged}, timeout=6.0)
            except (OSError, ValueError, EOFError):
                pass

        res = rpc("C", merged, timeout=5.0)
        if not res.get("ok"):
            raise RuntimeError(res.get("error", "无法启动双目标定会话"))
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if (RUN / "calib.sock").exists():
                try:
                    return calib_request({"op": "state"}, timeout=3.0)
                except (OSError, ValueError, EOFError):
                    pass
            time.sleep(0.05)
        return self.get_state()

    def stop(self, unload=False):
        if not unload:
            try:
                body = request.get_json(silent=True) or {}
                unload = bool(body.get("unload", False))
            except RuntimeError:
                pass
        if (RUN / "calib.sock").exists():
            try:
                return calib_request({"op": "stop", "unload": bool(unload)}, timeout=6.0)
            except (OSError, ValueError, EOFError):
                pass
        if self.is_active() and not (RUN / "focus.sock").exists():
            rpc("STOP", timeout=4.0)
        return self._idle_state()

    def update_params(self, body=None):
        params = dict(body or {})
        params.pop("_focus_token",None)
        if (RUN / "calib.sock").exists():
            try:
                return calib_request({"op": "params", "params": params}, timeout=4.0)
            except (OSError, ValueError, EOFError):
                pass
        with self._lock:
            op = str(params.get("op", "")).strip().lower()
            if op == "reset":
                self._pending_params.clear()
            elif op == "auto_balance":
                raise RuntimeError("请先点击“开启双目预览”并等待首帧后再自动均衡")
            else:
                if "gain_db" in params:
                    g = round(max(0.0, min(12.7, float(params["gain_db"]))), 1)
                    self._pending_params["gain_db_left"] = g
                    self._pending_params["gain_db_right"] = g
                for k in ("exposure_us", "gain_db_left", "gain_db_right", "link_gain", "focus_aid", "auto_capture", "target_pairs"):
                    if k in params:
                        self._pending_params[k] = params[k]
        return self._idle_state()

    def perform_action(self, action):
        if not (RUN / "calib.sock").exists():
            raise RuntimeError("请先点击“开启双目预览”启动标定会话")
        st = calib_request({"op": "action", "action": action}, timeout=12.0)
        if action == "apply":
            self._svc.invalidate_calib_cache()
        return st


class Service(ScannerWebService):
    v2 = True

    def __init__(self):
        super().__init__(
            str(RESULTS),
            str(CALIB),
            DEFAULT_DM_REPO,
            limits_path=str(BASE / "motor_limits.json"),
            laser_ttl=NoHardware(),
        )
        self._fallback_calib = self.calib
        self.calib = CalibProxy(self)
        self.stream_lock = threading.Lock()
        self._live_cloud.max_display_points = 1_200_000
        self.stream_key = None
        self.stream_stride = 1
        self.stream_points = 0
        self.current = None
        self.cursor = 0

    def get_limits(self):
        limits = load_motor_limits(self.limits_path)
        with self._state_lock:
            self._limits = limits
        return dict(limits)

    def get_laser_state(self):
        try:
            r = rpc("LASER", timeout=2.0)
            on = bool(r.get("on", False))
            return {
                "ok": bool(r.get("ok", True)),
                "gpio_num": 129,
                "pin_label": "Pin 11 (GPIO4_A1)",
                "on": on,
                "voltage": "3.3V" if on else "0V",
            }
        except (OSError, ValueError) as e:
            return {"ok": False, "on": False, "voltage": "未知", "error": f"引擎不可用 {e}"}

    def set_laser_state(self, on):
        r = rpc("H", {"cmd": "laser_set", "on": bool(on)}, timeout=5.0)
        if not r.get("ok"):
            raise RuntimeError(r.get("error", "激光开关失败"))
        return r

    def mark_limit(self, side):
        r = rpc("H", {"cmd": "mark_limit", "side": side}, timeout=5.0)
        if not r.get("ok"):
            raise RuntimeError(r.get("error", "记录限位失败"))
        with self._state_lock:
            self._limits = dict(r["limits"])
        return r["limits"]

    def clear_limits(self):
        r = rpc("H", {"cmd": "clear_limits"}, timeout=5.0)
        if not r.get("ok"):
            raise RuntimeError(r.get("error", "清除限位失败"))
        with self._state_lock:
            self._limits = dict(r["limits"])
        return r["limits"]

    def poll_motor(self):
        try:
            st = rpc("STATUS", timeout=2.0)
            if st.get("busy"):
                return {"ok": True, "busy": True, "note": st.get("message", "引擎任务运行中")}
            return rpc("H", {"cmd": "motor_status"}, timeout=5.0)
        except (OSError, ValueError) as e:
            return {"ok": False, "connected": False, "error": str(e)}

    def capture_preview(self, params):
        r = rpc("H", {"cmd": "preview", "params": params}, timeout=15.0)
        if not r.get("ok"):
            raise RuntimeError(r.get("error", "单帧预览失败"))
        preview_file = RUN / str(r["file"])
        return json.loads(preview_file.read_text(encoding="utf-8"))

    def emergency_stop(self):
        r = rpc("STOP", timeout=8.0)
        msg = r.get("message")
        if not msg:
            if r.get("status_zh"):
                msg = f"已急停失能 ({r['status_zh']}, 当前 {r.get('pos_deg', '--')}°)"
            elif r.get("busy"):
                msg = "已请求停止，请等待引擎确认"
            else:
                msg = "已关闭激光并失能电机"
        r.setdefault("ok", True)
        r["message"] = msg
        return r

    def get_status(self):
        self.get_limits()
        s = super().get_status()
        try:
            st = rpc("STATUS", timeout=2.0)
            s.update(st)
            if st.get("phase")=="done" and st.get("quality"):
                s["quality"]=stability.quality_gate(st)
                if s["quality"].get("flags"):
                    s["message"]=s.get("message","").replace("已通过初筛","需复核")
            s["live_enabled"] = rpc("CAPS", timeout=2.0)["live"] and (open_web() or bool(os.getenv("STEREO_WEB_KEY")))
            s["laser"] = self.get_laser_state()
        except (OSError, ValueError) as e:
            s.update(phase="error", message=f"引擎不可用 {e}", busy=False, live_enabled=False)
        return s

    def list_scans(self):
        items = super().list_scans()
        for item in items:
            directory=RESULTS / item["scan_id"]
            item["protected"]=storage.protected(directory)
            item["has_images"]=(directory / "left" / "0001.png").is_file()
            summary = item.get("summary")
            if summary is not None:
                # The exposure sweep predates inline metering. Keep its original
                # summaries intact and read optional per-session analysis.
                sidecar=directory/"exposure_advice.json"
                if "exposure_advice" not in summary and sidecar.is_file() and not sidecar.is_symlink():
                    try:
                        meter=json.loads(sidecar.read_text())
                        if meter.get("version")==1 and meter.get("scan_id")==item["scan_id"]:
                            summary["exposure_advice"]=meter
                    except (OSError,ValueError,AttributeError):
                        pass
                summary["quality"]=stability.quality_gate(summary)
                summary.pop("frame_point_counts", None)
                hv = summary.get("hole_verification")
                if isinstance(hv, dict) and "holes" in hv:
                    summary["hole_verification"] = {k: v for k, v in hv.items() if k != "holes"}
                manifest = RESULTS / item["scan_id"] / "manifest.json"
                if "source_id" not in summary and manifest.is_file():
                    data = json.loads(manifest.read_text())
                    summary.update(source_id=data.get("source_scan"), background=data.get("background"))
        return items

    def _check_delete_locked(self, ids):
        if rpc("STATUS", timeout=2.0)["busy"]:
            raise RuntimeError("引擎忙")
        for key in ids:
            if (RESULTS / key).exists():
                storage.writable(storage.folder(RESULTS, key))

    def submit(self, mode, params):
        if not self._op_lock.acquire(False):
            raise RuntimeError("后处理正在运行")
        try:
            r = rpc(mode, params, timeout=4.0)
            if not r.get("ok"):
                raise ValueError(r.get("error"))
            return r["active_scan_id"]
        finally:
            self._op_lock.release()

    def start_scan(self, params):
        if "dual_exposure" in params:
            import dual_v2
            dual_v2.validate_request(params)
        validate_profile(params)
        storage.mode_of(params)
        storage.video_mode(params)
        direction = params.get("scan_direction", "forward")
        if direction not in ("auto", "forward", "reverse"):
            raise ValueError("未知扫描方向")
        if direction != "forward" and params.get("mit_profile", "off") != "off":
            raise ValueError("低速补偿仅支持固定正向")
        mode = params.get("control_mode", "MIT_RT")
        if mode not in ("MIT_RT", "MIT_RT_COUNT", "POS_VEL"):
            raise ValueError("未知控制模式，请刷新页面")
        return self.submit("L", dict(params, control_mode=mode))

    def get_live_cloud(self, scan_id, *, cursor=0, gen=-1):
        if not re.fullmatch(r"scan_[0-9_]+", scan_id):
            return self._live_cloud.get_delta("", cursor=0, client_gen=-1)
        with self.stream_lock:
            status = rpc("STATUS", timeout=2.0)
            if status.get("active_scan_id") == scan_id and status["busy"]:
                try:
                    stream=status.get("stream_id")
                    if stream not in (scan_id+"1",scan_id+"2"):stream=scan_id
                    with (RESULTS / (".partial_" + stream) / "stream.bin").open("rb") as f:
                        st = os.fstat(f.fileno())
                        total = st.st_size // 16
                        stride = 1
                        while total > self._live_cloud.max_display_points * stride:
                            stride *= 2
                        # A new file can also be an epipolar realignment within the same scan.
                        key = (scan_id, st.st_dev, st.st_ino, stride)
                        if key != self.stream_key or total < self.stream_points:
                            self._live_cloud.reset(scan_id, z_min_m=1.5, z_max_m=7)
                            self.current, self.cursor = scan_id, 0
                            self.stream_key, self.stream_stride = key, stride
                        self.stream_points = total
                        # Cursor in preview samples, not bytes or raw vertices.
                        count = (total + stride - 1) // stride
                        if count > self.cursor:
                            data = np.memmap(f, dtype="<f4", mode="r", shape=(total, 4))
                            xyz = data[self.cursor * stride::stride, :3].copy()
                            self._live_cloud.append_points(scan_id, xyz)
                            self.cursor = count
                except FileNotFoundError:
                    pass
            result = self._live_cloud.get_delta(scan_id, cursor=cursor, client_gen=gen, page_size=120_000)
            if result["active"]:
                result.update(source_points=self.stream_points, stride=self.stream_stride)
            return result


def application():
    svc = Service()
    app = create_app(svc)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
    secret = os.getenv("STEREO_WEB_KEY", "")

    @app.before_request
    def authorize():
        local = request.remote_addr in ("127.0.0.1", "::1") and request.host.split(":")[0] in ("127.0.0.1", "localhost")
        allowed = (
            secret
            and request.remote_addr == os.getenv("STEREO_OPERATOR_IP")
            and request.host in os.getenv("STEREO_WEB_HOSTS", "").split(",")
        )
        if not (open_web() or local or allowed):
            return jsonify(ok=False, error="仅允许本机或 SSH 隧道"), 403
        if secret and not open_web():
            auth = request.authorization
            if not auth or auth.username != "operator" or not secrets.compare_digest((auth.password or "").encode(), secret.encode()):
                return Response("请登录", 401, {"WWW-Authenticate": 'Basic realm="R6C V2"'})

        path = request.path
        if path.endswith("/reconstruct"):
            return jsonify(ok=False, error="V2 请使用“历史图像回放 -> 新建离线重建”，不覆盖原图"), 403

        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("Origin")
            if origin and urlsplit(origin).netloc != request.host:
                return jsonify(ok=False, error="来源不匹配"), 403
            is_calib_beacon = path == "/api/calib/stop"
            if not is_calib_beacon and not path.startswith("/api/calib/") and request.headers.get("X-Scanner") != "v2":
                return jsonify(ok=False, error="缺少管理端请求头"), 403
            if path == "/api/scan/start" and not (open_web() or secret):
                return jsonify(ok=False, error="未设置操作员密钥，在线扫描已禁用"), 403
            if path not in ("/api/motor/stop", "/api/calib/stop", "/api/calib/params", "/api/calib/action",
                            "/api/v2/focus/frame","/api/v2/focus/stop") and not path.startswith("/api/calib/"):
                if rpc("STATUS", timeout=2.0)["busy"]:
                    return jsonify(ok=False, error="引擎忙"), 409

    @app.errorhandler(OSError)
    def unavailable(e):
        return jsonify(ok=False, error=str(e)), 503

    @app.get("/focus")
    def focus_page():
        return app.send_static_file("focus.html")

    @app.post("/api/v2/focus/<op>")
    def focus_control(op):
        body=request.get_json(silent=True)
        if op not in ("start","stop","frame") or not isinstance(body,dict):
            return jsonify(ok=False,error="对焦请求无效"),400
        if op=="start":
            if not (open_web() or secret) or not rpc("CAPS").get("live"):
                return jsonify(ok=False,error="设备预览未启用"),403
            token=secrets.token_hex(16)
            # The dashboard's motor status query briefly occupies the child slot
            # while STATUS still reports idle. Never queue behind another session.
            until=time.monotonic()+1.8
            while True:
                r=rpc("C",{"_focus_token":token},timeout=4.)
                if r.get("ok") or r.get("error")!="engine busy" or time.monotonic()>=until:
                    break
                if rpc("STATUS").get("busy"):break
                time.sleep(.08)
            if not r.get("ok"):
                return jsonify(ok=False,error="相机已占用，请在当前任务结束后重试"),409
            deadline=time.monotonic()+5
            while time.monotonic()<deadline:
                if (RUN/"focus.sock").exists() and rpc("STATUS").get("phase")=="focusing":
                    return jsonify(ok=True,token=token)
                time.sleep(.05)
            return jsonify(ok=False,error="相机进程启动超时，请检查设备占用"),503
        token=body.get("token")
        if not isinstance(token,str) or not re.fullmatch("[0-9a-f]{32}",token):
            return jsonify(ok=False,error="对焦会话无效"),400
        try:
            result=calib_request(dict(body,op=op),timeout=7.,focus=True)
        except (OSError,EOFError):
            if op=="stop":return jsonify(ok=True)
            return jsonify(ok=False,error="对焦已结束，请重新启动"),409
        return jsonify(result),200 if result.get("ok") else 409

    @app.get("/api/v2/ping")
    def v2_ping():
        return Response("v2", mimetype="text/plain", headers={"Cache-Control":"no-store"})

    @app.get("/api/v2/health")
    def v2_health():
        try:
            state = json.loads(Path("/run/stereo-guard/health.json").read_text())
            age = max(0, int(time.monotonic() - state["up"]))
            state.pop("boot", None)
            result = jsonify(ok=age < 20, age=age, **state)
        except (OSError, ValueError, KeyError, TypeError):
            result = jsonify(ok=False, error="监测尚未就绪")
        result.headers["Cache-Control"] = "no-store"
        return result

    @app.get("/api/v2/features/<sid>")
    def download_features(sid):
        if not re.fullmatch(r"scan_[0-9]{8}_[0-9]{6}(?:_[0-9]+)?",sid):
            abort(404)
        path=RESULTS/sid/"subpixel.npz"
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():abort(404)
        return send_file(path,mimetype="application/octet-stream",as_attachment=True,
                         download_name=sid+"_subpixel.npz")

    @app.get("/api/v2/video/<sid>/<stream>")
    def scan_video(sid,stream):
        if not re.fullmatch(r"scan_[0-9]{8}_[0-9]{6}(?:_[0-9]+)?",sid):
            abort(404)
        if stream=="preview":
            offset=request.args.get("offset",0,type=int)
            if not 0<=offset<=2**31:
                abort(400)
            try:
                file=preview_path(sid)
                if file.is_symlink():abort(404)
                with file.open("rb") as f:
                    f.seek(offset)
                    data=f.read(512*1024)
            except FileNotFoundError:
                data=b""
            return Response(data, status=200 if data else 204, mimetype="video/mp4",
                            headers={"Cache-Control":"no-store"})
        if stream not in ("left","right"):abort(404)
        path=RESULTS/sid/(stream+".mp4")
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():abort(404)
        return send_file(path,mimetype="video/mp4",as_attachment=True,
                         download_name=sid+"_"+stream+".mp4")

    @app.get("/api/v2/storage")
    def storage_status():
        disk = storage.capacity(RESULTS)
        try:
            estimate = storage.estimate(request.args, svc.get_limits(), disk["free"])
        except (ValueError, TypeError, KeyError, ZeroDivisionError, OverflowError):
            estimate = {}
        return jsonify(ok=True, disk=disk, estimate=estimate, auto=storage.auto_enabled(RESULTS))

    @app.route("/api/v2/storage/tasks", methods=["GET", "POST"])
    @app.get("/api/v2/storage/download")
    @app.get("/api/v2/storage/diagnostics")
    def storage_tasks():
        if not svc._op_lock.acquire(False):
            return jsonify(ok=False, error="有任务正在执行，请稍后重试"), 409
        streaming = False
        try:
            status = rpc("STATUS", timeout=2.0)
            if status["busy"] or status.get("calib_active"):
                return jsonify(ok=False, error="扫描或标定期间暂停存储管理"), 409
            if request.path.endswith("/diagnostics"):
                folder=storage.folder(RESULTS,request.args.get("id"))
                return jsonify(ok=True,report=stability.read_report(folder))
            if request.path.endswith("/download"):
                paths = storage.selection(RESULTS, request.args.getlist("id"))
                files = []
                snapshots = set()
                for p in paths:
                    files.append((p, p.name))
                    files.extend((f, f.relative_to(RESULTS).as_posix())
                                 for f in storage.entries(p) if f.name != storage.LOCK)
                    sha = storage.read_json(p/"manifest.json").get("calibration_sha256")
                    if isinstance(sha, str) and re.fullmatch("[0-9a-f]{64}", sha):
                        snapshots.add(sha)
                for sha in sorted(snapshots):
                    f = RESULTS / ".calibration" / (sha + ".npz")
                    if f.is_file() and not f.is_symlink() and not f.parent.is_symlink():
                        files.append((f, ".calibration/" + f.name))
                response = Response(storage.zip_stream(files), mimetype="application/zip")
                response.headers["Content-Disposition"] = 'attachment; filename="scans_' + time.strftime("%Y%m%d_%H%M%S") + '.zip"'
                response.headers["Cache-Control"] = "no-store"
                response.call_on_close(svc._op_lock.release)
                streaming = True
                return response
            recovered=None
            if request.method == "POST":
                body = request.get_json(silent=True)
                if not isinstance(body, dict):
                    raise ValueError("无效请求")
                if body.get("action")=="recover":
                    paths=storage.selection(RESULTS,body.get("ids"))
                    if len(paths)!=1:
                        raise ValueError("请单选一个中断任务")
                    recovered=stability.recover(RESULTS,paths[0].name)
                else:
                    storage.manage(RESULTS, body)
            return jsonify(ok=True, rows=storage.inventory(RESULTS), disk=storage.capacity(RESULTS),
                           auto=storage.auto_enabled(RESULTS), recovered=recovered)
        except ValueError as exc:
            return jsonify(ok=False, error=str(exc)), 400
        finally:
            if not streaming:
                svc._op_lock.release()

    @app.get("/api/v2/sources")
    def sources():
        seen = set()
        ids = []
        for root in (RESULTS, ARCHIVE):
            for d in sorted(root.glob("scan_*"), reverse=True):
                if (
                    d.name not in seen
                    and not d.is_symlink()
                    and (d / "manifest.json").exists()
                    and (d / "reconstruct_summary.json").exists()
                    and (d / "left" / "0001.png").exists()
                ):
                    seen.add(d.name)
                    ids.append(d.name)
        ids.sort(reverse=True)
        return jsonify(ok=True, ids=ids)

    @app.post("/api/v2/replay")
    def replay():
        try:
            p = request.get_json()
            validate_profile(p)
            source(p["scan_id"])
            return jsonify(ok=True, scan_id=svc.submit("R", p))
        except (ValueError, KeyError, TypeError, RuntimeError) as e:
            return jsonify(ok=False, error=str(e)), 409

    return app


if __name__ == "__main__":
    alt_port = int(os.getenv("STEREO_PORT", "8082"))
    if open_web():
        ports = ["0.0.0.0:8080"]
        if alt_port != 8080:
            ports.append(f"0.0.0.0:{alt_port}")
        listen = " ".join(ports)
    else:
        listen = f"127.0.0.1:{alt_port}"
        if os.getenv("STEREO_OPERATOR_IP"):
            if not os.getenv("STEREO_WEB_KEY") or not os.getenv("STEREO_WEB_HOSTS"):
                raise RuntimeError("Missing operator key or allowed hosts")
            listen += " 0.0.0.0:8080"
    serve(application(), listen=listen, threads=6)
