"""NanoPi R6C V2 guard. Root-owned, no imports from the application."""
import collections
import datetime as dt
import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time

STATE = Path('/var/lib/stereo-guard')
RUN = Path('/run/stereo-guard')
SOCK = '/home/pi/stereo_laser_scan_v2/run/engine.sock'
ENGINE, WEB = 'stereo-v2-engine.service', 'stereo-v2-web.service'
BOOT = Path('/proc/sys/kernel/random/boot_id').read_text().strip() if sys.platform == 'linux' else 'test'
EVENT_LOCK = threading.Lock()
VIN = '/sys/class/power_supply/simple-vin/'
RPS = '/sys/class/net/eth1/queues/rx-0/rps_cpus'
REG = '/sys/kernel/debug/feaf0000.watchdog/registers'
SIGNATURES = {'softirq': 'at kernel/softirq.c:', 'gpu': 'KCPU Fence signal timeout detected',
              'io': 'I/O error', 'oom': 'Out of memory: Killed process', 'lockup': 'soft lockup',
              'ext4': 'EXT4-fs error', 'thermal': 'critical temperature reached'}


def read(name, default=''):
    try:
        return Path(name).read_text().strip()
    except OSError:
        return default


def load(path):
    try:
        return json.loads(read(path))
    except ValueError:
        return {}


def save(path, obj, durable=False):
    temp = path.with_suffix('.new')
    with temp.open('w') as out:
        json.dump(obj, out, separators=(',', ':'), allow_nan=False)
        if durable:
            out.flush()
            os.fsync(out.fileno())
    os.replace(temp, path)
    if durable and hasattr(os, 'O_DIRECTORY'):
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def stamp():
    return dict(boot=BOOT, up=int(time.monotonic()),
                utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
                synced=Path('/run/systemd/timesync/synchronized').exists())


def event(kind, **fields):
    with EVENT_LOCK:
        _record(kind, fields)


def _record(kind, fields):
    line = json.dumps(dict(stamp(), event=kind, **fields), separators=(',', ':'))
    print(line, flush=True)
    try:
        p = STATE / 'events.jsonl'
        if p.exists() and p.stat().st_size > 2**20:
            p.replace(STATE / 'events.old')
        with p.open('a') as f:
            f.write(line + '\n')
            f.flush()
            os.fsync(f.fileno())
    except OSError as e:
        print('event persistence failed', e, flush=True)


def classify(old):
    if not old:
        return 'unknown'
    if old.get('status') == 'shutdown_requested':
        return 'shutdown_requested'
    if old.get('status') == 'watchdog_test':
        return 'watchdog_test'
    return 'unclosed'


def boot():
    old = load(STATE / 'current.json')
    if old.get('boot') == BOOT:
        return
    if old:
        save(STATE / 'previous.json', old, True)
    save(STATE / 'current.json', dict(stamp(), status='running'), True)
    event('boot', previous=classify(old), last=old,
          pstore=[p.name for p in Path('/var/lib/systemd/pstore').glob('*')][:15])


def mark(status):
    old = load(STATE / 'current.json')
    if old.get('boot') == BOOT:
        old.update(stamp(), status=status)
        save(STATE / 'current.json', old, True)
        event(status)


def probe():
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as s:
        s.settimeout(1)
        s.connect(SOCK)
        s.sendall(b'STATUS')
        x = json.loads(s.recv(65536))
        return x['busy'] is not False or bool(x.get('calib_active'))


def http_ok():
    c = http.client.HTTPConnection('127.0.0.1', 8080, timeout=1.5)
    try:
        c.request('GET', '/api/v2/ping')
        r = c.getresponse()
        return r.status == 200 and r.read(16).strip() == b'v2'
    except (OSError, http.client.HTTPException):
        return False
    finally:
        c.close()


def command(*args):
    return subprocess.run(['systemctl', *args], capture_output=True, text=True, timeout=4)


def fail_safe():
    """Invoked after engine processes exit. Never enable or clear a motor fault."""
    for pin in (129, 128):
        path = Path('/sys/class/gpio/gpio%d/value' % pin)
        try:
            path.write_text('0')
            if read(path) != '0':
                print('GPIO low not confirmed', pin, flush=True)
        except OSError as exc:
            print('GPIO off failed', exc, flush=True)
    # A clean service stop already runs worker cleanup. On abnormal exit match
    # SocketCanMotor.stop() for DM motor 1 on the dedicated can0 bus.
    if os.getenv('SERVICE_RESULT') == 'success' and not (RUN / 'force-disable').exists():
        return
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        bus.bind(('can0',))
        bus.settimeout(.08)
        for _ in range(3):
            for ident in (1, 0x101, 0x201, 0x301):
                try:
                    bus.send(struct.pack('=IB3x8s', ident, 8, b'\xff'*7+b'\xfd'))
                except OSError as exc:
                    print('disable send', exc, flush=True)
            end = time.monotonic() + .08
            while time.monotonic() < end:
                try:
                    ident, size, data = struct.unpack('=IB3x8s', bus.recv(16))
                except socket.timeout:
                    break
                if ident == 0 and size == 8 and data[0] == 1:
                    print('DM1 disabled feedback', flush=True)
                    return
        print('ALERT: DM1 disable NOT confirmed', flush=True)
        sys.exit(1)


def check_rps():
    dev = Path('/sys/class/net/eth1')
    if (dev / 'device/driver').resolve().name == 'r8125' and read(dev/'address') == '9a:71:d0:c1:c0:ff':
        Path(RPS).write_text('0\n')
        if read(RPS) not in ('0','00'):
            raise RuntimeError('eth1 RPS verification failed')


def watchdog():
    regs = dict(re.findall(r'(\w+) = (0x[\da-f]+)', read(REG)))
    return bool(int(regs.get('cr','0'), 16) & 1) and any(
        str(fd.resolve()) in ('/dev/watchdog','/dev/watchdog0')
        for fd in Path('/proc/1/fd').iterdir())


def alerts(x):
    out = []
    for name in ('engine','web','wdt','online'):
        if not x[name]:
            out.append(name)
    if x['mv'] < 4500 or x['mv'] > 21000:
        out.append('voltage')
    if x['temp'] < 0 or x['temp'] >= 80:
        out.append('temperature')
    if x['free_mb'] < 2048:
        out.append('storage')
    if x['ram_mb'] < 512:
        out.append('memory')
    if x['fs_errors']:
        out.append('ext4')
    if x['rps'] not in ('00', '0'):
        out.append('rps')
    if x['gpio'] not in ('0','1'):
        out.append('gpio')
    return out


class Voltage:
    """10 Hz ADC history in RAM. Persist a significant excursion immediately."""
    def __init__(self):
        self.buf = collections.deque(maxlen=600)
        self.lock = threading.Lock()
        self.last_event = -60
        self.last_step = None
        self.initial = 0

    def push(self, mv, now):
        with self.lock:
            self.buf.append((now, mv))
            if not self.initial and mv > 0:
                self.initial = mv
            before = self.initial
            if mv > 0:
                self.initial = mv
            if before and abs(mv-before) >= max(500,before//10) and now-self.last_event >= 60:
                self.last_event = now
                self.last_step = dict(up=round(now,2), before=before, after=mv)
                return dict(self.last_step, readings=list(self.buf)[-20:])

    def run(self):
        while True:
            try:
                info = self.push(int(read(VIN+'voltage_now'))//1000, time.monotonic())
                if info:
                    event('voltage_step', **info)
            except (OSError, ValueError):
                pass
            time.sleep(.1)

    def snapshot(self, now):
        with self.lock:
            if not self.buf or now-self.buf[-1][0] > 2:
                return dict(mv=0,min_mv=0,max_mv=0,step=self.last_step)
            values = [v for t,v in self.buf if now-t <= 60]
            return dict(mv=values[-1],min_mv=min(values),max_mv=max(values),step=self.last_step)


def sample(voltage):
    mem = re.search(r'MemAvailable:\s+(\d+)', read('/proc/meminfo'))
    st = os.statvfs(STATE)
    try:
        busy = probe()
    except (ValueError, OSError, KeyError, TypeError):
        busy = None
    return dict(stamp(), engine=busy is not None, busy=busy, web=http_ok(), wdt=watchdog(),
                online=read(VIN+'online') == '1', **voltage.snapshot(time.monotonic()),
                temp=round(max([int(read(p, '-1000')) for p in
                       Path('/sys/class/thermal').glob('thermal_zone*/temp')] or [-1000])/1000,1),
                ram_mb=int(mem[1])//1024, free_mb=st.f_bavail*st.f_frsize//1048576,
                load=float(read('/proc/loadavg').split()[0]),
                fs_errors=sum(int(read(p,'0')) for p in Path('/sys/fs/ext4').glob('mmcblk0p*/errors_count')),
                gpio=read('/sys/class/gpio/gpio129/value','?'), rps=read(RPS,'?'),
                links=[read('/sys/class/net/eth%d/carrier'%i,'?') for i in range(3)])


def notify():
    name = os.getenv('NOTIFY_SOCKET')
    if name:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.sendto(b'WATCHDOG=1', '\0'+name[1:] if name.startswith('@') else name)


def kernel_counts():
    # Read the kernel ring without consuming it for other readers.
    fd = os.open('/dev/kmsg', os.O_RDONLY | os.O_NONBLOCK)
    counts = collections.Counter()
    while True:
        for _ in range(8192):
            try:
                line = os.read(fd, 65536).decode(errors='replace').split(';',1)[-1]
            except BlockingIOError:
                break
            except BrokenPipeError:
                counts['overrun'] += 1
                continue
            for k, match in SIGNATURES.items():
                if match in line:
                    counts[k] += 1
        yield dict(counts)


def decide(x, failures, attempts, now):
    # Only automatic recovery of a persistently unresponsive service, not
    # a slow scan, camera error, low voltage or deliberately stopped unit.
    if now < 90 or len(attempts) >= 3 or (attempts and now-attempts[-1] < 90):
        return None
    if failures['engine'] >= 6:
        return ENGINE
    if failures['web'] >= 6 and x['busy'] is False and x['gpio']=='0':
        return WEB
    return None


def recover(unit, attempts):
    if command('is-active', unit).stdout.strip() != 'active':
        return
    if command('is-system-running').stdout.strip() not in ('running','degraded'):
        return
    try:
        busy = probe()
    except (ValueError, OSError, KeyError, TypeError):
        busy = None
    if unit == ENGINE:
        if busy is not None:
            return
        (RUN / 'force-disable').touch()
    elif busy is not False or read('/sys/class/gpio/gpio129/value') != '0' or http_ok():
        return
    attempts.append(int(time.monotonic()))
    save(RUN/'attempts.json', attempts)
    event('recovery_requested', unit=unit)
    result = command('--no-block','try-restart',unit)
    if result.returncode:
        event('recovery_failed', unit=unit, rc=result.returncode)


def monitor():
    boot()
    voltage = Voltage()
    thread = threading.Thread(target=voltage.run, daemon=True)
    thread.start()
    time.sleep(.15)
    wdt_time = command('show','-p','RuntimeWatchdogUSec','--value').stdout.strip()
    previous = load(STATE/'previous.json')
    last = {k:previous.get(k) for k in ('utc','synced','up','mv','temp','min_mv','max_mv','issues','busy')}
    attempts = load(RUN/'attempts.json') or []
    failures = {'web':0, 'engine':0}
    recent = collections.deque(maxlen=18)
    kernel = kernel_counts()
    issues = counts = None
    step = None
    next_save = 0
    while True:
        start = time.monotonic()
        try:
            if not thread.is_alive():
                raise RuntimeError('voltage sampler stopped')
            x = sample(voltage)
            recent.append([x['up'],x['mv'],x['temp'],x['ram_mb']])
            x.update(wdt_time=wdt_time, previous=classify(previous), last=last, kernel=next(kernel))
            x['issues'] = alerts(x)
            if any(s != '1' for s in x['links']):
                x['issues'].append('link')
            if x['step'] and start-x['step']['up'] < 60:
                x['issues'].append('step')
            for name in failures:
                failures[name] = 0 if x[name] else failures[name]+1
            attempts = [t for t in attempts if start-t < 900]
            x['restarts_15m'] = len(attempts)
            changed = issues != x['issues'] or counts != x['kernel']
            if changed:
                event('health', issues=x['issues'], kernel=x['kernel'], recent=list(recent))
            if step != x['step']:
                changed = True
            step, issues, counts = x['step'], x['issues'], x['kernel']
            save(RUN/'health.json', x)
            if start >= next_save or changed:
                try:
                    save(STATE/'current.json', dict(x,status='running',recent=list(recent)), True)
                    next_save = start+60
                except OSError as e:
                    print('checkpoint failed',e,flush=True)
            if x['engine'] and (RUN/'force-disable').exists():
                (RUN/'force-disable').unlink(missing_ok=True)
            unit = decide(x,failures,attempts,start)
            if unit:
                recover(unit, attempts)
            notify()
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            print('sample error',e,flush=True)
        time.sleep(max(.1, 5-(time.monotonic()-start)))


if __name__ == '__main__':
    {'monitor':monitor,'fail-safe':fail_safe,'rps':check_rps,
     'shutdown':lambda:mark('shutdown_requested'),
     'test-marker':lambda:mark('watchdog_test')}[sys.argv[1]]()
