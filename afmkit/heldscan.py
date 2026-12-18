"""
heldscan.py - runs one held scan and hands every finished line to a controller.

    def my_controller(line, history):        # line: the LineData just scanned; history: every line so far
        return {"gain": 40}                  # settings for the NEXT line (or None to keep them, or STOP to end)

    scan = HeldScan(twin, dict(points=64, lines=32, scan_rate=2, setpoint_ac=0.5, gain=20), my_controller, log=log)
    lines = scan.run()                       # list of LineData
    height = scan.image("Height")            # the whole image as numpy [line, point]

Simulated time stands still while the scan is held, so a controller may take its time (but must answer within
300 s, or the twin goes on by itself).  Network hiccups are retried; the scan resumes where it stopped.
"""
import time

import numpy as np
import requests

from afm_client import TwinError

STOP = "STOP"
NET_ERRORS = (requests.exceptions.RequestException, ConnectionError)

# limits of the scan settings (from twin.schema()); controllers' answers are clipped into them
LIMITS = dict(setpoint_ac=(0.01, 5.0), gain=(0.0, 100.0), drive_amp=(0.001, 2.0), scan_rate=(0.1, 10.0),
              drive_freq=(5000.0, 2.5e6))


def clip_settings(s):
    out = {}
    for k, v in (s or {}).items():
        if k in LIMITS and v is not None:
            lo, hi = LIMITS[k]
            v = float(min(max(float(v), lo), hi))
        out[k] = v
    return out


class LineData:
    """One scan line: number (scan order), row (its row in the image), data[channel][direction] (numpy),
    metrics (the twin's), setpoint_m (loop setpoint, metres), settings (the scan settings it was scanned with)."""

    def __init__(self, line, settings):
        self.number = line.number
        self.row = line.line
        self.data = line.data
        self.metrics = line.metrics or {}
        self.setpoint_m = float(line.setpoint) if line.setpoint else None
        self.settings = dict(settings)
        self.stats = {}          # filled by controllers (metrics.line_stats)
        # The line's setpoint field may hold the base setpoint when it is changed inside one image; recompute it from
        # the volts we actually sent, once the scan knows the nm-per-volt.

    def __repr__(self):
        return f"<LineData #{self.number} row {self.row} {self.settings}>"


class HeldScan:
    def __init__(self, twin, scan, controller=None, channels=("Height", "Amplitude", "Phase"), log=None,
                 invols=None, label="scan"):
        self.twin = twin
        self.scan = clip_settings(scan)
        self.controller = controller
        self.channels = list(channels)
        self.log = log
        self.invols = invols        # metres per volt; used to recompute each line's true setpoint
        self.label = label
        self.run_obj = None
        self.lines = []

    @property
    def run_id(self):
        return self.run_obj.id if self.run_obj else None

    def _start(self):
        for i in range(5):
            try:
                self.run_obj = self.twin.image(hold=True, **self.scan)
                return
            except NET_ERRORS:
                time.sleep(3 * (i + 1))
            except TwinError as e:
                # "one run per person at a time": wait for the previous one to finish
                if "running" in str(e).lower() or "busy" in str(e).lower() or "queue" in str(e).lower():
                    time.sleep(10)
                else:
                    raise
        raise RuntimeError("could not start the scan")

    def _send_next(self, changes, after):
        """Ask for the next line.  If the request is lost on the way, check whether the twin got it before resending,
        so a line is never skipped."""
        for i in range(4):
            try:
                self.run_obj.next(scan=changes)
                return True
            except requests.exceptions.ReadTimeout:
                return True            # the server got it; the line is being scanned
            except NET_ERRORS:
                time.sleep(2 * (i + 1))
                try:
                    st = self.run_obj.state()
                    if st.get("lines_done", 0) > after or not st.get("holding", True):
                        return True
                except NET_ERRORS:
                    pass
            except TwinError as e:
                if self.log:
                    self.log.note(f"next() refused: {e}")
                # e.g. the run already ended
                return False
        return False

    def run(self):
        """Scan until the image is done or the controller says STOP.  Returns the list of LineData."""
        self._start()
        total = int(self.scan.get("lines", 0)) or None
        now = dict(self.scan)
        after = 0
        failures = 0
        done = False
        t0 = time.time()
        while not done:
            try:
                for line in self.run_obj.lines(after=after, channels=self.channels):
                    after = line.number + 1
                    ld = LineData(line, now)
                    if self.invols and "setpoint_ac" in now:
                        ld.setpoint_m = float(now["setpoint_ac"]) * self.invols
                    self.lines.append(ld)
                    if total is None:
                        total = int(self.run_obj.state().get("lines", 0) or 0) or 10 ** 9
                    if after >= total:
                        done = True
                        break
                    answer = self.controller(ld, self.lines) if self.controller else None
                    if answer == STOP:
                        try:
                            self.run_obj.stop()
                        except (TwinError, *NET_ERRORS):
                            pass
                        done = True
                        break
                    changes = clip_settings(answer or {})
                    now.update(changes)
                    if self.log:
                        self.log.line(self.label, ld, changes)
                    if not self._send_next(changes, after):
                        done = True
                        break
                else:
                    done = True          # the generator ended: the run is over
            except NET_ERRORS as e:
                failures += 1
                if self.log:
                    self.log.note(f"network problem ({e.__class__.__name__}), resuming after line {after}")
                if failures > 8:
                    raise
                time.sleep(3 * failures)
            except TwinError as e:
                # a slow first line (AC55 at a low rate: about a minute of computing) can make the server answer
                # "no image lines" before the first line exists; wait for it
                if "no image lines" not in str(e) or after > 0:
                    raise
                failures += 1
                if failures > 30:
                    raise
                time.sleep(5)
        try:
            self.run_obj.wait(poll=1.0)
        except (TwinError, *NET_ERRORS):
            pass
        if self.log:
            self.log.note(f"{self.label}: {len(self.lines)} lines, run {self.run_id}, {time.time() - t0:.0f} s")
        return self.lines

    def image(self, channel="Height", direction="Trace"):
        for i in range(4):
            try:
                return self.run_obj.image(channel, direction)
            except NET_ERRORS:
                time.sleep(3 * (i + 1))
        return self.run_obj.image(channel, direction)

    def delete(self):
        try:
            self.run_obj.delete()
        except (TwinError, *NET_ERRORS):
            pass


def plain_scan(twin, scan, log=None, label="final"):
    """An ordinary (not held) image; waits for it.  Returns the Run."""
    run = twin.image(hold=False, **clip_settings(scan))
    t0 = time.time()
    while True:
        try:
            st = run.wait(poll=2.0)
            break
        except NET_ERRORS:
            time.sleep(5)
    if log:
        log.note(f"{label}: run {run.id} {st.get('status')} in {time.time() - t0:.0f} s")
    return run


def image_from_lines(lines, channel="Height", direction="Trace"):
    """Stack the lines of a held scan into an image [row, point] in row order."""
    rows = sorted(lines, key=lambda l: l.row)
    return np.array([np.asarray(l.data[channel][direction], float) for l in rows])
