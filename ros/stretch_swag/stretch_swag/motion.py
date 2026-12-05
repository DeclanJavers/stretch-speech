"""Base motion skills, closed-loop on odometry.

    go_to(x, y, stop_distance)   turn toward the goal, drive there (absolute position)
    turn_to(yaw)                 face an absolute heading
    turn(angle)                  turn by a relative angle (can exceed 180 deg, for spinning)
    drive_distance(d)            straight line (kept for the old demo node)

Every skill returns {success, reason}, publishes Twists continuously while moving
(the sim driver stops the base when they stop), and always ends with a zero Twist.

Interrupts: setting `driver.interrupt` makes the running skill stop and return
reason "interrupted" (used when perception spots someone mid-move).

Safety: `safety()` is called each step while driving forward; if it returns a reason
(someone within 0.6 m ahead), the base stops and waits; blocked for too long = failure.
"""

import bisect
import math
import threading
import time
from collections import deque
from typing import Callable

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

RATE_HZ = 20.0
ODOM_STALE_S = 1.0
CLEAR_S = 1.0        # after being blocked, the way must stay clear this long before driving on


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


NEAR_M = 0.25        # this close to the goal: stop steering, just creep along the current heading


def drive_command(dx: float, dy: float, yaw: float, stop_distance: float, tolerance: float,
                  max_v: float, max_w: float) -> tuple[float | None, float]:
    """(v, w) toward a goal dx, dy away (world frame) for a robot facing yaw; (None, 0) = arrived.

    Far away: turn toward the goal and drive. Near it: no more turning (steering at a goal a few
    cm away makes the robot circle it when it overshoots); creep forward or backward along the
    current heading until the goal is beside us (the remaining sideways error is small)."""
    dist = math.hypot(dx, dy) - stop_distance
    if dist <= tolerance:
        return None, 0.0
    if stop_distance == 0.0 and dist < NEAR_M:
        along = dx * math.cos(yaw) + dy * math.sin(yaw)          # signed distance ahead
        if abs(along) <= tolerance:
            return None, 0.0
        return math.copysign(clamp(0.8 * abs(along), 0.04, max_v), along), 0.0
    heading_err = wrap(math.atan2(dy, dx) - yaw)
    v = clamp(0.8 * dist, 0.05, max_v) if abs(heading_err) < 0.6 else 0.0
    return v, clamp(2.0 * heading_err, -max_w, max_w)


class BaseDriver:
    def __init__(self, node, cmd_vel_topic: str = "/stretch/cmd_vel", odom_topic: str = "/odom",
                 linear_speed: float = 0.3, angular_speed: float = 0.8,
                 safety: Callable[[], str | None] | None = None, blocked_timeout_s: float = 15.0,
                 dry_run: bool = False):
        self.node = node
        self.pub = node.create_publisher(Twist, cmd_vel_topic, 10)
        self.linear_speed, self.angular_speed = linear_speed, angular_speed
        self.safety = safety
        self.blocked_timeout_s = blocked_timeout_s
        self.dry_run = dry_run                # motion disabled: skills "succeed" without moving
        self.cancel = threading.Event()       # shutdown: abort everything
        self.interrupt = threading.Event()    # perception: stop the current move
        self._pose = None
        self._pose_t = 0.0
        self._lock = threading.Lock()
        self._yaws: deque[tuple[float, float]] = deque(maxlen=400)   # (odom stamp, yaw): the last ~10 s
        node.create_subscription(Odometry, odom_topic, self._on_odom, 10)

    # ---- odometry --------------------------------------------------------------
    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose
        with self._lock:
            self._pose = (p.position.x, p.position.y, yaw_of(p.orientation))
            self._pose_t = time.monotonic()
            self._yaws.append((msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, self._pose[2]))

    def yaw_at(self, stamp: float | None) -> float | None:
        """Which way the robot faced at `stamp` (ROS time, e.g. a camera image's), from the odometry
        history; None if that's not in the history (then the caller can only use the current yaw)."""
        with self._lock:
            hist = list(self._yaws)
        if stamp is None or len(hist) < 2 or not hist[0][0] - 0.05 <= stamp <= hist[-1][0] + 0.2:
            return None
        i = bisect.bisect_left([t for t, _ in hist], stamp)
        if i <= 0:
            return hist[0][1]
        if i >= len(hist):
            return hist[-1][1]
        (t0, y0), (t1, y1) = hist[i - 1], hist[i]
        f = (stamp - t0) / (t1 - t0) if t1 > t0 else 0.0
        return wrap(y0 + f * wrap(y1 - y0))

    def pose(self):
        """(x, y, yaw), or None if odometry is missing or stale."""
        with self._lock:
            if self._pose is None or time.monotonic() - self._pose_t > ODOM_STALE_S:
                return None
            return self._pose

    def wait_for_pose(self, timeout_s: float = 10.0):
        end = time.monotonic() + timeout_s
        while time.monotonic() < end and not self.cancel.is_set():
            p = self.pose()
            if p:
                return p
            time.sleep(0.1)
        return None

    # ---- skills ----------------------------------------------------------------
    def _publish(self, v: float, w: float) -> None:
        msg = Twist()
        msg.linear.x, msg.angular.z = float(v), float(w)
        self.pub.publish(msg)

    def velocity(self, v: float, w: float) -> None:
        """Drive at (v m/s, w rad/s) until the next call (the caller loops, checks safety, then stop())."""
        if not self.dry_run:
            self._publish(v, w)

    def _aborted(self):
        if self.cancel.is_set():
            return {"success": False, "reason": "cancelled"}
        if self.interrupt.is_set():
            return {"success": False, "reason": "interrupted"}
        return None

    def _dry(self) -> dict | None:
        if self.dry_run:
            time.sleep(1.0)
            return {"success": True, "reason": "motion disabled"}
        return None

    def turn_to(self, yaw: float, tolerance: float = 0.04, timeout_s: float = 30.0) -> dict:
        if (r := self._dry()):
            return r
        t0 = time.monotonic()
        try:
            while True:
                if (r := self._aborted()):
                    return r
                p = self.pose()
                if p is None:
                    return {"success": False, "reason": "no odometry"}
                err = wrap(yaw - p[2])
                if abs(err) < tolerance:
                    return {"success": True, "reason": ""}
                if time.monotonic() - t0 > timeout_s:
                    return {"success": False, "reason": "turn timeout"}
                w = clamp(2.0 * err, -self.angular_speed, self.angular_speed)
                if abs(w) < 0.15:
                    w = math.copysign(0.15, err)
                self._publish(0.0, w)
                time.sleep(1.0 / RATE_HZ)
        finally:
            self.stop()

    def spin(self, angle: float, speed: float, on_tick=None, timeout_s: float = 120.0) -> dict:
        """Turn `angle` (rad, sign = direction) smoothly at `speed` rad/s without stopping, calling
        on_tick() every cycle (head nodding). Eases in, and eases out when interrupted (a face)."""
        if (r := self._dry()):
            return r
        p = self.pose()
        if p is None:
            return {"success": False, "reason": "no odometry"}
        last, turned, t0, w = p[2], 0.0, time.monotonic(), 0.0
        target = math.copysign(abs(speed), angle)
        try:
            while True:
                if (r := self._aborted()):
                    for k in range(5, 0, -1):                 # ease to a stop over ~0.25 s
                        self._publish(0.0, w * k / 6)
                        time.sleep(1.0 / RATE_HZ)
                    return r
                p = self.pose()
                if p is not None:
                    turned += abs(wrap(p[2] - last))
                    last = p[2]
                if turned >= abs(angle) - 0.02:
                    return {"success": True, "reason": ""}
                if time.monotonic() - t0 > timeout_s:
                    return {"success": False, "reason": "turn timeout"}
                w += clamp(target - w, -0.05, 0.05)           # ease in (~0.5 s to full speed)
                self._publish(0.0, w)
                if on_tick:
                    on_tick()
                time.sleep(1.0 / RATE_HZ)
        finally:
            self.stop()

    def turn(self, angle: float, timeout_s: float = 60.0) -> dict:
        """Relative turn, tracking accumulated rotation (works past 180 deg)."""
        if (r := self._dry()):
            return r
        p = self.pose()
        if p is None:
            return {"success": False, "reason": "no odometry"}
        last, turned, t0 = p[2], 0.0, time.monotonic()
        w = math.copysign(self.angular_speed, angle)
        try:
            while True:
                if (r := self._aborted()):
                    return r
                p = self.pose()
                if p is not None:
                    turned += abs(wrap(p[2] - last))
                    last = p[2]
                if turned >= abs(angle) - 0.02:
                    return {"success": True, "reason": ""}
                if time.monotonic() - t0 > timeout_s:
                    return {"success": False, "reason": "turn timeout"}
                self._publish(0.0, w)
                time.sleep(1.0 / RATE_HZ)
        finally:
            self.stop()

    def go_to(self, x: float, y: float, stop_distance: float = 0.0, tolerance: float = 0.08,
              timeout_s: float = 120.0) -> dict:
        if (r := self._dry()):
            return r
        p = self.pose()
        if p is None:
            return {"success": False, "reason": "no odometry"}
        if math.hypot(x - p[0], y - p[1]) <= stop_distance + tolerance:
            return {"success": True, "reason": "already there"}
        r = self.turn_to(math.atan2(y - p[1], x - p[0]), tolerance=0.1)
        if not r["success"]:
            return r
        t0 = time.monotonic()
        blocked_since = clear_since = None
        last_reason = ""
        try:
            while True:
                if (r := self._aborted()):
                    return r
                p = self.pose()
                if p is None:
                    return {"success": False, "reason": "no odometry"}
                dx, dy = x - p[0], y - p[1]
                dist = math.hypot(dx, dy) - stop_distance
                if dist <= tolerance:
                    return {"success": True, "reason": ""}
                if time.monotonic() - t0 > timeout_s:
                    return {"success": False, "reason": "go_to timeout"}
                reason = self.safety() if self.safety else None
                now = time.monotonic()
                if reason or (blocked_since is not None and now - (clear_since or now) < CLEAR_S):
                    # Blocked, or not clear for long enough yet: a reading flickering at the edge of
                    # the safety distance must not make the robot inch forward (nor reset the timeout).
                    self._publish(0.0, 0.0)
                    if reason:
                        clear_since = None
                        last_reason = reason
                    else:
                        clear_since = clear_since or now
                    blocked_since = blocked_since or now
                    if now - blocked_since > self.blocked_timeout_s:
                        return {"success": False, "reason": f"blocked: {last_reason}"}
                    time.sleep(1.0 / RATE_HZ)
                    continue
                blocked_since = clear_since = None
                v, w = drive_command(dx, dy, p[2], stop_distance, tolerance, self.linear_speed, self.angular_speed)
                if v is None:
                    return {"success": True, "reason": ""}
                self._publish(v, w)
                time.sleep(1.0 / RATE_HZ)
        finally:
            self.stop()

    def drive_distance(self, distance_m: float, speed_mps: float | None = None) -> dict:
        """Straight line, relative (used by the old demo node)."""
        if (r := self._dry()):
            return r
        p = self.pose()
        if p is None:
            return {"success": False, "reason": "no odometry"}
        speed = math.copysign(abs(speed_mps or self.linear_speed), distance_m)
        start = p
        try:
            while True:
                if (r := self._aborted()):
                    return r
                p = self.pose()
                done = math.hypot(p[0] - start[0], p[1] - start[1]) if p else 0.0
                if done >= abs(distance_m):
                    return {"success": True, "reason": ""}
                # slow down over the last few cm (full speed to the end coasts past, then backs up)
                v = math.copysign(clamp(1.5 * (abs(distance_m) - done), 0.03, abs(speed)), speed)
                # hold the starting heading: a wheel slipping on the floor otherwise curves the
                # "straight" line by a few degrees (seen at the table: 7 deg over 30 cm)
                w = clamp(2.0 * wrap(start[2] - p[2]), -0.3, 0.3) if p else 0.0
                self._publish(v, w)
                time.sleep(1.0 / RATE_HZ)
        finally:
            self.stop()

    def stop(self) -> None:
        for _ in range(3):
            try:
                self._publish(0.0, 0.0)
            except Exception:  # noqa: BLE001 - context may be shutting down
                return
            time.sleep(0.02)
