"""The swag robot: state machine, conversation, perception and skills in one ROS 2 node.

See MASTER-PLAN.md for the state diagram and what triggers each transition.

    ros2 run stretch_swag robot --ros-args -p llm_url:=http://192.168.64.1:8081/v1

Topics
    in   /swag/heard   std_msgs/String JSON {"text": "a few words"}         streaming STT (or a cheat)
    in   /swag/faces   std_msgs/String JSON [face, ...]                      face cutouts with position
         face = {"embedding" | "image_jpeg_b64", "x", "y", "distance", "bearing"}
    in   /swag/obstacles std_msgs/String JSON [[x, y], ...]                  people positions (lidar stand-in)
    in   /odom         nav_msgs/Odometry
    out  /swag/say     std_msgs/String JSON {"text", "person_id", "duration_s", "final"}   to TTS
    out  /swag/state   std_msgs/String                                       current state name
    out  /swag/status  std_msgs/String JSON                                  state, target, held item, stock
    out  /stretch/cmd_vel geometry_msgs/Twist
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import signal
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rcl_interfaces.msg import ParameterDescriptor
from tf2_ros import Buffer, TransformException, TransformListener
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64, String
from visualization_msgs.msg import MarkerArray

from .core.conversation import Conversation
from .core.events import EventLog
from .core.face_client import FaceClient, FaceServiceError
from .core.llm import LLMClient, LLMError, Reply
from .core.prompt import GREETINGS, ITEM_WORDS
from .core.registry import Registry
from .core.states import InvalidTransition, RobotState, State, Trigger, next_state
from .core.geometry import arena_reach, free_distance_points, free_distance_scan, rotate, scan_obstacle
from .arm import Arm
from .keys import api_key
from .motion import BaseDriver, wrap, yaw_of
from .pick import READY, Picker
from .robot_io.locate import Locator


GAZE_PERIOD_S = 0.4         # how often the head corrects toward the face it's looking at
MAX_FACE_VIEWS = 15         # face embeddings kept per person (the face service keeps up to 20)


def cosine(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def parse_pairs(text: str) -> dict[str, int]:
    return {k.strip(): int(v) for k, v in (p.split(":") for p in text.split(",") if p.strip())}


def parse_floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",")]


class TopicSpeaker:
    """Publishes robot speech to /swag/say. A TTS node (or the cheat console) plays it.
    The duration is an estimate so the mic stays muted while the speech would play."""

    def __init__(self, node: Node, words_per_s: float = 2.7):
        self.node = node
        self.words_per_s = words_per_s
        self.pub = node.create_publisher(String, "/swag/say", 10)

    def say(self, text: str, person_id: str | None) -> float:
        duration = round(0.3 + len(text.split()) / self.words_per_s, 2)
        self.pub.publish(String(data=json.dumps({"text": text, "person_id": person_id,
                                                 "duration_s": duration, "final": False})))
        self.node.get_logger().info(f"\033[96mROBOT>\033[0m {text}")
        return duration

    def done(self, person_id: str | None) -> None:
        self.pub.publish(String(data=json.dumps({"text": "", "person_id": person_id,
                                                 "duration_s": 0.0, "final": True})))


class SwagRobot(Node):
    def __init__(self):
        super().__init__("swag_robot")
        p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        # hosted LLM (OpenRouter): llm_url https://openrouter.ai/api/v1, llm_model e.g. anthropic/claude-haiku-5.5;
        # the key: OPENROUTER_API_KEY, or the file ~/.config/stretch_swag/openrouter_key (kept out of git:
        # the repo is public, and keys pushed to GitHub get revoked)
        llm_url = p("llm_url", "http://192.168.64.1:8081/v1")
        key = api_key("openrouter") if "openrouter" in llm_url else ""
        if "openrouter" in llm_url and not key:
            self.get_logger().error("no OpenRouter key: put it in ~/.config/stretch_swag/openrouter_key")
        self.llm = LLMClient(llm_url, p("llm_model", "anthropic/claude-haiku-5.5"), api_key=key,
                             reasoning=p("llm_reasoning", ""))
        self.faces = FaceClient(p("face_url", "http://192.168.64.1:8100"))
        stock = parse_pairs(p("stock", "pen:5,shirt:5,plushie:5"))
        self.table = parse_floats(p("table", "0.0,0.0"))
        self.arena = parse_floats(p("arena", "1.0,-3.0,6.0,3.0"))           # xmin, ymin, xmax, ymax
        self.approach_range = float(p("approach_range", 2.5))
        self.standoff = float(p("standoff", 1.0))                            # stop this far from a person
        self.safety_distance = float(p("safety_distance", 0.6))
        self.tick_s = float(p("tick_s", 0.5))
        self.no_response_s = float(p("no_response_s", 20.0))
        self.still_there_s = float(p("still_there_s", 8.0))
        self.max_conversation_s = float(p("max_conversation_s", 180.0))
        self.search_timeout_s = float(p("search_timeout_s", 30.0))
        self.recall_s = float(p("recall_s", 10.0))
        self.no_new_people_s = float(p("no_new_people_s", 300.0))
        self.pickup_s = float(p("pickup_s", 4.0))
        self.pickup_success = float(p("pickup_success", 1.0))
        self.pickup_attempts = int(p("pickup_attempts", 3))
        self.max_fetch_failures = int(p("max_fetch_failures", 2))   # per person, then give up politely
        self.handover_s = float(p("handover_s", 3.0))
        self.giving_chat_s = float(p("giving_chat_s", 6.0))
        self.rng = random.Random(int(p("seed", 0)) or None)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_dir = pathlib.Path(p("log_dir", str(pathlib.Path.home() / ".ros" / "stretch_swag"))) / f"run-{stamp}"
        self.session = stamp

        self.robot = RobotState(state=State.LOOKING, since=time.time(), stock=stock)
        self.registry = Registry()
        self.log = EventLog(run_dir / "events.jsonl")
        self.speaker = TopicSpeaker(self)
        self.turn_note: str | None = None        # extra line for the LLM's system prompt, set per state
        self.turn_tools: list[str] = []           # tools the LLM may call right now
        self.conv = Conversation(self.llm, self.log, self.registry,
                                 lambda: (self.robot, self.turn_note, self.turn_tools), self.speaker,
                                 llm_log_path=run_dir / "llm.jsonl",
                                 min_pause_s=float(p("reply_pause_s", 0.5)),
                                 mute_while_speaking=bool(p("mute_while_speaking", True)))
        # Real robot: safety_source "scan" (the lidar). Simulation: "obstacles" (sim_people's positions).
        self.safety_source = p("safety_source", "obstacles")
        # Robot-forward angle in the lidar's frame. "tf" (default): read the lidar's mounting from
        # TF (Stretch's lidar is mounted rotated 180 deg). A number overrides it.
        yaw = self.declare_parameter("scan_yaw_offset", "tf", ParameterDescriptor(dynamic_typing=True)).value
        self.scan_yaw_fixed = None if str(yaw).strip().lower() == "tf" else float(yaw)
        self.scan_yaw_cache: dict[str, float] = {}
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.wander = bool(p("wander", True))                        # False: only spin in place while looking
        self.wander_min_m = float(p("wander_min_m", 0.8))            # each wander leg: this far ...
        self.wander_max_m = float(p("wander_max_m", 2.5))            # ... to this far
        self.look_step = math.radians(float(p("look_step_deg", 35.0)))   # head camera sees about +-21 deg
        self.look_pause_s = float(p("look_pause_s", 1.0))            # stand still and look after each move
        self.search_speed = float(p("search_speed", 0.35))         # rad/s: continuous spin while looking (~20 deg/s)
        self.nod_period = float(p("nod_period_s", 2.0))            # head waves level -> up -> level this often
        # head tilts to look at while turning to find people (rad, + = up): low for far/short people,
        # high for tall people up close. While walking up to / talking with someone it follows their face.
        self.look_tilts = parse_floats(p("look_tilts", "-0.05,0.3"))
        self.gaze = bool(p("gaze", True))
        self.close_enough_m = float(p("close_enough_m", 0.8))        # blocked this close to the table = arrived
        self.see_range = float(p("see_range", 6.0))                  # notice new faces up to this far ...
        self.talk_distance = float(p("talk_distance", 0.75))         # walk up until this close, then talk
        # a face counts only if it's in this many camera frames within confirm_window_s, at the same spot
        # (one frame of something face-like, e.g. a 0.6 score on a poster, isn't enough)
        self.confirm_frames = int(p("confirm_frames", 2))
        self.confirm_window_s = float(p("confirm_window_s", 1.2))   # face_detect runs at <= 5 Hz
        self.lost_s = float(p("lost_s", 1.0))                        # walking up: face gone this long = give up
        self.blocked_give_up_s = float(p("blocked_give_up_s", 1.5))  # walking up: blocked this long = give up
        self.ignored: list[tuple[float, float, float]] = []          # (x, y, until): spots to skip while looking
        self.motion_enabled = bool(p("motion_enabled", True))        # False: skills "succeed" without moving
        self.driver = BaseDriver(self, p("cmd_vel_topic", "/stretch/cmd_vel"), p("odom_topic", "/odom"),
                                 linear_speed=float(p("linear_speed", 0.3)),
                                 angular_speed=float(p("angular_speed", 0.8)), safety=self.safety_check,
                                 blocked_timeout_s=float(p("blocked_timeout_s", 8.0)), dry_run=not self.motion_enabled)
        self.shutdown = threading.Event()
        self.driver.docking = False                                   # True while lining up at the table
        self.docking_distance = float(p("docking_safety_distance", 0.15))
        self.near_table_m = float(p("near_table_m", 1.2))             # this close to the table spot: docking distance
        # Picking: "mock" (wait, configurable success rate) or "arm" (goodie bags in lanes, see pick.py)
        self.pick_mode = p("pick_mode", "mock")
        self.arm = Arm(self, dry_run=not self.motion_enabled, stop=self.shutdown)
        self.bags: tuple[float, list[dict]] = (0.0, [])               # latest /swag/bags (bag_detect)
        self.create_subscription(String, "/swag/bags", self.on_bags, 5)
        self.marker_obs: tuple[float, dict] = (0.0, {})              # latest lane markers seen (aruco_detect)
        self.locator = Locator(self)
        self.create_subscription(MarkerArray, "/swag/lane_markers", self.on_markers, 5)
        self.table_facing_pub = self.create_publisher(Float64, "/swag/table_facing", 1)
        self.picker = Picker(self, self.driver, self.arm, self.bags_in_base, self.markers_seen, {
            "table_dir": math.radians(float(p("table_dir_deg", 180.0))),
            "markers": parse_pairs(p("lane_markers", "pen:20,shirt:21,plushie:22")),
            "handle_top_m": float(p("handle_top_m", 0.78)),
            "marker_to_edge_m": float(p("marker_to_edge_m", 0.45)),
            "clearance_m": float(p("clearance_m", 0.24)),
            "first_slot_m": float(p("first_slot_m", 0.08)),
            "slot_pitch_m": float(p("slot_pitch_m", 0.13)),
            "slots": int(p("slots", 3)),
            "grip_depth_m": float(p("grip_depth_m", 0.04)),
            "grasp_offset_m": float(p("grasp_offset_m", 0.0)),
            "holding_above": float(p("holding_above", -0.12)),
        }, on_table=lambda yaw: self.table_facing_pub.publish(Float64(data=float(yaw))))
        self.create_timer(1.0, lambda: self.picker.facing is not None and self.table_facing_pub.publish(
            Float64(data=float(self.picker.facing))))
        self.get_logger().info(f"Logging to {run_dir}")

        self.flags_lock = threading.Lock()   # guards state changes vs. perception flags below
        self.detections: tuple[float, list[dict]] = (0.0, [])
        self.recent_frames: list[tuple[float, list[dict]]] = []   # the last few seconds of face frames
        self.obstacles: tuple[float, list[list[float]]] = (0.0, [])
        self.scan: tuple[float, LaserScan | None] = (0.0, None)
        self.candidate: tuple[dict, str | None] | None = None   # (face, known pid) found while looking
        self.found: dict | None = None                          # target's face found while searching
        self.last_view_t = 0.0
        self.last_gaze_t = 0.0
        self.walkup_views: list[dict] = []                        # the candidate's face, seen walking up
        self.last_new_person_t = time.time()
        self._warned: dict[str, float] = {}

        self.heard_turn = -1                                               # last finished turn (mic_node)
        self.create_subscription(String, "/swag/heard", self.on_heard, 50)
        self.create_subscription(String, "/swag/hearing", self.on_hearing, 50)   # streaming STT: words so far
        self.create_subscription(String, "/swag/faces", self.on_faces, 10)
        self.create_subscription(String, p("obstacles_topic", "/swag/obstacles"), self.on_obstacles, 10)
        self.create_subscription(LaserScan, p("scan_topic", "/scan_filtered"),
                                 lambda msg: setattr(self, "scan", (time.time(), msg)), qos_profile_sensor_data)
        self.state_pub = self.create_publisher(String, "/swag/state", 10)
        self.status_pub = self.create_publisher(String, "/swag/status", 10)
        self.create_timer(0.5, self.publish_status)
        self.registry_pub = self.create_publisher(String, "/swag/registry", 2)
        self.create_timer(1.0, self.publish_registry)

        self.threads = [threading.Thread(target=self.run, daemon=True),
                        threading.Thread(target=self.perception_loop, daemon=True)]
        for t in self.threads:
            t.start()

    # ---- helpers -----------------------------------------------------------------
    def warn_once(self, key: str, text: str, every_s: float = 10.0) -> None:
        if time.time() - self._warned.get(key, 0) > every_s:
            self._warned[key] = time.time()
            self.get_logger().warn(text)

    def log_once(self, key: str, text: str, every_s: float) -> None:
        if time.time() - self._warned.get(key, 0) > every_s:
            self._warned[key] = time.time()
            self.get_logger().info(text)

    def sleep(self, seconds: float) -> bool:
        """Returns False if shutting down."""
        return not self.shutdown.wait(seconds)

    def target(self):
        return self.registry.get(self.robot.target)

    def publish_status(self) -> None:
        person = self.target()
        self.state_pub.publish(String(data=self.robot.state.value))
        self.status_pub.publish(String(data=json.dumps({
            "state": self.robot.state.value, "target": self.robot.target,
            "target_name": person.name if person else None,
            "target_position": person.position if person else None,
            "held_item": self.robot.held_item, "stock": self.robot.stock,
            "speaking": self.conv.speaking})))

    def fire(self, trigger: Trigger) -> bool:
        if self.shutdown.is_set():
            return False
        old = self.robot.state
        try:
            new = next_state(old, trigger)
        except InvalidTransition as e:
            self.get_logger().error(str(e))
            self.log.append("note", self.robot.target, text=str(e))
            return False
        person = self.target()
        item = self.robot.held_item or (person.item if person else None)
        with self.flags_lock:
            self.robot.state, self.robot.since = new, time.time()
            self.candidate = self.found = None          # perception flags belong to one state
            self.driver.interrupt.clear()
        self.log.append("state", self.robot.target, state=new.value, prev=old.value,
                        trigger=trigger.value, item=item)
        self.get_logger().info(f"\033[93m{old.value} --{trigger.value}--> {new.value}\033[0m"
                               + (f"  [{person.id} {person.name or ''}]" if person else ""))
        self.publish_status()
        return True

    def face_of(self, det: dict) -> dict:
        return {k: det[k] for k in ("embedding", "image_jpeg_b64") if k in det}

    @staticmethod
    def remember_look(person, det: dict) -> None:
        """Keep the sharpest face picture (and the badge id) for the debug view."""
        if det.get("badge") is not None:
            person.badge = det["badge"]
        if det.get("thumb") and det.get("face_px", 0) >= person.thumb_px:
            person.thumb, person.thumb_px = det["thumb"], det.get("face_px", 0)

    def publish_registry(self) -> None:
        people = [{"id": q.id, "name": q.name, "item": q.item, "outcome": q.outcome, "badge": q.badge,
                   "thumb": q.thumb} for q in list(self.registry.people.values())]
        self.registry_pub.publish(String(data=json.dumps({
            "state": self.robot.state.value, "target": self.robot.target, "held_item": self.robot.held_item,
            "people": people})))

    def turn_toward(self, x: float, y: float) -> None:
        pose = self.driver.pose()
        if pose:
            self.driver.turn_to(math.atan2(y - pose[1], x - pose[0]))

    def wait_speech_done(self, limit_s: float = 8.0) -> None:
        end = time.time() + limit_s
        while self.conv.speaking and time.time() < end and self.sleep(0.1):
            pass

    # ---- inputs ------------------------------------------------------------------
    def on_heard(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            text = data.get("text", "")
            self.heard_turn = max(self.heard_turn, int(data.get("turn", -1)))
        except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
            text = msg.data
        self.conv.heard(text)

    def on_hearing(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            if int(data.get("turn", -1)) > self.heard_turn:     # not a late partial of a finished turn
                self.conv.hearing(data.get("text", ""))
        except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
            pass

    def on_faces(self, msg: String) -> None:
        try:
            now, dets = time.time(), json.loads(msg.data)
            self.detections = (now, dets)
            self.recent_frames = [f for f in self.recent_frames if now - f[0] < 3.0] + [(now, dets)]
        except json.JSONDecodeError:
            pass

    def on_obstacles(self, msg: String) -> None:
        try:
            self.obstacles = (time.time(), json.loads(msg.data))
        except json.JSONDecodeError:
            pass

    def scan_yaw_offset(self, frame: str) -> float | None:
        """Robot-forward angle in the lidar frame, from TF (cached: the mounting doesn't change)."""
        if self.scan_yaw_fixed is not None:
            return self.scan_yaw_fixed
        if frame not in self.scan_yaw_cache:
            try:
                t = self.tf.lookup_transform("base_link", frame, Time())
            except TransformException as e:
                self.warn_once("scan_tf", f"no transform base_link -> {frame} yet: {e}")
                return None
            self.scan_yaw_cache[frame] = -yaw_of(t.transform.rotation)
            self.get_logger().info(f"lidar frame '{frame}' is rotated {math.degrees(-self.scan_yaw_cache[frame]):.0f} deg "
                                   "from the base (from TF)")
        return self.scan_yaw_cache[frame]

    def on_bags(self, msg: String) -> None:
        try:
            m = json.loads(msg.data)
            self.bags = (m.get("stamp", time.time()), m.get("bags", []))
        except json.JSONDecodeError:
            pass

    def bags_in_base(self, item: str, since: float):
        """That item's bags in base_link [(x, y)], from an image taken after `since` (so not while
        the robot or head was still moving); None if there's no such image yet."""
        t, bags = self.bags
        if t < since:
            return None
        return [(b["x"], b["y"]) for b in bags if b["item"] == item]

    def on_markers(self, msg: MarkerArray) -> None:
        """Lane markers (aruco_detect): where each is in base_link and odom, and which way it faces."""
        seen, stamp = {}, None
        for mk in msg.markers:
            stamp = mk.header.stamp
            frame, pos, q = mk.header.frame_id, mk.pose.position, mk.pose.orientation
            point = (pos.x, pos.y, pos.z)
            base = self.locator.to_base(frame, point, stamp)
            odom = self.locator._lookup(self.locator.odom_frame, frame, stamp)
            if base is None or odom is None:
                continue
            tq = odom.transform.rotation
            nx, ny, _ = rotate((tq.x, tq.y, tq.z, tq.w), rotate((q.x, q.y, q.z, q.w), (0.0, 0.0, 1.0)))
            ox, oy, _ = self.locator._apply(odom, point)
            seen[mk.id] = {"base": (round(base[0], 4), round(base[1], 4)), "odom": (round(ox, 4), round(oy, 4)),
                           "facing": math.atan2(ny, nx)}
        if stamp is not None:
            self.marker_obs = (stamp.sec + stamp.nanosec * 1e-9, seen)

    def markers_seen(self, since: float):
        t, seen = self.marker_obs
        return seen if t >= since else None

    def near_table(self) -> bool:
        """Heading for (or at) the table and close to it: the table's legs are in the lidar's view
        there, so only stop for things right in front of the base (docking distance)."""
        if self.robot.state not in (State.TO_TABLE, State.PICKING_UP, State.RETURNING_ITEM, State.DONE):
            return False
        pose = self.driver.pose()
        return pose is not None and math.hypot(pose[0] - self.table[0], pose[1] - self.table[1]) < self.near_table_m

    def safety_check(self) -> str | None:
        """Something within safety_distance in front of the base? Called every step while driving."""
        stop_at = self.docking_distance if (self.driver.docking or self.near_table()) else self.safety_distance
        if self.safety_source == "scan":
            t, scan = self.scan
            if scan is None or time.time() - t > 0.5:
                return "no recent lidar scan"              # can't see: don't drive
            offset = self.scan_yaw_offset(scan.header.frame_id)
            if offset is None:
                return "lidar mounting unknown (no TF yet)"     # can't tell front from back: don't drive
            d = scan_obstacle(scan.ranges, scan.angle_min, scan.angle_increment, stop_at,
                              yaw_offset=offset, min_range=max(scan.range_min, 0.15))
            return f"obstacle {d:.2f} m ahead (lidar)" if d is not None else None
        t, points = self.obstacles                          # simulation: sim_people's positions
        pose = self.driver.pose()
        if not pose or time.time() - t > 1.0:
            return None
        for x, y in points:
            d = math.hypot(x - pose[0], y - pose[1])
            if d < stop_at and abs(wrap(math.atan2(y - pose[1], x - pose[0]) - pose[2])) < 1.2:
                return f"person {d:.2f} m ahead"
        return None

    # ---- perception worker: identify / verify / register faces --------------------
    def set_flag(self, state: State, name: str, value) -> None:
        """Set candidate/found and interrupt the current move, unless the state changed meanwhile."""
        with self.flags_lock:
            if self.robot.state == state and getattr(self, name) is None:
                setattr(self, name, value)
                self.driver.interrupt.set()

    def frames_with(self, det: dict) -> int:
        """In how many recent camera frames (confirm_window_s) a face was at det's spot."""
        now = time.time()
        return sum(1 for t, dets in self.recent_frames if now - t < self.confirm_window_s and
                   any(math.hypot(d["x"] - det["x"], d["y"] - det["y"]) < 0.4 for d in dets))

    def perception_loop(self) -> None:
        while not self.shutdown.is_set():
            self.sleep(0.25)
            t, dets = self.detections
            if time.time() - t > 0.6 or not dets:
                continue
            state = self.robot.state
            try:
                if state in (State.LOOKING, State.DONE) and self.candidate is None and self.robot.items_in_stock():
                    for det in sorted(dets, key=lambda d: d["distance"]):
                        if det["distance"] > self.see_range or self.is_ignored(det["x"], det["y"]):
                            continue
                        frames = self.frames_with(det)
                        if frames < self.confirm_frames:
                            self.log_once("unconfirmed", f"face? score {det.get('score', 0):.2f} at "
                                          f"{det['distance']:.2f} m ({det.get('by', '?')}) in {frames} frame(s) "
                                          f"so far: waiting for {self.confirm_frames}", 1.0)
                            continue
                        pid, _ = self.faces.identify(self.face_of(det))
                        person = self.registry.get(pid)
                        if pid is None or (person and person.outcome == "missed"):
                            self.get_logger().info(
                                f"candidate: score {det.get('score', 0):.2f} at {det['distance']:.2f} m "
                                f"({det.get('by', '?')}; size says {det.get('by_size', 0):.2f} m), "
                                f"bearing {math.degrees(det.get('bearing', 0)):+.0f} deg, at ({det['x']:.2f}, "
                                f"{det['y']:.2f}), {frames} frames, {'known as ' + pid if pid else 'new face'}")
                            self.walkup_views = [det]
                            self.set_flag(state, "candidate", (det, pid))
                            break
                elif state == State.SEARCHING and self.found is None and self.robot.target:
                    for det in dets:
                        if det["distance"] <= self.approach_range + 1.0:
                            match, score = self.faces.verify(self.robot.target, self.face_of(det))
                            self.log_once("verify", f"verify {self.robot.target}: score {score:.2f} "
                                          f"at {det['distance']:.1f} m -> {'match' if match else 'no match'}", 2.0)
                            if match:
                                self.set_flag(state, "found", det)
                                break
                elif state in (State.LOOKING, State.DONE) and self.candidate is not None:
                    # Walking up to someone new: keep their face from each distance on the way
                    # (registered with them once they're confirmed up close, in take_candidate).
                    target = self.candidate[0]
                    near = [d for d in dets if math.hypot(d["x"] - target["x"], d["y"] - target["y"]) < 0.8]
                    if near and time.time() - self.last_view_t > 0.7:
                        self.walkup_views.append(min(near, key=lambda d: d["distance"]))
                        self.last_view_t = time.time()
                elif state in (State.TALKING, State.GIVING) and self.robot.target:
                    # Add views of the person we're talking to (the closest face roughly ahead): over
                    # a conversation they turn, lean, step back, so later they're recognized from
                    # other angles and distances too. The face service skips near-duplicates.
                    person = self.target()
                    close = [d for d in dets if d["distance"] < 3.0 and abs(d.get("bearing", 0)) < 0.7]
                    if person and close and person.face_views < MAX_FACE_VIEWS and time.time() - self.last_view_t > 1.0:
                        det = min(close, key=lambda d: d["distance"])
                        person.face_views = self.faces.register(person.id, self.face_of(det))
                        self.remember_look(person, det)
                        self.last_view_t = time.time()
            except FaceServiceError as e:
                self.warn_once("faces", f"face service: {e}")
            self.follow_face(state, dets)

    def follow_face(self, state: State, dets: list[dict]) -> None:
        """Look people in the eye: tilt (and while talking, pan) the head toward the face we care
        about, so it sits in the middle of the image (tall people up close are near the top edge
        otherwise, seen from below, and recognized badly)."""
        if not self.gaze or not self.motion_enabled or time.time() - self.last_gaze_t < GAZE_PERIOD_S:
            return
        det = None
        if state in (State.LOOKING, State.DONE) and self.candidate is not None:
            target = self.candidate[0]
            near = [d for d in dets if math.hypot(d["x"] - target["x"], d["y"] - target["y"]) < 0.8]
            det = min(near, key=lambda d: d["distance"]) if near else None
        elif state in (State.TALKING, State.GIVING) and self.robot.target:
            close = [d for d in dets if d["distance"] < 3.0 and abs(d.get("bearing", 0)) < 1.2]
            det = min(close, key=lambda d: d["distance"]) if close else None
        if det is None or "elev" not in det:
            return
        tilt, pan = self.arm.position("head_tilt"), self.arm.position("head_pan")
        if tilt is None or pan is None:
            return
        move = {}
        # small, frequent corrections (not big jumps once a second): the head glides after the face
        if abs(det["elev"]) > 0.05:
            move["head_tilt"] = min(0.5, max(-0.6, tilt + 0.7 * det["elev"]))
        if state in (State.TALKING, State.GIVING) and abs(det["bearing"] - pan) > 0.08:   # base stands still
            move["head_pan"] = min(0.9, max(-0.9, pan + 0.7 * (det["bearing"] - pan)))
        if move:
            self.arm.nudge(duration_s=GAZE_PERIOD_S, **move)
            self.last_gaze_t = time.time()

    def head_home(self, tilt: float | None = None) -> None:
        """Head straight ahead (at `tilt`, default the first look tilt), without waiting."""
        if self.motion_enabled:
            self.arm.nudge(head_pan=0.0, head_tilt=self.look_tilts[0] if tilt is None else tilt)

    def sweep(self, angle: float, on_tick=None) -> dict:
        """Spin `angle` smoothly while the head nods between the look tilts: no stop-and-look."""
        tilts, swing = (max(self.look_tilts), min(self.look_tilts)), self.nod_period / 2
        state = {"next": 0.0, "i": 0}

        def tick():
            # Stretch's driver runs single-point head goals in navigation mode (multi-point ones are
            # refused), so alternate up / down targets, each a half-period long: a smooth, continuous nod.
            if time.time() >= state["next"]:
                self.arm.nudge(duration_s=swing, head_pan=0.0, head_tilt=tilts[state["i"] % 2])
                state["i"] += 1
                state["next"] = time.time() + swing
            if on_tick:
                on_tick()
        r = self.driver.spin(angle, self.search_speed, tick)
        self.head_home()
        return r

    def look_around_here(self) -> None:
        """Stand still and look low, then high (tall people up close sit above the camera's view)."""
        for tilt in self.look_tilts:
            if self.candidate:
                return
            self.head_home(tilt)
            if not self.sleep(max(0.7, self.look_pause_s / len(self.look_tilts)) + 0.4):
                return

    # ---- the state machine ---------------------------------------------------------
    def run(self) -> None:
        try:
            if self.motion_enabled and self.driver.wait_for_pose(30.0) is None:
                self.get_logger().error("No odometry on /odom after 30 s. Is the sim (or fake_base) running?")
            for name, check in (("LLM", self.llm.health), ("face service", self.faces.health)):
                try:
                    self.get_logger().info(f"{name} OK: {check()}")
                except (LLMError, FaceServiceError) as e:
                    self.get_logger().warn(f"{name} not reachable yet: {e}")
            try:
                self.faces.reset(self.session)
            except FaceServiceError:
                pass
            if self.pick_mode == "arm":                      # arm up and in, gripper down: clear of tables
                r = self.arm.move(**READY, head_pan=0.0, head_tilt=-0.1)
                self.get_logger().info(f"arm ready pose: {r['reason'] or 'ok'}")
            self.log.append("state", None, state=self.robot.state.value, prev=None, trigger="start")
            handlers = {
                State.LOOKING: self.do_looking, State.TALKING: self.do_talking,
                State.TO_TABLE: self.do_to_table, State.PICKING_UP: self.do_picking_up,
                State.TO_PERSON: self.do_to_person, State.SEARCHING: self.do_searching,
                State.GIVING: self.do_giving, State.RETURNING_ITEM: self.do_returning_item,
                State.DONE: self.do_done,
            }
            while not self.shutdown.is_set():
                handlers[self.robot.state]()
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"state machine crashed: {e!r}")
            self.log.append("note", None, text=f"crash: {e!r}")
            raise
        finally:
            self.driver.stop()

    def take_candidate(self) -> None:
        """A face worth talking to was found: register them (if new) and turn to face them."""
        det, known = self.candidate              # stays set until fire() clears it
        self.driver.interrupt.clear()
        self.walkup_views = [v for v in self.walkup_views if v is not det]
        if known:
            person = self.registry.get(known)
        else:
            person = self.registry.new(time.time())
            try:
                person.face_views = self.faces.register(person.id, self.face_of(det))
                # plus their face as seen walking up (farther away, other angles), if it's clearly them
                for view in self.walkup_views[-8:]:
                    if cosine(view["embedding"], det["embedding"]) > 0.5:
                        person.face_views = self.faces.register(person.id, self.face_of(view))
            except (FaceServiceError, KeyError) as e:
                self.warn_once("faces", f"register failed: {e}")
            self.log.append("person", person.id, change="registered", views=person.face_views)
        self.walkup_views = []
        person.position = (det["x"], det["y"])
        self.remember_look(person, det)
        self.robot.target = person.id
        self.last_new_person_t = time.time()
        pose = self.driver.pose()
        bearing = self.bearing_now(det)
        if pose and abs(bearing) > 0.25:                          # well off-centre: face them
            self.driver.turn_to(pose[2] + bearing)
        self.fire(Trigger.NEW_PERSON)

    def do_looking(self) -> None:
        """Look for someone new: turn in place one camera-width at a time. The moment a new face
        shows up (even far away) walk straight toward it, then talk. After a full turn with
        nobody new, wander to an open spot (if allowed) and look again."""
        if not self.robot.items_in_stock():
            self.fire(Trigger.OUT_OF_STOCK)
            return
        self.candidate = None
        self.driver.interrupt.clear()
        looking_since, turned = time.time(), 0.0
        while not self.shutdown.is_set():
            if self.candidate:
                if self.approach_candidate():
                    return
                turned = 0.0
                continue
            if time.time() - looking_since > self.no_new_people_s:    # time spent looking, not fetching
                self.fire(Trigger.NO_NEW_PEOPLE)
                return
            pose = self.driver.pose()
            if not (self.wander and pose and turned >= 2 * math.pi - 0.01):
                self.sweep(2 * math.pi)                              # one smooth full turn, nodding
                turned += 2 * math.pi
                continue
            if self.wander and pose and turned >= 2 * math.pi - 0.01:
                heading, distance = self.pick_wander_target(pose)
                turned = 0.0
            else:
                heading, distance = (pose[2] if pose else 0.0) + self.look_step, 0.0
                turned += self.look_step
            if pose and distance:
                self.log_once("wander", f"nobody new around: turn {math.degrees(wrap(heading - pose[2])):+.0f} deg, "
                              f"drive {distance:.1f} m", 0.0)
            self.driver.turn_to(heading)
            if self.candidate:
                continue
            if distance and pose:
                p = self.driver.pose() or pose
                self.driver.go_to(p[0] + distance * math.cos(heading), p[1] + distance * math.sin(heading))
                if self.candidate:
                    continue
            self.look_around_here()

    def is_ignored(self, x: float, y: float) -> bool:
        now = time.time()
        self.ignored = [z for z in self.ignored if z[2] > now]
        return any(math.hypot(x - zx, y - zy) < 0.8 for zx, zy, _ in self.ignored)

    def approach_candidate(self) -> bool:
        """The simple rule: a new face in view -> drive forward, steering by where the face is in the
        latest camera frame (robot-relative, so no odometry / map positions that go stale while the
        robot was still spinning), and talk once it's within talk_distance. Face out of view for
        lost_s, or something in the way short of them -> back to looking (True = talking now)."""
        det, known = self.candidate
        self.driver.interrupt.clear()
        stamp = det.get("stamp")
        self.get_logger().info(f"new face {det['distance']:.2f} m ahead: {math.degrees(det['bearing']):+.0f} deg in "
                               f"the photo" + (f" taken {self.get_clock().now().nanoseconds * 1e-9 - stamp:.2f} s ago"
                                               if stamp else "")
                               + f", {math.degrees(self.bearing_now(det)):+.0f} deg from where the robot points now: "
                               "walking forward")
        last_seen, blocked_since, last_log = time.time(), None, 0.0
        try:
            while not self.shutdown.is_set() and self.motion_enabled:
                now = time.time()
                face = self.same_face(det)
                if face is not None:
                    det, last_seen = face, now
                    self.candidate = (det, known)          # gaze + walk-up views follow it
                elif now - last_seen > self.lost_s:
                    self.get_logger().info(f"lost the face ({now - last_seen:.1f} s out of view): looking again")
                    self.candidate = None
                    return False
                if det["distance"] <= self.talk_distance:
                    self.get_logger().info(f"face at {det['distance']:.2f} m: close enough")
                    break
                reason = self.safety_check()
                if reason:
                    self.driver.stop()
                    if det["distance"] <= self.talk_distance + 0.35:
                        self.get_logger().info(f"{reason}, face at {det['distance']:.2f} m: that's them, close enough")
                        break
                    blocked_since = blocked_since or now
                    if now - blocked_since > self.blocked_give_up_s:
                        self.get_logger().info(f"{reason} with the face still {det['distance']:.2f} m away: "
                                               "skipping them for now, looking again")
                        self.ignored.append((det["x"], det["y"], time.time() + 30.0))
                        self.candidate = None
                        return False
                    self.sleep(0.05)
                    continue
                blocked_since = None
                bearing = self.bearing_now(det)       # out of view for a moment: still toward where it last was
                w = max(-0.4, min(0.4, 1.0 * bearing))
                ahead = det["distance"] - self.talk_distance
                v = 0.0 if abs(bearing) > 0.5 else max(0.05, min(self.driver.linear_speed, 0.6 * ahead))
                self.driver.velocity(v, w)
                if now - last_log > 1.0:
                    last_log = now
                    self.get_logger().info(f"  walking: face {det['distance']:.2f} m, bearing "
                                           f"{math.degrees(bearing):+.0f} deg -> v {v:.2f} m/s, w {w:+.2f} rad/s")
                self.sleep(0.05)
        finally:
            self.driver.stop()
        # up close: who is it really?
        try:
            known, _ = self.faces.identify(self.face_of(det))
        except FaceServiceError as e:
            self.warn_once("faces", f"face service: {e}")
        person = self.registry.get(known) if known else None
        if person and person.outcome != "missed":
            self.get_logger().info(f"up close it's {person.id} ({person.label()}), already met: looking elsewhere")
            self.ignored.append((det["x"], det["y"], time.time() + 120.0))
            self.candidate = None
            return False
        self.candidate = (det, known)
        self.take_candidate()
        return True

    def bearing_now(self, det: dict) -> float:
        """Where the face is now, relative to the robot's nose (rad, + = left): its bearing in the
        photo, minus however far the robot has turned since that photo was taken (the image's
        timestamp vs. the odometry history). Spinning at 20 deg/s, a face that took 0.5 s to
        notice is otherwise ~10 deg off."""
        pose = self.driver.pose()
        then = self.driver.yaw_at(det.get("stamp"))
        if pose is None or then is None:
            self.warn_once("stamp", "can't line up face photos with odometry (camera and odom clocks differ?): "
                                    "steering by the bearing in the photo")
            return det["bearing"]
        return wrap(then + det["bearing"] - pose[2])

    def same_face(self, det: dict) -> dict | None:
        """The face in the latest camera frame that is `det` (closest to it, robot-relative), or None."""
        t, dets = self.detections
        if time.time() - t > 0.6:
            return None
        b = self.bearing_now(det)
        px, py = det["distance"] * math.cos(b), det["distance"] * math.sin(b)
        best, best_d = None, 0.5
        for d in dets:
            bd = self.bearing_now(d)
            dx = d["distance"] * math.cos(bd) - px
            dy = d["distance"] * math.sin(bd) - py
            if math.hypot(dx, dy) < best_d:
                best, best_d = d, math.hypot(dx, dy)
        return best

    def go_to_around(self, x: float, y: float, stop_distance: float = 0.0, detours: int = 4) -> dict:
        """go_to, but when something stays in the way (someone standing between the robot and the
        goal), step aside toward the more open side and try again."""
        r = {"success": False, "reason": ""}
        for k in range(detours + 1):
            r = self.driver.go_to(x, y, stop_distance=stop_distance)
            if r["success"] or not r["reason"].startswith("blocked") or k == detours:
                return r
            pose = self.driver.pose()
            if pose is None:
                return r
            toward = math.atan2(y - pose[1], x - pose[0])
            options = [toward + math.radians(a) for a in (60, -60, 100, -100)]
            heading = max(options, key=lambda h: min(self.free_distance(pose, h), 1.5) - 0.1 * options.index(h))
            if self.free_distance(pose, heading) < 1.0:
                return r
            self.get_logger().info(f"blocked on the way: stepping aside ({math.degrees(wrap(heading - toward)):+.0f} deg)")
            self.driver.go_to(pose[0] + 0.7 * math.cos(heading), pose[1] + 0.7 * math.sin(heading))
        return r

    def free_distance(self, pose, heading: float) -> float:
        """Open space ahead along `heading` (lidar in the real robot, sim_people's positions otherwise)."""
        if self.safety_source == "scan":
            t, scan = self.scan
            offset = self.scan_yaw_offset(scan.header.frame_id) if scan else None
            if scan is None or offset is None or time.time() - t > 1.0:
                return 0.0
            return free_distance_scan(scan.ranges, scan.angle_min, scan.angle_increment, wrap(heading - pose[2]),
                                      yaw_offset=offset, min_range=max(scan.range_min, 0.15))
        return free_distance_points(self.obstacles[1], pose[:2], heading)

    def pick_wander_target(self, pose) -> tuple[float, float]:
        """A random turn (40-180 deg either way) toward a spot that is open and inside the arena."""
        margin = self.safety_distance + 0.3
        for _ in range(24):
            heading = pose[2] + self.rng.choice((-1, 1)) * self.rng.uniform(math.radians(40), math.pi)
            reach = min(self.free_distance(pose, heading) - margin, arena_reach(pose[:2], heading, self.arena),
                        self.wander_max_m)
            if reach >= self.wander_min_m:
                return heading, self.rng.uniform(self.wander_min_m, reach)
        return pose[2] + self.look_step, 0.0                  # boxed in: just turn and look

    def handle_reply(self, reply: Reply | None) -> bool:
        """Turn the LLM's tool call (if any) into a transition. Returns True if the state changed."""
        if not reply or reply.tool not in ("fetch_item", "end_conversation"):
            return False
        person = self.target()
        self.wait_speech_done()
        self.conv.stop()
        if reply.tool == "fetch_item":                   # item already checked against stock by the engine
            person.item, person.outcome = reply.args["item"], "waiting"
            self.log.append("person", person.id, change="outcome", outcome="waiting", item=person.item)
            return self.fire(Trigger.REQUEST_ITEM)
        declined = reply.args.get("reason", "declined") == "declined"
        person.outcome = "declined" if declined else "ended"
        self.log.append("person", person.id, change="outcome", outcome=person.outcome)
        self.robot.target = None
        return self.fire(Trigger.DECLINE if declined else Trigger.END)

    def do_talking(self) -> None:
        person = self.target()
        item_word = ITEM_WORDS.get(person.item, person.item)
        self.turn_tools = ["say_to_visitor", "fetch_item", "wait_for_visitor", "end_conversation"]
        self.turn_note = None
        self.conv.start(person.id)
        if person.outcome == "waiting" and self.robot.held_item is None:
            # Back from a failed fetch (the fetch_item result says what went wrong).
            if person.fetch_failures >= self.max_fetch_failures:
                self.turn_note, self.turn_tools = (f"Picking things up keeps failing, so you can't give {person.label()} "
                                                   f"anything right now. Apologize and say goodbye."), ["say_to_visitor"]
                self.conv.respond()
                self.wait_speech_done()
                self.conv.stop()
                person.outcome = "ended"
                self.log.append("person", person.id, change="outcome", outcome="ended", reason="pickup kept failing")
                self.robot.target = None
                self.fire(Trigger.END)
                return
            self.turn_note = (f"You don't have the {item_word}: picking it up failed. Apologize to {person.label()} "
                              f"and ask if they'd like something else instead.")
            person.item = None
            first = self.conv.respond()
        elif person.outcome == "missed":
            # A fixed opener (like GREETINGS): asking the LLM to open, with only its own earlier
            # call-outs in the chat and nothing new from the visitor, made it say goodbye.
            hello = f"{person.name}, there you are!" if person.name else "Hi again!"
            self.conv.say(f"{hello} Do you still want the {item_word}?")
            first = None
        else:
            self.conv.say(self.rng.choice(GREETINGS))
            first = None
        resumed = person.outcome in ("waiting", "missed")
        person.outcome = "talking"
        if self.handle_reply(first):
            return
        self.turn_note = None
        started, asked_still_there = time.time(), False
        while self.robot.state == State.TALKING and self.sleep(self.tick_s):
            if self.handle_reply(self.conv.tick()):
                return
            silent = self.conv.unanswered_for()
            if silent > self.still_there_s and not asked_still_there:
                asked_still_there = True
                self.conv.say("Are you still there?")
                continue
            had_reply = any(e.kind == "heard" and e.person_id == person.id for e in self.log.snapshot())
            if silent > self.no_response_s or self.conv.failures >= 5 \
                    or time.time() - started > self.max_conversation_s:
                self.conv.stop()
                person.outcome = "ended" if had_reply or resumed else "no_response"
                self.log.append("person", person.id, change="outcome", outcome=person.outcome)
                self.robot.target = None
                self.fire(Trigger.END if had_reply or resumed else Trigger.NO_RESPONSE)
                return

    def do_to_table(self) -> None:
        self.head_home()
        for attempt in range(1, 100):
            self.driver.interrupt.clear()
            r = self.go_to_around(*self.table)
            self.log.append("skill", self.robot.target, skill="drive to table", attempt=attempt, **r)
            if r["success"] or self.shutdown.is_set():
                break
            pose = self.driver.pose()
            if pose and math.hypot(pose[0] - self.table[0], pose[1] - self.table[1]) < self.close_enough_m:
                break                                    # blocked or stuck, but we're at the table
            self.sleep(2.0)
        self.fire(Trigger.ARRIVED)

    def do_picking_up(self) -> None:
        person = self.target()
        item = person.item
        for attempt in range(1, self.pickup_attempts + 1):
            if self.pick_mode == "arm":
                r = self.picker.pick(item)
                ok, reason = r["success"] and self.robot.stock.get(item, 0) > 0, r["reason"]
            else:
                if not self.sleep(self.pickup_s):               # mocked grasp
                    return
                ok = self.rng.random() < self.pickup_success and self.robot.stock.get(item, 0) > 0
                reason = "" if ok else "grasp failed"
            self.log.append("skill", person.id, skill="pickup", attempt=attempt, success=ok, reason=reason)
            if self.shutdown.is_set():
                return
            if ok:
                self.robot.held_item = item
                self.robot.stock[item] -= 1
                self.fire(Trigger.PICKED_UP)
                return
        person.fetch_failures += 1
        self.fire(Trigger.PICKUP_GAVE_UP)

    def do_to_person(self) -> None:
        self.head_home()
        person = self.target()
        x, y = person.position
        for attempt in range(1, 4):
            self.driver.interrupt.clear()
            r = self.go_to_around(x, y, stop_distance=self.standoff)
            self.log.append("skill", person.id, skill="drive to person", attempt=attempt, **r)
            if r["success"] or self.shutdown.is_set():
                break
        self.fire(Trigger.ARRIVED)

    def do_searching(self) -> None:
        person = self.target()
        self.found = None
        self.driver.interrupt.clear()
        self.conv.start(person.id)
        held = ITEM_WORDS.get(self.robot.held_item)
        call = (f"{person.name}? " if person.name else "Hello? ") + (f"I have your {held}!" if held else "I'm back!")
        self.conv.say(call, aside=True)
        deadline, last_call = time.time() + self.search_timeout_s, time.time()
        last_call = [last_call]

        def recall():
            if time.time() - last_call[0] > self.recall_s:
                self.conv.say(call, aside=True)
                last_call[0] = time.time()
        while self.found is None and time.time() < deadline and not self.shutdown.is_set():
            r = self.sweep(2 * math.pi, recall)                      # smooth turn, nodding, calling their name
            if self.found:
                break
            self.driver.interrupt.clear()
            if r["reason"] in ("cancelled", "no odometry", "motion disabled") and not self.sleep(1.0):
                break
        self.conv.stop()
        holding = self.robot.held_item is not None
        if self.found:
            det = self.found                         # stays set until fire() clears it
            self.driver.interrupt.clear()
            person.position = (det["x"], det["y"])
            if det["distance"] > self.standoff + 0.3:          # they moved: walk up to them first
                r = self.driver.go_to(det["x"], det["y"], stop_distance=self.standoff)
                self.log.append("skill", person.id, skill="drive to person", **r)
            self.turn_toward(det["x"], det["y"])
            self.fire(Trigger.TARGET_FOUND if holding else Trigger.TARGET_FOUND_NO_ITEM)
            return
        person.outcome = "missed"
        self.log.append("person", person.id, change="outcome", outcome="missed")
        if holding:
            self.fire(Trigger.TARGET_NOT_FOUND)                # keep target: the item is theirs
        else:
            self.robot.target = None
            self.fire(Trigger.TARGET_NOT_FOUND_NO_ITEM)

    def do_giving(self) -> None:
        person = self.target()
        item = self.robot.held_item
        self.conv.start(person.id)
        self.turn_note, self.turn_tools = f"Hand them the {ITEM_WORDS.get(item, item)}.", ["say_to_visitor"]
        self.conv.respond()
        self.turn_note, self.turn_tools = None, ["say_to_visitor", "wait_for_visitor"]
        if self.pick_mode == "arm":
            r = self.picker.hand_over(person.position or self.driver.pose()[:2], self.handover_s)
        else:
            self.sleep(self.handover_s)                       # mocked: extend arm, open gripper
            r = {"success": True, "reason": ""}
        self.log.append("skill", person.id, skill="handover", **r)
        self.robot.held_item = None
        person.outcome = "served"
        self.log.append("person", person.id, change="outcome", outcome="served")
        self.turn_note = (f"You just gave {person.label()} the {ITEM_WORDS.get(item, item)}. That's their one item, "
                          f"so don't offer anything else; just be friendly.")
        end = time.time() + self.giving_chat_s                # a few seconds for "thank you!"
        while time.time() < end and self.sleep(self.tick_s):
            self.conv.tick()
        self.wait_speech_done()
        self.conv.stop()
        self.robot.target = None
        self.fire(Trigger.ITEM_GIVEN)

    def do_returning_item(self) -> None:
        item = self.robot.held_item
        r = self.go_to_around(*self.table)
        self.log.append("skill", self.robot.target, skill="drive to table", **r)
        if self.pick_mode == "arm":
            r = self.picker.put_back(item)
        else:
            self.sleep(1.0)                                   # mocked: put it back
            r = {"success": True, "reason": ""}
        self.robot.stock[item] = self.robot.stock.get(item, 0) + 1
        self.robot.held_item = None
        self.log.append("skill", self.robot.target, skill="put back", **r)
        self.robot.target = None
        self.fire(Trigger.ARRIVED)

    def do_done(self) -> None:
        self.go_to_around(*self.table)
        self.candidate = None
        while not self.shutdown.is_set():
            if self.candidate and self.approach_candidate():
                return
            self.sleep(0.5)

    def stop(self) -> None:
        self.shutdown.set()
        self.driver.cancel.set()
        self.driver.stop()                                    # zero Twist first, before anything can hang
        try:
            for t in self.threads:
                t.join(timeout=1.0)
        except KeyboardInterrupt:
            pass
        self.driver.stop()


def main() -> None:
    # Our own Ctrl+C handling (so we can send a zero Twist before ROS shuts down). Install it
    # explicitly: a process started in the background inherits SIGINT "ignored". SIGTERM too.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = SwagRobot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info("Stopping: sending zero Twist")
        try:
            node.stop()
        except KeyboardInterrupt:                 # a second Ctrl+C: still try one last zero Twist
            node.driver.stop()
        try:
            node.destroy_node()
            rclpy.shutdown()
        except (KeyboardInterrupt, RuntimeError):
            pass


if __name__ == "__main__":
    main()
