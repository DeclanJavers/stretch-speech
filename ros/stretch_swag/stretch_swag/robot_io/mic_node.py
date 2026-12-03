"""The robot's microphone -> /swag/heard. `arecord` (ALSA, no Python audio packages) reads 16 kHz mono.

stt:=deepgram (default): the audio streams live to Deepgram Flux, straight from the robot. Flux
    transcribes as you talk and decides when the turn is over (wording + intonation, not just
    silence). Words so far go to /swag/hearing (the robot holds its reply while you're mid-sentence),
    the finished turn to /swag/heard. Key: DEEPGRAM_API_KEY or ~/.config/stretch_swag/deepgram_key.
stt:=whisper: an energy detector cuts out each utterance and POSTs it to the Mac's speech service
    (/transcribe, Whisper). Slower; no internet needed.

While the robot talks (/swag/speaking from speaker_node) and `echo_s` after, the mic is muted
(Deepgram gets silence, so it doesn't transcribe the robot's own voice).

    ros2 run stretch_swag mic_node --ros-args -p device:=default
    ros2 topic echo /swag/hearing      # words as they're recognised
    arecord -l                         # list the robot's mics; device:=plughw:CARD=ArrayUAC10,DEV=0
"""

import json
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, String

from ..keys import api_key
from .ws import WebSocket, WebSocketError

RATE, CHUNK = 16000, 512                       # 32 ms chunks (whisper)
DG_CHUNK = 1280                                # 80 ms chunks, what Deepgram recommends
DG_URL = "wss://api.deepgram.com/v2/listen"


class MicNode(Node):
    def __init__(self):
        super().__init__("mic_node")
        p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self.mac_url = p("mac_url", "http://192.168.64.1:8200").rstrip("/")
        self.device = p("device", "default")
        self.ratio = float(p("start_ratio", 3.0))         # speech = this many times louder than the noise
        self.min_level = float(p("min_level", 300.0))     # ...and at least this loud (int16 RMS)
        self.end_silence_s = float(p("end_silence_s", 0.6))
        self.max_s = float(p("max_utterance_s", 8.0))
        self.end_fraction = float(p("end_fraction", 0.2))  # quieter than this x the utterance's peak = pause
        self.echo_s = float(p("echo_s", 0.6))
        self.stt = p("stt", "deepgram")
        self.dg_model = p("dg_model", "flux-general-en")
        self.eot_threshold = float(p("eot_threshold", 0.7))     # Flux: how sure it must be the turn is over
        self.eot_timeout_ms = int(p("eot_timeout_ms", 3000))    # ...or this long a silence ends it anyway
        self.keyterms = [k.strip() for k in p("keyterms", "plushie,t-shirt").split(",") if k.strip()]
        self.pub = self.create_publisher(String, "/swag/heard", 10)
        self.partial_pub = self.create_publisher(String, "/swag/hearing", 10)
        self.level_pub = self.create_publisher(String, "/swag/mic_level", 10)
        self.dg_key = api_key("deepgram") if self.stt == "deepgram" else ""
        if self.stt == "deepgram" and not self.dg_key:
            self.get_logger().error("no Deepgram key (DEEPGRAM_API_KEY or ~/.config/stretch_swag/deepgram_key): "
                                    "using Whisper on the Mac instead")
            self.stt = "whisper"
        self.last_partial, self.last_report = "", 0.0
        # turn numbers keep growing across reconnects and restarts (robot_node drops late partials by number)
        self.turn_offset = self.max_turn = int(time.time()) * 1000
        self.speaking, self.quiet_since = False, 0.0
        self.create_subscription(Bool, "/swag/speaking", self.on_speaking, 10)
        if not shutil.which("arecord"):
            self.get_logger().error("arecord not found: sudo apt install alsa-utils")
            return
        threading.Thread(target=self.loop, daemon=True).start()

    def on_speaking(self, msg: Bool) -> None:
        self.speaking = msg.data
        if not msg.data:
            self.quiet_since = time.time()

    def muted(self) -> bool:
        return self.speaking or time.time() - self.quiet_since < self.echo_s

    def loop(self) -> None:
        cmd = ["arecord", "-q", "-D", self.device, "-f", "S16_LE", "-r", str(RATE), "-c", "1", "-t", "raw"]
        while rclpy.ok():
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            where = f"Deepgram {self.dg_model}" if self.stt == "deepgram" else f"{self.mac_url}/transcribe"
            self.get_logger().info(f"listening on '{self.device}' -> {where}")
            try:
                if self.stt == "deepgram":
                    self.stream(proc)
                else:
                    self.listen(proc)
            finally:
                proc.kill()
            err = proc.stderr.read().decode(errors="replace").strip()
            self.get_logger().error(f"arecord stopped ({err or 'no error'}); restarting in 2 s")
            time.sleep(2.0)

    def listen(self, proc) -> None:
        noise, recorded, speaking, last_loud, started, last_report, peak = 200.0, [], False, 0.0, 0.0, 0.0, 0.0
        preroll: list[bytes] = []
        while rclpy.ok():
            data = proc.stdout.read(CHUNK * 2)
            if len(data) < CHUNK * 2:
                return
            now = time.time()
            if self.muted():
                recorded, speaking, preroll = [], False, []
                continue
            level = float(np.sqrt(np.mean(np.frombuffer(data, np.int16).astype(np.float32) ** 2)))
            loud = level > max(self.min_level, noise * self.ratio)
            if now - last_report > 1.0:
                self.level_pub.publish(String(data=f"level {level:.0f} noise {noise:.0f}"))
                last_report = now
            if not speaking:
                noise = 0.97 * noise + 0.03 * min(level, noise * 2)      # follow the room, not the voices
                preroll = (preroll + [data])[-10:]                       # 0.3 s before the start
                if loud:
                    speaking, started, last_loud, recorded, peak = True, now, now, preroll[:], level
                continue
            recorded.append(data)
            peak = max(peak, level)
            # still talking = loud against the room AND not far below this utterance's loudest part
            # (a fan or a noisy room can sit above the start threshold the whole time)
            if loud and level > self.end_fraction * peak:
                last_loud = now
            if now - last_loud > self.end_silence_s or now - started > self.max_s:
                speaking = False
                self.get_logger().info(f"utterance {now - started:.1f} s (peak {peak:.0f}, noise {noise:.0f})"
                                       + (" - hit the max length: raise min_level?" if now - started > self.max_s else ""))
                if last_loud - started > 0.25:                           # not just a click
                    audio = b"".join(recorded)
                    threading.Thread(target=self.transcribe, args=(audio,), daemon=True).start()
                recorded, preroll = [], []

    # ---- Deepgram Flux (streaming) ------------------------------------------------
    def report_level(self, data: bytes, now: float) -> None:
        if now - self.last_report > 1.0:
            level = float(np.sqrt(np.mean(np.frombuffer(data, np.int16).astype(np.float32) ** 2)))
            self.level_pub.publish(String(data=f"level {level:.0f}" + (" (muted)" if self.muted() else "")))
            self.last_report = now

    def connect(self) -> WebSocket:
        query = [("model", self.dg_model), ("encoding", "linear16"), ("sample_rate", str(RATE)),
                 ("eot_threshold", str(self.eot_threshold)), ("eot_timeout_ms", str(self.eot_timeout_ms))]
        query += [("keyterm", k) for k in self.keyterms]
        return WebSocket(DG_URL + "?" + urllib.parse.urlencode(query), {"Authorization": f"Token {self.dg_key}"})

    def stream(self, proc) -> None:
        """Send the mic to Deepgram in 80 ms chunks (silence while muted); handle its messages in
        between. If the connection drops, keep reading the mic and reconnect."""
        silence = bytes(DG_CHUNK * 2)
        ws, retry_at, failures = None, 0.0, 0
        try:
            while rclpy.ok():
                data = proc.stdout.read(DG_CHUNK * 2)
                if len(data) < DG_CHUNK * 2:
                    return                                               # arecord stopped
                now = time.time()
                self.report_level(data, now)
                if ws is None:
                    if now < retry_at:
                        continue
                    try:
                        t0 = time.time()
                        ws = self.connect()
                        failures, self.turn_offset = 0, self.max_turn + 1
                        self.get_logger().info(f"Deepgram connected ({time.time() - t0:.1f} s)")
                    except (OSError, WebSocketError) as e:
                        failures += 1
                        retry_at = now + min(2.0 * failures, 10.0)
                        self.get_logger().error(f"can't reach Deepgram: {e} (internet? key?)",
                                                throttle_duration_sec=10.0)
                        continue
                try:
                    ws.send_binary(silence if self.muted() else data)
                    for message in ws.poll():
                        self.on_flux(message)
                    if ws.closed:
                        raise WebSocketError(ws.close_reason or "closed")
                except (OSError, WebSocketError) as e:
                    self.get_logger().warn(f"Deepgram connection lost ({e}); reconnecting")
                    ws.close()
                    ws, retry_at = None, time.time() + 1.0
        finally:
            if ws is not None:
                ws.close('{"type": "CloseStream"}')

    def on_flux(self, message) -> None:
        try:
            m = json.loads(message)
        except (TypeError, ValueError):
            return
        kind = m.get("type")
        if kind == "TurnInfo":
            event, text = m.get("event"), (m.get("transcript") or "").strip()
            turn = self.turn_offset + int(m.get("turn_index") or 0)
            self.max_turn = max(self.max_turn, turn)
            if event == "EndOfTurn":
                self.last_partial = ""
                muted = self.muted()
                self.get_logger().info(f"heard: {text!r}" + (" (dropped: robot talking)" if muted else "")
                                       + ("" if m.get("trigger", "model") == "model" else f" [{m.get('trigger')}]"))
                if text and not muted:
                    self.pub.publish(String(data=json.dumps({"text": text, "turn": turn})))
            elif text and text != self.last_partial and not self.muted():
                self.last_partial = text
                self.partial_pub.publish(String(data=json.dumps({"text": text, "turn": turn, "event": event})))
        elif kind in ("Error", "Warning"):
            self.get_logger().warn(f"Deepgram {kind}: {m.get('code')} {m.get('description')}")

    # ---- Whisper on the Mac --------------------------------------------------------
    def transcribe(self, audio: bytes) -> None:
        req = urllib.request.Request(self.mac_url + "/transcribe", data=audio, method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                text = json.loads(r.read()).get("text", "").strip()
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as e:
            self.get_logger().warn(f"transcription failed: {e}", throttle_duration_sec=5.0)
            return
        self.get_logger().info(f"heard ({len(audio) / 2 / RATE:.1f} s): {text!r}")
        if text and not self.muted():
            self.pub.publish(String(data=json.dumps({"text": text})))


def main():
    rclpy.init()
    node = MicNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, RuntimeError, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except (KeyboardInterrupt, RuntimeError, ExternalShutdownException):
            pass
