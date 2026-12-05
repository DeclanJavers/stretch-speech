"""Real face recognition on the robot: YuNet (face detector) + SFace (face embeddings), both small
CNNs that run on the CPU with plain OpenCV (no PyTorch). Same output as badge_faces:

    /swag/faces   [{"embedding": [128 floats], "x", "y" (odom), "distance", "bearing",
                    "face_px": face width in pixels, "thumb": small JPEG (base64) of the aligned face}]
    /swag/camera_debug   the camera image, upright, faces boxed (view: rqt_image_view)

The Mac face service then registers / identifies / verifies the embeddings (cosine similarity).

Distance comes from the face's size in the image (the detector's box on an adult face is ~14 cm wide: set
face_width_m if it reads consistently long or short). Stretch's head camera is mounted sideways,
so images are rotated upright before detection (rotate: cw | ccw | none).

Models: run `bash models/get_models.sh` once (needs OpenCV >= 4.8 for this YuNet).

    ros2 run stretch_swag face_detect
"""

import base64
import json
import math
import pathlib
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from .aruco_detect import bgr_to_image, image_to_bgr
from .locate import Locator

MODELS = pathlib.Path(__file__).resolve().parents[2] / "models"
ROTATIONS = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE}


def unrotate(xr: float, yr: float, rotate: str, w: int, h: int) -> tuple[float, float]:
    """A pixel in the upright (rotated) image -> the same pixel in the camera's original image (w x h)."""
    if rotate == "cw":                 # original (x, y) -> rotated (h-1-y, x)
        return yr, h - 1 - xr
    if rotate == "ccw":                # original (x, y) -> rotated (y, w-1-x)
        return w - 1 - yr, xr
    return xr, yr


class FaceDetect(Node):
    def __init__(self):
        super().__init__("face_detect")
        p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        models = pathlib.Path(p("models_dir", str(MODELS)))
        self.rotate = p("rotate", "cw")
        self.max_hz = float(p("max_hz", 5.0))
        self.face_width_m = float(p("face_width_m", 0.14))
        self.min_score = float(p("min_score", 0.6))             # YuNet confidence to count as a face
        self.brighten_below = float(p("brighten_below", 110.0))  # mean brightness (0-255): dark frames get CLAHE
        self.log_every_s = float(p("log_every_s", 1.0))         # print what the detector sees (0 = off)
        self.last_log = 0.0
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self.min_face_px = int(p("min_face_px", 16))
        self.max_distance = float(p("max_distance", 7.0))
        self.detector = cv2.FaceDetectorYN.create(str(models / "face_detection_yunet_2023mar.onnx"), "",
                                                  (320, 320), 0.3, 0.3, 50)   # low: near-misses get logged
        self.recognizer = cv2.FaceRecognizerSF.create(str(models / "face_recognition_sface_2021dec.onnx"), "")
        self.locator = Locator(self)
        self.K = None
        self.last = 0.0
        self.last_pub = 0.0
        self.create_subscription(CameraInfo, p("camera_info_topic", "/camera/color/camera_info"),
                                 lambda m: setattr(self, "K", np.array(m.k, dtype=np.float64).reshape(3, 3)),
                                 qos_profile_sensor_data)
        self.create_subscription(Image, p("image_topic", "/camera/color/image_raw"), self.on_image,
                                 qos_profile_sensor_data)
        # depth (aligned to the colour image, mm): the face's real distance; the face's size is the fallback
        self.depth, self.depth_t = None, 0.0
        self.create_subscription(Image, p("depth_topic", "/camera/aligned_depth_to_color/image_raw"),
                                 self.on_depth, qos_profile_sensor_data)
        # MuJoCo renders depth from the colour camera itself (32FC1, metres) on this topic. On the real
        # robot that topic is the raw depth sensor's own view (16UC1, not lined up), so only floats count.
        self.create_subscription(Image, "/camera/depth/image_rect_raw",
                                 lambda m: m.encoding == "32FC1" and self.on_depth(m), qos_profile_sensor_data)
        self.pub = self.create_publisher(String, "/swag/faces", 10)
        self.debug_pub = self.create_publisher(Image, "/swag/camera_debug", 2)
        self.create_timer(1.0, self.publish_empty_if_stale)
        self.get_logger().info(f"Face detection up (YuNet + SFace, OpenCV {cv2.__version__}, rotate={self.rotate})")

    def on_depth(self, msg: Image) -> None:
        if msg.encoding in ("16UC1", "mono16"):                    # RealSense: millimetres
            self.depth = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.width).astype(np.float32) / 1000
        elif msg.encoding == "32FC1":                              # MuJoCo: metres
            self.depth = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
        else:
            return
        self.depth_t = time.time()

    def depth_at(self, u: float, v: float, half: float, w: int, h: int) -> float | None:
        """Median depth (m) in a small window around pixel (u, v) of the colour image, or None."""
        d = self.depth
        if d is None or time.time() - self.depth_t > 0.5:
            return None
        sy, sx = d.shape[0] / h, d.shape[1] / w                  # depth may be a different resolution
        r = max(2, int(half * sx))
        x0, y0 = int(u * sx), int(v * sy)
        patch = d[max(0, y0 - r):y0 + r + 1, max(0, x0 - r):x0 + r + 1]
        good = patch[(patch > 0.2) & (patch < 8.0)]
        return float(np.median(good)) if good.size > 5 else None

    def on_image(self, msg: Image) -> None:
        now = time.time()
        if self.K is None or now - self.last < 1.0 / self.max_hz:
            return
        self.last = now
        raw = image_to_bgr(msg)
        if raw is None:
            return
        h, w = raw.shape[:2]
        img = cv2.rotate(raw, ROTATIONS[self.rotate]) if self.rotate in ROTATIONS else raw
        brightness = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        brightened = brightness < self.brighten_below
        if brightened:        # dim room: lift local contrast (faces in shadow, darker skin) on brightness only
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        self.detector.setInputSize((img.shape[1], img.shape[0]))
        _, found = self.detector.detect(img)
        seen, missed = [], []
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        faces, boxes = [], []
        for f in [] if found is None else found:
            x, y, bw, bh = f[:4]
            score = float(f[-1])
            if score < self.min_score:
                missed.append(f"{score:.2f}")
                continue
            if bw < self.min_face_px:
                missed.append(f"{score:.2f} tiny {int(bw)}px")
                continue
            u, v = unrotate(x + bw / 2, y + bh / 2, self.rotate, w, h)
            by_size = (fx + fy) / 2 * self.face_width_m / bw
            by_depth = self.depth_at(u, v, bw / 4, w, h)
            # trust the depth camera when it roughly agrees it's a face-sized thing there (not the wall behind)
            distance = by_depth if by_depth is not None and 0.5 * by_size < by_depth < 1.6 * by_size else by_size
            src = "depth" if distance is by_depth else "size"
            if distance > self.max_distance:
                missed.append(f"{score:.2f} far {distance:.1f}m")
                continue
            ray = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
            point = ray / np.linalg.norm(ray) * distance             # camera optical frame
            where = self.locator.describe(msg.header.frame_id, point, msg.header.stamp)
            if where is None:
                missed.append(f"{score:.2f} no TF")
                continue
            seen.append(f"{score:.2f} at {distance:.2f}m ({src}; size says {by_size:.2f})")
            crop = self.recognizer.alignCrop(img, f)
            emb = self.recognizer.feature(crop).ravel()
            emb = emb / (np.linalg.norm(emb) + 1e-9)
            ok, jpg = cv2.imencode(".jpg", cv2.resize(crop, (64, 64)), [cv2.IMWRITE_JPEG_QUALITY, 70])
            # how far above the image's middle the face is (rad, + = up): the robot tilts the head by
            # this to look people in the eye (the upright image's vertical is the camera's x if rotated)
            if self.rotate == "cw":
                elev = math.atan2(cx - u, fx)
            elif self.rotate == "ccw":
                elev = math.atan2(u - cx, fx)
            else:
                elev = math.atan2(cy - v, fy)
            faces.append({**where, "elev": round(elev, 3), "embedding": [round(float(v), 4) for v in emb], "face_px": int(bw),
                          "by": src, "by_size": round(float(by_size), 2),
                          "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,   # when the photo was taken
                          "score": round(float(f[-1]), 2), "thumb": base64.b64encode(jpg).decode() if ok else None})
            boxes.append((int(x), int(y), int(bw), int(bh), where["distance"]))
        self.pub.publish(String(data=json.dumps(faces)))
        self.last_pub = now
        if self.log_every_s > 0 and now - self.last_log >= self.log_every_s:
            self.last_log = now
            self.get_logger().info(f"brightness {brightness:.0f}{' (brightened)' if brightened else ''}: "
                                   f"faces [{', '.join(seen)}]" + (f"  rejected [{', '.join(missed)}]" if missed else ""))
        if self.debug_pub.get_subscription_count():
            for x, y, bw, bh, d in boxes:
                cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
                cv2.putText(img, f"{d:.1f}m", (x, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 160, 0), 2)
            cv2.putText(img, f"{len(boxes)} face(s)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            self.debug_pub.publish(bgr_to_image(img, msg.header))

    def publish_empty_if_stale(self) -> None:
        if time.time() - self.last_pub > 1.0:
            self.pub.publish(String(data="[]"))
            self.last_pub = time.time()


def main():
    rclpy.init()
    node = FaceDetect()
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
