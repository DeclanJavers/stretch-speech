# Running the swag robot on the real Stretch

Three ways to run it, each written out in full:

1. **Fake pick-up**: finds people, chats, drives to the table, pretends to pick, hands over nothing.
2. **Pick-up test**: the robot only picks bags at the table (no people, no chat). For calibrating.
3. **Full test**: the whole loop with real bag picking.

Every terminal is an SSH session to the robot: `ssh <user>@<robot-ip>`.
Someone stays on the runstop button whenever the robot can move.

---

## Before any of them

### After a `git pull` (once)
```bash
cd ~/ament_ws/src/stretch-speech && git pull
cd ~/ament_ws && colcon build --packages-select stretch_swag && source install/setup.bash
ln -sfn ~/ament_ws/src/stretch-speech/ros/stretch_swag/models \
        ~/ament_ws/install/stretch_swag/lib/python3.10/site-packages/models
```
The `ln` line re-links the face models (a build can drop the link).

### Once per robot (already done on stretch-se3-3061)
```bash
pip3 install --user pyquaternion
mkdir -p ~/.config/stretch_swag && chmod 700 ~/.config/stretch_swag
nano ~/.config/stretch_swag/openrouter_key      # paste the real key, save
nano ~/.config/stretch_swag/deepgram_key        # paste the real key, save
chmod 600 ~/.config/stretch_swag/*_key
```
The keys never go in the repo (it's public).

### Each time the robot is powered on
```bash
stretch_robot_home.py
pactl set-sink-volume @DEFAULT_SINK@ 100%
```

### Place the robot, THEN start the driver
The driver zeroes odometry where it starts, and the robot treats that spot as the table.
Put the robot about 0.5 m in front of the table, **back to the table**, before starting T1.
If the robot gets moved by hand, Ctrl+C T1, put it back, and start T1 again.

---

## 1. Run with fake pick-up

**T1: driver**
```bash
source ~/ament_ws/install/setup.bash
ros2 launch stretch_core stretch_driver.launch.py mode:=navigation broadcast_odom_tf:=True
```

**T2: lidar**
```bash
source ~/ament_ws/install/setup.bash
ros2 launch stretch_core rplidar.launch.py
```

**T3: head camera**
```bash
source ~/ament_ws/install/setup.bash
ros2 launch stretch_core d435i_high_resolution.launch.py
```

**T4: face service**
```bash
source ~/ament_ws/install/setup.bash
python3 ~/ament_ws/src/stretch-speech/mac-service/face_service.py --verbose
```

**T5: the swag robot**
```bash
source ~/ament_ws/install/setup.bash
ros2 launch stretch_swag robot.launch.py mac_ip:=127.0.0.1 motion:=true pick_mode:=mock
```

---

## 2. Pick-up test

No people, no chat: only the driver, the camera and the lane-marker reader, then `pick_test`.

**T1: driver**
```bash
source ~/ament_ws/install/setup.bash
ros2 launch stretch_core stretch_driver.launch.py mode:=navigation broadcast_odom_tf:=True
```

**T2: head camera**
```bash
source ~/ament_ws/install/setup.bash
ros2 launch stretch_core d435i_high_resolution.launch.py
```

**T3: lane-marker reader** (finds ArUco 20/21/22 behind the lanes)
```bash
source ~/ament_ws/install/setup.bash
ros2 run stretch_swag aruco_detect --ros-args -r __node:=lane_markers \
    -p default_length_mm:=100.0 -p debug_image:=false -p max_hz:=10.0 \
    -r /aruco/marker_array:=/swag/lane_markers
```

**T4: pick**
```bash
source ~/ament_ws/install/setup.bash
ros2 run stretch_swag pick_test pen --ros-args \
    -p table_dir_deg:=180.0 \
    -p handle_top_m:=0.85 \
    -p grip_depth_m:=0.06 \
    -p marker_to_edge_m:=0.8 \
    -p first_slot_m:=0.15 \
    -p slot_pitch_m:=0.17 \
    -p slots:=3 \
    -p grasp_offset_m:=0.0 \
    -p clearance_m:=0.24 \
    -p lane_markers:=pen:20,shirt:21,plushie:22 \
    -p put_back:=true
```
- **Other items:** replace `pen` with `shirt`, `plushie`, or `pen shirt plushie` for all three.
- **Reading the log:** each `[pick]` line is one step. Send them to me if a pick fails.
- **After each run:** Ctrl+C T4, and put the robot back at the start spot if it ended up somewhere else.

---

## 3. Full test (real pick-up)

T1–T4 are the same as in run 1.

**T1: driver**
```bash
source ~/ament_ws/install/setup.bash
ros2 launch stretch_core stretch_driver.launch.py mode:=navigation broadcast_odom_tf:=True
```

**T2: lidar**
```bash
source ~/ament_ws/install/setup.bash
ros2 launch stretch_core rplidar.launch.py
```

**T3: head camera**
```bash
source ~/ament_ws/install/setup.bash
ros2 launch stretch_core d435i_high_resolution.launch.py
```

**T4: face service**
```bash
source ~/ament_ws/install/setup.bash
python3 ~/ament_ws/src/stretch-speech/mac-service/face_service.py --verbose
```

**T5: the swag robot, picking for real**
```bash
source ~/ament_ws/install/setup.bash
ros2 launch stretch_swag robot.launch.py mac_ip:=127.0.0.1 motion:=true \
    pick_mode:=arm \
    table_dir_deg:=180.0 \
    handle_top_m:=0.85 \
    grip_depth_m:=0.06 \
    marker_to_edge_m:=0.8 \
    marker_mm:=100.0 \
    first_slot_m:=0.15 \
    slot_pitch_m:=0.17 \
    grasp_offset_m:=0.0 \
    clearance_m:=0.24
```
Use the same table numbers that worked in the pick-up test.

---

## Optional extras (any run)

| want | do |
|---|---|
| type instead of talking | add `mic:=false` to T5, then in another terminal: `source ~/ament_ws/install/setup.bash && ros2 run stretch_swag chat_console` |
| no movement at all | `motion:=false` in T5 |
| drive around looking for people instead of spinning in place | add `wander:=true arena:=-1.5,-1.5,1.5,1.5` to T5 |
| see what the robot sees | `ros2 run rqt_image_view rqt_image_view /swag/debug` (needs a display: `ssh -X`) |
| check what it hears | `ros2 topic echo /swag/hearing` |
| check the mic level | `ros2 topic echo /swag/mic_level` |

---

## All the constants

### `robot.launch.py` (T5)

| setting | default | meaning |
|---|---|---|
| `mac_ip` | 192.168.64.1 | machine running the face service (and, if used, the Mac speech/LLM services). On the robot: `127.0.0.1` |
| `llm` | openrouter | `openrouter` (Claude over the internet, key in `~/.config/stretch_swag/openrouter_key`) or `local` (the Mac's llama-server) |
| `llm_model` | anthropic/claude-haiku-5.5 | which OpenRouter model chats |
| `llm_reasoning` | "" | OpenRouter reasoning effort; empty = the model's default |
| `motion` | false | `true`: the robot moves. `false`: no motion, skills just report success |
| `wander` | false | `true`: drives around the `arena` looking for people. `false`: spins in place |
| `arena` | -1.5,-1.5,1.5,1.5 | wandering area, `xmin,ymin,xmax,ymax` in metres from the start spot |
| `table` | 0.0,0.0 | where the table spot is, in metres from the start spot |
| `table_dir_deg` | 180.0 | direction from the table spot to the table (180 = behind the robot at start) |
| `speech` | espeak | voice: `espeak` (robot speaker), `mac` (Kokoro on the Mac), `print` (text only) |
| `mic` | true | `true`: the robot's microphone. `false`: type with `chat_console` |
| `stt` | deepgram | speech-to-text: `deepgram` (live, key in `~/.config/stretch_swag/deepgram_key`) or `whisper` (the Mac) |
| `mic_device` | default | ALSA mic device (`arecord -l` lists them) |
| `mic_min_level` | 300.0 | Whisper mode only: quietest sound counted as speech |
| `perception` | faces | `faces` (face recognition) or `badges` (ArUco badges people wear) |
| `aruco` | stretch | badges only: whose ArUco detector to use |
| `pick_mode` | mock | `mock`: pause and pretend. `arm`: really pick bags from the lanes |
| `pickup_s` | 4.0 | mock only: how long the pretend pick takes |
| `handle_top_m` | 0.89 (this table: **0.85**) | **measure:** floor to the top of a standing bag. Use the real height; don't use it to grab lower |
| `grip_depth_m` | 0.04 (this table: **0.06**) | how far below the bag's top the fingertips go before closing. Deeper = more paper in the grip (try 0.06–0.08) |
| `marker_to_edge_m` | 0.58 (this table: **0.8**) | **measure:** the lane marker's face to the table's front edge |
| `marker_mm` | 100.0 | **measure:** side of the printed marker's black square, in mm |
| `first_slot_m` | 0.10 (this table: **0.15**) | **measure:** table front edge to the middle of a lane's front bag |
| `slot_pitch_m` | 0.17 | **measure:** bag to bag in a lane, middle to middle |
| `grasp_offset_m` | 0.0 | shifts the grab point toward the robot (+) or away (−) from the bag's middle. Pinched-top bags: 0 |
| `clearance_m` | 0.24 | how close the robot's centre drives to the table edge before turning side-on (at least 0.18 so it can turn) |
| `holding_above` | -0.12 | gripper reading above which it counts as holding something (`pick_test` logs the reading) |
| `talk_distance` | 0.75 | walks up to this far from a new person's face (m), checks it's really them, then talks |
| `confirm_frames` | 2 | a face must show up in this many camera frames (within 1.2 s) before the robot goes for it |
| `safety_distance` | 0.5 | lidar safety stop: brakes if anything is this close in front of the base (m) |
| `linear_speed` | 0.15 | driving speed, m/s |
| `angular_speed` | 0.5 | turning speed, rad/s |
| `scan_topic` | /scan_filtered | lidar topic for the safety stop |
| `scan_yaw_offset` | tf | lidar mounting angle: from TF, or a number to override |

### `pick_test` only (pick-up test, T4)

| setting | default | meaning |
|---|---|---|
| `put_back` | true | `true`: hold the bag 3 s, then put it back. `false`: keep holding it |
| `slots` | 3 | bags per lane; the counter fails with "lane is empty" past this |
| `lane_markers` | pen:20,shirt:21,plushie:22 | which ArUco marker ID marks which item's lane |
| everything else | | same meaning as in `robot.launch.py` above. `pick_test`'s own defaults are older values, so always pass them all |

### Fixed in the code (not settings)

| constant | value | meaning |
|---|---|---|
| `GRASP_DZ` | −0.136 m | fingertips are this far below the lift's reading |
| `LIFT_MAX` | 1.08 m | highest lift position used, so bag tops above about 0.90 m can't be gripped |
| `GRASP_OPEN` | 1.5 | gripper opening before reaching (more than any gripper can do: the driver opens it to this robot's maximum, reads ~1.09) |
| `GRASP_CLOSE` | −0.4 | gripper close command; past fully closed, so it squeezes until the paper stops it |

---

## Troubleshooting

| symptom | fix |
|---|---|
| `No module named 'pyquaternion'` (driver) | `pip3 install --user pyquaternion` |
| `package 'stretch_core' not found` | `source ~/ament_ws/install/setup.bash` |
| OpenRouter 401 | the key file holds a placeholder; put the real key in `~/.config/stretch_swag/openrouter_key` |
| no sound | `pactl set-sink-volume @DEFAULT_SINK@ 100%` |
| no `[face_detect]` lines | the camera isn't running (check the terminals aren't running the lidar twice) |
| `(size; ...)` instead of `(depth; ...)` in `[face_detect]` | no depth image: check the camera terminal for errors |
| robot turns the wrong way to the table | the driver was started somewhere other than the table spot; place the robot and restart T1 |
| "can't see marker" | the lane-marker reader or the camera isn't running, or the markers are out of view |
