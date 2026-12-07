# TRACE

### Camera-only reference line generation for autonomous racing with vision transformers

*Autonomous Race Engineering Systems (ARES) VIP · Purdue University*

TRACE predicts the path a small autonomous race car should drive from **one front-camera frame**. A vision transformer turns the image into heatmaps on a top-down grid of the ground ahead, the heatmap peaks become waypoints in meters, and a standard controller follows them. **No map, lidar or precomputed reference line is used while driving.**

![Predicted heatmaps in the camera view and top-down, on a straight and on a bend](docs/images/heatmaps_camera_and_topdown.png)
<sub>Real model output. Left: the six waypoint heatmaps drawn back into the camera image. Right: the same heatmaps on the top-down grid; the dashed line is what the camera can see. Green = label, cyan = prediction. On the bend (bottom), most of the path is outside the camera's view and is still predicted.</sub>

---

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Quick start: drive with a trained model](#quick-start-drive-with-a-trained-model)
- [Test robustness on many tracks](#test-robustness-on-many-tracks)
- [Full pipeline: record, label, train](#full-pipeline-record-label-train)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)

---

## Results

### Closed-loop driving on a track never used for training

| Metric (track `lab_15`) | Result |
|---|---|
| Distance driven | **67.8 m** (0.75 lap; the recording was stopped early) |
| Duct contacts | **0** |
| Time stuck | **0 s** |
| Average distance from the track centerline | **0.11 m** |
| Closest approach to a duct | 2.4 cm |

### Model and data

| Item | Value |
|---|---|
| Parameters | **24.9 M**: 21.7 M ViT-Small encoder + 3.2 M top-down decoder and heads |
| Input | One 320×240 camera frame (resized to 224×224) |
| Output | 6 waypoints, 1.0–2.5 m ahead, 0.3 m apart |
| Training data | 15 tracks (`lab_00`–`lab_14`), about 30,300 labelled frames |
| Held-out tracks | `lab_15` (development), `lab_16`–`lab_20` (never touched) |
| Camera rate in simulation | about 5 frames per second (laptop, WSL2, integrated graphics) |

### Version 1 vs. version 2 on bends

The first version predicted heatmaps in image pixels. On sharp bends most waypoints fall outside the picture, so they got no training signal and the predicted path veered toward the ducts:

![Version 1 on a sharp bend: prediction 0.46 m off](docs/images/v1_bend_failure.png)
<sub>Version 1 on a sharp bend: 0.46 m average error (another bend frame: 0.60 m).</sub>

Version 2 predicts on a top-down grid, so every waypoint is trained on every frame, in view or not. On the same kind of frames it stays on the label:

![Version 2 predictions on bends and straights](docs/images/v2_predictions.png)
<sub>Version 2, example frames from the inspect notebook. Average waypoint error per frame, top to bottom: 0.03 m and 0.17 m on bends, 0.02 m and 0.02 m on straights. These are example frames, not averages over the test set.</sub>

### Still running

- **Seen vs. unseen tracks.** `test_all.py` and `compare_results.py` drive and score 11 tracks in both directions; the table and `robustness.png` will be added here.
- **Static obstacle avoidance.** The avoiding expert and labels are built and checked in a 2D simulation; training is waiting on GPU time.

---

## How it works

![Training and driving pipeline](docs/images/pipeline.png)

**Training data.** An autopilot that has the track map drives each training track while the camera is recorded. It deliberately weaves up to 25 cm off-center, so the model sees what recovering looks like. Each frame is labelled with the next 6 points of the track centerline, 1.0 to 2.5 m ahead, in the car's frame. **The map is used only to make labels and to grade drives. It is never a model input.**

**Model.**

![Model architecture](docs/images/model.png)

| Part | Details |
|---|---|
| Encoder | ViT-Small/16 from `timm` (`vit_small_patch16_224.augreg_in21k_ft_in1k`), fine-tuned. 196 patch tokens per image. |
| Geometry prior | Each cell of a floor grid around the car starts from the image feature where the camera sees that cell (inverse perspective mapping from the camera's own calibration). |
| Decoder | 640 floor queries, 3 transformer layers of self-attention and cross-attention to all image tokens. This is how it fills in parts of a bend the camera cannot see. |
| Output | One heatmap per waypoint on a top-down grid: 0–4 m ahead, ±3.2 m sideways, 8 cm cells. The decoded peak is the waypoint in meters. |

**Controller.** Pure pursuit steers toward the point 1.4 m along the predicted path and slows down in bends. Because the output is an ordinary path in meters, other path-following controllers such as MPC can use it unchanged.

**Why a top-down grid.**

![Version 1 vs version 2](docs/images/v1_vs_v2.png)

---

## Repository layout

```
scripts/      Everything that runs next to the simulator (WSL / Ubuntu)
  record_all.py        record many tracks unattended (sim + autopilot + recorder)
  autodrive.py         map-based autopilot used as the teacher; --weave for off-center driving
  gz_collect.py        saves camera frames with the car's pose
  gz_make_labels.py    turns recordings into waypoint labels
  model_drive.py       runs the trained model on live camera frames and steers the car
  eval_drive.py        scores one recorded drive against the map
  test_all.py          drives and scores the model on several tracks unattended
  compare_results.py   seen-vs-unseen table and figure from test_all.py results
  trace_bev.py         model, loss and decoding (shared by training and driving)
notebooks/    Google Colab
  TRACE_train_bev.ipynb     training
  TRACE_inspect_bev.ipynb   heatmaps and paths vs labels and centerline, error tables
  camera_heatmap_cell.py    optional cell: heatmaps projected into the camera view
  trace_ref_bev.py          plotting and metric helpers (embedded in the inspect notebook)
legacy/       Superseded work kept for reference
  v1_image_heatmaps/   first model: heatmaps in image pixels (fails on bends)
  carla/               early CARLA recording scripts (never run)
docs/images/  Figures used in this README
```

The scripts in `scripts/` import each other, so keep them in one folder and run them from there.

### Requirements

| Item | Details |
|---|---|
| OS | Ubuntu 22.04 (tested under WSL2 on Windows, Intel integrated graphics) |
| ROS | ROS 2 Humble |
| Simulator | [jfasate/f1tenth_gym_gazebo](https://github.com/jfasate/f1tenth_gym_gazebo) on Gazebo Classic 11 |
| Python (WSL) | System Python 3.10 with `numpy`, `pillow`, `scipy`, `pyyaml`, `matplotlib`, plus CPU `torch` and `timm` for driving |
| Training | Google Colab with a T4 GPU, or any CUDA GPU |

---

## Quick start: drive with a trained model

You need a checkpoint, `trace_vit_bev.pt`. It is too large for the repository; get it from the project's shared drive.

### 1. Install the simulator

```bash
sudo apt update
sudo apt install -y ros-humble-gazebo-ros-pkgs ros-humble-rqt-image-view \
  python3-colcon-common-extensions python3-rosdep python3-numpy python3-pil \
  python3-scipy python3-yaml python3-matplotlib git
sudo rosdep init 2>/dev/null; rosdep update

mkdir -p ~/sim_ws/src && cd ~/sim_ws/src
git clone https://github.com/jfasate/f1tenth_gym_gazebo.git
cd ~/sim_ws
rosdep install --from-paths src --ignore-src -y --skip-keys ament_python
```

On slow machines Gazebo takes longer to start than the 30 seconds the simulator's spawner waits, and the car never appears. Raise the limit, then build:

```bash
sed -i "s/'-Y', yaw\],/'-Y', yaw, '-timeout', '120'],/" \
  ~/sim_ws/src/f1tenth_gym_gazebo/launch/sim_launch.py
colcon build
echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
echo "source ~/sim_ws/install/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

### 2. Install TRACE and PyTorch

```bash
git clone https://github.com/anand-k185/TRACE.git ~/TRACE
cd ~/TRACE/scripts
cp /path/to/trace_vit_bev.pt .

pip3 install --user torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip3 install --user --no-deps timm
pip3 install --user huggingface_hub safetensors
```

`--no-deps` keeps pip from replacing the numpy that ROS depends on.

### 3. Run

Use three terminals, all in `~/TRACE/scripts`:

```bash
# Terminal 1: simulator on a track the model has never seen. Wait for "Gazebo write path OK".
ros2 launch f1tenth_gym_gazebo sim_launch.py map_name:=lab_19 enable_lidar3d:=false \
  gui:=false rviz:=false camera_image_width:=320 camera_image_height:=240

# Terminal 2: record the drive so it can be scored
python3 gz_collect.py --map lab_19 --out test_drives/ --hz 5

# Terminal 3: the model drives
python3 model_drive.py --ckpt trace_vit_bev.pt --speed 0.6 --duration 300
```

Watch the predicted path on the camera image with `ros2 run rqt_image_view rqt_image_view /trace/overlay`.

When the model stops, press Ctrl-C in the recorder, then the simulator, and score the drive:

```bash
python3 eval_drive.py --episode $(ls -d test_drives/lab_19/ep_* | tail -1) --map lab_19
```

This prints laps, duct contacts, closest approach and distance from the centerline, and saves `drive_eval.png` in the episode folder.

- Always pass `map_name:=lab_XX`. Only `lab_00`–`lab_20` launch as shipped.
- The camera must be 320×240, the same as in the training recordings.
- `gui:=true` shows the Gazebo window but costs frame rate on weak graphics.

<details>
<summary><code>model_drive.py</code> options</summary>

| Option | Default | Use it when |
|---|---|---|
| `--speed` | 0.8 | Lower to 0.4 if the car touches ducts on hairpins |
| `--lookahead` | 1.4 | Raise if it weaves on straights; lower if it cuts corners |
| `--steer-gain` | 1.0 | Lower to about 0.85 if it turns too hard into bends |
| `--smooth` | 0.0 | Raise to about 0.3 if the steering is jerky |
| `--threads` | 4 | Adjust if the log shows more than about 300 ms per frame |

</details>

---

## Test robustness on many tracks

```bash
cd ~/TRACE/scripts
python3 test_all.py --ckpt trace_vit_bev.pt --duration 240 --speed 0.6 \
  --maps lab_03 lab_08 lab_09 lab_11 lab_14 lab_15 lab_16 lab_17 lab_18 lab_19 lab_20
python3 compare_results.py
```

`test_all.py` starts the simulator, then drives and scores each track in both directions, unattended (22 drives, 2.5–3 hours). `compare_results.py` groups the drives into **Trained on** (`lab_00`–`lab_14`), **Development** (`lab_15`) and **Brand new** (`lab_16`–`lab_20`), and writes `robustness.png` (one panel per measure), `robustness_table.csv` (one row per group) and `robustness_drives.csv` (one row per drive).

---

## Full pipeline: record, label, train

Only needed to retrain or add data.

**1. Record.** For each track and direction, `record_all.py` starts the simulator, waits for the car (spawning it itself if the simulator's spawner gives up), runs the recorder and two laps of the weaving autopilot, then shuts down. Recordings go to `data/lab_XX/ep_*/`.

```bash
cd ~/TRACE/scripts
python3 record_all.py --maps lab_03              # trial: 2 runs, about 10 minutes
python3 record_all.py                            # 15 training tracks, both directions, 2-3 hours
python3 record_all.py --maps lab_15 --weave 0    # held-out test track, no weaving
```

**2. Label.** Check a few images in `data/lab_XX/viz/`: the green line should run between the ducts and lead back to the middle when the car is off-center.

```bash
for d in data/lab_*; do
  python3 gz_make_labels.py --data $d --labels centerline --start 1.0 --spacing 0.3 --viz 10
done
tar czf trace_data.tar.gz --exclude='*/viz' data/
```

**3. Train (Colab).** Upload `trace_data.tar.gz` to the top level of Google Drive, open `notebooks/TRACE_train_bev.ipynb` in Colab with a T4 GPU, and run all cells. It trains on every `lab_*` folder except `lab_15` for 12 epochs, reports errors in meters for curves and straights, and saves the best checkpoint to `My Drive/trace_runs/trace_vit_bev.pt`.

**4. Inspect (Colab).** `notebooks/TRACE_inspect_bev.ipynb` shows, for each frame, the predicted heatmaps, the predicted path against the label and the map centerline, and the camera view, plus error tables. Paste `camera_heatmap_cell.py` into a new cell to get the camera-view heatmaps shown at the top of this page.

---

## Troubleshooting

<details>
<summary>Common problems and fixes</summary>

| Symptom | Fix |
|---|---|
| `SetEntityState: entity [f1tenth] does not exist` repeats forever | The car never spawned. Apply the `-timeout` patch above, or spawn it by hand with `ros2 run gazebo_ros spawn_entity.py -entity f1tenth -topic ego_robot_description -x X -y Y -z 0.0 -Y YAW -timeout 120`, using the pose from `maps/generated_safe_maps_spawns.yaml` in the simulator repository. The error is normal for the first seconds of every launch. |
| `Refusing to launch while old sim/RViz nodes are still running` | `pkill -f gzserver; pkill -f gzclient; pkill -f robot_state_publisher; pkill -f dynamics_plant; pkill -f map_publisher` |
| `rosdep` cannot resolve `ament_python` | Add `--skip-keys ament_python` |
| `colcon build` fails with `canonicalize_version() got an unexpected keyword argument` | pip installed a newer `setuptools` in your user folder: `pip3 uninstall -y setuptools` |
| Gazebo crashes or the camera is black under WSL | `export LIBGL_ALWAYS_SOFTWARE=1` before launching |
| Camera runs at about 5 Hz | Expected on integrated graphics. Keep 320×240 and `gui:=false`. |
| `model_drive.py: unrecognized arguments` | An old copy of `model_drive.py` is in use; take the one from this repository |
| Colab prints `CUDA: False` | The runtime has no GPU selected |
| Colab trains on old data | Runtime → Disconnect and delete runtime, then run all |

</details>

---

## Roadmap

1. **Robustness:** finish the seen-versus-unseen comparison and tests under new wall colors, floors and lighting.
2. **Obstacle avoidance:** boxes on the track, an expert that swerves around the ones the camera can see, the same model fine-tuned on that data (in progress).
3. **Route decisions with a vision-language model:** a model such as Qwen2.5-VL recognizes exits, signs and junctions, combines them with where the car needs to go, and tells TRACE which path to follow.
4. **Safety and memory:** a sampling-based controller (MPPI) that checks the predicted path before following it, and memory of recent frames so the car remembers obstacles it has passed.
5. **Real car:** more visual variety in simulation, then an F1TENTH car.

## Limitations

- Simulation only so far, with one visual environment (same ducts, floor and lighting on every track).
- Training labels need an occupancy map of each training track. Driving does not.
- Assumes a flat floor and a fixed camera mount.
- About 5 camera frames per second on the test laptop; reaction delay is not compensated.

## Acknowledgements

- Simulator: [jfasate/f1tenth_gym_gazebo](https://github.com/jfasate/f1tenth_gym_gazebo)
- Encoder: Dosovitskiy et al., *An Image is Worth 16x16 Words* ([arXiv:2010.11929](https://arxiv.org/abs/2010.11929)); pretrained weights via [timm](https://github.com/huggingface/pytorch-image-models)
