# TRACE

### Transformer-based Reference-line Autonomy for Course Estimation

*Camera-only reference line generation for autonomous racing with vision transformers*

**Connor Coladonato · Anand Krishnan · Liam Yates**\
Autonomous Race Engineering Systems (ARES) VIP · Center for Connected and Automated Transportation (CCAT) · Purdue University\
Presented at the Purdue Fall Undergraduate Research Expo, November 18, 2026

TRACE predicts the path a small autonomous race car should drive from **one front-camera frame**. A vision transformer turns the image into heatmaps on a top-down grid of the ground ahead, the heatmap peaks become waypoints in meters, and a standard controller follows them. **No map, lidar or precomputed reference line is used while driving.**

| Original look (orange ducts, carpet) | Unseen look (grey ducts, tile floor) |
|---|---|
| ![TRACE driving with its predicted path overlaid](docs/images/drive_demo_1.gif) | ![TRACE driving on a tile floor with grey ducts it never trained on](docs/images/drive_demo_2.gif) |

<sub>The model driving in Gazebo, shown at 2× speed. Yellow circles are the predicted waypoints. Right: a duct color and floor the model never saw in training.</sub>

---

## Contents

- [Goals](#goals)
- [Results](#results)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Quick start: drive with a trained model](#quick-start-drive-with-a-trained-model)
- [Test robustness on many tracks](#test-robustness-on-many-tracks)
- [Full pipeline: record, label, train](#full-pipeline-record-label-train)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Team](#team)

---

## Goals

Racing lines and the reference lines that controllers such as MPC follow are computed ahead of time for each track, and a small change to the track makes them useless. TRACE asks:

> **How can vision transformers generate reference trajectories that enable stable closed-loop driving on unseen tracks?**

- Eliminate precomputed, track-specific reference lines from autonomous racing control stacks.
- Deploy faster on unfamiliar tracks.
- Adapt live to changing road and track conditions.
- Stay lightweight enough for inexpensive onboard hardware.
- Work with existing controllers such as MPC and pure pursuit.
- Make autonomous vehicles safer.

---

## Results

### Closed-loop driving

| Metric | `lab_15` (never trained on) | `lab_14` (trained on) |
|---|---|---|
| Laps completed | **3.0** | **2.88** |
| Duct contacts | **0** | **0** |
| Average distance from the track centerline | **0.10 m** | **0.06 m** |

![Driven paths on lab_15 and lab_14, colored by distance from the centerline](docs/images/closed_loop_drives.png)
<sub>Driven path over the track, colored by distance from the centerline (green = on it). The map is used only to grade the drive.</sub>

### Seen vs. unseen tracks (22 drives)

Each track was driven in both directions and scored automatically with `test_all.py` and `compare_results.py`.

| Group | Drives | Avg. distance from centerline | Worst-case drift (95th pct.) | Duct contacts per 100 m | Closest approach to a duct |
|---|---|---|---|---|---|
| Trained on (`lab_00`–`lab_14`) | 10 | **5.3 cm** | 13.0 cm | **0.00** | 25.4 cm |
| Development (`lab_15`) | 2 | 17.3 cm | 28.9 cm | **0.00** | 3.2 cm |
| Brand new (`lab_16`–`lab_20`) | 10 | **9.2 cm** | 16.9 cm | 0.29 | 15.4 cm |

On brand-new tracks, average distance from the centerline rose only from about 5 to 9 cm, and **8 of the 10 drives had no duct contact**. All contacts came from two drives.

![Seen vs unseen tracks: one mark per drive, black bar = group average](docs/images/robustness_seen_vs_unseen.png)

### New appearances (open loop)

The model was trained only on orange ducts and light-grey carpet. It was then tested on an unseen 52 m track in all 9 combinations of duct color (orange, blue, grey) and floor (carpet, dark carpet, tiles):

![Example camera views of the test appearances](docs/images/appearance_tests.png)

| Ducts | Floor | Frames | Path error, straights | Path error, curves |
|---|---|---|---|---|
| Orange (trained) | Carpet (trained) | 263 | 0.05 m | 0.06 m |
| Orange | Dark carpet | 268 | 0.04 m | 0.10 m |
| Orange | Tiles | 267 | 0.05 m | 0.09 m |
| Grey | Carpet | 275 | 0.09 m | 0.17 m |
| Grey | Dark carpet | 271 | 0.05 m | 0.14 m |
| Grey | Tiles | 268 | 0.08 m | 0.17 m |
| Blue | Carpet | 277 | 0.05 m | 0.15 m |
| Blue | Dark carpet | 278 | 0.05 m | 0.16 m |
| Blue | Tiles | 270 | 0.07 m | 0.13 m |

Curves are always harder than straights, and unfamiliar colors widen that gap. Measured against the average track width of 1.05 m, error ranges from about **5% of the track width** in the trained look to about **16%** in the hardest one.

<details>
<summary>Chart</summary>

![Open-loop path error by condition](docs/images/open_loop_by_appearance.png)

</details>

### Model and data

| Item | Value |
|---|---|
| Parameters | **24.9 M**: 21.7 M ViT-Small encoder + 3.2 M top-down decoder and heads |
| Input | One 320×240 camera frame (resized to 224×224) |
| Output | 6 waypoints, 1.0–2.5 m ahead, 0.3 m apart |
| Training data | 15 tracks (`lab_00`–`lab_14`), about 30,000 labelled frames |
| Held-out tracks | `lab_15` (development), `lab_16`–`lab_20` (never touched) |
| Camera rate in simulation | About 5 frames per second (laptop, WSL2, integrated graphics) |

---

## How it works

![TRACE pipeline: training in simulation, then driving from the camera alone](docs/images/pipeline.png)

> [!NOTE]
> The track map is used only offline, to make labels and to grade drives. While driving, the model receives one camera frame and nothing else.

### 1. Training data

<p align="center"><img src="docs/images/training_labels.png" width="560" alt="Car off-center in a duct corridor with its six centerline labels"></p>

An autopilot that has the track map drives each training track while the camera is recorded.

- **Weave on purpose.** The expert drifts up to 25 cm off-center, so the camera records what a slightly-off car sees.
- **Label with the centerline.** Each frame gets 6 points on the map centerline, 1.0–2.5 m ahead of the car.
- **Learn to recover.** Off-center frames get labels that point back to the middle.

### 2. The model

![Model: ViT encoder, floor queries, decoder, six heatmaps](docs/images/model.png)

| Part | Details |
|---|---|
| Encoder | ViT-Small/16 from `timm` (`vit_small_patch16_224.augreg_in21k_ft_in1k`), fine-tuned. 196 patch tokens per image. |
| Geometry prior | Each cell of a floor grid around the car starts from the image feature where the camera sees that cell (inverse perspective mapping from the camera's own calibration). |
| Decoder | 640 floor queries, one per 20 cm of floor; 3 transformer layers of self-attention and cross-attention to all image tokens. This is how it fills in parts of a bend the camera cannot see. |
| Output | One heatmap per waypoint on a top-down grid: 0–4 m ahead, ±3.2 m sideways, 8 cm cells. The decoded peak is the waypoint in meters. |

### 3. Why predict on the floor, not on the image

![Version 1 vs version 2](docs/images/v1_vs_v2.png)

Version 1 predicted heatmaps in image pixels. On a sharp bend only 2 of the 6 waypoints are inside the picture, so the rest got no training signal and the model was 0.46–0.60 m off on bends. Version 2 places every waypoint on the floor grid, in view or not, and is 0.03–0.17 m off on bends of the unseen track. Version 1 is kept in `legacy/`.

### 4. Heatmaps to path

![Heatmaps on a straight and on a bend, in the camera view and top-down](docs/images/heatmaps_straight_and_bend.png)

<sub>Model output on the unseen track. Left: heatmaps drawn into the camera view. Right: the same heatmaps top-down; the dashed line is what the camera can see. Green circles = expert's waypoints. On the bend, the camera sees only 28%, 41%, 17%, 1%, 0% and 0% of the six heatmaps, and the model still places the far ones beside the expert's.</sub>

Each heatmap peak becomes one waypoint:

![Model path vs expert path, top-down, on a bend and a straight](docs/images/path_topdown.png)

<sub>Red = model's path, green = expert's path, blue = map centerline, grey = duct walls. Average error: 0.17 m on the bend, 0.02 m on the straight.</sub>

### 5. Controller

Pure pursuit steers toward the point 1.4 m along the predicted path and slows down in bends. Because the output is an ordinary path in meters, other path-following controllers such as MPC can use it unchanged.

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
docs/images/  Figures and videos used in this README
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

> [!NOTE]
> You need a checkpoint, `trace_vit_bev.pt`. It is too large for the repository; get it from the project's shared drive.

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

> [!WARNING]
> On slow machines Gazebo takes longer to start than the 30 seconds the simulator's spawner waits, and the car never appears (`SetEntityState: entity [f1tenth] does not exist` repeats forever). Raise the limit **before** building:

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

> [!WARNING]
> Keep `--no-deps` on `timm`. Without it, pip replaces the numpy that ROS depends on and the simulator nodes break.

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

> [!WARNING]
> The camera must be **320×240**, the same as in the training recordings. Always pass `map_name:=lab_XX`: only `lab_00`–`lab_20` launch as shipped.

Watch the predicted path on the camera image with `ros2 run rqt_image_view rqt_image_view /trace/overlay`. Use `gui:=true` to see the Gazebo window; it costs frame rate on weak graphics.

When the model stops, press Ctrl-C in the recorder, then the simulator, and score the drive:

```bash
python3 eval_drive.py --episode $(ls -d test_drives/lab_19/ep_* | tail -1) --map lab_19
```

This prints laps, duct contacts, closest approach and distance from the centerline, and saves `drive_eval.png` (like the plots under [Results](#closed-loop-driving)) in the episode folder.

<details>
<summary><code>model_drive.py</code> options</summary>

| Option | Default | Use it when |
|---|---|---|
| `--speed` | 0.8 | Lower to 0.4 if the car touches ducts on hairpins |
| `--lookahead` | 1.4 | Raise if it weaves on straights; lower if it cuts corners |
| `--steer-gain` | 1.0 | Lower to about 0.85 if it turns too hard into bends |
| `--smooth` | 0.0 | Raise to about 0.3 if the steering is jerky |
| `--curve-slow` | 0.45 | How much to slow down when steering hard (0–0.8) |
| `--duration` | 0 | Stop after this many simulated seconds (0 = until Ctrl-C) |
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

`test_all.py` starts the simulator, then drives and scores each track in both directions, unattended (22 drives, 2.5–3 hours). Without `--maps` it tests only the held-out tracks `lab_15`–`lab_20`. `compare_results.py` groups the drives into **Trained on** (`lab_00`–`lab_14`), **Development** (`lab_15`) and **Brand new** (`lab_16`–`lab_20`), and writes:

| File | Content |
|---|---|
| `robustness.png` | One panel per measure, one mark per drive, grouped (the figure under [Results](#seen-vs-unseen-tracks-22-drives)) |
| `robustness_table.csv` | One row per group |
| `robustness_drives.csv` | One row per drive |

---

## Full pipeline: record, label, train

Only needed to retrain or add data.

**1. Record.** For each track and direction, `record_all.py` starts the simulator, waits for the car (spawning it itself if the simulator's spawner gives up), runs the recorder and two laps of the weaving autopilot, then shuts down. Recordings go to `data/lab_XX/ep_*/`. Without `--maps` it records the 15 training tracks `lab_00`–`lab_14`.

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

> [!WARNING]
> Pass `--labels centerline --spacing 0.3` explicitly. The script's defaults (`--labels driven`, `--spacing 0.5`) produce labels the trained model was not built for.

**3. Train (Colab).** Upload `trace_data.tar.gz` to the top level of Google Drive, open `notebooks/TRACE_train_bev.ipynb` in Colab with a T4 GPU, and run all cells. It trains on every `lab_*` folder except `lab_15` for 12 epochs, reports errors in meters for curves and straights, and saves the best checkpoint to `My Drive/trace_runs/trace_vit_bev.pt`.

**4. Inspect (Colab).** `notebooks/TRACE_inspect_bev.ipynb` shows, for each frame, the predicted heatmaps, the predicted path against the label and the map centerline, and the camera view, plus error tables. Paste `camera_heatmap_cell.py` into a new cell to get the camera-view heatmaps shown under [How it works](#4-heatmaps-to-path).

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

1. **Simulation refinement:** train on Purdue's Gilbreth GPU cluster, and move to CARLA for more realistic physics and scenes.
2. **Obstacle avoidance:** boxes on the track, an expert that swerves around the ones the camera can see, and the same model fine-tuned on that data (in progress).
3. **Local directions from a vision-language model:** instead of a reference line, a VLM reads the camera for exits, signs and junctions, combines them with GPS, and tells TRACE "straight", "left" or "right". The transformer then generates the matching path.
4. **Safety and memory:** a sampling-based controller (MPPI) that checks the predicted path before following it, and memory of recent frames so the car remembers obstacles it has passed.
5. **Applications:** a first-pass race line on a new course for RoboRacer (formerly F1TENTH), then a real car.

## Limitations

- Simulation only so far. Training used one visual environment (orange ducts, light-grey carpet); the appearance tests above show how far that carries.
- Training labels need an occupancy map of each training track. Driving does not.
- Assumes a flat floor and a fixed camera mount.
- About 5 camera frames per second on the test laptop; reaction delay is not compensated.

## Team

| Role | Names |
|---|---|
| Students | Connor Coladonato, Anand Krishnan, Liam Yates |
| Mentors | Professor Labi, Andres Felipe Hoyos, Richard Osita Alazu, Reed, Joseph Freer, Jayesh Milind Fasate |

Part of the Autonomous Race Engineering Systems (ARES) Vertically Integrated Projects (VIP) team at Purdue University, with the Center for Connected and Automated Transportation (CCAT). The project is inspired by RoboRacer, the autonomous RC racing competition.

## Acknowledgements and references

- Simulator: [jfasate/f1tenth_gym_gazebo](https://github.com/jfasate/f1tenth_gym_gazebo)
- A. Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," ICLR 2021 ([arXiv:2010.11929](https://arxiv.org/abs/2010.11929)); pretrained weights via [timm](https://github.com/huggingface/pytorch-image-models)
- A. Vaswani et al., "Attention is all you need," NeurIPS 2017
- Z. Li et al., "BEVFormer: Learning bird's-eye-view representation from multi-camera images via spatiotemporal transformers," ECCV 2022
- J. Philion and S. Fidler, "Lift, splat, shoot: Encoding images from arbitrary camera rigs by implicitly unprojecting to 3D," ECCV 2020
- R. C. Coulter, "Implementation of the pure pursuit path tracking algorithm," CMU-RI-TR-92-01, 1992
- N. Koenig and A. Howard, "Design and use paradigms for Gazebo, an open-source multi-robot simulator," IROS 2004
- M. O'Kelly et al., "F1TENTH: An open-source evaluation environment for continuous control and reinforcement learning," PMLR vol. 123, 2020
- S. Ross, G. J. Gordon, and J. A. Bagnell, "A reduction of imitation learning and structured prediction to no-regret online learning," AISTATS 2011

The full IEEE-format reference list is in the research talk.
