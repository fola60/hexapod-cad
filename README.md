# Hexapod CAD

CAD and simulation files for a six-legged walking robot, built for a final-year
robotics project (TU Dublin, TU857). The robot is designed in Fusion 360 and
trained with reinforcement learning in MuJoCo.

![Simulation preview](docs/sim_preview.png)

## Robot at a glance

| | |
|---|---|
| Legs | 6, three per side, 3 joints each (hip yaw, femur pitch, knee) |
| Servos | 18 × Feetech STS3215 C018 (12 V serial bus) |
| Leg lengths | femur 75 mm, tibia 80 mm |
| Hip layout | 240 × 170 mm, corner legs angled out 45° |
| Joint limits | hip ±30°, femur ±60°, knee ±60° |
| Battery | 3S LiPo, 2200 mAh |
| Controller | ESP32-S3 + Waveshare bus servo adapter |
| IMU | Adafruit BNO085 |
| Printer | Elegoo Centauri Carbon 2 (256 mm bed) |
| Materials | PETG for structure, TPU 95A for feet |

## Folders

| Folder | Contents |
|---|---|
| `cad/` | Fusion 360 designs (`.f3d`), organized into body, leg and assembly folders |
| `step/` | STEP exports, for opening in any CAD program |
| `stl/` | Printable parts |
| `sim/` | MuJoCo model and the script that generates it |
| `docs/` | Notes and images |

## CAD files

Open `cad/assemblies/Robot_Presentation_Assembly.f3d` for the complete assembled
robot. A matching export is available at
`step/assemblies/Robot_Presentation_Assembly.step` for other CAD programs.

The custom part designs are in `cad/body/` and `cad/leg/`, with matching STEP
exports under `step/body/` and `step/leg/`:

- Body: base plate, middle plate and top plate, including their modeled mounts,
  clamps, lid and handle.
- Leg: hip bracket, thigh, femur, calf and foot.


## Simulation

`sim/gen_crab.py` builds `sim/crab.xml` from named dimensions and masses at the
top of the script, in the same spirit as Fusion's user parameters. Change a
number, then rebuild:

## Training
Traing configuration and files are based on https://github.com/vwxyzjn/cleanrl PPO implementation.

```sh
pip install mujoco
python sim/gen_crab.py
python -m mujoco.viewer --mjcf sim/crab.xml
```



