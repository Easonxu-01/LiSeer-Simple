# LiSeer

**Zero-shot Generalizable LiDAR Semantic Segmentation via Scene–Sensor Disentanglement**

[Project page](https://easonxu-01.github.io/LiSeer-Simple/) · [Code Ocean capsule](https://codeocean.com/capsule/6152219/tree/v1) · [Pretrained weights](https://cloud.tsinghua.edu.cn/d/6d0d7ba5e36449fa96cf/)

LiSeer is a sensor-agnostic LiDAR semantic-segmentation model. It separates the structure of the scene from the sampling pattern of the sensor, so a model trained on one LiDAR can be applied to LiDARs it has never seen, without fine-tuning.

This repository contains the **inference code** of LiSeer:

- `infer.py` runs a trained checkpoint on raw `.bin` LiDAR scans and writes a semantic label for every point.
- `videoviewer.py` displays the predictions together with the camera image and a drivable-area grid.

The same code runs as a [Code Ocean capsule](https://codeocean.com/capsule/6152219/tree/v1), where the environment, the weights and scans from three vehicles are already set up.

## Installation

Ubuntu 22.04, Python 3.10, PyTorch 2.1.0 and CUDA 11.8. **A CUDA GPU is required**: the sparse max-pooling in spconv has no CPU implementation.

Install PyTorch first, then the other packages in this order:

```bash
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
pip install mmengine==0.10.3
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html
pip install spconv-cu118==2.3.6
pip install torch-scatter==2.1.2+pt21cu118 -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
pip install numpy==1.26.4 numba==0.58.1 open3d==0.18.0 plyfile==1.1.1 pyyaml scipy tqdm PyQt5
```

[`requirements.txt`](requirements.txt) lists the pinned versions. On a minimal system, `open3d`, OpenCV and Qt also need these packages:

```bash
apt-get install libgomp1 libgl1 libglib2.0-0 libfontconfig1 libfreetype6 libx11-6 libxext6 libxrender1 libsm6 libxcb1
```

## Weights and data

| Resource | Content | Link |
| --- | --- | --- |
| Pretrained weights | `LiSeer_SK_681.pth`, trained on SemanticKITTI, is the one used below | [Tsinghua Cloud](https://cloud.tsinghua.edu.cn/d/6d0d7ba5e36449fa96cf/) |
| Real-vehicle clips | Point clouds with LiSeer predictions from the three vehicles (`.ply` and `.label`) | [Tsinghua Cloud](https://cloud.tsinghua.edu.cn/d/26f0485231e5455eae19/) |

The scripts and results of the supplementary analyses are in [`review_analysis_public/`](review_analysis_public/).

Put the weights in `ckpts/`.

## Run inference

Place your scans in `<clip>/bin/`. Each `.bin` file is a `float32` array with four values per point (x, y, z, intensity), as in SemanticKITTI. The model uses the coordinates only.

```bash
export PYTHONPATH=.

# every scan in <clip>/bin/  ->  <clip>/pred_sk/
python infer.py projects/configs/pointocc/liseer_realdata_infer.py \
    --checkpoint ckpts/LiSeer_SK_681.pth \
    --data-root /path/to/clip

# a single scan  ->  written next to the .bin file
python infer.py projects/configs/pointocc/liseer_realdata_infer.py \
    --checkpoint ckpts/LiSeer_SK_681.pth \
    --bin /path/to/000000.bin
```

> [!IMPORTANT]
> **Check the ground height of your scans.** The SemanticKITTI weights expect the ground at about z = −1.75 m. If the ground in your scans lies at a different height, you must shift the scans, otherwise the predictions are not reliable. The shift is off by default. To turn it on, edit `projects/configs/pointocc/liseer_realdata_infer.py`: set `coor_alignment = True` and `shift_coors=[0, 0, dz]`, where `dz` is the ground height of your scans plus 1.75 m. For example, if your ground is at z = −2.10 m, then `dz` is −0.35. The code subtracts `dz` from z.

Each frame gives two files, `<frame>.label` (`uint32`, one label per point) and `<frame>.ply`. Points outside the range of the model (±51.2 m in x and y, −5 to 3 m in z) are removed first, so both files describe the same remaining points in the same order.

| Option | Meaning |
| --- | --- |
| `--pred-dir <dir>` | Output folder; created if it does not exist |
| `--gpus 0,2` | GPUs to use. By default the frames are shared among all visible GPUs |
| `--list-txt <file>` | Run only the frames listed in this file (one name per line, path relative to the data root) |
| `--workers-per-gpu <n>` | Data-loading workers per process (default 4) |

### Classes

| ID | Class | ID | Class |
| --- | --- | --- | --- |
| 0 | Other | 4 | Nature |
| 1 | Driveable Ground | 5 | Living Being |
| 2 | Structure | 6 | Objects (named "Movable Objects" in the viewer) |
| 3 | Vehicle | 7 | Other Ground |

## Visualization

```bash
python videoviewer.py --data-dir /path/to/clips
```

The viewer expects one folder per vehicle or clip, `<clips>/<clip>/`, and finds every subfolder with `.label` files by itself. Each frame shows the camera image (if `<clip>/png/` exists), the point cloud from above, coloured by class, and a drivable-area grid derived from the predictions.

If the predictions are stored elsewhere, add `--pred-dir <root>`. On a machine without a display, render the frames to images and video instead:

```bash
python videoviewer.py --data-dir /path/to/clips --export out/vis --max-frames 50 --video --fps 10
```

## Code Ocean

The capsule applies one checkpoint, trained only on SemanticKITTI (64-beam), to three vehicles with other LiDARs, without fine-tuning:

| Folder | Vehicle | LiDAR |
| --- | --- | --- |
| `CS55` | TH-CS55 | 128-beam |
| `Wildcat` | TH-AVT | 80-beam |
| `YHS` | TH-Courier | 32-beam |

`run` is the script behind its Reproducible Run. It reads scans and weights from `/data`, writes the predictions to `/results`, and renders the viewer to video, because no display is available there. `visualize.ipynb` steps through the rendered frames in a cloud workstation.

## Repository layout

```
infer.py                      inference
videoviewer.py                viewer
run, visualize.ipynb          Code Ocean entry script and notebook
projects/
  configs/pointocc/           inference config and label mapping
  unilidar_plugin/            model and data pipeline
review_analysis_public/       scripts and results of the supplementary analyses
docs/                         project page
```

## Citation

```bibtex
@article{xu2026liseer,
  title   = {Zero-shot Generalizable LiDAR Semantic Segmentation
             via Scene--Sensor Disentanglement},
  author  = {Xu, Zikun and others},
  journal = {Preprint},
  year    = {2026}
}
```

## License

[Apache License 2.0](LICENSE)
