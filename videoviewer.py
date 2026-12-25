#!/usr/bin/env python3
"""
Drivable-Area Viewer  (3-column BEV GUI)
========================================
Rewritten from the original point-cloud segmentation viewer, keeping all
interactions but switching to a three-column layout:

  Column 1 : camera image (CS55 six-view mosaic / single camera)
  Column 2 : colour-rendered semantic segmentation (BEV, one prediction source)
  Column 3 : drivable-area grid map derived from those labels (BEV)

Main additions / changes:
  * Top "Source" combo: pick one auto-discovered prediction folder (drives columns 2-3)
  * Top "Grid res" combo: default 0.1 m, options 0.05 / 0.1 / 0.2 / 0.5
  * Top "Fill holes" check box: on by default (dilation fills ground gaps)
  * BEV range defaults to +/-40 m; columns 2 and 3 share the same range
  * Drivable value map: 1->1.0 ground, 7->0.8 other ground, 4->0.1 vegetation,
    0/2/3/5/6->0.0 obstacle; (0,1] renders grey, 0 red, empty black
  * Hole filling ports the C++ Pass3 logic: only empty cells are filled; obstacles
    and their halo are barriers that never spread or receive fill, and small
    isolated seeds are dropped so distant errors do not grow into blocks
  * The drivable grid is cached (key = vehicle/frame/source/range/resolution/fill)
  * Top "Plan traj" toggle + "len": sampling-based local trajectory planning on the
    current grid; candidates and the best trajectory are drawn on column 3

Data layout (same as the original program):
  BASE_DIR/<vehicle>/<ply folder>/<frame>.ply    -> point geometry (read once)
  BASE_DIR/<vehicle>/<pred_folder>/<frame>.label -> per-point int32 labels
  BASE_DIR/<vehicle>/png[/<view>]/<frame>.png    -> camera images
"""

import sys
import os
import argparse
import base64
import time
from collections import OrderedDict

try:                                  # Optional: the scipy EDT distance field makes planner
    from scipy import ndimage as _scipy_ndimage   # collision checks ~10x faster; without it we
except ImportError:                   # fall back to an integral-image box approximation.
    _scipy_ndimage = None

import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QComboBox,
    QGridLayout, QVBoxLayout, QHBoxLayout, QScrollArea,
    QSizePolicy, QFrame, QSpinBox, QStatusBar, QLineEdit,
    QShortcut, QGroupBox, QPushButton, QDesktopWidget, QCheckBox
)
from PyQt5.QtGui import (
    QImage, QPixmap, QFont, QPainter, QColor, QPen, QKeySequence,
    QBrush, QPolygonF, QPainterPath
)
from PyQt5.QtCore import Qt, QSize, QTimer, QPointF

# ===========================================================================
# PLY loading: open3d -> plyfile -> hand-written parser
# ===========================================================================
_PLY_READER = None
try:
    import open3d as o3d
    _PLY_READER = 'open3d'
except ImportError:
    pass
if _PLY_READER is None:
    try:
        from plyfile import PlyData
        _PLY_READER = 'plyfile'
    except ImportError:
        _PLY_READER = 'manual'


def read_ply_points(path: str) -> np.ndarray:
    """Read a PLY file -> Nx3 float64 array."""
    if _PLY_READER == 'open3d':
        pcd = o3d.io.read_point_cloud(path)
        return np.asarray(pcd.points).reshape(-1, 3)
    elif _PLY_READER == 'plyfile':
        from plyfile import PlyData
        ply = PlyData.read(path)
        v = ply['vertex']
        return np.column_stack([np.array(v['x'], dtype=np.float64),
                                np.array(v['y'], dtype=np.float64),
                                np.array(v['z'], dtype=np.float64)])
    else:
        pts = []
        num_vertex = 0
        x_idx, y_idx, z_idx = 0, 1, 2
        with open(path, 'rb') as f:
            first_line = f.readline().decode('ascii', errors='ignore').strip()
            if first_line != 'ply':
                raise ValueError(f"Not a PLY file: {path}")
            is_binary = False
            prop_idx = 0
            while True:
                line = f.readline().decode('ascii', errors='ignore').strip()
                if line.startswith('format binary'):
                    is_binary = True
                if line.startswith('element vertex'):
                    num_vertex = int(line.split()[-1])
                if line.startswith('property'):
                    name = line.split()[-1]
                    if name == 'x':   x_idx = prop_idx
                    elif name == 'y': y_idx = prop_idx
                    elif name == 'z': z_idx = prop_idx
                    prop_idx += 1
                if line == 'end_header':
                    break
            if is_binary:
                data = np.fromfile(f, dtype=np.float32,
                                   count=num_vertex * prop_idx)
                data = data.reshape(num_vertex, prop_idx)
                return np.column_stack([data[:, x_idx],
                                        data[:, y_idx],
                                        data[:, z_idx]]).astype(np.float64)
            else:
                for _ in range(num_vertex):
                    line = f.readline().decode('ascii', errors='ignore').strip()
                    vals = line.split()
                    pts.append([float(vals[x_idx]),
                                float(vals[y_idx]),
                                float(vals[z_idx])])
        return np.array(pts, dtype=np.float64)


def read_labels(path: str) -> np.ndarray:
    return np.fromfile(path, dtype=np.int32)


# ===========================================================================
# Configuration
# ===========================================================================
# Real-vehicle data root. Defaults to <repo>/data/Real_data (the data/ symlink);
# override with the LISEER_DATA_DIR env var (e.g. on Code Ocean: /data/Real_data).
BASE_DIR = os.environ.get(
    'LISEER_DATA_DIR',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'Real_data'))

# Predictions (.ply + .label) root, when they do NOT live beside the data.
# Empty -> predictions are read from BASE_DIR (the classic layout).
# On Code Ocean infer writes to /results, so run with:
#   LISEER_DATA_DIR=/data  LISEER_PRED_DIR=/results
# and camera images keep loading from /data while geometry+labels come from /results.
PRED_DIR = os.environ.get('LISEER_PRED_DIR', '')


def pred_root():
    """Root holding <vehicle>/<pred_folder>/*.ply|*.label."""
    return PRED_DIR or BASE_DIR

VEHICLE_CONFIGS = {
    'CS55': {
        'display_name': 'TH-CS55',
        'multi_cam': True,
        'cam_views': ['FL', 'FR', 'FW', 'RL', 'RN', 'RR'],
    },
    'Wildcat': {
        'display_name': 'TH-AVT',
        'multi_cam': False,
        'cam_views': None,
    },
    'YHS': {
        'display_name': 'TH-Courier',
        'multi_cam': False,
        'cam_views': None,
    },
}

# Prediction sources are not hard-coded: ANY subdirectory of a vehicle folder holding
# .label files is auto-discovered, so custom infer output dirs (e.g. pred_mine) show up
# in the drop-down by themselves. The map below only supplies nicer display names.
PRED_DISPLAY_NAMES = {
    'pred_ori_nu': 'Pred-Ori-Nu', 'pred_nu': 'Pred-Nu',
    'pred_ori_sk': 'Pred-Ori-SK', 'pred_sk': 'Pred-SK',
    'pred_ori_waymo': 'Pred-Ori-Waymo', 'pred_waymo': 'Pred-Waymo',
}
# Preferred default source / geometry folder when present
PREFERRED_PRED_FOLDER = 'pred_sk'
# Directories that never hold predictions
NON_PRED_DIRS = {'bin', 'png', 'velodyne', 'lidar', 'pointcloud',
                 'image', 'images', 'calib', 'labels', 'label'}


def _dir_has_ext(path, ext):
    """True if the directory holds at least one file ending in ext (early exit)."""
    try:
        with os.scandir(path) as it:
            for e in it:
                if e.name.endswith(ext):
                    return True
    except OSError:
        pass
    return False


def discover_pred_folders(vehicle_dir):
    """Every subdirectory holding .label files is a source; the preferred one comes first."""
    if not os.path.isdir(vehicle_dir):
        return []
    found = []
    for d in sorted(os.listdir(vehicle_dir)):
        if d in NON_PRED_DIRS:
            continue
        full = os.path.join(vehicle_dir, d)
        if os.path.isdir(full) and _dir_has_ext(full, '.label'):
            found.append(d)
    found.sort(key=lambda d: (d != PREFERRED_PRED_FOLDER, d))
    return found


def discover_ply_folder(vehicle_dir, pred_folders):
    """Folder providing point geometry (.ply): prefer pred_sk, else any source with .ply."""
    for d in [PREFERRED_PRED_FOLDER] + list(pred_folders):
        full = os.path.join(vehicle_dir, d)
        if os.path.isdir(full) and _dir_has_ext(full, '.ply'):
            return d
    return PREFERRED_PRED_FOLDER


def pred_display_name(folder):
    return PRED_DISPLAY_NAMES.get(folder, folder)

# Segmentation palette: source values are BGR, reversed to RGB for Qt display
_COLOR_MAP_BGR_RAW = {
    0: [0, 0, 0],
    1: [250, 217, 213],
    2: [117, 166, 240],
    3: [161, 233, 157],
    4: [250, 206, 160],
    5: [255, 242, 204],
    6: [186, 200, 211],
    7: [225, 213, 231],
}
COLOR_MAP_RGB = {k: list(reversed(v)) for k, v in _COLOR_MAP_BGR_RAW.items()}

CLASS_NAMES = {
    0: 'Other',
    1: 'Driveable Ground',
    2: 'Structure',
    3: 'Vehicle',
    4: 'Nature',
    5: 'Living Being',
    6: 'Movable Objects',
    7: 'Other Ground',
}

_COLOR_LUT = np.full((256, 3), 40, dtype=np.uint8)
for _k, _v in COLOR_MAP_RGB.items():
    _COLOR_LUT[_k] = _v

BEV_BG = np.array([255, 255, 255], dtype=np.uint8)   # white background for the seg BEV


# ===========================================================================
# Drivable-grid core (pure numpy, unit-tested)
# ===========================================================================
N_CLASSES = 8
# label -> drivable value
#   1 drivable ground -> 1.0 ; 7 other ground -> 0.8 ; 4 nature -> 0.30
#   0/2/3/5/6 -> 0.0 (obstacle)
DRIVABLE_LUT = np.zeros(N_CLASSES, dtype=np.float32)
DRIVABLE_LUT[1] = 1.0
DRIVABLE_LUT[7] = 0.8
DRIVABLE_LUT[4] = 0.30

COLOR_UNKNOWN = np.array([0, 0, 0], dtype=np.uint8)       # unknown / no points: black
COLOR_OBSTACLE = np.array([220, 30, 30], dtype=np.uint8)  # value == 0: red (very dangerous)
COLOR_EGO = np.array([0, 140, 255], dtype=np.uint8)       # ego-vehicle centre marker

# Ego self-return filter radius (m): points closer than this are mostly returns off the ego
# body and are often mis-labelled as Vehicle/Other. Left in the grid they form a ring of fake
# obstacles under the car that stalls every candidate at its start (render_bev filters alike).
EGO_SELF_RADIUS_M = 2.0

DEFAULT_FILL_PARAMS = dict(
    drive_thresh=0.79,   # observed >=0.81 => may seed the spread (true drivable ground = 1.0)
                        # observed <drive_thresh (with points) => barrier (obstacle/vegetation)
    fill_iters=60,      # rounds; each dilates 1 cell outward => bridges gaps up to ~iters*cell
                        # (raised to 60: sparse near-field scan lines need more rounds to fill)
    fill_decay=0.994,   # confidence decay per cell (farther = less certain; higher fills farther)
                        # 0.994 => reliably reaches ~3.5 m from a seed (until the value hits 0.81)
    baseline=0.7,       # floor for filled cells (filled ground stays at least mildly drivable)
    block_halo=2,       # barrier halo thickness in cells (2 => 5x5)
    # Isolated-seed removal (fixes distant mis-segmented cells growing into blocks): uses a
    # "neighbourhood support" test rather than connected-component size, because sparse LiDAR
    # road is itself a set of isolated cells (gaps between scan lines), so a pure size test
    # would kill real road. Test: fewer than min_support ground cells within support_radius.
    iso_support_radius=1.5,   # support test radius (m)
    iso_min_support=6,        # min ground cells required in that window (incl. self)
    # Segmentation-noise override (isolated cells inside the road mis-labelled as another
    # class should be filled in by surrounding ground). Test: non-ground cells within
    # noise_blk_radius <= noise_max_blockers AND ground cells within noise_ground_radius
    # >= noise_min_ground. Real obstacles (cars/people/poles) cluster, so they are kept.
    noise_blk_radius=0.3,     # test 1 (isolated): non-ground neighbourhood radius (m)
    noise_max_blockers=2,     # max non-ground cells allowed in it (incl. self); 0 = disable test 1
    noise_ground_radius=1.0,  # ground-support radius shared by both tests (m)
    noise_min_ground=12,      # min ground cells required within that radius
    # Test 2 (arc / ribbon soft noise): when a whole scan line is mis-labelled as a low-value
    # class its cells neighbour each other and fail the "isolated" test, so use "ground
    # dominance" instead: cell value > noise_soft_min_value (excludes hard 0-value obstacles)
    # and ground count >= noise_soft_ratio x non-ground count (an arc is 1-D and ground is 2-D,
    # so in-road arcs score 3-6, while real kerb vegetation scores <=1 and is kept).
    noise_soft_ratio=2.0,     # ground/non-ground dominance threshold; 0 = disable test 2
    noise_soft_min_value=0.05,  # values <= this are hard obstacles, never soft-overridden
    noise_passes=2,           # override passes: pass 2 clears leftovers exposed by pass 1
    # Test 3 (enclosed on both sides): arcs hugging a dense barrier (vegetation belt / wall)
    # have their 1 m window polluted by the barrier, so the test 2 dominance ratio fails (which
    # is why lowering the ratio never removed the residual ring). Use geometry instead: close
    # the drivable region and override soft cells (value > 0) trapped in the gap, then refill.
    noise_env_radius=1,     # closing radius (m): clears rings up to 2*radius wide; 0 = disable
    noise_env_hi=0.8,         # "high-confidence drivable" threshold (observed or filled >= this)
    noise_env_open=0.2,       # opening radius (m) applied to the high-confidence region first:
                              # fill can seep through halo gaps into the vegetation belt as
                              # thin-linked pockets; opening cuts those links and drops the
                              # pockets, leaving only solid road as the enclosure basis
)

_OFFSETS8 = [(-1, -1), (-1, 0), (-1, 1),
             (0, -1),           (0, 1),
             (1, -1),  (1, 0),  (1, 1)]


def compute_drivable_grid(points, labels, range_m=40.0, cell_size=0.1,
                          max_grid=2000):
    """
    Point cloud + segmentation labels -> (grid (GxG float, NaN = empty), G, eff_cell)
    grid[r,c] = minimum drivable value of all points in the cell (most dangerous wins);
                one obstacle point therefore paints the whole cell as obstacle (0 = red).
    Empty cells are NaN. Orientation matches the seg BEV: +x (front) up, +y (left) left.
    """
    eff_cell = float(cell_size)
    G = int(round(2.0 * range_m / eff_cell))
    if G > max_grid:                      # resolution cap, guards memory blow-up / stutter
        eff_cell = 2.0 * range_m / max_grid
        G = max_grid
    G = max(1, G)

    grid = np.full((G, G), np.nan, dtype=np.float32)
    if points is None or labels is None or len(points) == 0 or len(labels) == 0:
        return grid, G, eff_cell

    n = min(len(points), len(labels))
    pts = np.asarray(points[:n], dtype=np.float64)
    lbl = np.asarray(labels[:n])

    x = pts[:, 0]
    y = pts[:, 1]
    # Drop out-of-range points and near-field ego self-returns: the latter are often
    # mis-labelled as Vehicle and fake obstacles under the car (render_bev filters <2 m too)
    m = ((np.abs(x) < range_m) & (np.abs(y) < range_m)
         & (x * x + y * y >= EGO_SELF_RADIUS_M * EGO_SELF_RADIUS_M))
    x, y, lbl = x[m], y[m], lbl[m]
    if len(x) == 0:
        return grid, G, eff_cell

    row = ((range_m - x) / (2.0 * range_m) * (G - 1)).astype(np.int64)
    col = ((range_m - y) / (2.0 * range_m) * (G - 1)).astype(np.int64)
    np.clip(row, 0, G - 1, out=row)
    np.clip(col, 0, G - 1, out=col)

    flat = row * G + col
    lbl_c = np.clip(lbl, 0, N_CLASSES - 1).astype(np.int64)

    # Each cell keeps its most dangerous label: the lowest drivable value wins
    # (obstacle 0 < vegetation 0.1 < other ground 0.8/1.0), so mixed cells still show red
    uniq, inv = np.unique(flat, return_inverse=True)
    drivable_vals = DRIVABLE_LUT[lbl_c].astype(np.float32)   # per-point drivable value
    cell_min = np.full(uniq.shape[0], np.inf, dtype=np.float32)
    np.minimum.at(cell_min, inv, drivable_vals)              # aggregate per cell by minimum

    flat_grid = grid.reshape(-1)
    flat_grid[uniq] = cell_min
    return grid.reshape(G, G), G, eff_cell


def _dilate_n(mask, n):
    """Dilate a boolean mask n times with 8-connectivity (in-place slicing, fast)."""
    out = mask.copy()
    for _ in range(max(1, int(n))):
        prev = out
        out = prev.copy()
        G, H = prev.shape
        pu = prev.astype(np.uint8)
        acc = np.zeros_like(pu)
        for dr, dc in _OFFSETS8:
            rds, rde = max(0, -dr), G - max(0, dr)
            cds, cde = max(0, -dc), H - max(0, dc)
            acc[rds:rde, cds:cde] |= pu[rds + dr:rde + dr, cds + dc:cde + dc]
        out |= acc.astype(bool)
    return out


def _integral_image(mask):
    """Boolean mask -> (G+1)x(H+1) integral image (O(1) counting in any rectangle)."""
    a = mask.astype(np.int64)
    G, H = a.shape
    ii = np.zeros((G + 1, H + 1), dtype=np.int64)
    ii[1:, 1:] = a.cumsum(0).cumsum(1)
    return ii


def _box_sum_at(ii, rows, cols, r):
    """Count, on integral image ii, the cells in a box of half-width r centred at each
    (rows, cols) point (sampled only at those coords; borders are clamped)."""
    G = ii.shape[0] - 1
    H = ii.shape[1] - 1
    r0 = np.clip(rows - r, 0, G)
    r1 = np.clip(rows + r + 1, 0, G)
    c0 = np.clip(cols - r, 0, H)
    c1 = np.clip(cols + r + 1, 0, H)
    return ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]


def _isolated_seed_ban_mask(ground, cell, support_radius, min_support):
    """
    Find isolated ground seeds surrounded by emptiness: a ground cell with fewer than
    min_support ground cells (incl. itself) inside a support_radius box is treated as a
    mis-segmentation. Such cells still display normally but may not seed hole filling,
    which stops single mis-labelled ground cells in far, nearly empty regions from
    dilating outward and growing into a square filled block.

    Why not connected-component size: real road under sparse LiDAR is itself a set of
    non-adjacent cells (gaps between scan lines/rings), so a size test would ban the whole
    road surface and leave it unfilled. Neighbourhood support works instead: a legitimate
    road cell always has other road observations within a metre or two, an isolated one does not.
    Implemented with an integral image, O(G^2), no scipy required.
    """
    if not ground.any():
        return np.zeros_like(ground, dtype=bool)
    r = max(1, int(round(support_radius / max(cell, 1e-6))))
    rows, cols = np.nonzero(ground)
    cnt = _box_sum_at(_integral_image(ground), rows, cols, r)  # includes self
    ban = np.zeros_like(ground, dtype=bool)
    sel = cnt < int(min_support)
    ban[rows[sel], cols[sel]] = True
    return ban


def fill_drivable_grid(grid, cell=0.1, **params):
    """
    Ground-guided hole filling (fast path, identical in meaning to per-round max morphology):
      - only empty cells are filled;
      - non-drivable observations (obstacle/vegetation) and their halo are barriers that are
        never filled and never spread; growth is outward from real ground (>=drive_thresh) only,
      - segmentation-noise override (three tests): (1) isolated non-ground cells ringed by ground;
        (2) arc/ribbon soft noise inside the road where ground observations dominate;
        (3) arcs enclosed on both sides by high-confidence drivable area (closing the filled
        result exposes the gap; this handles rings hugging vegetation/walls where test 2 fails) --
        matched cells count as unobserved and get filled (hard 0-value obstacles never qualify);
      - isolated-seed removal: unsupported mis-labelled ground cells do not spread;
      - speed-up: when all seeds share one value (1.0 by default) and baseline < drive_thresh,
        a multi-source BFS distance field yields ring d = seed*decay^d in a single pass,
        strictly equivalent to per-round dilation and 5-10x faster; other configs fall back.
    cell: grid edge length (m), used to convert the radius parameters from metres to cells.
    """
    p = dict(DEFAULT_FILL_PARAMS)
    p.update(params or {})
    drive_thresh = float(p['drive_thresh'])
    fill_iters = int(p['fill_iters'])
    decay = float(p['fill_decay'])
    baseline = float(p['baseline'])
    block_halo = int(p['block_halo'])
    iso_radius = float(p.get('iso_support_radius', 1.5))
    iso_min = int(p.get('iso_min_support', 6))
    nz_blk_r = float(p.get('noise_blk_radius', 0.3))
    nz_blk_max = int(p.get('noise_max_blockers', 2))
    nz_gnd_r = float(p.get('noise_ground_radius', 1.0))
    nz_gnd_min = int(p.get('noise_min_ground', 12))

    filled = grid.astype(np.float32, copy=True)
    has_points = np.isfinite(grid)
    G, H = filled.shape
    cell = max(float(cell), 1e-6)

    # ---- 1) segmentation-noise override: two tests, several passes ----
    #   test 1 (isolated cell): non-ground within 0.3 m <= noise_max_blockers, ground support ok;
    #   test 2 (arc/ribbon soft noise): non-zero value (excludes hard obstacles) and, within 1 m,
    #     ground count >= noise_soft_ratio x non-ground count (ground dominance => in-road error).
    #   Matched cells become unobserved -> filled by surrounding ground, and stop forming a halo.
    #   Multiple passes: once the main arc is gone, kerb leftovers become isolated for test 1.
    nz_ratio = float(p.get('noise_soft_ratio', 2.0))
    nz_soft_min = float(p.get('noise_soft_min_value', 0.05))
    nz_passes = int(p.get('noise_passes', 2))
    if nz_blk_max > 0 or nz_ratio > 0:
        rb = max(1, int(round(nz_blk_r / cell)))
        rg = max(1, int(round(nz_gnd_r / cell)))
        ground0 = has_points & (filled >= drive_thresh)
        ii_gnd = _integral_image(ground0)          # ground observations never change, build once
        for _ in range(max(1, nz_passes)):
            blocker0 = has_points & (filled < drive_thresh)
            rows, cols = np.nonzero(blocker0)
            if not rows.size:
                break
            ii_blk = _integral_image(blocker0)
            cnt_gnd = _box_sum_at(ii_gnd, rows, cols, rg)
            sel = np.zeros(rows.size, dtype=bool)
            if nz_blk_max > 0:                     # test 1: isolated
                cnt_blk = _box_sum_at(ii_blk, rows, cols, rb)
                sel |= (cnt_blk <= nz_blk_max) & (cnt_gnd >= nz_gnd_min)
            if nz_ratio > 0:                       # test 2: ground-dominated soft noise
                vals = filled[rows, cols]
                cnt_all = _box_sum_at(ii_blk, rows, cols, rg)
                sel |= ((vals > nz_soft_min)
                        & (cnt_gnd >= nz_gnd_min)
                        & (cnt_gnd >= nz_ratio * cnt_all))
            if not sel.any():
                break
            filled[rows[sel], cols[sel]] = np.nan  # override noise -> hand it to the filler
            keep = np.ones_like(has_points)
            keep[rows[sel], cols[sel]] = False
            has_points = has_points & keep

    # ---- 2) isolated-seed removal (ground observations are unaffected, computed once) ----
    ground_obs = has_points & (filled >= drive_thresh)
    seed_ban = _isolated_seed_ban_mask(ground_obs, cell, iso_radius, iso_min)
    seeds = ground_obs & (~seed_ban)
    if not seeds.any() or fill_iters <= 0:
        return filled

    def _core(obs, hp):
        """Barriers/halo -> multi-source BFS (or iterative) fill. Called again after test 3."""
        out = obs.astype(np.float32, copy=True)
        blocker = hp & (out < drive_thresh)           # non-ground observations
        near_block = _dilate_n(blocker, block_halo)   # barriers + halo
        fillable_base = (~hp) & (~near_block)         # only these cells may be filled

        seed_vals = out[seeds]
        uniform = float(seed_vals.max()) - float(seed_vals.min()) < 1e-6
        if uniform and baseline < drive_thresh:
            # ---- fast path: multi-source BFS distance field (equals per-round dilation) ----
            # all seeds share value v0: ring d = v0*decay^d (floored at baseline);
            # only rings still >= drive_thresh keep propagating => max depth d_relay+1.
            v0 = float(seed_vals.max())
            if 0.0 < decay < 1.0 and 0.0 < drive_thresh <= v0:
                d_relay = int(np.floor(np.log(drive_thresh / v0)
                                       / np.log(decay)))
            else:
                d_relay = fill_iters
            depth = max(0, min(fill_iters, d_relay + 1))
            frontier = seeds
            unwritten = fillable_base.copy()
            dist = np.zeros((G, H), dtype=np.int32)
            reached = np.zeros((G, H), dtype=bool)
            for d in range(1, depth + 1):
                if not frontier.any():
                    break
                nxt = np.zeros((G, H), dtype=bool)
                for dr, dc in _OFFSETS8:              # 8-neighbour boolean dilation (in place)
                    rds, rde = max(0, -dr), G - max(0, dr)
                    cds, cde = max(0, -dc), H - max(0, dc)
                    nxt[rds:rde, cds:cde] |= frontier[rds + dr:rde + dr,
                                                      cds + dc:cde + dc]
                nxt &= unwritten
                if not nxt.any():
                    break
                dist[nxt] = d
                reached |= nxt
                unwritten &= ~nxt
                frontier = nxt
            if reached.any():
                # ring chain = seed value times decay in float32 order (matches the loop bitwise)
                chain = np.concatenate([np.float32([v0]),
                                        np.full(depth, decay,
                                                dtype=np.float32)])
                dpow = np.cumprod(chain, dtype=np.float32)
                vals = np.maximum(dpow[dist[reached]], np.float32(baseline))
                out[reached] = np.clip(vals, 0.0, 1.0)
            return out

        # ---- fallback: non-uniform seeds / unusual params -> per-round max dilation ----
        dt32 = np.float32(drive_thresh)
        bl32 = np.float32(baseline)
        dc32 = np.float32(decay)
        for _ in range(fill_iters):
            seed = np.where(np.isfinite(out) & (out >= dt32) & (~seed_ban),
                            out, np.float32(-1.0)).astype(np.float32)
            dil = seed.copy()
            for dr, dc in _OFFSETS8:                  # 8-neighbour max dilation (in place)
                rds, rde = max(0, -dr), G - max(0, dr)
                cds, cde = max(0, -dc), H - max(0, dc)
                dv = dil[rds:rde, cds:cde]
                np.maximum(dv, seed[rds + dr:rde + dr, cds + dc:cde + dc],
                           out=dv)
            fillable = fillable_base & (~np.isfinite(out)) & (dil > 0.0)
            if not fillable.any():
                break
            proposed = np.clip(dil * dc32, 0.0, 1.0)
            out[fillable] = np.maximum(proposed[fillable], bl32)
        return out

    filled1 = _core(filled, has_points)

    # ---- 3) test 3 (enclosure / morphological closing): clear arcs near dense barriers ----
    #   Chebyshev-close the high-confidence drivable region D: closing(D)\D is the gap
    #   enclosed by D on both sides. Soft cells (value > 0) inside it can only be arcs
    #   embedded in the road: real vegetation has no D outside it, hard obstacles never apply.
    #   Overriding them releases their halo, so one more fill pass closes the whole ring.
    env_r = float(p.get('noise_env_radius', 0.7))
    env_hi = float(p.get('noise_env_hi', 0.8))
    env_open = float(p.get('noise_env_open', 0.2))
    if env_r > 0:
        k = max(1, int(round(env_r / cell)))
        D = np.isfinite(filled1) & (filled1 >= np.float32(env_hi))
        if env_open > 0:                              # opening first: keep only solid regions
            ko = max(1, int(round(env_open / cell)))
            Dc = _dilate_n(~_dilate_n(~D, ko), ko)
        else:
            Dc = D
        clo = ~_dilate_n(~_dilate_n(Dc, k), k)        # then Chebyshev closing
        soft = (has_points & (filled > np.float32(nz_soft_min))
                & (filled < np.float32(drive_thresh)))
        sel = soft & clo & (~D)
        if sel.any():
            filled[sel] = np.nan                      # override the enclosed arc noise
            has_points = has_points & (~sel)
            filled1 = _core(filled, has_points)
    return filled1


def render_drivable(grid, draw_ego=True, gray_floor=0):
    """
    grid -> GxGx3 uint8
      value in (0,1] -> grey (round(v*255), brighter = more drivable)
      value == 0     -> red
      NaN            -> black (unknown)
    """
    G = grid.shape[0]
    img = np.empty((G, G, 3), dtype=np.uint8)
    img[:] = COLOR_UNKNOWN

    finite = np.isfinite(grid)
    obst = finite & (grid <= 0.0)
    pos = finite & (grid > 0.0)

    v = np.where(finite, np.clip(grid, 0.0, 1.0), 0.0)
    if gray_floor > 0:
        gray = (gray_floor + v * (255 - gray_floor)).astype(np.uint8)
    else:
        gray = np.round(v * 255.0).astype(np.uint8)
    gray3 = np.stack([gray, gray, gray], axis=-1)

    img[pos] = gray3[pos]
    img[obst] = COLOR_OBSTACLE

    if draw_ego:
        cx = G // 2
        rad = max(2, G // 150)
        r0, r1 = max(0, cx - rad), min(G, cx + rad + 1)
        img[r0:r1, r0:r1] = COLOR_EGO
    return img


# ===========================================================================
# Ego icon & sampling-based local trajectory planning
# ===========================================================================
EGO_SIZE_M = (4.5, 1.5)          # ego bounding box (length along +x, width along +y) in m
                                 # width 1.9 for CS55-class vehicles (1.855 m); change per car
EGO_ICON_SCALE = 4.0 / 3.0       # icon scale relative to the true vehicle length in pixels
COLOR_TRAJ = (0, 255, 60)        # best planned trajectory (bright green, thick)
COLOR_CAND = (0, 210, 255)       # candidates (bright cyan; only feasible ones are drawn)
COLOR_REF = (255, 140, 0)        # reference path (bright orange dashed)
COLOR_EGO_FILL = (0, 200, 255)   # ego fill (bright cyan)
COLOR_EGO_EDGE = (0, 40, 90)     # ego outline (dark blue)

# Local trajectory planning parameters (tune as needed)
PLAN_V_SET = 5.0            # current vehicle speed (m/s): held constant at 5
PLAN_A_SET = 0.0            # current longitudinal acceleration: held constant at 0
PLAN_REPLAN_DT = 0.1        # frame interval (s): advances the last best path to this frame
PLAN_N_PTS = 28             # number of discrete samples per candidate trajectory
PLAN_LAT_MAX = 5.0          # max terminal lateral offset sampled (m, symmetric)
PLAN_N_LAT = 21             # number of terminal lateral offsets: 0.5 m spacing within +/-5 m,
                            # so narrow passages (oncoming traffic) still get candidates
PLAN_TF_RATIOS = (0.75, 1.0)    # terminal time samples (relative to horizon/v)
PLAN_SF_RATIOS = (0.85, 1.0)    # terminal longitudinal distance samples (relative to v*tf)
PLAN_V_MIN, PLAN_V_MAX = 0.3, 12.0   # feasible speed range (m/s)
PLAN_A_MAX = 3.0            # max resultant acceleration (m/s^2)
PLAN_KAPPA_MAX = 0.20       # max curvature (1/m), i.e. minimum turning radius about 5 m
PLAN_LAT_CORRIDOR = PLAN_LAT_MAX + 1.5   # hard lateral corridor half-width (m)
PLAN_BLOCK_THRESH = 0.5     # normal stage: value < 0.5 is infeasible (obstacle 0/vegetation 0.3)
PLAN_HARD_BLOCK_THRESH = 0.15   # soft-pass stage: only values < 0.15 count as collisions,
                            # low cells like vegetation become passable at high risk cost (PLAN_W['risk'])
PLAN_N_CIRCLES = 5          # body-envelope circles: radius = hypot(L/2K, W/2),
                            # 5 circles = effective width 2.10 m (3 gives 2.42 m, too fat)
PLAN_SOFT_MARGIN = 0.6      # soft safety margin (m): obstacles inside this ring add cost
PLAN_UNKNOWN_NEAR_FREE = 4.0    # unknown cells within this radius are blind spots (m)
PLAN_EGO_CLEAR_R = 2.6      # obstacles within this radius of the ego are self-returns (m)

PLAN_W = dict(              # cost weights
    lat_end=0.30,    # terminal lateral offset^2: stay near the reference endpoint
    offset=0.35,     # mean lateral offset^2: stay near the reference centre
    jerk=0.10,       # mean longitudinal + lateral jerk^2: smoother
    time=0.30,       # terminal time: prefer efficiency
    progress=0.50,   # longitudinal progress shortfall: cover the desired length
    soft=6.0,        # obstacle fraction in the soft ring: keep clear of obstacles/borders
    unknown=1.2,     # unknown fraction under the body: avoid unknown areas
    risk=3.0,        # cell-value risk under the path (lower value costs more): helps pick
                     # better routes, and dominates low-value avoidance during soft-pass
    consist=0.15,    # deviation from the last best lf: temporal consistency, avoids jumps
)


def world_to_px(x, y, range_m, S):
    """BEV world coords (m, +x front / +y left) -> pixels (col=px, row=py), matching the grid."""
    px = (range_m - y) / (2.0 * range_m) * (S - 1)   # column
    py = (range_m - x) / (2.0 * range_m) * (S - 1)   # row
    return px, py


def _decode_ego_pixmap():
    """Decode the embedded top-view vehicle PNG (base64) to a QPixmap; None on failure."""
    try:
        if not EGO_ICON_PNG_B64:
            return None
        raw = base64.b64decode(EGO_ICON_PNG_B64)   # non-alphabet chars (newlines) are ignored
        pm = QPixmap()
        if pm.loadFromData(raw, 'PNG') and not pm.isNull():
            return pm
    except Exception:
        pass
    return None


class QuinticPoly:
    """Quintic polynomial p(t), fixed by boundary conditions (p0,v0,a0)@t=0 and (pf,vf,af)@t=T."""

    def __init__(self, p0, v0, a0, pf, vf, af, T):
        self.T = float(T)
        T1 = self.T
        T2, T3, T4, T5 = T1 * T1, T1 ** 3, T1 ** 4, T1 ** 5
        self.c0, self.c1, self.c2 = float(p0), float(v0), 0.5 * float(a0)
        b = np.array([pf - (self.c0 + self.c1 * T1 + self.c2 * T2),
                      vf - (self.c1 + 2.0 * self.c2 * T1),
                      af - 2.0 * self.c2], dtype=np.float64)
        A = np.array([[T3, T4, T5],
                      [3 * T2, 4 * T3, 5 * T4],
                      [6 * T1, 12 * T2, 20 * T3]], dtype=np.float64)
        try:
            c345 = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            c345 = np.zeros(3)
        self.c3, self.c4, self.c5 = (float(c345[0]), float(c345[1]),
                                     float(c345[2]))

    def pos(self, t):
        return (self.c0 + self.c1 * t + self.c2 * t ** 2
                + self.c3 * t ** 3 + self.c4 * t ** 4 + self.c5 * t ** 5)

    def vel(self, t):
        return (self.c1 + 2 * self.c2 * t + 3 * self.c3 * t ** 2
                + 4 * self.c4 * t ** 3 + 5 * self.c5 * t ** 4)

    def acc(self, t):
        return (2 * self.c2 + 6 * self.c3 * t + 12 * self.c4 * t ** 2
                + 20 * self.c5 * t ** 3)

    def jerk(self, t):
        return 6 * self.c3 + 24 * self.c4 * t + 60 * self.c5 * t ** 2


class ReferencePath:
    """
    Reference path: polyline -> moving-average smoothing -> arc-length resampling, plus a
      Frenet frame: s = arc length along the path, l = left offset from the centre (+ = left).
    The default reference is a short straight segment ahead of the vehicle (+x); since the
    heading changes while turning, it only needs to express short-horizon direction.
    """

    def __init__(self, waypoints, ds=0.5, smooth_k=3):
        wp = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2)
        if len(wp) < 2:
            wp = np.array([[0.0, 0.0], [1.0, 0.0]])
        # 1) resample the raw polyline at even arc-length intervals
        seg = np.linalg.norm(np.diff(wp, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = max(float(cum[-1]), 1e-6)
        s_new = np.arange(0.0, total + ds * 0.5, ds)
        x = np.interp(s_new, cum, wp[:, 0])
        y = np.interp(s_new, cum, wp[:, 1])
        # 2) moving-average smoothing (endpoints kept; identity for a straight reference)
        k = int(smooth_k) | 1
        if k >= 3 and len(x) > k:
            ker = np.ones(k) / k
            xs = np.convolve(x, ker, mode='same')
            ys = np.convolve(y, ker, mode='same')
            h = k // 2
            xs[:h], xs[-h:] = x[:h], x[-h:]
            ys[:h], ys[-h:] = y[:h], y[-h:]
            x, y = xs, ys
        # 3) rebuild s and unit tangents from the true arc length after smoothing
        seg2 = np.hypot(np.diff(x), np.diff(y))
        self.s = np.concatenate([[0.0], np.cumsum(seg2)])
        self.x, self.y = x, y
        tx = np.gradient(x, self.s, edge_order=1)
        ty = np.gradient(y, self.s, edge_order=1)
        norm = np.hypot(tx, ty)
        norm[norm < 1e-9] = 1.0
        self.tx, self.ty = tx / norm, ty / norm
        self.length = float(self.s[-1])

    def tangent_at(self, s_arr):
        s_c = np.clip(s_arr, 0.0, self.length)
        tx = np.interp(s_c, self.s, self.tx)
        ty = np.interp(s_c, self.s, self.ty)
        norm = np.hypot(tx, ty)
        norm = np.where(norm < 1e-9, 1.0, norm)
        return tx / norm, ty / norm

    def frenet_to_cart(self, s_arr, l_arr):
        """(s,l) -> global (x,y). Left normal = (-ty, tx), so +l lies left of the path."""
        s_c = np.clip(s_arr, 0.0, self.length)
        px = np.interp(s_c, self.s, self.x)
        py = np.interp(s_c, self.s, self.y)
        tx, ty = self.tangent_at(s_c)
        return px - l_arr * ty, py + l_arr * tx


class SamplingLocalPlanner:
    """
    Sampling-based local trajectory planner (Frenet + quintic polynomials, vectorised). Steps:
      1. take the current drivable grid + vehicle state (v=PLAN_V_SET, a=PLAN_A_SET, ego centred);
      2. smooth/resample the reference path (short straight line ahead) and build its s/l frame;
      3. once-per-frame cost-map preprocessing (cached): crop the reachable sub-window (+ margin)
         and build a Euclidean distance field to the nearest obstacle, so collisions are O(1);
         obstacles beside the ego are exempt as self-returns, near-field unknowns cost nothing;
      4. sample terminal conditions (tf, sf, lf) around the short-horizon goal; the lateral
         quintic is affine in lf, so every lf in a (tf,sf) group is solved at once;
      5. dynamic feasibility: speed / resultant acceleration / curvature / lateral corridor;
      6. map back to global coords, cover the body with circles -> dist < radius means collision;
      7. colliding or off-road candidates are dropped; unknown cells only add cost, never block;
      8. the rest are ranked by cost (endpoint, centre, jerk, time, progress, clearance,
         unknown exposure, consistency with the last frame); whichever side is blocked, the
         feasible cluster and the best trajectory shift to the other side to avoid it;
      9. return the curvature one frame ahead of the best trajectory as the next warm start.
    Without scipy the distance field degrades to integral-image box counting (a bit conservative).
    """

    def __init__(self):
        self._prep_cache = OrderedDict()   # small LRU cache of cost maps
                                           # (normal and soft-pass variants keyed apart)

    @staticmethod
    def _win_sum(ii, r, c, w):
        """Count cells in a box of half-width w centred at (r,c) on integral image ii."""
        Hi = ii.shape[0] - 1
        Wi = ii.shape[1] - 1
        r0 = np.clip(r - w, 0, Hi)
        r1 = np.clip(r + w + 1, 0, Hi)
        c0 = np.clip(c - w, 0, Wi)
        c1 = np.clip(c + w + 1, 0, Wi)
        return ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]

    def _prepare_maps(self, grid, cell, range_m, horizon, prep_key,
                      relaxed=False):
        """Once-per-frame cost-map preprocessing (small LRU cache; normal/soft-pass stored apart).
        Computed only on the reachable cropped sub-window (expanded by rc + soft_margin),
        which keeps every in-window EDT query identical to the full grid but ~10x faster.
        relaxed=True: soft-pass stage, where only real obstacles (< PLAN_HARD_BLOCK_THRESH)
        collide; low-value cells are constrained by risk cost instead."""
        key = (prep_key, round(float(horizon), 2), round(float(range_m), 2),
               bool(relaxed))
        if prep_key is not None and key in self._prep_cache:
            self._prep_cache.move_to_end(key)
            return self._prep_cache[key]
        G = grid.shape[0]
        L, W = EGO_SIZE_M
        K = PLAN_N_CIRCLES
        rc = float(np.hypot(L / (2.0 * K), W / 2.0))
        reach = rc + PLAN_SOFT_MARGIN + 0.6       # query influence radius + margin
        x_max = horizon + L / 3.0 + reach
        x_min = -(L / 3.0 + reach)
        y_abs = PLAN_LAT_CORRIDOR + L / 3.0 + reach

        def _rc_of(v):                            # world coords -> row/col (same formula)
            return (range_m - v) / (2.0 * range_m) * (G - 1)

        r0 = int(max(0, np.floor(_rc_of(x_max))))
        r1 = int(min(G, np.ceil(_rc_of(x_min)) + 1))
        c0 = int(max(0, np.floor(_rc_of(y_abs))))
        c1 = int(min(G, np.ceil(_rc_of(-y_abs)) + 1))
        if r1 - r0 < 3 or c1 - c0 < 3:            # crop failed -> fall back to the full grid
            r0, r1, c0, c1 = 0, G, 0, G
        sub = grid[r0:r1, c0:c1]
        Hc, Wc = sub.shape

        thresh = PLAN_HARD_BLOCK_THRESH if relaxed else PLAN_BLOCK_THRESH
        blocked = np.isfinite(sub) & (sub < thresh)
        unknown = ~np.isfinite(sub)
        er = G // 2 - r0                          # ego position inside the sub-window
        ec = G // 2 - c0
        gr, gc = np.ogrid[:Hc, :Wc]
        d2 = (gr - er) ** 2 + (gc - ec) ** 2
        rcl = max(1, int(round(PLAN_EGO_CLEAR_R / cell)))
        blocked = blocked & (d2 > rcl * rcl)      # points beside the ego are self-returns
        rbl = max(1, int(round(PLAN_UNKNOWN_NEAR_FREE / cell)))
        unknown_pen = unknown & (d2 > rbl * rbl)  # near-field blind-spot unknowns are free

        edt_m = None
        blk_ii = None
        if _scipy_ndimage is not None:
            edt_m = _scipy_ndimage.distance_transform_edt(
                ~blocked, sampling=cell).astype(np.float32)
        else:                                      # no scipy: integral-image box approximation
            a = blocked.astype(np.int64)
            blk_ii = np.zeros((Hc + 1, Wc + 1), dtype=np.int64)
            blk_ii[1:, 1:] = a.cumsum(0).cumsum(1)
        u = unknown_pen.astype(np.int64)
        unk_ii = np.zeros((Hc + 1, Wc + 1), dtype=np.int64)
        unk_ii[1:, 1:] = u.cumsum(0).cumsum(1)

        maps = dict(r0=r0, c0=c0, Hc=Hc, Wc=Wc,
                    edt_m=edt_m, blk_ii=blk_ii, unk_ii=unk_ii)
        if prep_key is not None:
            self._prep_cache[key] = maps
            while len(self._prep_cache) > 4:
                self._prep_cache.popitem(last=False)
        return maps

    def plan(self, grid, range_m, cell, horizon_m,
             v0=None, a0=None, warm=None, prep_key=None):
        """
        grid: GxG float32 (NaN = unknown), ego centred, +x up, +y left (matching the render).
        horizon_m: desired trajectory length (m). warm: dict(ddl0, lf_prev) or None.
        prep_key: frame-level cache key (redraws of the same frame reuse the cost map).
        Two stages: plan with the normal threshold (low-value cells are obstacles); if no
        candidate is feasible, replan once with only real obstacles colliding and low-value
        cells passable at high risk cost (soft-pass), so narrow passing still yields output.
        Returns dict(best, cands, ref_pts, warm_next, stats);
        stats['relaxed'] = True means this frame used the soft-pass.
        """
        v0 = PLAN_V_SET if v0 is None else float(v0)
        a0 = PLAN_A_SET if a0 is None else float(a0)
        empty = dict(best=None, cands=[], ref_pts=np.zeros((0, 2)),
                     warm_next=None,
                     stats=dict(n_all=0, n_dyn=0, n_free=0, relaxed=False))
        if grid is None or grid.ndim != 2 or grid.shape[0] < 20:
            return empty
        horizon = float(np.clip(horizon_m, 3.0, max(3.0, range_m - 2.0)))
        G = grid.shape[0]
        ref = ReferencePath([(0.0, 0.0), (horizon * 1.25 + 4.0, 0.0)])
        T = max(0.8, horizon / max(0.5, v0))

        ddl0 = 0.0
        lf_prev = None
        if warm:
            ddl0 = float(np.clip(warm.get('ddl0', 0.0),
                                 -PLAN_A_MAX, PLAN_A_MAX))
            lf_prev = warm.get('lf_prev', None)

        L, W = EGO_SIZE_M
        K = PLAN_N_CIRCLES
        rc = float(np.hypot(L / (2.0 * K), W / 2.0))   # K-circle cover: effective width 2*rc
        c_off = ((np.arange(K) + 0.5) / K - 0.5) * L   # circle centres spread along the length
        w_rc = max(1, int(np.ceil(rc / cell)))
        win_area = float((2 * w_rc + 1) ** 2)
        w_soft = max(w_rc + 1, int(np.ceil((rc + PLAN_SOFT_MARGIN) / cell)))
        soft_area = float((2 * w_soft + 1) ** 2)
        lf_set = np.linspace(-PLAN_LAT_MAX, PLAN_LAT_MAX, PLAN_N_LAT)

        def _evaluate(maps):
            """Full sampling evaluation on a cost map: generation / dynamics / collision / cost."""
            Hc, Wc = maps['Hc'], maps['Wc']
            mr0, mc0 = maps['r0'], maps['c0']
            edt = maps['edt_m']
            blk_ii = maps['blk_ii']
            unk_ii = maps['unk_ii']
            cands = []
            best = None
            best_meta = None
            n_all = n_dyn = n_free = 0
            for tf_r in PLAN_TF_RATIOS:
                tf = T * tf_r
                if tf < 0.8:
                    continue
                t = np.linspace(tf / PLAN_N_PTS, tf, PLAN_N_PTS)
                for sf_r in PLAN_SF_RATIOS:
                    sf = v0 * tf * sf_r
                    lon = QuinticPoly(0.0, v0, a0, sf, v0, 0.0, tf)
                    s_t, vs_t = lon.pos(t), lon.vel(t)
                    as_t, js_t = lon.acc(t), lon.jerk(t)
                    # the lateral quintic is affine in lf: solve twice per group, vectorise all lf
                    lb = QuinticPoly(0.0, 0.0, ddl0, 0.0, 0.0, 0.0, tf)
                    lu = QuinticPoly(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, tf)
                    LT = (lb.pos(t)[None, :]
                          + lf_set[:, None] * lu.pos(t)[None, :])
                    VL = (lb.vel(t)[None, :]
                          + lf_set[:, None] * lu.vel(t)[None, :])
                    AL = (lb.acc(t)[None, :]
                          + lf_set[:, None] * lu.acc(t)[None, :])
                    JL = (lb.jerk(t)[None, :]
                          + lf_set[:, None] * lu.jerk(t)[None, :])
                    n_all += PLAN_N_LAT

                    spd = np.hypot(vs_t[None, :], VL)
                    acc = np.hypot(as_t[None, :], AL)
                    kap = (vs_t[None, :] * AL - VL * as_t[None, :]) \
                        / np.maximum(spd, 1e-3) ** 3
                    dyn_ok = ((spd.min(axis=1) >= PLAN_V_MIN)
                              & (spd.max(axis=1) <= PLAN_V_MAX)
                              & (acc.max(axis=1) <= PLAN_A_MAX + 1e-6)
                              & (np.abs(kap).max(axis=1) <= PLAN_KAPPA_MAX)
                              & (np.abs(LT).max(axis=1) <= PLAN_LAT_CORRIDOR)
                              & bool(s_t.min() >= -0.5))
                    n_dyn += int(dyn_ok.sum())
                    if not dyn_ok.any():
                        continue

                    # Frenet -> global (all lf share the same s(t) reference)
                    s_c = np.clip(s_t, 0.0, ref.length)
                    px = np.interp(s_c, ref.s, ref.x)
                    py = np.interp(s_c, ref.s, ref.y)
                    tx, ty = ref.tangent_at(s_c)
                    X = px[None, :] - LT * ty[None, :]
                    Y = py[None, :] + LT * tx[None, :]
                    vx = vs_t[None, :] * tx[None, :] - VL * ty[None, :]
                    vy = vs_t[None, :] * ty[None, :] + VL * tx[None, :]
                    hn = np.maximum(np.hypot(vx, vy), 1e-9)
                    hx, hy = vx / hn, vy / hn

                    # body K-circle cover -> O(1) distance-field lookup
                    CX = X[:, :, None] + c_off[None, None, :] * hx[:, :, None]
                    CY = Y[:, :, None] + c_off[None, None, :] * hy[:, :, None]
                    Rr = np.round((range_m - CX) / (2.0 * range_m)
                                  * (G - 1)).astype(np.int64) - mr0
                    Cc = np.round((range_m - CY) / (2.0 * range_m)
                                  * (G - 1)).astype(np.int64) - mc0
                    inb = (Rr >= 0) & (Rr < Hc) & (Cc >= 0) & (Cc < Wc)
                    Rq = np.clip(Rr, 0, Hc - 1)
                    Cq = np.clip(Cc, 0, Wc - 1)
                    if edt is not None:
                        dsu = np.where(inb, edt[Rq, Cq], np.float32(1e6))
                        collide = (dsu < rc).any(axis=(1, 2))
                        soft = (np.clip((rc + PLAN_SOFT_MARGIN) - dsu,
                                        0.0, PLAN_SOFT_MARGIN)
                                / PLAN_SOFT_MARGIN).mean(axis=(1, 2))
                    else:
                        cb = self._win_sum(blk_ii, Rq, Cq, w_rc)
                        collide = ((cb > 0) & inb).any(axis=(1, 2))
                        cs = self._win_sum(blk_ii, Rq, Cq, w_soft)
                        soft = (cs / soft_area).mean(axis=(1, 2))
                    unk = np.where(
                        inb,
                        self._win_sum(unk_ii, Rq, Cq, w_rc) / win_area,
                        0.0).mean(axis=(1, 2))

                    # risk cost: lower cell values under the path centre cost more. The normal
                    # stage picks better routes; soft-pass makes it dominate low-value avoidance.
                    Rg = np.round((range_m - X) / (2.0 * range_m)
                                  * (G - 1)).astype(np.int64)
                    Cg = np.round((range_m - Y) / (2.0 * range_m)
                                  * (G - 1)).astype(np.int64)
                    gin = (Rg >= 0) & (Rg < G) & (Cg >= 0) & (Cg < G)
                    gv = grid[np.clip(Rg, 0, G - 1), np.clip(Cg, 0, G - 1)]
                    riskc = np.where(gin & np.isfinite(gv),
                                     np.clip(0.9 - gv, 0.0, 0.9) / 0.9, 0.0)
                    risk = riskc.mean(axis=1)

                    feasible = dyn_ok & (~collide)
                    n_free += int(feasible.sum())

                    prog_short = max(0.0, horizon - float(s_t[-1]))
                    jerk_lon = float(np.mean(js_t ** 2))
                    cost = (PLAN_W['lat_end'] * lf_set ** 2
                            + PLAN_W['offset'] * np.mean(LT ** 2, axis=1)
                            + PLAN_W['jerk'] * (np.mean(JL ** 2, axis=1)
                                                + jerk_lon)
                            + PLAN_W['time'] * tf
                            + PLAN_W['progress'] * prog_short
                            + PLAN_W['soft'] * soft
                            + PLAN_W['unknown'] * unk
                            + PLAN_W['risk'] * risk)
                    if lf_prev is not None:
                        cost = cost + PLAN_W['consist'] * np.abs(lf_set
                                                                 - lf_prev)

                    for i in range(PLAN_N_LAT):
                        if not dyn_ok[i]:
                            continue
                        pts = np.column_stack([X[i], Y[i]])
                        cands.append((pts, bool(feasible[i])))
                        if feasible[i] and (best is None
                                            or float(cost[i]) < best['cost']):
                            best = dict(cost=float(cost[i]), pts=pts,
                                        lf=float(lf_set[i]), tf=float(tf),
                                        sf=float(s_t[-1]))
                            best_meta = (lon, float(tf), float(lf_set[i]))
            return cands, best, best_meta, n_all, n_dyn, n_free

        # ---- two stages: normal (vegetation = obstacle) -> soft-pass (real obstacles only) ----
        maps = self._prepare_maps(grid, cell, range_m, horizon, prep_key,
                                  relaxed=False)
        cands, best, best_meta, n_all, n_dyn, n_free = _evaluate(maps)
        relaxed = False
        if n_free == 0:
            maps2 = self._prepare_maps(grid, cell, range_m, horizon, prep_key,
                                       relaxed=True)
            c2, b2, m2, a2, d2, f2 = _evaluate(maps2)
            if f2 > 0:
                cands, best, best_meta = c2, b2, m2
                n_all, n_dyn, n_free = a2, d2, f2
                relaxed = True

        # ---- warm start: curvature one cycle ahead of the best path -> next lateral accel ----
        warm_next = None
        if best is not None:
            lon_b, tf_b, lf_b = best_meta
            lat_b = QuinticPoly(0.0, 0.0, ddl0, lf_b, 0.0, 0.0, tf_b)
            td = min(PLAN_REPLAN_DT, tf_b * 0.5)
            vs_, as_ = lon_b.vel(td), lon_b.acc(td)
            vl_, al_ = lat_b.vel(td), lat_b.acc(td)
            spd3 = max(float(np.hypot(vs_, vl_)), 1e-3) ** 3
            kapd = (vs_ * al_ - vl_ * as_) / spd3
            warm_next = dict(
                ddl0=float(np.clip(v0 * v0 * kapd, -PLAN_A_MAX, PLAN_A_MAX)),
                lf_prev=lf_b)
            best['lon'] = lon_b
            best['lat'] = lat_b

        s_ref = np.linspace(0.0, horizon, 25)
        rx, ry = ref.frenet_to_cart(s_ref, np.zeros_like(s_ref))
        return dict(best=best, cands=cands,
                    ref_pts=np.column_stack([rx, ry]),
                    warm_next=warm_next,
                    stats=dict(n_all=n_all, n_dyn=n_dyn, n_free=n_free,
                               relaxed=relaxed))


# ===========================================================================
# Segmentation BEV rendering (unchanged from the original program)
# ===========================================================================
def render_bev(points, labels, img_size=500, range_m=40.0, point_radius=1):
    img = np.full((img_size, img_size, 3), BEV_BG, dtype=np.uint8)
    if points is None or labels is None or len(points) == 0 or len(labels) == 0:
        return img

    dist = np.linalg.norm(points[:, :2], axis=1)
    keep = dist >= 2.0
    points = points[keep]
    if len(labels) == len(keep):
        labels = labels[keep]
    else:
        labels = labels[keep[:len(labels)]]

    n = min(len(points), len(labels))
    points, labels = points[:n], labels[:n]
    if n == 0:
        return img

    mask = (np.abs(points[:, 0]) < range_m) & (np.abs(points[:, 1]) < range_m)
    pts, lbls = points[mask], labels[mask]
    if len(pts) == 0:
        return img

    row = ((range_m - pts[:, 0]) / (2.0 * range_m) * (img_size - 1)).astype(np.int32)
    col = ((range_m - pts[:, 1]) / (2.0 * range_m) * (img_size - 1)).astype(np.int32)
    row = np.clip(row, 0, img_size - 1)
    col = np.clip(col, 0, img_size - 1)

    z_order = np.argsort(pts[:, 2])
    row, col, lbls = row[z_order], col[z_order], lbls[z_order]
    colours = _COLOR_LUT[np.clip(lbls, 0, 255).astype(np.int32)]

    if point_radius <= 1:
        img[row, col] = colours
    else:
        for dr in range(-point_radius + 1, point_radius):
            for dc in range(-point_radius + 1, point_radius):
                r2 = np.clip(row + dr, 0, img_size - 1)
                c2 = np.clip(col + dc, 0, img_size - 1)
                img[r2, c2] = colours
    return img


# ===========================================================================
# Qt helpers
# ===========================================================================
def np_to_qpixmap(arr):
    h, w, _ = arr.shape
    arr = np.ascontiguousarray(arr)
    qimg = QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


def make_placeholder_pixmap(w, h, text, color='#cc0000'):
    pix = QPixmap(w, h)
    pix.fill(QColor(245, 245, 245))
    p = QPainter(pix)
    p.setPen(QPen(QColor(color)))
    p.setFont(QFont('Arial', 9))
    p.drawText(pix.rect(), Qt.AlignCenter | Qt.TextWordWrap, text)
    p.end()
    return pix


def _draw_corner_tag(pixmap, text):
    """Draw a label in the top-left corner, scaling font and size with the pixmap width."""
    out = QPixmap(pixmap)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.Antialiasing, True)
    W = out.width()
    # scale against a 500 px baseline so all three column labels grow with the window
    scale = max(1.0, W / 500.0)
    font_pt = max(8, int(round(8 * scale)))
    painter.setFont(QFont('Arial', font_pt, QFont.Bold))
    fm = painter.fontMetrics()
    pad = max(8, int(round(8 * scale)))
    tag_h = max(16, int(round(16 * scale)))
    tag_w = min(max(24, pad + fm.horizontalAdvance(text) + pad), int(W * 0.6))
    painter.fillRect(2, 2, tag_w, tag_h, QColor(0, 0, 0, 150))
    painter.setPen(QPen(QColor(255, 255, 255)))
    painter.drawText(2, 2, tag_w, tag_h, Qt.AlignCenter, text)
    painter.end()
    return out


def _load_cam_pixmap(img_path, target_width, target_height=None, overlay_text=None):
    def _scale_and_crop(source_pix):
        if target_height is None:
            return source_pix.scaledToWidth(target_width, Qt.SmoothTransformation)
        scaled = source_pix.scaled(
            target_width, target_height,
            Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
        dx = max(0, (scaled.width() - target_width) // 2)
        dy = max(0, (scaled.height() - target_height) // 2)
        return scaled.copy(dx, dy, target_width, target_height)

    if os.path.exists(img_path):
        pix = QPixmap(img_path)
        if not pix.isNull():
            pix = _scale_and_crop(pix)
            return _draw_corner_tag(pix, overlay_text) if overlay_text else pix
    basename = os.path.basename(os.path.dirname(img_path)) + '/' \
               + os.path.basename(img_path)
    ph_h = target_height if target_height is not None else int(target_width * 0.45)
    pix = make_placeholder_pixmap(target_width, ph_h, f'{basename}\nFile not found')
    return _draw_corner_tag(pix, overlay_text) if overlay_text else pix


def scale_pixmap_nearest(pixmap, size):
    """Nearest-neighbour resize to size x size (keeps obstacle-red edges sharp)."""
    return pixmap.scaled(size, size, Qt.IgnoreAspectRatio, Qt.FastTransformation)


# ===========================================================================
# Main window
# ===========================================================================
class DrivableViewer(QMainWindow):
    N_COLS = 3  # camera / segmentation / drivable

    def __init__(self):
        super().__init__()
        self.setWindowTitle('Drivable-Area Viewer — LiDAR Segmentation → Grid Map')

        screen_geo = QDesktopWidget().availableGeometry()
        self.setGeometry(screen_geo)

        # state
        self.vehicle_folders = self._detect_vehicles()
        if 'CS55' in self.vehicle_folders:
            self.current_vehicle = 'CS55'
        else:
            self.current_vehicle = (self.vehicle_folders[0]
                                    if self.vehicle_folders else '')
        # prediction sources and geometry dir auto-discovered for the current vehicle
        self.pred_folders = []
        self.ply_folder = PREFERRED_PRED_FOLDER
        self._detect_sources()

        self.frame_list = []
        self.current_idx = 0

        # PLY cache (point geometry is read once)
        self._ply_cache_key = ''
        self._ply_cache_pts = None

        # drivable-grid render cache: key=(vehicle,frame,pred,range,cell,fill) -> QPixmap
        self._grid_cache = OrderedDict()
        self._grid_cache_max = 24

        # sampling-based local planner + last-frame state (warm start / temporal consistency)
        self._planner = SamplingLocalPlanner()
        self._last_plan = None

        # embedded vehicle icon (lazy: decoded only once a QApplication exists)
        self._ego_pixmap = None
        self._ego_loaded = False

        # auto play
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(100)
        self._play_timer.timeout.connect(self._auto_next)
        self._is_playing = False

        self._build_ui()

        default_idx = (self.vehicle_folders.index(self.current_vehicle)
                       if self.current_vehicle in self.vehicle_folders else 0)
        # setCurrentIndex() emits nothing when the index is already 0, which would
        # leave the viewer empty on startup. Set it quietly, then load explicitly.
        self.combo_vehicle.blockSignals(True)
        self.combo_vehicle.setCurrentIndex(default_idx)
        self.combo_vehicle.blockSignals(False)
        self._on_vehicle_changed(default_idx)

    def _detect_vehicles(self):
        # A vehicle counts if it appears under EITHER root: predictions may live in
        # /results while the camera images stay in /data.
        roots = [pred_root(), BASE_DIR]
        ordered = list(VEHICLE_CONFIGS.keys())
        found = [v for v in ordered
                 if any(os.path.isdir(os.path.join(r, v)) for r in roots)]
        for root in roots:
            if not os.path.isdir(root):
                continue
            for d in sorted(os.listdir(root)):
                if os.path.isdir(os.path.join(root, d)) and d not in found:
                    found.append(d)
        return found if found else list(VEHICLE_CONFIGS.keys())

    def _detect_sources(self):
        """Re-discover the prediction sources and geometry dir for the current vehicle."""
        vdir = os.path.join(pred_root(), self.current_vehicle)
        self.pred_folders = discover_pred_folders(vdir)
        self.ply_folder = discover_ply_folder(vdir, self.pred_folders)

    def _repopulate_sources(self):
        """Refresh the Source combo from the discovery result (without triggering a redraw)."""
        self.combo_source.blockSignals(True)
        self.combo_source.clear()
        if self.pred_folders:
            for folder in self.pred_folders:
                self.combo_source.addItem(pred_display_name(folder), folder)
            if self.ply_folder in self.pred_folders:
                self.combo_source.setCurrentIndex(
                    self.pred_folders.index(self.ply_folder))
        else:
            self.combo_source.addItem('(no predictions)', '')
        self.combo_source.blockSignals(False)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 2)
        root.setSpacing(3)

        # ---- toolbar row 1: data source / navigation / playback ----
        row1 = QHBoxLayout()
        row1.setSpacing(6)

        row1.addWidget(QLabel('Vehicle:'))
        self.combo_vehicle = QComboBox()
        for v in self.vehicle_folders:
            cfg = VEHICLE_CONFIGS.get(v, {})
            self.combo_vehicle.addItem(cfg.get('display_name', v), v)
        self.combo_vehicle.currentIndexChanged.connect(self._on_vehicle_changed)
        row1.addWidget(self.combo_vehicle)

        row1.addSpacing(10)
        row1.addWidget(QLabel('Source:'))
        self.combo_source = QComboBox()
        self._repopulate_sources()
        self.combo_source.currentIndexChanged.connect(lambda _: self._refresh())
        row1.addWidget(self.combo_source)

        row1.addSpacing(12)
        self.btn_prev = QPushButton('◀')
        self.btn_prev.setFixedWidth(36)
        self.btn_prev.clicked.connect(self._go_prev)
        row1.addWidget(self.btn_prev)

        self.lbl_frame = QLabel('Frame: —')
        self.lbl_frame.setFont(QFont('Consolas', 11, QFont.Bold))
        row1.addWidget(self.lbl_frame)

        self.btn_next = QPushButton('▶')
        self.btn_next.setFixedWidth(36)
        self.btn_next.clicked.connect(self._go_next)
        row1.addWidget(self.btn_next)

        row1.addSpacing(8)
        row1.addWidget(QLabel('Jump:'))
        self.edit_jump = QLineEdit()
        self.edit_jump.setPlaceholderText('59 / 000059')
        self.edit_jump.setFixedWidth(90)
        self.edit_jump.returnPressed.connect(self._go_to_frame_input)
        row1.addWidget(self.edit_jump)
        self.btn_go = QPushButton('Go')
        self.btn_go.setFixedWidth(44)
        self.btn_go.clicked.connect(self._go_to_frame_input)
        row1.addWidget(self.btn_go)

        row1.addSpacing(12)
        self.btn_play = QPushButton('▶ Play')
        self.btn_play.setFixedWidth(90)
        self._style_play_button(False)
        self.btn_play.clicked.connect(self._toggle_play)
        row1.addWidget(self.btn_play)

        row1.addSpacing(6)
        row1.addWidget(QLabel('Speed(Hz):'))
        self.spin_hz = QSpinBox()
        self.spin_hz.setRange(1, 60)
        self.spin_hz.setValue(10)
        self.spin_hz.valueChanged.connect(self._on_speed_changed)
        row1.addWidget(self.spin_hz)

        row1.addStretch()
        root.addLayout(row1)

        # ---- toolbar row 2: rendering parameters ----
        row2 = QHBoxLayout()
        row2.setSpacing(6)

        row2.addWidget(QLabel('BEV range(m):'))
        self.spin_range = QSpinBox()
        self.spin_range.setRange(10, 200)
        self.spin_range.setValue(40)          # default +/-40 m
        self.spin_range.setSingleStep(10)
        self.spin_range.valueChanged.connect(lambda _: self._on_grid_param_changed())
        row2.addWidget(self.spin_range)

        row2.addSpacing(8)
        row2.addWidget(QLabel('Grid res(m):'))
        self.combo_cell = QComboBox()
        self.combo_cell.addItems(['0.05', '0.1', '0.2', '0.5'])
        self.combo_cell.setCurrentText('0.1')  # default 0.1 m
        self.combo_cell.currentTextChanged.connect(lambda _: self._on_grid_param_changed())
        row2.addWidget(self.combo_cell)

        row2.addSpacing(8)
        self.chk_fill = QCheckBox('Fill holes')
        self.chk_fill.setChecked(True)         # hole filling on by default
        self.chk_fill.stateChanged.connect(lambda _: self._on_grid_param_changed())
        row2.addWidget(self.chk_fill)

        row2.addSpacing(8)
        self.chk_plan = QCheckBox('Plan traj')
        self.chk_plan.setChecked(True)         # local trajectory planning on by default
        self.chk_plan.setToolTip(
            'Sampling-based local trajectory planning on the current drivable grid:\n'
            'quintic candidates are sampled along a reference line ahead of the vehicle,\n'
            'filtered by dynamics and collision, ranked by cost, and drawn on column 3')
        self.chk_plan.stateChanged.connect(lambda _: self._on_plan_param_changed())
        row2.addWidget(self.chk_plan)

        self.spin_horizon = QSpinBox()
        self.spin_horizon.setRange(5, 40)
        self.spin_horizon.setValue(15)         # default length 15 m (about 3 s at 5 m/s)
        self.spin_horizon.setPrefix('len ')
        self.spin_horizon.setSuffix('m')
        self.spin_horizon.setToolTip('Trajectory length (m); bounded by the BEV range, horizon is about len/5 s')
        self.spin_horizon.valueChanged.connect(lambda _: self._on_plan_param_changed())
        row2.addWidget(self.spin_horizon)

        row2.addSpacing(12)
        row2.addWidget(QLabel('Pt size:'))
        self.spin_pt = QSpinBox()
        self.spin_pt.setRange(1, 4)
        self.spin_pt.setValue(1)
        self.spin_pt.valueChanged.connect(lambda _: self._refresh())
        row2.addWidget(self.spin_pt)

        row2.addSpacing(8)
        row2.addWidget(QLabel('Max size:'))
        self.spin_res = QComboBox()
        self.spin_res.addItems(['Auto', '600', '800', '1000', '1200', '1400'])
        self.spin_res.setCurrentText('Auto')   # default: auto-fit the window
        self.spin_res.setToolTip('Upper size limit for the three columns; Auto = grow to fill the window')
        self.spin_res.currentTextChanged.connect(lambda _: self._refresh())
        row2.addWidget(self.spin_res)

        row2.addStretch()
        hint = QLabel('↑↓ / Scroll: switch  |  Space: play/pause')
        hint.setStyleSheet('color: #999; font-size: 10px;')
        row2.addWidget(hint)
        root.addLayout(row2)

        # ---- three-column display area ----
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.grid_widget = QWidget()
        self.grid_layout = QGridLayout(self.grid_widget)
        self.grid_layout.setHorizontalSpacing(6)
        self.grid_layout.setVerticalSpacing(1)
        self.grid_layout.setContentsMargins(2, 2, 2, 2)
        self.grid_layout.setAlignment(Qt.AlignCenter)
        self.scroll.setWidget(self.grid_widget)
        root.addWidget(self.scroll, stretch=1)

        # ---- legend: semantic classes + drivable grid ----
        legend = QHBoxLayout()
        legend.addWidget(self._bold_label('Class:'))
        for lid in sorted(CLASS_NAMES.keys()):
            c = COLOR_MAP_RGB.get(lid, [128, 128, 128])
            legend.addWidget(self._swatch(CLASS_NAMES.get(lid, f'Class {lid}'),
                                          c, border='#bbb'))
        legend.addSpacing(18)
        legend.addWidget(self._bold_label('Drivable:'))
        # drivable greyscale sample + obstacle red + unknown black
        legend.addWidget(self._swatch('1.0 Ground', [255, 255, 255], border='#bbb'))
        legend.addWidget(self._swatch('0.8 OtherGnd', [204, 204, 204], border='#bbb'))
        legend.addWidget(self._swatch('0.3 Nature', [77, 77, 77], border='#bbb'))
        legend.addWidget(self._swatch('0 Obstacle', list(COLOR_OBSTACLE), border='#bbb'))
        legend.addWidget(self._swatch('Unknown', list(COLOR_UNKNOWN), border='#bbb'))
        legend.addSpacing(18)
        legend.addWidget(self._bold_label('Plan:'))
        legend.addWidget(self._swatch('Best traj', list(COLOR_TRAJ), border='#bbb'))
        legend.addWidget(self._swatch('Candidates', list(COLOR_CAND), border='#bbb'))
        legend.addWidget(self._swatch('Ref path', list(COLOR_REF), border='#bbb'))
        legend.addStretch()
        root.addLayout(legend)

        self.statusBar().showMessage('Ready')

    # ---- legend widgets ----
    @staticmethod
    def _bold_label(text):
        lbl = QLabel(text)
        lbl.setStyleSheet('font-weight: bold;')
        return lbl

    @staticmethod
    def _swatch(name, rgb, border='#bbb'):
        c = rgb
        lbl = QLabel(f' {name} ')
        brightness = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        tc = '#000' if brightness > 128 else '#fff'
        lbl.setStyleSheet(
            f'background-color: rgb({c[0]},{c[1]},{c[2]}); '
            f'color: {tc}; padding: 2px 6px; '
            f'border: 1px solid {border}; border-radius: 3px; font-size: 10px;')
        return lbl

    # ---- Play / Pause ----
    def _style_play_button(self, playing):
        if playing:
            self.btn_play.setText('⏸ Pause')
            self.btn_play.setStyleSheet(
                'QPushButton { background-color: #e74c3c; color: white; '
                'border: none; border-radius: 3px; padding: 4px 10px; '
                'font-weight: bold; }'
                'QPushButton:hover { background-color: #c0392b; }')
        else:
            self.btn_play.setText('▶ Play')
            self.btn_play.setStyleSheet(
                'QPushButton { background-color: #27ae60; color: white; '
                'border: none; border-radius: 3px; padding: 4px 10px; '
                'font-weight: bold; }'
                'QPushButton:hover { background-color: #2ecc71; }')

    def _toggle_play(self):
        if self._is_playing:
            self._stop_play()
        else:
            self._start_play()

    def _start_play(self):
        self._is_playing = True
        self._style_play_button(True)
        self._update_play_interval()
        self._play_timer.start()

    def _stop_play(self):
        self._is_playing = False
        self._play_timer.stop()
        self._style_play_button(False)

    def _auto_next(self):
        if self.frame_list and self.current_idx < len(self.frame_list) - 1:
            self.current_idx += 1
            self._ply_cache_key = ''
            self._refresh()
        else:
            self._stop_play()

    def _update_play_interval(self):
        hz = self.spin_hz.value() if hasattr(self, 'spin_hz') else 10
        self._play_timer.setInterval(max(1, int(round(1000.0 / hz))))

    def _on_speed_changed(self, _):
        self._update_play_interval()

    def _on_grid_param_changed(self):
        # a parameter affecting the drivable grid changed -> drop cache and planner warm start
        self._grid_cache.clear()
        self._last_plan = None
        self._refresh()

    def _on_plan_param_changed(self):
        # planner toggle/length changed -> discard the previous frame planning state
        self._last_plan = None
        self._refresh()

    # ---- vehicle / frame ----
    def _on_vehicle_changed(self, idx):
        if idx < 0 or idx >= len(self.vehicle_folders):
            return
        self._stop_play()
        self.current_vehicle = self.vehicle_folders[idx]
        self._ply_cache_key = ''
        self._ply_cache_pts = None
        self._grid_cache.clear()
        self._last_plan = None
        # re-discover the prediction sources for the newly selected vehicle
        self._detect_sources()
        self._repopulate_sources()
        self._scan_frames()
        self._refresh()

    def _vehicle_cam_cfg(self):
        cfg = VEHICLE_CONFIGS.get(self.current_vehicle,
                                  {'multi_cam': False, 'cam_views': None})
        return bool(cfg.get('multi_cam') and cfg.get('cam_views')), \
               cfg.get('cam_views')

    def _frame_files_complete(self, vehicle_dir, frame_id):
        """Check the frame has every required file: point cloud + camera image(s).
        Any missing file makes the frame incomplete and the caller should skip it."""
        # geometry comes from the predictions root, images from the data root
        ply_path = os.path.join(pred_root(), self.current_vehicle,
                                self.ply_folder, f'{frame_id}.ply')
        if not os.path.exists(ply_path):
            return False
        png_dir = os.path.join(vehicle_dir, 'png')
        if not os.path.isdir(png_dir):
            return True          # no camera images here: judge completeness by point cloud
        is_multi_cam, cam_views = self._vehicle_cam_cfg()
        if is_multi_cam:
            for view in cam_views:
                if not os.path.exists(os.path.join(png_dir, view, f'{frame_id}.png')):
                    return False
        else:
            if not os.path.exists(os.path.join(png_dir, f'{frame_id}.png')):
                return False
        return True

    def _scan_frames(self):
        vehicle_dir = os.path.join(BASE_DIR, self.current_vehicle)
        frames = set()
        ply_dir = os.path.join(pred_root(), self.current_vehicle, self.ply_folder)
        if os.path.isdir(ply_dir):
            for fn in os.listdir(ply_dir):
                if fn.endswith('.ply'):
                    frames.add(fn[:-4])
        if not frames:
            for d in ['bin', 'velodyne', 'lidar', 'pointcloud']:
                bdir = os.path.join(vehicle_dir, d)
                if not os.path.isdir(bdir):
                    continue
                for fn in os.listdir(bdir):
                    if fn.endswith('.bin'):
                        frames.add(fn[:-4])
                if frames:
                    break
        # drop frames missing a point cloud or camera image so navigation only hits complete ones
        all_frames = sorted(frames)
        complete = [fid for fid in all_frames
                    if self._frame_files_complete(vehicle_dir, fid)]
        skipped = len(all_frames) - len(complete)
        if skipped > 0:
            print(f'[scan] {self.current_vehicle}: skipped {skipped}/{len(all_frames)} '
                  f'incomplete frames (missing ply/png)')
            self.statusBar().showMessage(
                f'Skipped {skipped} incomplete frames (missing ply/png)')
        self.frame_list = complete
        self.current_idx = 0

    def _estimate_single_cam_ratio(self, vehicle_dir, frame_id):
        img_path = os.path.join(vehicle_dir, 'png', f'{frame_id}.png')
        if os.path.exists(img_path):
            pix = QPixmap(img_path)
            if not pix.isNull() and pix.height() > 0:
                return pix.width() / pix.height()
        return 16.0 / 9.0

    # ---- adaptive sizing (3 columns: camera + 2 BEV) ----
    def _compute_adaptive_sizes(self, is_multi_cam, single_cam_ratio=1.0):
        viewport = self.scroll.viewport().size()
        vw = max(1, viewport.width())
        vh = max(1, viewport.height())

        spacing_x = self.grid_layout.horizontalSpacing()
        margins = self.grid_layout.contentsMargins()
        # 3 columns -> 2 inter-column gaps
        available_w = max(80, vw - margins.left() - margins.right()
                          - spacing_x * (self.N_COLS - 1))

        header_h = 18
        available_h = max(40, vh - margins.top() - margins.bottom() - header_h)
        res_txt = self.spin_res.currentText()
        bev_pref = 100000 if res_txt == 'Auto' else int(res_txt)

        if is_multi_cam:
            # square camera column (== bev_size), total width = 3 * bev_size
            col_width_by_w = max(40, available_w // self.N_COLS)
            cam_limit_by_h = max(40, int((available_h - 52) / 0.9))
            bev_size = max(40, min(col_width_by_w, available_h,
                                   cam_limit_by_h, bev_pref))
            return bev_size, bev_size

        ratio = min(3.0, max(0.5, float(single_cam_ratio)))
        # total width = ratio*bev + 2*bev = (2 + ratio) * bev
        bev_by_w = max(40, int(available_w / (2.0 + ratio)))
        bev_size = max(40, min(bev_by_w, available_h, bev_pref))
        cam_col_width = max(40, int(round(bev_size * ratio)))
        return cam_col_width, bev_size

    # ---- drivable grid (cached) ----
    def _get_drivable_pixmap_native(self, points, labels, frame_id, pred_folder):
        """Return (native_pixmap (GxG), grid (GxG float32), G, eff_cell, stats). Cached."""
        range_m = float(self.spin_range.value())
        cell = float(self.combo_cell.currentText())
        fill_on = self.chk_fill.isChecked()
        key = (self.current_vehicle, frame_id, pred_folder,
               range_m, cell, fill_on)

        if key in self._grid_cache:
            self._grid_cache.move_to_end(key)
            return self._grid_cache[key]

        grid, G, eff_cell = compute_drivable_grid(
            points, labels, range_m=range_m, cell_size=cell)
        occ_before = int(np.isfinite(grid).sum())
        if fill_on:
            grid = fill_drivable_grid(grid, cell=eff_cell)
        occ_after = int(np.isfinite(grid).sum())
        rgb = render_drivable(grid, draw_ego=False)   # ego icon is drawn later as a Qt overlay
        pix = np_to_qpixmap(rgb)
        stats = dict(G=G, eff_cell=eff_cell,
                     occ_before=occ_before, occ_after=occ_after,
                     total=G * G)
        result = (pix, grid, G, eff_cell, stats)   # cache the grid so the planner can reuse it

        self._grid_cache[key] = result
        self._grid_cache.move_to_end(key)
        while len(self._grid_cache) > self._grid_cache_max:
            self._grid_cache.popitem(last=False)
        return result

    def _run_planner(self, grid_arr, eff_cell):
        """Run one sampling-based local planning pass and manage the warm-start state:
        only when stepping forward one frame under identical source/parameters does it
        inherit the previous best path advanced by 0.1 s, reducing frame-to-frame jitter.
        The cost map is cached per frame (prep_key), so redraws/resizes skip preprocessing."""
        range_m = float(self.spin_range.value())
        horizon = float(self.spin_horizon.value())
        key = (self.current_vehicle, self.combo_source.currentData(),
               range_m, float(self.combo_cell.currentText()),
               self.chk_fill.isChecked(), horizon)
        frame_id = (self.frame_list[self.current_idx]
                    if self.frame_list else '')
        prep_key = (self.current_vehicle, frame_id,
                    self.combo_source.currentData(), range_m,
                    float(self.combo_cell.currentText()),
                    self.chk_fill.isChecked())

        warm = None
        lp = self._last_plan
        if lp is not None and lp.get('key') == key:
            if lp.get('idx') == self.current_idx:
                warm = lp.get('warm_used')        # same-frame redraw: identical input
            elif lp.get('idx') == self.current_idx - 1:
                warm = lp.get('warm_next')        # stepping forward one frame: warm start
        t0 = time.time()
        try:
            plan = self._planner.plan(grid_arr, range_m, eff_cell, horizon,
                                      warm=warm, prep_key=prep_key)
        except Exception as pe:
            print('[plan] failed:', pe)
            return None
        plan['ms'] = (time.time() - t0) * 1000.0
        self._last_plan = dict(key=key, idx=self.current_idx,
                               warm_used=warm,
                               warm_next=plan.get('warm_next'))
        return plan

    # ---- overlay: reference line / candidates / best trajectory / ego icon ----
    def _draw_drivable_overlays(self, pixmap, range_m, plan):
        S = pixmap.width()
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing, True)

        def _poly_path(pts_xy):
            path = QPainterPath()
            started = False
            lim = range_m * 1.05
            for (x, y) in pts_xy:
                if abs(x) > lim or abs(y) > lim:
                    started = False
                    continue
                px_, py_ = world_to_px(x, y, range_m, S)
                if not started:
                    path.moveTo(px_, py_)
                    started = True
                else:
                    path.lineTo(px_, py_)
            return path

        if plan is not None:
            # 1) reference path (bright orange dashed, thick)
            pen = QPen(QColor(*COLOR_REF))
            pen.setWidthF(max(2.0, S / 320.0))
            pen.setStyle(Qt.DashLine)
            pen.setCapStyle(Qt.RoundCap)
            painter.setPen(pen)
            painter.drawPath(_poly_path(plan['ref_pts']))
            # 2) candidates: only those passing the dynamic + collision filters (bright cyan).
            #    Rejected ones are hidden, so the cluster leans away from the blocked side.
            for pts, ok in plan['cands']:
                if not ok:
                    continue
                col = QColor(*COLOR_CAND)
                col.setAlpha(190)
                pen = QPen(col)
                pen.setWidthF(max(1.8, S / 420.0))
                pen.setCapStyle(Qt.RoundCap)
                painter.setPen(pen)
                painter.drawPath(_poly_path(pts))
            # 3) best trajectory (bright green, thickest)
            if plan['best'] is not None:
                pen = QPen(QColor(*COLOR_TRAJ))
                pen.setWidthF(max(3.6, S / 170.0))
                pen.setCapStyle(Qt.RoundCap)
                pen.setJoinStyle(Qt.RoundJoin)
                painter.setPen(pen)
                painter.drawPath(_poly_path(plan['best']['pts']))

        # 4) ego icon: prefer the embedded top view (nose up = +x), else fall back to drawing
        L, W = EGO_SIZE_M
        cx, cy = world_to_px(0.0, 0.0, range_m, S)
        top = world_to_px(L / 2.0, 0.0, range_m, S)[1]   # nose (smaller py)
        bot = world_to_px(-L / 2.0, 0.0, range_m, S)[1]  # tail
        box_h = max(16.0, EGO_ICON_SCALE * abs(bot - top))  # true length x EGO_ICON_SCALE

        if not self._ego_loaded:
            self._ego_pixmap = _decode_ego_pixmap()
            self._ego_loaded = True

        if self._ego_pixmap is not None:
            scaled = self._ego_pixmap.scaledToHeight(
                int(round(box_h)), Qt.SmoothTransformation)
            painter.drawPixmap(int(round(cx - scaled.width() / 2.0)),
                               int(round(cy - scaled.height() / 2.0)), scaled)
        else:
            left = world_to_px(0.0, W / 2.0, range_m, S)[0]
            right = world_to_px(0.0, -W / 2.0, range_m, S)[0]
            x0, x1 = min(left, right), max(left, right)
            y0, y1 = min(top, bot), max(top, bot)
            # same x EGO_ICON_SCALE enlargement as the icon, about the ego centre
            sc = EGO_ICON_SCALE
            x0, x1 = cx - (cx - x0) * sc, cx + (x1 - cx) * sc
            y0, y1 = cy - (cy - y0) * sc, cy + (y1 - cy) * sc
            if (x1 - x0) < 12:
                x0, x1 = cx - 6, cx + 6
            if (y1 - y0) < 20:
                y0, y1 = cy - 10, cy + 10
            w, h = (x1 - x0), (y1 - y0)
            body = QPainterPath()
            body.addRoundedRect(x0, y0, w, h,
                                max(2.0, w * 0.25), max(2.0, w * 0.25))
            painter.setPen(QPen(QColor(*COLOR_EGO_EDGE), max(1.0, S / 600.0)))
            painter.setBrush(QBrush(QColor(*COLOR_EGO_FILL)))
            painter.drawPath(body)
            head = QPolygonF([
                QPointF(cx, y0 - h * 0.30),
                QPointF(x0 + w * 0.18, y0 + h * 0.04),
                QPointF(x1 - w * 0.18, y0 + h * 0.04),
            ])
            painter.setBrush(QBrush(QColor(*COLOR_EGO_EDGE)))
            painter.setPen(QPen(QColor(*COLOR_EGO_EDGE), 1))
            painter.drawPolygon(head)
        painter.end()

    # ---- main refresh ----
    def _refresh(self):
        # resize events can re-enter refresh; guard against nested calls
        if getattr(self, '_refreshing', False):
            return
        self._refreshing = True
        try:
            self._refresh_impl()
        finally:
            self._refreshing = False

    def _refresh_impl(self):
        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            w = item.widget()
            if w:
                w.setParent(None)
                w.deleteLater()

        if not self.frame_list:
            self.lbl_frame.setText('No frames found')
            self.statusBar().showMessage(f'No data for {self.current_vehicle}')
            lbl = QLabel('No frames found for this vehicle.\n'
                         'Check data folder for .ply / .label / .png files.')
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet('color: #cc0000; font-size: 13px;')
            self.grid_layout.addWidget(lbl, 0, 0)
            return

        frame_id = self.frame_list[self.current_idx]
        self.lbl_frame.setText(
            f'Frame: {frame_id}  ({self.current_idx + 1}/{len(self.frame_list)})')

        vehicle_dir = os.path.join(BASE_DIR, self.current_vehicle)
        cfg = VEHICLE_CONFIGS.get(self.current_vehicle,
                                  {'multi_cam': False, 'cam_views': None})
        bev_range = self.spin_range.value()
        is_multi_cam = bool(cfg.get('multi_cam') and cfg.get('cam_views'))
        single_cam_ratio = (self._estimate_single_cam_ratio(vehicle_dir, frame_id)
                            if not is_multi_cam else 1.0)
        cam_col_width, bev_size = self._compute_adaptive_sizes(
            is_multi_cam, single_cam_ratio)
        pt_radius = self.spin_pt.value()

        pred_folder = self.combo_source.currentData()
        pred_tag = self.combo_source.currentText()

        # geometry: prefer the .ply shipped with the selected source (infer writes them paired),
        # falling back to the shared geometry folder when absent
        pred_vehicle_dir = os.path.join(pred_root(), self.current_vehicle)
        ply_path = (os.path.join(pred_vehicle_dir, pred_folder, f'{frame_id}.ply')
                    if pred_folder else '')
        if not ply_path or not os.path.exists(ply_path):
            ply_path = os.path.join(pred_vehicle_dir, self.ply_folder, f'{frame_id}.ply')
        points = self._load_ply_cached(ply_path)

        # ---- column 0: camera ----
        cam_container = QWidget()
        cam_lay = QVBoxLayout(cam_container)
        cam_lay.setSpacing(0)
        cam_lay.setContentsMargins(0, 0, 0, 0)
        cam_container.setFixedSize(cam_col_width, bev_size)
        cam_container.setStyleSheet(
            'background-color: #ffffff; border: 1px solid #666666;')
        if is_multi_cam:
            self._build_cs55_cameras(cam_lay, vehicle_dir, frame_id,
                                     cam_col_width, bev_size)
        else:
            img_path = os.path.join(vehicle_dir, 'png', f'{frame_id}.png')
            ilbl = QLabel()
            ilbl.setAlignment(Qt.AlignCenter)
            ilbl.setFixedSize(cam_col_width, bev_size)
            ilbl.setPixmap(_load_cam_pixmap(
                img_path, cam_col_width, bev_size, overlay_text='Camera'))
            cam_lay.addWidget(ilbl)
        self.grid_layout.addWidget(cam_container, 0, 0, Qt.AlignCenter)

        status_parts = [f'src={pred_folder}']

        # read labels (shared by columns 2 and 3)
        lbl_path = os.path.join(pred_vehicle_dir, pred_folder, f'{frame_id}.label')
        labels = None
        label_err = None
        if points is None:
            label_err = 'no PLY'
        elif not os.path.exists(lbl_path):
            label_err = 'no label'
        else:
            try:
                labels = read_labels(lbl_path)
            except Exception as e:
                label_err = f'label err: {str(e)[:40]}'

        # ---- column 1: semantic segmentation BEV ----
        seg_lbl = QLabel()
        seg_lbl.setAlignment(Qt.AlignCenter)
        seg_lbl.setFixedSize(bev_size, bev_size)
        seg_lbl.setStyleSheet('background-color: #ffffff; border: 1px solid #666666;')
        if labels is not None:
            try:
                n = min(len(points), len(labels))
                bev_img = render_bev(points[:n], labels[:n],
                                     img_size=bev_size, range_m=bev_range,
                                     point_radius=pt_radius)
                seg_lbl.setPixmap(_draw_corner_tag(
                    np_to_qpixmap(bev_img), f'Segmentation · {pred_tag}'))
                status_parts.append('seg: OK')
            except Exception as e:
                seg_lbl.setPixmap(_draw_corner_tag(make_placeholder_pixmap(
                    bev_size, bev_size, f'Error:\n{str(e)[:80]}'), 'Segmentation'))
                status_parts.append('seg: ERROR')
        else:
            seg_lbl.setPixmap(_draw_corner_tag(make_placeholder_pixmap(
                bev_size, bev_size, f'{label_err}:\n{frame_id}'), 'Segmentation'))
            status_parts.append(f'seg: {label_err}')
        self.grid_layout.addWidget(seg_lbl, 0, 1, Qt.AlignCenter)

        # ---- column 2: drivable grid ----
        drv_lbl = QLabel()
        drv_lbl.setAlignment(Qt.AlignCenter)
        drv_lbl.setFixedSize(bev_size, bev_size)
        drv_lbl.setStyleSheet('background-color: #000000; border: 1px solid #666666;')
        if labels is not None:
            try:
                n = min(len(points), len(labels))
                native_pix, grid_arr, G, eff_cell, stats = \
                    self._get_drivable_pixmap_native(
                        points[:n], labels[:n], frame_id, pred_folder)
                disp = scale_pixmap_nearest(native_pix, bev_size)  # nearest keeps red edges
                # optional sampling-based local planning on the current drivable grid
                plan = None
                if self.chk_plan.isChecked():
                    plan = self._run_planner(grid_arr, eff_cell)
                # overlay: reference line / candidates / best trajectory / ego icon
                self._draw_drivable_overlays(
                    disp, float(self.spin_range.value()), plan)
                fill_txt = 'fill' if self.chk_fill.isChecked() else 'raw'
                tag = f'Drivable · {eff_cell:.02f}m · {fill_txt}'
                drv_lbl.setPixmap(_draw_corner_tag(disp, tag))
                if plan is not None:
                    st = plan['stats']
                    if plan['best'] is not None:
                        tag = ' [soft-pass]' if st.get('relaxed') else ''
                        status_parts.append(
                            f"plan{tag} {st['n_free']}/{st['n_all']} free, "
                            f"best lf={plan['best']['lf']:+.1f}m "
                            f"cost={plan['best']['cost']:.2f} "
                            f"({plan.get('ms', 0):.0f}ms)")
                    else:
                        status_parts.append(
                            f"plan {st['n_free']}/{st['n_all']} free: "
                            f"NO feasible trajectory "
                            f"({plan.get('ms', 0):.0f}ms)")
                cov_b = 100.0 * stats['occ_before'] / max(1, stats['total'])
                cov_a = 100.0 * stats['occ_after'] / max(1, stats['total'])
                status_parts.append(
                    f'grid G={G}@{eff_cell:.02f}m cover {cov_b:.1f}%→{cov_a:.1f}%')
            except Exception as e:
                drv_lbl.setPixmap(_draw_corner_tag(make_placeholder_pixmap(
                    bev_size, bev_size, f'Error:\n{str(e)[:80]}'), 'Drivable'))
                status_parts.append('grid: ERROR')
        else:
            drv_lbl.setPixmap(_draw_corner_tag(make_placeholder_pixmap(
                bev_size, bev_size, f'{label_err}:\n{frame_id}'), 'Drivable'))
            status_parts.append('grid: n/a')
        self.grid_layout.addWidget(drv_lbl, 0, 2, Qt.AlignCenter)

        self.statusBar().showMessage(' | '.join(status_parts))

    # ------------------------------------------------------------------
    # CS55 six-camera layout (4 rows):
    #   row 1: FW      centred, half column width
    #   row 2: FL | FR side by side, full column width
    #   row 3: RL | RR side by side, full column width
    #   row 4: RN      centred, half column width
    # ------------------------------------------------------------------
    def _build_cs55_cameras(self, parent_lay, vehicle_dir, frame_id,
                            col_width, total_height):
        half_w = col_width // 2
        pair_each = col_width // 2
        png_dir = os.path.join(vehicle_dir, 'png')
        parent_lay.setSpacing(0)
        parent_lay.setContentsMargins(0, 0, 0, 0)

        base_h = total_height // 4
        row_heights = [base_h, base_h, base_h, total_height - 3 * base_h]

        def _path(view):
            return os.path.join(png_dir, view, f'{frame_id}.png')

        # row 1: FW
        r1 = QHBoxLayout(); r1.setSpacing(0); r1.setContentsMargins(0, 0, 0, 0)
        r1.addStretch(1)
        img = QLabel(); img.setAlignment(Qt.AlignCenter)
        img.setFixedSize(half_w, row_heights[0])
        img.setPixmap(_load_cam_pixmap(_path('FW'), half_w, row_heights[0],
                                       overlay_text='FW'))
        r1.addWidget(img); r1.addStretch(1)
        w1 = QWidget(); w1.setLayout(r1); w1.setFixedHeight(row_heights[0])
        parent_lay.addWidget(w1)

        # row 2: FL | FR
        r2 = QHBoxLayout(); r2.setSpacing(0); r2.setContentsMargins(0, 0, 0, 0)
        for view in ('FL', 'FR'):
            il = QLabel(); il.setAlignment(Qt.AlignCenter)
            il.setFixedSize(pair_each, row_heights[1])
            il.setPixmap(_load_cam_pixmap(_path(view), pair_each, row_heights[1],
                                          overlay_text=view))
            r2.addWidget(il)
        w2 = QWidget(); w2.setLayout(r2); w2.setFixedHeight(row_heights[1])
        parent_lay.addWidget(w2)

        # row 3: RL | RR
        r3 = QHBoxLayout(); r3.setSpacing(0); r3.setContentsMargins(0, 0, 0, 0)
        for view in ('RL', 'RR'):
            il = QLabel(); il.setAlignment(Qt.AlignCenter)
            il.setFixedSize(pair_each, row_heights[2])
            il.setPixmap(_load_cam_pixmap(_path(view), pair_each, row_heights[2],
                                          overlay_text=view))
            r3.addWidget(il)
        w3 = QWidget(); w3.setLayout(r3); w3.setFixedHeight(row_heights[2])
        parent_lay.addWidget(w3)

        # row 4: RN
        r4 = QHBoxLayout(); r4.setSpacing(0); r4.setContentsMargins(0, 0, 0, 0)
        r4.addStretch(1)
        img4 = QLabel(); img4.setAlignment(Qt.AlignCenter)
        img4.setFixedSize(half_w, row_heights[3])
        img4.setPixmap(_load_cam_pixmap(_path('RN'), half_w, row_heights[3],
                                        overlay_text='RN'))
        r4.addWidget(img4); r4.addStretch(1)
        w4 = QWidget(); w4.setLayout(r4); w4.setFixedHeight(row_heights[3])
        parent_lay.addWidget(w4)

    # ---- PLY cache ----
    def _load_ply_cached(self, ply_path):
        if (self._ply_cache_key == ply_path and self._ply_cache_pts is not None):
            return self._ply_cache_pts
        if not os.path.exists(ply_path):
            self._ply_cache_key = ply_path
            self._ply_cache_pts = None
            return None
        try:
            pts = read_ply_points(ply_path)
            self._ply_cache_key = ply_path
            self._ply_cache_pts = pts
            return pts
        except Exception as e:
            print(f'[ERROR] PLY read failed {ply_path}: {e}')
            self._ply_cache_key = ply_path
            self._ply_cache_pts = None
            return None

    # ---- navigation ----
    def _go_next(self):
        if self.frame_list and self.current_idx < len(self.frame_list) - 1:
            self.current_idx += 1
            self._ply_cache_key = ''
            self._refresh()

    def _go_prev(self):
        if self.frame_list and self.current_idx > 0:
            self.current_idx -= 1
            self._ply_cache_key = ''
            self._refresh()

    def _go_to_frame_input(self):
        if not self.frame_list:
            return
        raw = self.edit_jump.text().strip()
        if not raw:
            return
        if not raw.isdigit():
            self.statusBar().showMessage(f'Invalid frame: {raw}')
            return
        target6 = raw.zfill(6)
        target_idx = -1
        if target6 in self.frame_list:
            target_idx = self.frame_list.index(target6)
        elif raw in self.frame_list:
            target_idx = self.frame_list.index(raw)
        else:
            target_val = int(raw)
            for i, fid in enumerate(self.frame_list):
                if fid.isdigit() and int(fid) == target_val:
                    target_idx = i
                    break
        if target_idx < 0:
            self.statusBar().showMessage(f'Frame not found: {target6}')
            return
        self._stop_play()
        self.current_idx = target_idx
        self._ply_cache_key = ''
        self._refresh()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key_Space:
            self._toggle_play()
        elif key in (Qt.Key_Down, Qt.Key_Right, Qt.Key_D, Qt.Key_S):
            self._go_next()
        elif key in (Qt.Key_Up, Qt.Key_Left, Qt.Key_A, Qt.Key_W):
            self._go_prev()
        elif key == Qt.Key_Home:
            if self.frame_list:
                self.current_idx = 0
                self._ply_cache_key = ''
                self._refresh()
        elif key == Qt.Key_End:
            if self.frame_list:
                self.current_idx = len(self.frame_list) - 1
                self._ply_cache_key = ''
                self._refresh()
        else:
            super().keyPressEvent(event)

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta < 0:
            self._go_next()
        elif delta > 0:
            self._go_prev()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.frame_list:
            self._refresh()


# ===========================================================================
# Light theme
# ===========================================================================
LIGHT_STYLE = """
QMainWindow, QWidget { background-color: #ffffff; color: #222222; }
QComboBox, QSpinBox {
    background-color: #f7f7f7; color: #222222;
    border: 1px solid #cccccc; padding: 3px 6px;
    border-radius: 3px; min-width: 48px;
}
QComboBox::drop-down { border: none; }
QComboBox QAbstractItemView {
    background-color: #ffffff; color: #222222;
    selection-background-color: #d0e8ff;
}
QCheckBox { color: #222222; padding: 2px; }
QLabel { color: #222222; }
QScrollArea { border: none; background-color: #ffffff; }
QStatusBar {
    background-color: #f5f5f5; color: #555555;
    font-size: 11px; border-top: 1px solid #ddd;
}
QScrollBar:vertical, QScrollBar:horizontal {
    background: #f5f5f5; width: 10px; height: 10px;
}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
    background: #c0c0c0; border-radius: 4px; min-height: 30px;
}
"""


# ===========================================================================
# Embedded ego top-view icon (PNG, base64; nose up = +x, decoded at runtime, no external file)
# ===========================================================================
EGO_ICON_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAG4AAADICAYAAAAJHtQIAABexElEQVR42t29d5Ql13kf+LuVX+7c03lC9+TBYAaBBAgQAEGQB5REiDQHssVg2d5jk1Sy9pzds/Z6PRjtOuxakikt18sgk6JIBWLABIgSAYggQBAgEokwwAyAiT3dPZ27X36v0r37R9Wtd6u6XuieAe2zfU5j0Om9qvrul3/f7yP4b/jBGCMAyMmTJ8mxY8eoJEmMMdbs1yUABoAkgPS+ffu6K5UKGRgYMIaHhy3DMJRUKtXtv2bc+7iMMTOfz5dkWSbVarV69uxZcuHChSqAKoAyAMv/3PBBCAGllADgr88IIey/1bMjv+g3PH78uPTAAw/Av+nojSsjIyPb9u07NEqpNTQ8PDjS29s3lM129SeTyUEjkcikE4luPWH0JhLJpK5rVFFVzdANW5IkRZIkWZZlwhgjjDEwxkCId4uUUkIpAyGoUcoIpa5VLpfkYrFkVSpls1arl8qV8tLy8sqKS2m9VqtcXl9dv2ia5rnnn39+em1tbRGAHXfwHnjgAZw4cYL+/1Jwx48flwCEbvCFF14YY0zekc+v7CgUCkdt296rqupUIpEczmTSejqdRiKZgKZqUBQFsqJAliSIQhE1NE5bCSGB8ABAkqTQ9/knpRSUUti2DdM0Ua1WUalUkM+vW7VafY5Sel7TtLOGYZwZGRn5eX9//7lt27YtCu8t/SK1kPwCzGHohn70ox+NmqZ5x9jIyH2aYRyt1+tjkiRpmqZBVVVIksQfImOMMUopmphPIgqHf4sQwPuSoCGvwLoJv0cYY4yID1qSpECQkiSDEBBZlgkXtmVZqNfrYIyVNV2f0TTtWUbIo6V8/sndu3cvi1pICHlHNVB5J/3XAw88ENzAc889dzifz/86Y/RYf1/fjlQmA8dxoOsaGAOjlDLLshj3I8STBhE1Jvpv+Hsbtav52SQgBKTZL3Dt84XFJEniZp1omkYkSUorirLPMIx9lm3/s1wud/r8+fMP7dy58y8JIW95t//OaiB5p8wiN4kvv/zGgbnZC5+Zvnz5H/T29m6bnNwFTdOZpmn8xMMXUqxgWl58zO81viVFtKxhJpu9RlTw4vVETHIgTMMw5HQ6jRdeeB61Wn117969fzE+Pv7HhJAL0Wfx37PgyLFjx6STJ0+6y8vLmZdeeul3F5cWf6tSrgxalonrjxyhmXQG6XRa4g8lzkc1iyy5X4sKrN3XnX6/mRAliYCQeN9ICGGZTIatr6/jhRdekFKpNPr6ei+MjY39h8HBwa8QQug7ITxyLU0jNwuPPfbYjfPz839k2/btlmWiWq25k5OT0uDgAEkkktB1Hdx3RYUUd+LF/+d+qL3mkVBU2U6To1rViaZzX5pMJpHNZnHmzBl29uxZlkwmJF030NXVdfLw4cP/xjCMtxljUpNIeksf0rUyjb6zl//6r//6X05PT//AcezbqevSUrFEBwb65d7eXkIpg6ZpoahQkqTQJ/+eeKrF72/qVHYgtLBmSR19Ng6r5w9rtRps28bu3btJX1+f5DguJQS0Uqkce+H557/3gx/84JcJIdS/b/LfheCOHTsmnzhxgv7H//gfc5///Oc/V6vV/rOua72UMnfuyhWpu6dH2rVrFxzHQSqVgizLTYKI9hpzlRaho99p9tnqQLiui3q9Dk1TccsttyCdTkvLy8sSpa4ryfJexthffes73/ptQggjhDCeGv03M5Xcdv/Zn/3ZyPLy6tf6+3vuVhSFFotFMj09TXbu3IXrrjuEer0ORVExMDAQ5EyMsSByayW8ZsFCJ6ay3fc69Y3RwIexqG+m0DQdvb290DQVrkvx4x//GJcvT2N4eJhmszmpWCrCrNf+uL9/8H+77bbbSr7ppL9wjeNCO3ny5O3LK8vf7e/vvVtRVFoqlci5c+fIjh07cOTIEViWBdelSCaT0DStI3MnCiwq3HZ+qpmpDedoja9lmZtAL++TJC8Yifts/L33Gt7fev9vWRYsywJjgCzLuPPOOzE0NISLFy9K+fw6TSWTNJfr/t18fv1bjz322JRvOqVfpMYR34Sxxx9//FPT05c+p6pqNwGh5UpZOnPmDHbtmsRtt92GarUK13VBCMHIyDA0TYdt23BdN5QrtTKV0WCkmRa200oxIe80YOnElPMP13Wh63pgVWRZhmXZeOSRh7G4uIDt23cgkUhQyavLvdHf3//P9+3b9+xWNU/agqYRQgj7yY9//HvLy0tfkWS5m1FGy5WKdObMmxgc3IZbb70Vtm2DMQbXdZFKpaDrBiilm3pQUc1pF2C0+pQkBNrSPFnfus+UJAm2bcE0TUh+WU6WJdx1113o7u7BxYsXUa/XJEpdlzF2QJblv7Jt+5e3qnlkkxcrEULo00899S/zhcIfLK8sSwCYaVrS+XPnkMlm8f673w9VU2FZFhzHhutSjI6OIJFIBprmum7w/62EIOZtraomrf5fksg7Wt0TNY8ximQyhb6+Pt+Xu6hWa6hWq3j44YdhWSZ27ZqEoqhuMmnI+/btz3d3d3+CEPL9zWqetBmfRgihP/rR33+CEfxfhWJBBgDHdqSLFy+CSBLueO97ISsyXNcFYxSO4yKRMJBMJgJtEwXQSWTZrOTV7v8bQiPXRGhx5nqjT5VgmiYcxxHqnQSGYeCDH/wgHNvG5cuXQKkrFwpFd25urstxnM+vra0d9jWPXFPB8UDka1/72hEQ+Y9KpbJqWRZ1XZcsLC5gbW0Nd911FzRdB3UbESOlDNlsDoTIbcPyZoHFZkpe0dCd0muW727Q/mYVHJ7X8Q9d1+G6Lnp6enDXXe/D0tIylpaWIMuyPDMz45bL5e2pVOoBxpguFKmvvsjsvxCbnJzM9vT0/KGh6/1X5uZc13XlYqGAt958C3fedRf6+/pRqVagaRoodeE4DjRNRSqV6iiHahX2NzODcXlevLBZpEPQWfqwmdRBvMdarYZMJgNCCBRFgaZpME0TOycnceTIUbz8858jlUpAkhRpdnaW7tmz55fOnTv3qampqS/z4vRVa9zJkyclQghLp9MfVVX1rpWVFSpJsuQ4Ds6fv4Ch4SEcOuTlaoQg0DTXpUilkr4gadswvtXDaJYIt3+4UeE1fF2rQKbVz+OuSbwuQkjQ0+Ovpeu6F7xYFm666SZksznMzs5BliUyNzeHpaUlNZPL/c+VSmWkU5MptdO2+++/333wwQcThmF80jAMRojEKKUkn8+jUCjg5ptuhmeQWFCI5TY+m812XP9rdbI7Tbz5ezXyLinwcYRILU1cu8MRbd62OoiUUpimGXytqioMw4uqk8kkjt5wBOVyBaZpol6vE9d1WV9Pz6TjOPd0Gkm10zgCAKlU7igIu4VSl9i2JTuOjcXFRfQPDGBkdBSObfsnmoVymmQytUHbWt1w3EMTH2az8pOYFDeiSLT0f5sth7XyeXGCrNVqQdTMGIOu61AUBY7jYPv2HchmMygUCpAkiUiSTGVZBqX0XsaY3InWdRhVOu9OJJIJx6HUtm3Ua3WUSxXs2LEDqqqCBV1qEsrdZFne1EPqNMqME5inUXG+Le71WeRz6wFLHIQizlxKkgRd18EYQyaTwdDQEKrVKmzbRr1eI/7r3Xzx4sXRq40qgzYNIeyA7LXyYZomCsUiKKMYHh72Qn80boCbyXQ6vaWTvJkEuxO/JwqmkwJyK41sh2+J/k29Xg997ZX8vKrK8PAIXNeB5aUPku8LRwYGBvZ2Yi6lNhfLHn300RQgTfIqOKUUpVIJqVQSvb29cF3X83CM23fPTCYSiQ0JdrtnFGcGN5MedCrAhs+TAr/cqWnczIdpmqFnIEkSNE2D61IMDAxAUTRUa3WePtBkMqlWq9WbrkrjHnjgAQIAlUplBBImeW2RMYZisYje3l5fOK5QLWdwHBfJZBKKosT4po3+qlkaENcwjQMO8Z5Ya5PHIiYSHQcj/OfRNKQTK2HbNizLgtjt1zQdhAC5XA7pdAqmWYdlNaCcmqYd5cWOVn6uleAAAJblHtYUbYBSykBAXNeFZVno7x8QHiaCVIAxIJ1Ox5qYRluEbSgXRbWqHdQuKvTw75NNaN/GwIUfsuiBiv89dBxdcq2TZRmGYaCnpweWZUZjgT333Xdfb7sbkdrd3dnzb37I0HWZEDBZkghX/56eHjBGhRvwqgaKIiOZTLbM3VoJZzN+MU77fAu/4Z4300jlkIROItJOzGU0cNE0DclkEkNDw3CcoGZLALBCobDv5MmTd/k59KYFR3wUU7JYLO6XFDnwC6ZlQdNU5HKZQMP4zTqOg0QiAVVVYwvIXgmqfSQZPdVxX0dNGaWNr+NKXRvfh7UQYKNBGvd7cYl4swPKi+3iYeUogO7uboBRP07wBGcYBrl8+fJ+ADh27BjbajqQyGa7NOJrEwBQ10U6nYFhJOC6NJJnAZlMvJkU761TZFcrsxRvvsJ1ysb3yaYbI/FVG7Zpq+C6LkwzdhwBPT09GBufEJvLrKenB9ddd91Au9PVMqpMJBJ6VyarEdJ4CIqioK+vF6qq+F2AxoknhCCZTDWJwJr7h1ZC20zSvBFS4F0XL8NxU9r5cw/nfZv1cfxDTAvEQ5fJZDAwMBAuHisKxsbG5C1HlYQQkBRhRCZJP3IjPNJLJBKQJDnQQl4VV1UVuq63vbFOo7WNWhuff0W/18nvdZ7HkcgnmibuzYTKu/7Re5VlGYqibIBzdHd361vuDjDGcHDnQcPQE0w0K5LkBR/hAMPL8TKZTFDW2Ywp7KT+14mg4yoYnf5tuDDdeb4W99pxaYHjOBsqSYQQ37U08DWSJCGdTitb0rjjx48TANi7d29G17W0qFmiOWyE5d6/qVQyZK7CD7F57bFVPbKZeYrTlnYaJeai4qf4fW5amwUmzQoJcdcl/hs1l/xnum5AVVV+fcTL5dSEECBuvh/nOA6TJCI1bpIil8sinc6ECqiUUsiy7BeV3ZjTzGL8D2upddGTHJl166jeGX2/djli1D8CvJAc30nwTFz7IIcx5iPANr5vLpeDbVuhe5JlJcGjzKtopDZu1HUphoaGoSgyXDfs33Rd9wrObYKGVr5FhDfEmR5R85sJJM7kxhWC44TWzNxFI+JwpNxZKcw0TbiuC1lWgr9hjGFwcBCu6zWeua9jDGq7E9FJBzx0sV6AEg63/QgUkiQF/o2Hz2J+xbUzbGbJBq2LCiPqvJtVXpr5nVZCafU77V6fHzTvGknTVIMDh2zb9kuBG+uxjuOI/cS2oKGWgkskEkQUXnMwK0MymWyaPMfZf37TYoWlmalsh3huFxx0WjxuF2i0+hsv6d9oVsW80rIsJBKJJq9JwUuTuq5b7fpNLQWnKArxhzkiQiEhXyZJctDhjSsIxwUDPDnlWtzsZLfyS5sRZCthiAeyHaos2kQVp2EbpbZwbZZrYLT81XgPFhsNb1pwDzzwADtx4gS6u7srhmHUWkV53L9xbElYUDSo3keFGE7er93oWCfaEze00axL0Q4K2Apu6LqN4IYQBtu2g0CuWUQsJIp0yxpn2wEmwQ+P482YpmmCSWOh0Jr/PhcUd8RbEVYnVYtOTCbvZsRhWcSH2gqfIsvyhrGr1oV0AsexYdt2KJ/ztFcKDnqH7Y3WgpNl2WWMlXlTlfeHeJTILyqRSPg3RINgRJwNENHLIoI5LueJHoy44Y1WzVVJIjF5VnRugAmFZOF6I+a8GQhWDJqic31xPUbxPi3LgmEYoWvznhsN8KeMMeeqBJfL5WwAVnOt9S5S143gzUXBMcbgOE4gMP59ceiDPwBZlkMlINGkeriMOur1Gmq1OsrlMqrVqv+9OkyzHlQnTNMKrkV8be8By1AUGZqm+V36JJLJxmcikQg+NU2DpmmBBvJ7iV63eO3R1CKq0V4+ZzZNmQDKNSTPE/Jmw/9KKzV/+umna1NTU5RSfjIRqsRT6kKSZGia6veVGgLjJlEUWsOveaaGg2ccx0GlUsb6eh4rK8s+2ncRy8srWFtbxdraOgqFAsrlMmq1mt8qcUJ+cqv+UFVVKIriC1RHNptFLpdDb28v+vv60D8wgG2DgxgaHsbAwAC6urqQyWSCyVp+YFzX9bhY/EPSrMTHu90NASN0UDvt/bXUuGKxyFzXZY3qf7hNY1kOkkktlL9RSuE4TmicivsOD2/hIp9fx+zsHN566y2cP38es7OzWFxcRH59HYViEZ5rfec+RPPF59q8jxJWVlZi/0bXdXR1daGvrw8TExPYt28f9u7di6mpKQwMDAT3xu+bCzCai1qWjVqtBsMwQj/3nzHxg5fKVQnunnvuMQnBslgAFcPhUqmEbDYbPAgOa+An0CuDefnd4uIiXnvtNbz00os4dep1nD9/HtVqtZlvbVmk5ie0MZzY+pSLf+c4DizLCp3yaGogQuoaPTUTi4uLWFxcxBtvvIG//du/BSEE4+PjOHz4MG699RbcfPO7MDY2BkVRUK/X4TgOFEUJJfKUUqyurqKvrw+JREKoSrmiaa1tVXD8bhxFUWrNEmnXdYP8jeMIHceBqqpIJhMoFIr4+c9/hqeeego/+ckzmJmZCUWTUWcv3gT3Hdzpc5PGBcXNHDeX0co7D7v5geO/Y1kWKpVKKKDg/881RrQeccOV4oGYnp7G9PQ0Hn74YQwODuLd7343PvCBD+CWW27BwMAA6nUPDMSvmft4sYPCYY2yLDPfYhUjyeGm2jqEEEJPnjy5xjMC8YK9djyCgYZqtQpFUZBOpzE/P4/HHnsUP/jBo3jjjTeCRJs/9GiFnn9fVdVAmNxfxHW7uTmqVCqhTnNUW+NYGxRFQTKZ3BAg8fvigQsPSkRz7zhObIDC33NxcRHf+9738L3vfQ/79+/Hfffdh49+9KMYGhoKmBn4NbmuEzLb/usRx3HACCtt2VT68DxG4ay6/ouKZpJrBQ9xk8kkFhYW8PDDD+O73/0u5ubmIEkSDMMITjG/YY6l5zcshtFciGIbplnAIyb2rWDu/DrjZsFFEjZ+KMSghUeW/N7F+xBdAwAkk8ngvmZnZ/FHf/SH+OY3v4lPfeqT+MhHPoru7m6USiXfXNvR6hADY5JlWUglUotX5eO8m1UKjG6sujPaaFU4joPvfOfb+NrX/hzT09MelmJsDOVyObhQXdeRSqWgqioSCSOoqPAHwYXHhdMQtgvXpaEibLS60a5p22myL5pE7gdlWUYiYfh9MyXogIg+i/tN/q+u6xga2obu7h5cuHABDzxwAg8+eBKf+cyncc89H8DS0hJSqdTGdhVjkBhjjLFqO5RXW8FRh675AiJiO4IyinQ6g1OnTuHP/uzP8OSTTwanjpsNxliQI3nVFY4BYYFQbNsJWOm4cDp50NcK3t5MwNz0AkC1Wg2Zc97CEhNwft9ceDMzs1haWkZ3dzcKhQJOnz6N3/7t38Gv/uqv4td//R/huuuua3bwLEVRCletceEba8w627aDkZFhPPHEj/Dkk08GJ5FrTDabDXyFlxibwc+4kJo1F3n4raoqVFWFpmkwEgkYPrSdQwBVVYXqJ+ySJIEICXFcHVA0vVyrbdtCvW6iVvNmtWu1WhBQ2LYF23ZCZtJxnGDilPthLw9UAtOaSqWQSqVQr9exvLwc+EJKKf7+7/8en/3sZwNBR8059+9XLTgSU/xzHNfXPKBabURo6XQ6sPEcxcsfEM+X4nhLEokEuru7kM3mkE6nkc1mkclkYBiGkCArsbRMneBA2k2uioQ5PLI0TU+YpVIJxWIRpVIJq6uryOfzgU/jguR5IBcir7p4o2ZeIFQul1Eul0Epxfr6+oZ74M/QcRw2OzsLoDWusq3g5ufnUxMT4yFsIaUuZFkKMIOU0mCsSjR7zfhMcrkcurq6MDAwgL7eXmRzORiGDlXVQrmi+MnDfv7QRB4UMWQX802xox4HY2hWH9V1HYZhoLu7OwSXME3TZ43NY2FhAcvLy8jn84EGNhOkYRhIpVLQNA3VagW2bQcaGPXX6+t57bvf/W73ln0cb+0sLy9vHxsbBSGEEgLZE4ZX0RYRuvV6PRRticLSNA3dXd0YGh5Cf38/enp6kEwkIAmV+GhhOo54rVVAEseuF6XxjVZOxGhW9GlRn8cPgKZpMAwD/f392L17NyzLRLFYwsLCAmZmZjA/P49qtRoqonPTWigUgjIfR8mJkblv3Gi9XpNee+21YQB44403Nq9xHGE0PT3dc/jwYSiKGKJ7rXpKaYBc9npNbuAHFUXB4OAghoaGMDQ0hFw2B1VTQ3kLBI0QBRR94NFuwWaajmLRVyw9RasZ0b6a+B7RSg7XellW0NfXh/7+fuzbtx/lcgnz8/O4fPkyZmZmQuwLHKaXTqfR19cnPEvXn+Dx3tc0TRTW11Nb9nH84tfWVoNaJUcG88Ko47gYGRlFJpNBqVQK8PATExMYGRlBV1dXKHzmD4gnws00Ik672iGbRfxGK7hBMx7LOPxLs+I7LxSEYR0EuVwOPT092Lt3LwqFAqanp/HWW29heXk50Oht27ZheHhYuN5GLkt882nadm6rguN4Bc00zSSlboh+l5eTHMfBQH8/hoeGUEynsXfvXvT09ARka2KpKdpXi/oXMdGOI39pBTfoNEdr3uRsP5suaiv3o3ETsvz7PT096Ovrw/79+3HlyhVcunQJb7zxBnbu3ImhoW2I1n8lSYIiy4wxBkZI9mqjSplSpnHoGGeG8wqigCyrSGcy2L1nD+bm5rBjxw5Ytg1JKFmJhKJcQGLnIK7bLApdfOhRyEQ7qEI8NmRj9Ckejujfi35Q1Ho+Mt2KDJXDOqamprBz505cuTKPgwcPIplMBb4vmUyGuumUUlDHYVcrOEIpNRonDqFcLZmUoaoKJicn8fLLLwc5Fw9QxAq8lxfZodMrFnnjOt78vcTAoVNuSvHhx2E8ooLhP48rVkd9nnjNYkAmSVLQFREL4rquY3FxEZS6eO973xvEBOvr68EQKBee/1pXLThQSplXk7ORz+eh6zpmZmZRLpfx3vfeDtO0sHfPHiSTiQA3yDsEPITmIBmxsh9HCiMKk1cmeJc7ihDzym6+1rXgaY5qcdzyCDFtECPCdkiwqGWIluz4z1VVhWmaGB0dxcGDBwPBPf3005iamkIqlYKiKJiamiJ+zutcreAcQkjBMw02urq60NvTi+effx6vvvoqbr75ZhAiYWx8DKlUGktLS9i2bRts20YqlcL6+npolFZ8iNy+R3tqvHLATyzvNF+8dAnTly41HVyMA9FyOg2ACBADb2CfJ8qKogSWgn+GqjK+tkZzUe7j+f+LPo4n8aKPX1hYwOTkriAwWVxcxN8//jgOHDiIqakprKysIJ/P83vYMliI+XgHK5FIlG3bgWHozDASYADK5TKWFpewuLiA8fEJZDJpTEyMY27uCkZGRoKao+u6oL6Z41M9mqaGTj4/oRzGJstK0IBUVTWYl65Vq1hcXISiKBsS605wiNGAKA5mx7EjYk0ykUhgeHgYXV1dTQvSInxcjFK5YG3bwcLCAm6//bagnHX+/DnMzV8BGEUikcDg4CBKpRLzh/2rV6NxBADTdX3RsW0oqRRxHAe25QF3avU6ZmdnMTo6CsYI9uzZg9dffz3wYx63FwmEIEsSTMtEoZBHtVaDaZq+GbXAk3qA+YAeBbquhyosmq8VYsATNV3NhNhucFJs6US113FdgDEYhhGMSokWohkaTURpVyoeVubmm98VmMk333wLYEC+0Kgnp9Np4ndTVgDg9OnTW6qcAAAGBgYuKarCZEUmruvAsi1UqzXIsozLl2dw5MhRWJaJvXv3glKGSqUMWVEDYI9Htmlhcclr+1drdSh+AMChC1F/wc3sufPnkTAMZDIZX4D9qNXqoQcjPmTxe2Ik2hhGYRFMpVAMCCZOEUKk8SKDqiobfGQrbee9Oh6YZLPZwL+trKxgenoasixjbW0tiCU0TSOKqrB6vb501cHJ2NjY05qmrxNCelzXpZZtSaZpQtc1rKwso1QqIZEwMDIyiu7ubqytrWN4eBiVeh2rq6tYWFgI+nKu6yKbzUJV1WBeLBxue8hn3r/TdR3FYjEoznJADg9+XNdFoVAI/CH3LzzC419Hdx3Isox0Ou0Xy7kgpQ2gWP65vLKCQrEMQ9eQzqShawY0XQsOIOOngWsfANePNLl/2717KvBvFy9eRLlchiRJyOfzonuSdu7ceXnX/l0vzM7OYv/+/VsvMh8+fHipUqmsMcZ6vB4aQ71egywrqPp+p7+/D4ahY2pyEm+cPo3JyUmcPXsWr7zySqBBmUwmEBZf8RXtdvMHVq1WAwYHbn5WV1cFZh4Xqqr6D79RdBa2TW3wR5x60Bsi9H6ez+dBqdu2P7e0tBSCXniYmiRyuSxyua5GV4QjAvwuuixJsEwTq6urePe7PxVYgXPnzgUBWsE3ld6hZZgYn5h98tEnZwkhQb1404JjjJEvfelLUiadtrh/Y7BRrVQDKtvZ2Rns378Ptm3j4KFDeO7553H27Fm8/vrrvpnJ+Ha+sqGgG0UMi1pRrVYDU1qtVgNnzzVUUZSgI8F9U6vJHu6bvPzTa7WUSsUNSX7UD3K8pJjL1et1FItFLC4u+h3yBLLZrFct6e2FYRhQ/ClTDky66SaP6alWq2N6etqzApT6h4fCsmw+V19+8sknt5YOMMbIk08+KRFCnN/7vd/L33jjjaZEJFDmtXSqtRoUxTM3y8srMOsmZFnBrp07oaoqpqeng1A+CtkTI8nAv8kSCEgQ2PBUgT/suEiQJ72GYaBcLodMYFwCzuuLtm0jkTBgWXZHJa9oVUVMvvkh4k3YhYUFv5GaRFdXN/r7+1Gv1zAwMIDJyUnfvy1hbW3Nm5dXVZTLJf6aTFEUWJa1etdddzmMMRkt6P2UqMDQWFrn/OhHP1JmZ2dvn52dHVUUBdVqlbz99luYmZlFLpdBKpVGsVhEoViApuvo7unB8NAQrszPI5FIBH5NfDAcqtbV1YVcLodsJgMjYUBVVDAfPba2to7V1VWsr68HXI9x0y18rwGPCGVZRnd3d2CSeWAiSRJKpVJwKLwqjtNRKhHtWsQVpMVqi+M4WFpaxvz8Ambn5mDoOj784Q8HHYGLFy9heXkZhmHg3LlzWF1dxV//9V/jpptuIv719S4vL2cIISX/HiT/+dFYwXHiLwDs4Ycf7qvX6/cvLi1+VFWVowDrfu6553Dq1CmysrKCcrmEcrmExcUlDAz0Y3llGT09vVBVFdt37sSFixdhGAZKpVIoylJVFX19vejv70cu1w3D0AAGEIlAIhI0XYeh69APJsB84Ojrr7+OCxcuxLbza7UaJElCb6/33pZlol43eWgNWZYDTsi+vr5gcrZarQawiVasfNGItRU3dLTAwBiDIktwXQc33nhDINxXXnkZP/3pT71ceGkJkiThM5/5DO677z7p7rvfx2644cZ7XNf9wdzc3MlKpfIIIeS8IMBgkaDCv+lR0//IqFarn3Ac57cMQz8MQiARgomJCXbhwgUyMzMTBBVcGGtr65i5PIM9u/fAcRzsnprCEz/8YQCx5j7HI2PpR1dXF2q1Gs6fPxfgO0SYOofuDQ0NYfv27fjwh38FZ868iSeeeCKWeI1HkNlsBoxlMDc3h3Q6DUVR0dWVDUHCNU2FrntwwXK53HErqJO+XzQd8Uy0gnQ6FQCDTNPEyy+/goWFhQBFRghBPp/Ha6+9ht/4jX9MFEUFIeTWRCJxazqd/l3TNL9BKf2vhJBLAt6VSRz4+jd/8zc76/X6XwH4sqKoh3XdoKqsuDMzs+zxxx8n3/nOd1GpVEKhNU+0T58+HUzK7NgxEZBocxqIVCqFbdsGoes6Ll2axptvvoXp6WmsrKygVqsF/o6XilIpjw6wXC7j9OkzSKfTgXMXzRRPETimpVAoCNgWF6ura6F5NC+KK4YKBHEwiU6oOLiJjrLE8tyPR8ijo2OYmNgelLleeeXlIGoWuyMvv/wyPv/5/wevvPIyFhcXqeu6lFK2nRDyb2RZfrxWq/3zL37xiyoXnkIIYd///vd3U0of0nX9UL1ep+VyGefOnSWvvvoqSqUSu3jxErFtGx/84AdhmmZQIenp6cbFi5fw5ptvolKpQFU19Pb2YXBwG9bW1pBIJGCaZtCqv3jxEsrlcqiFz6F7YsN1YmICtm1jbW0Nvb29eP31NzA8vA0DAwNYXFwMQcZ5UXtlZZWTU8NxHBSLxSAwEav3HHwkVkmilf9WzdlmCwijW7r4csM9e/agp6cHAHDmzBm8+eZbSCQSOHr0KE6fPo1cLof3vOc9qNdreOKJJ/gGSOzdu5fcfff76I4du1hPT/ekqqpf+PjHP95LCPkPjDGiPP300931eu0LkiQdunDhgnP27Nvk3LnzxLJM0tPTS1KpNFZW1vCRj/wqent78dprpzA3NwdCCK6//noYRgJvvvUWLl++HDRRJycn8cwzzwSdcV3XsLq6Ctu2/XUtCdTrdRhGIsKp7OVi586dg6ZpuHDhAvr7+6FpKi5fnkE6ncbi4uIGU8kHT3p7e4OAxu9BgQAwEglk/bTE0HVMX768YaIm2rIRAw8x34zrv/Hvlcvl0LCnLMs4dOhQMMj405/+FKZp4mMf+xjuvvt9+OKXvgRVUfBLH/oQbrr5JnzjG9/AK6+8SkZHR8iZM2fws5+9xKamduOOO+5w77jjDjmVSv0vjLGnCCHPKpIk/aO5uSt3vfjii/by8rLK8f/lMsO5c+deLxUKP/7UP/mNX5qa3DXx5ptvs0wmQ2RZhusjmiYnp6CqCi5fvowjR47CdV3s3j2Fp556Crlczm9pWNA0Hfv370MikfBRUMTvW8mRjYherlWtVn0iTs8E8jA/rqG5Y8cOdHd3Q1EUzM3N4eKF8+gG4Kg66oqMvZNT2LlrFxhjuDI3hzdOnw4FFXF1R56ScEvQbtWnaZohOiwPJJvA3j17grz07Nmz+NixY7j5xhthWTZkn/TA8GiQ2f/6v/4b8sUvfOHSl7785Uvvfve7bxkfn9BLpRK+/e1v44UXnnfuuecDmYmJiV+TJOlZ5c///M8/ls/nYVmWapomCoXCW1euXHlqYWHh8Vqt9gRjrPD9v/3+jY7tTKRSKdbX20u8m6EgACh1MDE+gVrdM1OqqmJ8fMJvn3gtmkqlgrGxMUiShJmZ2aD2Z9sOFEX2u+JOsCGE50a2bQctFwAoFAqhU87TgHK57AdDBKqqwDEtzJTLGBkcgCapsB0nKI2tra+jXq8jlUoFwFqeY4r5GReEmIrEAYq8LVZeTmgYBiqVSuDfenv7sGPnTgDA3NwcBgf6MTIyilqtjkQyATCgq6sbY2NjSCSSTFVV8lu//ds/++3f+Z2Pnzp16sjY2Ni9+/cfeH82mz7IKM0+9NBJ5PPrv3Lo0KH/rDz00EPf7+7urqqq+tqVK1deKhQKzwG4wi/u5MmTOUmSZI415ERrPFfiv1csFFCtVpBMeiTb2WwOjHm23gvJLdg2UK16IFOPbCwVtHS4s+ens1gsBibGMIwgAhVNl6qqqNVqmJ+fR7FY8B6koiBBCIYUFTYh0HQdq6urATxufn4ekiShp6cneP1KpRJwJ4vJfZQwNbowgpv2SqUCwzD8JYcuEokEXNfF+Pg4tm3z8CWzs7NgIAHsA5DAQNHT4yXqfFbOtm1CCDEZY8/NzMw8NzMz8+8B7J2amrqjp6fr3evrhdHFxcVuaW1t7Q/PnTv3q2fOnPnXhULh24SQKwDIxz72MZkxRtJmmhGJSHyiNJFMhECoitLoVPOEO51OY3BwICBk8YGe/mK8viAEXl/PB/PcHOXMP/v6+gQQqSfIuPojDwiy2SwMw4BpmrAoRVbTULVtVGo1OI4NXfdaQpxrhGsSN4mKEubfbMexwv+2VqsFUHsOhOU9w3379iGTyQAAZmZnQpRZvLCdSqaCYRjeRPULIdKxY8dkQohJCHn17Nmzf/L88y/+eqFQuPcDH/jAa4r/Qg58Jj3ORvPggw9SQgiTB2RXt/Uq7ybruuFXxYWhROL1mPL5AkZHKQgBRkdG8eabbwUY+aI/Ijw6Ooo9e/agWq1gfX0d9boZdAN4mUzXvc2OXGC82iI+VBHeUCwWPYRxoRAQb10BA8mTgBtD0zTkcrlgMV907prjREQgU6sZc14+4xaBQzQ4ANh1Xezx/ZvrulhZXobup1K8k8Cja98dMP9AVn0xEEKI6/dFyfHjx/H7v//7dHFxsXLy5MmgckKwkVqB+LmVA6DA8YQAICsNIjHiz4NLErC6uhr4nR07d8H6u7/zE2PvRtfW1lGpeOY0lUoFjESVSiW4aR7Oi3MHIhV+HMV9VBsbY7UBJwZM0wyq/Lpu+L413ETlWE8+w8dz1mYffBVNFL0tSRISCQNTU5PBoS2XKxtGtAgBNF1HMpmAwENkRqaCGQDeJQiYTpXILzU7XRI3ARyiB0aF/VBeU3JtbS0Y2hsfH/MfhBy8PIctVCoVFIvFYCmeyLsvCigK7xOH+nnHgQ8ixuEkm5GOWpaJtbV15HK5UDogdrijU7PRQ8MDEnFmgKcYlFIMDAxibGxcaB9RaKrqpSiCxnm+WhORbK1KNKzjfly5XGaedkgh0I1LvRyJE75wk+VFgxZ6enqQyWQCM1ev10O5E2+xNGPKi7IXRRNhr8DcemNxKyjf4uIiisUiEolE8OC5+eTlKDG0jx4MbnKjHJo8St2+fTv6+/uDjrfjWDB87RSNGof2b/ajk2kdsmvXLuKZQwkiPyMhJOg7qIrq96kK6O7uRm9vDv39fZient6AQRExk+LXPC/jcL53+kPs+cV9eNUgdcMMHBeiWPjm1+v5Nwc7d+4Mota1tbWQIyLCaJeiqNFD5l4Twa2trbmTk5MOf10O5glqdDwCkzzzUSgU/VqdhG3bhvDWW2/5+1KdEKaS3zwv9oofqqqiq6sL2WwW2WzG/zeHVCqFXC6HZDIJVfXhdaoKVfZgdMTHWEbBrMQjaGn4M8eGZdnBIalWqygUCiiVSiiXyyiWiigWiuA78kRTLl6jaAHEZi4hEnbs2BH8bH19HUSWRLX3MS50AwBXkiR6VYLztYAQQpxHHnnE9uFzjGseY6xhcP2LpZSiWCwEcIDRkRF/fq6hpbybzT+ymQxGx8awe/du7Ny5A2Nj4+jv70N3dzdyuS5kMmkYRiJEkRFHkxhcTwQDGS1VxbHe8Qlb/i9PbfL5dayurmFpaQlzc3O4cOEC3n77bczMzKBQKESE5X06rouEYWDnzh1+/9FEvrAORVYaboE0GNVVVXlnTKV/CgjnwhK5JiVu9wWGuEK+EIzqDg0PQ9d1pNNprK6uBh3ryclJ7N+/H9dffz0OHjiAkdHREM0Sx7aIBNw8TBd3ssWgCWPmAsLbGsOHs4H24v6X1xmTySQGBweDAMJLtm0UiwVcuTKHU6+dws9ffhmvvfYazp59O2BRSPsVGR6YVKs1lEtlKIrcgLwDAVMeN5XXVHC8aSfLcsk3jYRHl17+RiK4DglFgQ5iaGgIYAyf+tQnA3K2vXv3YmJiAl1dXSHUL/8UAxFRW0SymijBp19PDvUJxWtqmLS4YKVx7sRSGmcC5NEjR0CnUins3bsPBw8ewrH778f6+jrOnz+HM2fOQFM1PPnUU5iZnQ0qJuVyCbVaDbI/TiW+IaXsndU48SiLYToiESGvkPOeWF9fH1RNBaUMv/EbvxFUR/iMdZTgRazGNxtu9KJSEsJF8shWXFwrzvG1b4Y2BNO4HwmyjA0TRVz7ueZns1ncfPO7cMsttyKfz+M73/kOxsfGvL05ANbzediWDTWpCs/Mnzek1CfXvvaC40+EOw3GH0Zc1EcI8YEzXnO0q7sLPT29uHz5MorFYlD/474qOnMWHdAIbxCmAKTYPhghG5e0SxJCswPtp3ukGN/HhHtlsW0fnj64rov5+XlcmZ/HTTffHNxXsVAA5QV5P4iTpYZZF6PUTc37tdIyvjjCr5cFJz248JgH4LqOD8WjUGQZQ0NDmJ+fD7VPxHmwjTtPpdDAhiwTXwhSyxXQGz/D+WwcSWlcTy3cYhL/JnytIr8m/+RR6cTERPA8isUiZMlLmyRZ9gM5zyIw35Rv5aPDv2I1P2AjrYqv/ILK5QbH1sjICFZWloMKR7NhxWi/K+7hNxvWiE+ySZPXJBsG/Fv9XgMmKDVdbc2/v7KyAtd1MDY2JuSCVV+befrEy4Su3/ZS3zkf511XgxiTl3U2ukHmX2zJh5K76O/vR7FYRL1eDxYmxS09Dz+4OIEhQs/bEsjblAB7M1WWMHyBNF2lxj9WVlagKGoANXddF/VaDbJEIEkMoBQSKEDkIFiLGaRUr5ngKAUUpaEFfDnCxvFdz3ZzVjvHcdDX1+uFxOVy4LDjHtbGB0yaDCmSlrPg0bZMK2KAKF4kWuOM/m10yCQKV19eXkYikUBvb2+QlFeqFRBZ8oXuWwIQz98RdMQidDVRZZDzEAIofiREQ9wgjUiQV/gdx0Fvby8opcGQgzhiLD4ovsdbHL4IPyBu/hrRI9f8ZgwKmxk3jhtjjjsgLCaS5uW7lZVlZDKZ4IBalgXTNMHdGGfYJYR54V5Mbfaa+jgeoYmQ8fhaIgva/nxqJpvN+Y3UtVhgTsMUoSmZZ+O9EYo04x54nMCafS+OY6VZUbqZpjaGG23k19fR3d0d4GNs24br2A3zzxgkiXm0GIyBgQStsndM4xpPU2BQYAxShJ6dtzw8ukIHyWQCqqoEeJE48yrmZfHmkQuKbDCPm9nN3Q6x3GpnQTvTa5oW8oUCenp6gjUsHlzDDnjPeI0S/igZJxWPBubXMKoUVNkf92WMBcPz0Y8GGWhjy9X6eiFWAzx4Xud7cZppQJwGtdrC0U7Azf6m2VRPvV5DoVBEd3d3IAzvADcKBPw2GRDQakV9nCRJ11ZwYrTH2zsscqO8AG3bDhzH9YcKdSSTKeTz6+ImCyGSJLEhfydUT+0e8mag460i0DiNjPrDWq2OSqUSDHd4gnPA4EE5vASc+LBEyX9WZIPGOY5T7aChugWNQ2NiMz4lgN8usXyWPW/0iaOwxL9pVDVal6Ti4AqtFhVtRvitymGtcrbo61cqFZimGaCWueBowG5OIPk7diR/LRmN9PTeEVMZLSYHdcIYU+JFlG4QLSYSCb/kRUOBRqdkM832xW3WFG7VdLY7VBwH6jgOugV2BtuxhDTDR8H4aQGlFIQBakRwhJC1qxbcgQMH/JKXXIrSSgQP1O+CiymBB55xgkF5T+NKEYwiNizAawUIwgaz3JosrdXWqa1Ejq34oD2Ynkd32CXkqq5jA6CNFCeoIPjkOsTD4VxzjeN8iZIkOdHBCK/CTZtsBvY6AFwdU6lkMITYquDbqoQVF2W2Ml+b1ahW6UInbqRSqYBSGpqIdXxaYIlA6F54CbjjPwvVR2mTuHLR1WscYWKi6NnlcLWhAUuQQOAn2D71hGEkgqS8kYSSLT28VgOG79RHOxI3jxKkCnFzJXg3INBWEgiQEMCxbciyBFXV4joyV5fHcU7glZUVlsmkg8hRlpUQrRONBC6UubAtb/Wc6zqh3QPhh948CNhKdLjV6kkIm9Lm/aMm2nML1Ifkk9AqTcuyQCQFqqbDtkxPJsQ74C71Ft1ytyPLMgqFAmZnZ+2r1jhOUrOwsJArlUrwpyUDFgKRPYFr3NraGi5cuIhKteKTvVCflceG49hNSlmt/Uyz9c+bCUjaQDPavn6r5Nt1XVSrtWBCh39cvnwZTzzxJJZX1qConBfMdzP+sxOjyuXlZRQKheRVaRwfWWWMqV/5ylf22HZDWzgWsIGbUFCr1TA3N4dSqQSzbgbVbz4EwXO7KCFntIzVLLhoVeDdTDjfSeUk7hA1Y5Dlsw61atXnYdGDvzVNExcuXECpVMLevXuwb99+GLrqbWj0n5tQ8mK2bUEzjD2i0my15MVeeOGF7MrKyo7e3p6QdomMQGtrq5ibuxIw5ZmWx9ElruLcyDuJoE0kPsBm5NmbCRQ6EdZWluY2+11KKeqmCVmWoOsNn8UDMkoZ3njjNJaWVnD99YcwNbUnMI9iAj4/P4/19bVxxphCCHG48mxKcHy3zuLiYn+9XhvgY0i8kOz5L4ql5SXMz88HQuIIX9dtQLg5DjO8RLYz/9Mu9G9m4pqZ16gAOiXnbrYUnvfd+Ky5GGzwXNa2vWmhUqmIF174GSRJRaFQ9Of5gsFJUq3WQClGAfQBWECLbVZSO/+2vLycY4x6fIcgxJsFIFBVDYVC3qdqklGt1uE4LpLJpDcI4QuJD1BwyF74gbKmzc+4728mZG/fIW/+u5vVcA6AkmUl5LP4sKM3xNlYDPXKK69iZWUFXV3dkfdhSCYTyXodW2dB58sKKKVMIhJkRQYhQD6/jlKpGIxFOY7rDxw2zITHKmAHaCZFkQNT2UBkbaxPRunl2wUtzbTmaqPSzVZSeN4qQtQBoFarwqxb0PobTBWmWYeiyMhkskgmEjh9+jQIIRgYGPCpqigxzULbi5XaJd/btm1b13Wj5roOlpeWmON4lEqeiaCwbQuqqiCRMPxm4opPDpqAl+Y18PGNeTPSkXa02gXQaYH4als/rRJ7sYnaMJWNSkgum4Nu6JifXwClXnTNp5OqVY96ZPv27VheXsYrr7wC16Xo7+9fyOVyyxtM0iZMJQOAX/7lX54bGR09CxBkshn09Q1AlpWAWklVNWiajnK5gsXFRUxMTODo0aPQdN3vPXH0LguiyjhzuJmmZSdRYieJ9LWoVzYE52zQuG1DQ/j4r/8aDhzYj+npyzBNC4riEfBUq1XU6jX09PTgwIED6O3txfj4OCYnJ5/36ZSbBiYtBUcIYT5NVNUwjOf7+vqhabq/iVjysZHehZbLZSwuLuLQwYPY5bMbeEmt1/yRJI+hCKCxix86eZjNApQ44FGnr9EpLXDc34exKF6hIUoa5zg2VFXGh+59P97znltw7tx5H49DkEwkQ/jUoaEhDA4OwnGcNzvJsTtKwGuVyil/DJbw5h8npq7X67hy5QoOHTqI0dHRAOFLhGIy31kgVk5aQQ467XB30otr13jdSioQ1WhxcjbUX/MPcL1Ww/vuvA0333wjzpw546dNBIqiiVsrpcXFRbz44ouX2pnJjqELo+Pja35wQcQVK6Zp4/Lly5iamsLExHbUzTokyZ/oZO6G/l2j1UOuKhjopMq/GR/XCSl387zPnzPwh0ZCmsgYJOK1wMx6He+/+06srxfw+uuv47rrDvmwvUYwtnPnTnfbtm3VTp6H1OFpk8P9OA9dNTc3h/HxcW+zk2mC6xnnNiZEErCDLHbR31b8TCetma36r2b8mHGvzXmeXbfB37VxPyvxXQZAXRu/+uEPYWx0DG+88YYnWClMKawoCr1mgvN5N4K8jEdGA/39OHz4MFzHCQYKoyaFCxAgkQZr+8hwMwl3M7/XaQWlFUyhVbDDybf5mJYIKWeMBgF0UKCXgH/yT/8xxse3+4m5HtXoazOR6udyFgCLEKIBYKqiEs5VJQtMrnbsjlEaWoTO+3iuS0M3eS3zrE6bpp3kgVEBblyc6y3TcCP4TgDgEBtet5UkAsu20ZXOYHh4KOBHEZp1FmPMvGaCY8LVEkL8SneYBSF4ABFNCKLLCFUgv6EoZvNqoQSdRqLt0pFO/Rzfp8dLeyKg10NOIgRflyWPB822rVBdk9elJUkqXbWp5FGlZVk1BAvcfXSSJIcoIwghPv9J45SJUWKz0SzOD9JJ9NdphBkXrbYiDd1qSsAFJ67EDq0KpTSm2ICAF4WbSVFwiqLUr5mPU1XVJITUeBuGEDlEbySGxQ0zQYV0QA7RY/DzyAFDvDXSLnxv5gc79YWtgK+dvpb4Ow2huaDU3UB90VjkxAR8DfH/zg1aQMKBtqrVar2TdKAjwdm2XZEIcfnNy7IETfMWNjCwDXlLeHaOxY74Rk8id/Ct8qWr9YPtIk+R7bVdY5drTSMB90BBMcjkDa0s1z+onE5DkFHHHCEdzg5I1KWOyW9IUdQGsxzDBpMYXRbbqtYY7Wt1ym9yrYKZViCkuMAlSucrMhBtmBzasHGrQejjmUpty9fdzscxAEgkEqb4q3wUWOSvIuIAW1OnTjvqo0Up7ztNCZq1Z7Yq6KjQogersV6bRTcMt228uq4TmErxLcrlsnPNNE7XqQ0wy08oGde6YBNUCy1pmB4EgFgx8mrmy0SzuZVg4lqAi8TvxVmDYJjDH95oZSbFhJxRL/rnwCIhGDdt2752gjNNySUEVjAf4AOGPB+HpprWCPk9YbEANyLedHNuyDjcZquT3Ox3tipokdm8WYGZswM1iAJirkX4L2WAS1241A0EJ1yqret6R4LrNAEPTeoTQqBxCj9xlzchG7yrOLToBpEmbbmYPZpjxe0pvdr6ZCeHQZx1aNbSURQ1gGaEcji/asRiNFhkSo+8XmlkZKRyzTQuquqS7G3l4BrXyZoTQhr4S56wdpKbRR/g1dY1OxG0uD+g3bXxui2PtmN/VwxO4DFTMAoxOOHyLQOwrpngZFl2JYlUeXuGEAJV832c68ae0ii9HyGA62zcZxNdftTJg20Ha9hsfTLu+tuNVnnXDJ+BaCMtI+Ppjz8A6s1KMAAybNsNsDjRoOWapgOu6zLGSEhCmqptCI2DzfE+a1D4hqWW+VlcZT3OlImk2+2Kw+0DJhKbjmzsAGADL0pgChlCvC1B7grvAJiWG/gw6lPpui6FJAEJI7HliLdTjSMA1IaWyAEHlSv4AK86YvvbNBoTPeJqzPYmtb0WiWlIs65AO6F12k0QSWqa1TX5oIskyaGcTfV3KpiW66HPfbPJGPW3Iuvxccw11DiZUjcp8mZ5+EES0jaO4vLsPgv6cbx60iqPizvZrbQoSnbdCSXGxlIUbarBrXxksx08oTyOeBGkqkqQCGBZrre5i3gTu7IswwiiSm+4XZblBAD5mgnOsqwEYzB8TitCKYOuayA++zmDN30CoS4ZB8PrpHWy2ep/tOPQzBdGhyNbaVncXF7r/I/78ZgDxgBF8V7LdilkRfapg+UgOBFwONlLly6lrlpwPpoZpsl0xqi/sszzV6qqhECujDFoht5k4J0EuJP4XIh1PCjfzDdFBRhX8wx2k8cw4m0mEhWT8uAQgAlFZtL4r19kNgwDlu1FkxyfYhh6KPAkhHSpqpq5ZiUvRaEZxpDkvTVZ9pDMXqvGheQXV+WQg47mLs15/NvTMUkdaWCURl6McEWBNYP+dfo+sSQ1VKTpZQGtP6+3U+YNONbNxiqbGB8n9/T0SNfCVBIAqNfrwwDS/kMnfNTK2/BhhkeLI9XwaDaz2fJVu4p+J76sWdXjamqY4RCe35u0IdbwDisB84kMEoaOer0eFOoj+WqWMdYf2z7ZjOA4DL1er3dJkkQYY5SXdcS1JHwDVb1Wa8OQwNoy+TR7wHEdiHYdh3Zzdpvp5zV7/QbeRBEOsPfcGa9N+pyW3vWrsCwLhqEFy56ED8O27e5rVvIyDGOgQQjKAEhBUZXDFyilQWoAwAfAitM92HTVv5WZiq5YiRNOp9Fip5DBuIRc3M8THdgkQgcBAGTftXDYAk+piH+qCSGaqqrJayY413XTHM/C2fNUVYWqajETOE1MmC+8aAV9s+RjUd8S3SfXLMmOS6o3W1kRiw3h79EYs+5/HfNWLqVI6ekorS+TvI+hTkxlS8HxwQ/GWL+XSMvMQ20RaKoGQ9c9wfGL5vQZzBNUg56XgAj53NU2PTspgW3Vh7UTbpzGiYzr0cPKIm6egcHxYXl8ziByEHo6ScZbORty4sQJBgC2bfd5OaKXKEqSDFlRICsybMeJORosWPwXxpawjk58s5/HdaK3UvVvV1prxcq3EZ7XmLQVKyf8HG/kcgFsx0EikQgNiPBpXlmWB64qqvQvkDHGZFVVu/P5dViWxTicXNO8bU+Oj/SSPJydUHuUYmgKN48j2UzwcbX+s9VrtOpmxJlQbzZAESCLLGD/c2w7EBz/u5mZGV4nHfPfh/KKypYqJw888ECCENK9vr6OWq1GeKDh1dq0AJrGBz04X6U3eiw1wuVQrbLhsDv1N536p3jCHNaRFscl7O0OjrjKLMpoXigUYJrePljXZT4PszdD0QAK+f2ccolrbvdLL72kblnjeNVk+/YDaUWR04VCPlhH6VVCvN1vYhXCSw9MLC8tIZXKBHafR4GNFhBp6Xs3e+Lbl6TIltkaOhkI4cl9NJ+VZRmnXn8djDb4NillcB0HhsBPDXjbtdbW1qCqatIQSipb1ridOwcTAMmWSmUfEONdgKoqSHrbdBt8J/CYA7Zt24aurq7QIjxvdZm7KVz/VntqG6s2rZezN+sWREto8eSnLAj5own15OQuZDJZvHbqlMdxAg934zgOkqlwSbJYLCGfzwNAKpvNalejcVzd+xhjKW9lmB1QZSqK6m3W9XM4WZYxOzeLXK4Lff39QaNRbNdYlt1292gn5DSbzfuaaWIzQW7WCnBKDJ6XNQ6mhKNHj4BSijfeOA1FUT3a4wjnF3+GfoDS19/fn2uXErTVOFVVDVWVFW8ezgpeS1EUJJMpz1T6msYoxbYhb6cMZ9gRMYdxY1ZbfVibeeibCXjiqirRgxb9e8t24Dj2hh0CqVQKrktx6623YH19HbOzcz6ViINMJh2qpzJGOXhIdxynbaG5LeuCoiiyLMuyt3jdDGlRMulN7KyurCBfKGD37t1+a0dCMpkKLYdQFCUo+4hRWKfNz6jAOhmDuhaRa+vX9f61LdNnww1buGw2A8cP/Y8evQEvv/xzZDJpSJIUbCvmK0QzmQzJ5XIAkAIwsGWN4wRsjuPkCIE6MjIMXTcCv8XJWBzHwdyVKxgeHkIqmfJWN2saDEMXquNepYUPibTKx5r9rBPEcStAbLuCdSfCFT8bxWU+2MgQjSkymSw0zdtk2dfXix07duLUqddRr5tIpdKh+utNN93M4wLVMIyr1zjGnDQgS11d3cw06+BIPb6AvaurC6OjI+jvH4BLPVufTnvL+sTFeJq/OzRu1UmnVft2XFtRn9FqYqddNaZdxcTr8HvzAtyHJxLJ0LWkUmnouoF6vQ7LsrF37x709vZieXkZuVwuZJG6u7s4yR1xHCfVrnrSVuMoJWneruD0tIoPjhkdHcXU1BQMIxmCqWWyWX+JXyOqVHyNg08uHayj7gAg1CpHE78v9t44E3sU0NqpWWzXLhLNJfXTAZGrkvv5RCIhvLfn9+778H2YmJgQdhY4qNdNIswhylcdnBBCVCJ5lZBUKuOF9a6DublZKLKCdDqNeq0aCIgxj8rXq7CEghy4jrNJH9J5cML/37Zt1OsmKpWKvyHZ3nIA04oqihAWkGRT3yeIAFfmf53L5YIDJEkSqtUKevv7MDMzg+npSwGNZIRKqmvLGhfYUkXpUrxeE9M0jayuruHChfNIJpMYHx9HKpX0cYO8vUHQ3d0VamfwKNTyefjFBLxZcrsZfAr/fcdxUK1WMTs7g3/37/4dTp48GYTr7TicO9H08EEhYfQaIaGONr+vbDbjpQv+UIhpmhjatg3bt2/HysoqXnnlFTiOw4sZvpWjV5/HUUoNyrzNguvr61hbW8X4+HZs2zbkdXQTiRAsQFEU5HJdIftNCIGuaVs+/e16Y/yBuq6LcrmEt956C4888ghefPEFj0Keuh2VuJrlevEMfo2f8bJf3NhULtcVsC5IhMC2HaRTKaRSKdxwww3o6+vDmTNn/K64wiEGWw9OxIiHEOKfGILt27dD8seIiR/2i0yxhmEgk8kExNn8hjVd2xRdxmY0QzRlnGY3lUr59UCGDmmOmxYHosITvxYnbY0IgwIA9HR3N7g9fQhj1g9MXNfF6OgoUqlUaBxZURRpyxrHPwqFguLYDkhoL2lj3jmVSgJoYBQzmQySycQGwKo33eOtbCakbbup4wJydD1nJpNBX19vENHy1Z5XW2lpVvvku4QAFjfTjVxXV8Bhyf8+lUqF6qDcakmSRCzLwtraWuVqTCUDgHQ6nXYcB/l8Ho4Thh5IEvGjpsZNZ9JpKBs2NDHougHHcUND/VFTt9meXIw/RjqdxoEDB/Gv/tW/wj/4Bx8L1mG2Sthb5X3RayQxS6C82XcCLaY2zDWfxwCqqoZ4m3kBvlKpYHV11YfttS8ytzWVhmEkHceBoqhM0zTfX8jBrrdkMhXa4JjOZDxGBmaHHgL/W9elvtZujQmhGRs5fwCqqqKnpwf/8B/+ww3mvhn8oV2a0cw8cy13XRcSIdCF4IS/RiKRQDqVQiGfh+t6VRSe7zUmfiT09PSgWCwyr+qUVK7aVDoOZaqqIuVXs8WchBCCZDIZWuiXyWRCi/0aobEGy7KDyPNqi8OttEfMKZthJZsN77cyydFFSNwnuY4DKcJVyV9HURQkU8nApBqGEaK49wJA7zr7+/t5QMiuWnCEMEr8JT78TRrEMwSJhAHNjxhVRQlVBBo3AKiqFtBKcLj2Vuezm+FNxAGNDUx2bbSplQluBlnnGus2gorYYCedSoEQj23BMIygphmHyO70o20jlRBS5fhBHvmIH7quQ9c0b3mtH1FGCWe4xoljTO16clcTbTZb6dLqNUWspmhi474vBiiKogRkqs0EksnmABBYpol0OuVXlTaHhdlKOlBhjMJxXBKHs9c0Dbqho1wuwzAMJJPJDcL1BGc04OFb6IdFa5DNQvVmQUizmfBmWtSM/SGajPPtXTwIiruXVCoF4re1kslUyGLFaVonmqd04Gsox1N6AUZ4YELTdCQSCayuriGdTm+w3/xUermKN4ZlaFqwMCGKbG5XuxRHsNqZz053+Gylq84fcDqdBpGIvxgjuWHBhR+ZB8l3Nptt9dp+YZ85WxbcAw88gBMnToAxtsIjwKid52ivTCYDyzSRyWSgqiosyw5usl6vY37+Cmq1KnRdx8LCghe8UAZJltoy+HTSvvHGeVnHXfVWK6O5iWwU1UlsZwCg4NtPvAlTgpmZy8hms0in00in0wFXZzKVhKZpKJUrsYKL0kCaplm+ao2TCanAG5uVLNNksqIQ0U95nfAkHNdFNpsJIkZZllGv11EqlaBpKo4cOYIvfvGLyOVyQdAQNyHTLrKLCqOx9bE15Lx55MoExp+4A8KF1xjq4Nwm3KR95jOfwac//Wmk02mYpolisYjBwUF0+UsAU8kU0ukMVtbW4DdLI4EP5UOgxL/v9Xbdgbb9ODBWI5IEIhFGXQoZG9duptNeQJLznTAHg1qWiUwmjVQqDVXVkc16GslRvHziR1HkoK/VapA/xEzHNlZf2m3t6HToP64D4fk8jxGIzwW6rgvLMv2Rs8Y6GsYYCoUCstmsjwZIQtVUgLJYwXmROhghhNi2jYrHuB0UybekcTa11iRoriIrssMcJvoaSikURUUum4Wua0hn0l6/TpFRKpVx6dI0pqamoCjeXgLbtr1t9JWyt/jVr+hzreGjyHzpqyTJocF4PmjSANxKTfM0MZeMa//wCFdkiGgUy6mPl3T5QwUhkoBYFlMOCbpuQNMSyGQySKVSWF5exk9+8hOMjY0H9VvDMEAIAshC1MJwK+a4Dmq1Ws3viW5ecLyRyph8RZKkkqIoXdVqBYaR2BCNZXM55LK5oGlIiNe++OEPf4j+/j4MDQ0HN8Vrh9x5i0OH3qoyb384383DC9MiL6T3AFkIGc0YBQvT6AQaKT78uGSdR4T8ECiKBlVVAwF5Ay5q8HuNv/EOl6ZpoaHG73zn2zh16nXcf/8xOI4DTdO8agnhtV3RQlBfAby/dx23TinNb1njeFuHMbZKqVtQFKVLUVQGgHg2ubGZuKurC+MTEwGHpSzLqFYrmJ29jKWlJfT19QW+L+t3x7kARQ0QfQf/Pg+141js2vnFdlEjN73RtTBicVpczBfiMfHThUqlgrW1NeTzeVy4cAHP/OQneOzxR7Fr1yRKpVJQ3vKK331IJJKxKQdAmCzLxHXdsmmaS6LybFZw7MSJE0ilUmXTNNclSZrg+3TE50MpRSaTwXXXHQqQzZqmY3l5BUNDw+jp6cHs7AxWV1dx5co8lpaWMDDQj2w2h56eHqTTab+jkEIqlYCuG9B1HZqmBfvVxFJSVEgbc8HWK2CilRZRS0ULUK/XYZp11OtmEGSVSiUUCgUUCnmsra1jeXkZq6sryOfzKBSKKJVKvpAVlMsVFIslpFIpWJaJsbFR31yGc7joWXNdd7VUKq1ddVTZ3d1dmZ2dXTQM3VdpJaDBENsUBw8egiTJAQdzPp/H7t17oOt6sMmpUFjH448/DlVVAn4vTzhaELQkEgkYhoFUKuWbmAT6+vqQTCaRTBjQDQOapkNVFX89jBaYr0bZKxxpcjNsWZa/3MGB4ziwLAv1Wg1lH+ZQrVZRq9Wwvr4G27b9HThVmP7ctmmavm92QWmDlMDzdyp0XfOhHRTVagWlUhHDw8Oo1aoYGhrG+Pj2DXPoXtEdQmuMLd16662FdtAFpUViyh588EH54MGD1uOPP/qmJMkflGWZiaAhcRJHnPXi47Xbt08EAYfruti2bQhDQ0OoVCpQFEUIBFzU6w4qlbI/5O/dXKlURr1eB1866AUjYYYfMS0gRBYmhNiGkNsLOFjgV+LbSUCpVEI6nQr6a2JwFG4RNSJo0QLJsgzTNLG2th5Em5y0RwxG/L8I3tfb0WNehMc4f3Ua51248oLjOIwxJnH+KsbkyHJaJmA/vGBjaWkJ6XQ6oEhMJBLIZNIoFPLBAxajv0YqwHy+FC8w4JFYXBsmbDLdpvmcpxWdLvWjSKVSQQkrmnrwZL8xA9cADnFFcV2K9fU1oTDgHVA+hcoPM/85P+BmvV7wV5xubSkS0JhItSzrVcdx1hVFIcz7iMkNue2WguiwWq1haWkpWNGiKAr6+vpC/kh8rUaY3gjX43xanP8SOwOyLIW+Dud/zT8b74lYEuxgujZSDPBY8xgsy7tvj42ijqWlpZB2MYYQlUf0vW3bhmlZhXbJd1vB8S64YRjnGWOnFEXxuFjanFrPl3gkLNVq1Yeue281MDCwYauhF6WSYCNI41/xtYlQfmpUNcSfNT6lDQ86/HX455wlIdhjTjyz22mLyUvMXR8fWUO9XketVsXa2lpox4JnqRqRJE+D/H9JqVy2JUk6dVVtHe7njh8/Lt1111110zZ/JJRkgouIaoIHQbOCRXjeckCP2t1xHHR3dyOZTG6IpniuxTkfG0LxHqosNzSpoVFy4Of4z72fkdD/87+J+zl/Lf4+vAwmSfHMRt7rkWBnjpdzuqFUho8Fr66uhToMorUQl/0yHzns2Pb5VCr1bLvApKNGauPJ4pFarbYiSRJxXUqbkX9641Rm0BH3TEA9SIAVWfKdNF8EL4cE0DgEJHiQ7TrmG4bmt7Dcjx8UD+ganl+Pq5WKPGKcR5xfNzfd4jCoeOBFt8AYY5RS4n/+xdjY2Gw7/9aR4E6cOEEZY+TDH/7wz13X/StFUQjnLuGCicLWvDqeE0RYl6dn8Z/+0x/gpZdewnq+iHy+EPgFftPi820UqjdNYLtFjCYEn4tIoIHINW7kaW4Ik4QgE8ViCfV6PaJtGxDSTFEUUiqVXqeUfqnTg9bRk+Hd8FQq9TnHtmcWF5ekL3/5y/TKlSsBjb1YAjNNK2A85yaTUYbLM5cxP38lslY6HojDzWaDcuOd+xCnivgKGlHTGtaAhGqbYS0UaR1J4N9FwTUKygTf+9738LnPfY7Zti05jlMpl8v/enJycolS2lbbOhbciRMn6IMPPijfc889FxRVPUkpxbPPPsu++tWvoFgshFBevAfHtc+2baQzaXzqH38Kt73nNiwuLghUGq0fJj/dIo6z0xUqYqTZ/m8as+qNmmeUz8SjxhA5N8X34itINU0NtMo06wGJAReaoih47rmf4vOf/zzOnz9Pk8kkLMv624MHD/5NK5aFLfu4Y8eO+bmF8kQul3V27dopP/fc83j44UeCQCW69YKjoHi97/LlaZ9kU0W7bSQ+IU6oECvSQbUblxJ39mzScG7AqfB2TsPcbcwRPS4v7j6836vXTX+LZeP3r1yZxxe+8AUUCnnccMNRyTAMVqlUvutrmdSJtm1KcIQQRghhjmP+PJVKXR4ZGUHdNOkjjzyCU6+dCioEPKoKdqWShrlbWV4BYwzd3V1Q1cZCoHiSUECSeBDAYglCoyRvzQC2m8G0iIeD78xpUPCLZruB49R1PSBbEy2NLEuQ0DCxjDF84xvfwPPPP49kMkX37TtAXNe9UKvVfhwqo1xLwfHw9N57712WVeXU9u07oCkKlpaW8K1vfxulUsk3DyYmJiawc+dOFItFj/dLUbx//SajhzjOIJfLIZVKBrPTG0tQ0obIOJq4xkV7W50NFzWI11yDVZmssbxPUWQkEgYMI+FbDwhBiYxisYjh4RH85m/+FoyEEfBUv/LKK/jqV78KTdOQTqdw8OABUEq/f/jw4Y4iya0KDsePH5cAOJqmPTs8PIxMJkMIgOeeew5PP/0T36x4OJe7774bR45c71UUbCsAhorJs6pqyGRy6OnuRndXN9LpjH96JUHrpKZhfdwWDk8LNw93a4T4Tsg0c0FqmoZkMoF0Oo1kMsWnR/2enKeNtVoNtWoFN9xwA/7gD/4At9xyC8rlCgghqNfr+JM/+RMUi0VUKlU2OjpGEolEuVQqPdhJpWRLtUr+ceDAAS+6TGhP9vT0VIdHR5Orq6uMUkq++c1v4vDhwxga2gbH8RDLt912OyYnp3DmzGkUi0UQeA5bUbz58cZaM5lj5j1hMI+ozHFtVCpVv3GpgDEn8KfNolH+ELmWNOqo7YMa7o91XUcqlYIk8QbrxuVInK+Et35s28L4+AR+7f778aFf+iX09/djZmYGrutCVVU89NBDePTRRzEwOIDZmVn2rne9S1JV9ZHHHnvsRV/b6DsmuGPHjlEAsG2c6uvre+bGw4fvee3VV5kiSeTKlSv41re+hc985tMB+qlcLqG/vx9DQ3cjn89jaOgtJBIG5ucXUK16i8xVVYGmeu0QiRBIsgzFnxmXiIRyuYpsJoNkMukPRrpwbAeUMbiODcevWjQqOQ3TyqNdXvQWC8JewMD8jgKPJh2/0uOgVCoLWBMnqHRYloV6vY5q1SNV7e7uxu23344PfOAe3HTTzRgZGUGtVkOhUAjcwvT0JfzxH/8xDMPAyvIyGxkZkUZHR2aTyeT/ef/991uMMQmbHF/alOB4CezWW2+tPfHST79719T+e54zUuS0WYWmqvi7v/s77N27F4cPH4ZpmtA0DZVKBZqmobe3F/fccw/uuusuLC4u4tKlS5ievoS5uStYWVmBaZrBLHWjhaL6nM8k1DUPtCzSQRfhDIwBly9fwvT0Zdi2HZrhi5sdF80un4Xg1yJGpoqiYGRkBLfffjvuvPNO3HLLLZiamoIf1qNYLMK27VBx4o/+6D/j9OnT6O3pRaFQZB/5yEcIpewhQsirx48flzarbZsWXMg56tqPenZMLP2L/TcM/P7Pn2arlBKZMvzpn/4pPv3pf4HBwYGg8UopQ7lcgmmaSCaTmJiYwJ49u8EY/Mal101eXFzAwsIiVldXsb6+hmq1Bk3TUTdNkFIpIMORxCjSX8YUyt986MTrr78ReojNzGNcdMt/P5VKYXRkBNt37MD+/ftx+PBhHDhwAOPj4wF20jRNFAqFAAzF579TqST+63/9U/zlX/wFUskkllZX2PV9g9J7D13vSOnE3zPGSICme6cFxzks7zhz/vzn6uUf6zce/tjvzs6y/zc/S+ZlhvX1dXzjz78O0zRx++23o6+vP2jV2LaFatWjb+edbk3TMDIygvHxcaG2aaNaq6JSrqBUKqFSqaBSafy/Z6oqsC2vS23ZNqjrwnHdQLs0VcW2bduwvr4eAgLBZyzneBG+4toLPpLo6urC8PAQdmzfgZ27dmJycgqTk5PYtm1bAPjl2lkqeYx3nC3Qdd0AZ7q2toavf/3P8cUvfBGm66JKXRzWEvgfb3s/7GRy+fKF6WnyPsKOHz++pfB3S9I+fvy4dOLECXr8+PH73z579pvvrVBKf3aGfC8/T35orcG1vMjy+uuvx0c+8hHceOMNyGSyoYZpIpFANpsNHqqXpIeLtKHBCmDDEj5eVRHbKo7jwLItOLaDN998E8888xOcP38h0AhOlsMDkP7+fgwM9GNoaBhD24YwMDiA/v5+pNNp6LoWkIdGOyGO46BW81o4gDf8kkwmUSqV8MQTT+CLX/wCXnvtFIimYVjV8D4jg49s30ML73mX9Mj6zJOHMl2/cuK//JfyVi3elouAfnlG+6f/7J+dXFxc+JX3k6w7cGFB/tnyBTwrOThTr6BYKEBVVdxwww249957cfToEXR1dQf+Q9M0GIYHDuKgIK/FrzStjDRrqIo+igcS/G/4A/aCJs9P6brug5JUKIoHveMt7Wjyzl+PByd85tvDi3q0WAsLC3j2mWfw8COP4PnnnkMyk4EOgttt4J5sH3ZMTuHVsW30RbskTW7f/jv/+7//9//3v/23/1Y6ceIE/YUKjmvd808/feAvH3rooZ+dfmPv9kTCvS3VL2crVZwe7cVfPP4oLp49F2jZoUOHcOedd+Lo0SOYmJhAV1d3gJ0UmcQ5ZlGWlQDpJWIa49iIojmdiNdsaK9YTA6T2oRDfdfHf9jCz73qiadZKUgSwdraGk6fPo1nn30WzzzzE7z11tuo1+vo7urC/Z/8BMbPXsLNyxWs9vfh+6TmLicU+ZfufN9zn/3N3/wQISTvB0rsFyo4UXg//elPP/r2mTN/8chjjxnT83Pu4aFR+brrDqFIgB/8zffx5ltvYn09H0R22WwWR44cwZ133oH33PoeTE5NQpYVv49HQ4Ch6OmPAoWitctmlRSxgNysChNX8+SmXFUVGEYCq6ur+PnPf4ZnnnkWzz//HM6ePYdyuQxN09Hd3YVMJoM77rgDh68/jJWfvoBzxSIulYvu0esOyR/55Q8v3Hr7bfdpmvaCh98h9BduKqPCe+aZH3/WNp0/fPvtt40nfvyUu7a6RsbHRqXJySlUqxXMX5nHwsICFvzIcWlpCZZloSuXww033ohPfvKTOHr0aBByRzVL5BcJP/TWMwNxUzlxgo4nD23sSihXynj4u9/Dw488jLffPgvHcZDJZNDb24vBwUEMDg5ieHgIPT09UFUVL734M8ytLNHrDx5kH/nwffLk1FShXq9/dvfu3X95tUK7JoLj/o4Qwr7zne/8yujo6P+hyvJ1ly5fxg+feIKqqoKbbryJnD37NgghJJ8voFqtAoyhXKkEPI7Dw0P47G9+FuNj40H3vNmWKdH08WKvuH88CtsT+VbiKi5xwUdDkBJ0XcNXv/oVPProY35QlfGncboxODiInp4efwGEikQixZ5++scsm83irjvvlLbv2AGX0lfnr1z5n44ePfr4tRDaNROcf7MSIYR+/etfHx3etu1/SGezv5ZJp/e6lKJareL73/8+KpUKGxraRtfW1ki1WiP+VicyPDSEQrGAnTt34ujRG4IyGPeNIkw8+sBF7hFKKcrlsoeWMk2oqoKuri7outEUzdxMQ/m/lmVidXUNP/jBD7B/3z5kclmYdTMA9Wqayup1i83MXGYjIyPkyJEjEp9GyufzM+Vy+WvLy8v/5d57752/VkK7poIThQcAX//610cHBgY+nEgkP6AoyntMs969trYmT05NglGgVCqiWCzi7Ntv44dPPEEty8InPvEJ7N27NwgKeGTof5KIbyMczx9dFsiDEj64ETfI2Iw3kzV4+zkMg1UqFTz00Enk1/P49Y9/HL29vZxYVDIMA4uLi1hfX8PevfsAsKLr0hcty/q71dXVb3/wgx+8GH02/90JTkgTgqLp8ePHlRtuuGEyk8lsZ4ztqVarBw3D2Atgp67rPeVy2fjxj5/Cu999CyYnJ4UhCISExyM9IYdjPCKLCqYBQWeImygVQbgC7pIz4pKG6fVMpSwrqNdrePLJJ3Ho0CHs3r3bnxcooFarrti2M53Ndr2dTBqvOI7zxMMPP/z6iRMn6sLz2HL0+AsTXDMBRgKapGFgW7VKh3p6enoPHtzfXauZE+Vyebuu6z2GYXQTQlRZlnpUVeuSJIkQQjRKaUrXNVmWFUmWZUiyBInEz4+Lpay4D3HPHD8MlmWjVqtRQlBzHMdxXdexbduu1+tWrVZbAlAkRF6i1LlsGMZcMpmclWX3XG/v0MXbbrutFLU+/jg2fSee7zuLwvHf4/jx44S3hI4dO0bbnD7l5ptvThYKBfbRj340OTAw0EMpVRzH6aKUDvT29sqJRKLPdd1tkJAyNMN1XVcpl8sDhBCNEJJtdpAYY5Qxloe3gCjvOA5zqFOijiPV69aVQqFgV6vVlXK5XKjVaiVKabVQKFQsy3IuXrxYvnDhQhlAtRluhVImCdrF3smH+v8BKeYY3isHahAAAAAASUVORK5CYII="


def _write_video(png_paths, out_path, fps=10):
    """Stitch rendered PNGs into an mp4 so results are playable without a GUI."""
    try:
        import cv2
    except ImportError:
        print('[viewer] cv2 unavailable - skipping video')
        return False
    if not png_paths:
        return False
    first = cv2.imread(png_paths[0])
    if first is None:
        return False
    h, w = first.shape[:2]
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    if not vw.isOpened():
        print(f'[viewer] could not open video writer for {out_path}')
        return False
    for p in png_paths:
        img = cv2.imread(p)
        if img is not None:
            vw.write(img)
    vw.release()
    return True


def export_frames(win, out_dir, vehicles=None, max_frames=None, video=False, fps=10):
    """Headless render: save each frame's 3-column view as a PNG.

    Used by the Code Ocean run script, where there is no display to show a GUI.
    """
    os.makedirs(out_dir, exist_ok=True)
    keys = list(win.vehicle_folders)          # folder names, e.g. CS55 / Wildcat / YHS
    for v in (vehicles or []):
        if v not in keys:
            print(f'[viewer] skip {v}: not found (available: {", ".join(keys)})')
    targets = [v for v in (vehicles or keys) if v in keys]
    total = 0
    all_written = []          # every frame, vehicle after vehicle, for the combined video
    exported_vehicles = []    # only those that actually produced frames
    for vehicle in targets:
        idx = keys.index(vehicle)
        win.combo_vehicle.setCurrentIndex(idx)
        win._on_vehicle_changed(idx)
        QApplication.processEvents()
        n = len(win.frame_list)
        if not n:
            print(f'[viewer] skip {vehicle}: no complete frames')
            continue
        if max_frames:
            n = min(n, max_frames)
        vdir = os.path.join(out_dir, vehicle)
        os.makedirs(vdir, exist_ok=True)
        written = []
        for i in range(n):
            win.current_idx = i
            win._refresh_impl()
            QApplication.processEvents()
            frame_id = win.frame_list[i]
            p = os.path.join(vdir, f'{frame_id}.png')
            win.grab().save(p)
            written.append(p)
        print(f'[viewer] {vehicle}: exported {n} frames -> {vdir}', flush=True)
        if video:
            mp4 = os.path.join(out_dir, f'{vehicle}.mp4')
            if _write_video(written, mp4, fps=fps):
                print(f'[viewer] {vehicle}: video -> {mp4}', flush=True)
        all_written.extend(written)
        exported_vehicles.append(vehicle)
        total += n

    # One video playing every vehicle in sequence - the easiest thing to open.
    if video and len(exported_vehicles) > 1 and all_written:
        combined = os.path.join(out_dir, 'all_vehicles.mp4')
        if _write_video(all_written, combined, fps=fps):
            print(f'[viewer] combined ({" -> ".join(exported_vehicles)}): {combined}',
                  flush=True)

    print(f'[viewer] exported {total} frames total -> {out_dir}')
    return total


def main():
    global BASE_DIR, PRED_DIR
    parser = argparse.ArgumentParser(
        description='LiSeer drivable-area viewer (LiDAR segmentation -> grid map)')
    parser.add_argument(
        'data_dir', nargs='?', default=None,
        help='data root containing <vehicle>/ folders '
             '(default: $LISEER_DATA_DIR, else <repo>/data/Real_data)')
    parser.add_argument(
        '--data-dir', dest='data_dir_flag', default=None,
        help='same as the positional argument')
    parser.add_argument(
        '--pred-dir', default=None,
        help='root holding <vehicle>/<pred_folder>/*.ply|*.label when predictions do '
             'not sit beside the data (default: $LISEER_PRED_DIR, else the data root). '
             'On Code Ocean: --pred-dir /results')
    parser.add_argument(
        '--export', default=None,
        help='headless mode: render frames to PNG in this directory and exit '
             '(no GUI; use when there is no display, e.g. a Reproducible Run)')
    parser.add_argument(
        '--vehicle', action='append', default=None,
        help='vehicle to show. In GUI mode selects the one to open with; with '
             '--export limits the render to it (repeatable). Default: all found')
    parser.add_argument(
        '--max-frames', type=int, default=None,
        help='limit --export to the first N frames per vehicle')
    parser.add_argument(
        '--video', action='store_true',
        help='with --export, also write <vehicle>.mp4 and an all_vehicles.mp4 '
             'that plays every vehicle in sequence')
    parser.add_argument(
        '--fps', type=int, default=10, help='frame rate for --video (default 10)')
    args = parser.parse_args()

    chosen = args.data_dir_flag or args.data_dir
    if chosen:
        BASE_DIR = os.path.abspath(os.path.expanduser(chosen))
    if args.pred_dir:
        PRED_DIR = os.path.abspath(os.path.expanduser(args.pred_dir))
    print(f'[viewer] data dir: {BASE_DIR}')
    print(f'[viewer] pred dir: {pred_root()}')
    if not os.path.isdir(BASE_DIR):
        print(f'[viewer] WARNING: data dir does not exist: {BASE_DIR}')
    if not os.path.isdir(pred_root()):
        print(f'[viewer] WARNING: pred dir does not exist: {pred_root()}')

    # Headless export needs an offscreen Qt platform (no X server in a container).
    if args.export and not os.environ.get('QT_QPA_PLATFORM'):
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'

    # argparse already consumed argv, so hand Qt only the program name
    app = QApplication(sys.argv[:1])
    app.setStyle('Fusion')
    app.setStyleSheet(LIGHT_STYLE)
    win = DrivableViewer()

    if args.export:
        win.resize(1600, 900)
        export_frames(win, os.path.abspath(os.path.expanduser(args.export)),
                      vehicles=args.vehicle, max_frames=args.max_frames,
                      video=args.video, fps=args.fps)
        return 0

    # GUI mode: open directly on the requested vehicle
    if args.vehicle:
        keys = list(win.vehicle_folders)
        want = args.vehicle[0]
        if want in keys:
            i = keys.index(want)
            win.combo_vehicle.setCurrentIndex(i)
            win._on_vehicle_changed(i)
        else:
            print(f'[viewer] vehicle "{want}" not found '
                  f'(available: {", ".join(keys)})')

    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()