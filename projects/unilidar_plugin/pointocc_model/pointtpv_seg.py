import os
import os.path as osp

import numpy as np
import open3d as o3d
import torch

from ..registry import (DETECTORS, BaseDetector, DataContainer,
                        build_backbone, build_middle_encoder, build_neck,
                        build_voxel_encoder)


@DETECTORS.register_module()
class PointTPV_Seg(BaseDetector):

    def __init__(self,
                 lidar_tokenizer=None,
                 lidar_backbone=None,
                 lidar_neck=None,
                 tpv_aggregator=None,
                 empty_idx=None,
                 random=False,
                 reset_random_prob=0.0,
                 sensor=None,
                 consistency=False,
                 dense_train=False,
                 d2skd=False,
                 dynamic_loss_balance=None,
                 **kwargs):
        super().__init__()

        if lidar_tokenizer:
            self.lidar_tokenizer = build_middle_encoder(lidar_tokenizer)
        if lidar_backbone:
            self.lidar_backbone = build_backbone(lidar_backbone)
        if lidar_neck:
            self.lidar_neck = build_neck(lidar_neck)
        if tpv_aggregator:
            self.tpv_aggregator = build_voxel_encoder(tpv_aggregator)

        self.fp16_enabled = False
        self.empty_idx = empty_idx
        self.random = random
        self.sensor_config = sensor
        self.consistency = consistency
        self.dense_train = dense_train
        self.d2skd = d2skd
        # build_model(..., test_cfg=...) passes test_cfg via kwargs.
        self.train_cfg = kwargs.get('train_cfg', None)
        self.test_cfg = kwargs.get('test_cfg', None)

    def extract_feat(self, train_grid, voxel_label):
        """Extract features of points."""
        x_3view = self.lidar_tokenizer(train_grid, voxel_label)
        tpv_list = []
        x_tpv = self.lidar_backbone(x_3view)
        for x in x_tpv:
            x = self.lidar_neck(x)
            if not isinstance(x, torch.Tensor):
                x = x[0]
            tpv_list.append(x)
        return tpv_list

    def simple_test(self,
                    train_grid=None,
                    grid_ind=None,
                    grid_ind_vox=None,
                    train_voxel_label=None,
                    train_pts_label=None,
                    dataset_flag=None,
                    return_loss=False,
                    **kwargs):
        """Forward testing for semantic segmentation (inference only)."""
        x_lidar_tpv = self.extract_feat(train_grid=train_grid, voxel_label=grid_ind)
        grid_ind_ = grid_ind_vox if grid_ind_vox is not None else grid_ind
        if isinstance(grid_ind_, list):
            if all(pl.shape == grid_ind_[0].shape for pl in grid_ind_):
                grid_ind_ = torch.cat([pl[None, ...] for pl in grid_ind_], dim=0)
            else:
                grid_ind_ = [pl[None, ...] for pl in grid_ind_]
        if isinstance(train_pts_label, list):
            if all(pl.shape == train_pts_label[0].shape for pl in train_pts_label):
                train_pts_label = torch.cat([pl[None, ...] for pl in train_pts_label], dim=0)
            else:
                train_pts_label = [pl[None, ...] for pl in train_pts_label]
        if isinstance(train_voxel_label, list):
            if all(pl.shape == train_voxel_label[0].shape for pl in train_voxel_label):
                train_voxel_label = torch.cat([pl[None, ...] for pl in train_voxel_label], dim=0)
            else:
                train_voxel_label = [pl[None, ...] for pl in train_voxel_label]
        pred_list = None
        # Variable point counts per frame: run per-sample, then pad.
        if (
            isinstance(grid_ind_, list)
            or isinstance(train_pts_label, list)
            or isinstance(train_voxel_label, list)
            or (isinstance(dataset_flag, list) if dataset_flag is not None else False)
        ):
            bs = x_lidar_tpv[0].shape[0]
            pred_list = []
            for i in range(bs):
                x_i = [feat.index_select(0, torch.tensor([i], device=feat.device)) for feat in x_lidar_tpv]
                if isinstance(grid_ind_, list):
                    points_i = grid_ind_[i].unsqueeze(0)
                else:
                    points_i = grid_ind_[i:i + 1]
                if isinstance(train_voxel_label, list):
                    voxel_label_i = train_voxel_label[i].unsqueeze(0)
                else:
                    voxel_label_i = train_voxel_label[i:i + 1] if train_voxel_label is not None else None
                if isinstance(train_pts_label, list):
                    pl_i = train_pts_label[i]
                    point_labels_i = pl_i.unsqueeze(0)
                else:
                    point_labels_i = train_pts_label[i:i + 1] if train_pts_label is not None else None
                if isinstance(dataset_flag, list):
                    dataset_flag_i = dataset_flag[i]
                elif isinstance(dataset_flag, torch.Tensor):
                    dataset_flag_i = dataset_flag[i:i + 1]
                else:
                    dataset_flag_i = dataset_flag
                _, logits_pts_i, pred_sensor_output = self.tpv_aggregator(
                    x_i,
                    points=points_i,
                    voxel_label=voxel_label_i,
                    point_labels=point_labels_i,
                    dataset_flag=dataset_flag_i,
                    return_loss=return_loss,
                )
                logits_pts_i = logits_pts_i.squeeze(-1).squeeze(-1).squeeze(0)  # [classes, n_i]
                pred_i = torch.argmax(logits_pts_i, dim=0).detach().cpu()
                pred_list.append(pred_i)
            max_n = max(p.shape[0] for p in pred_list)
            predict_labels_pts = torch.zeros((bs, max_n), dtype=pred_list[0].dtype)
            for i in range(bs):
                n_i = pred_list[i].shape[0]
                predict_labels_pts[i, :n_i] = pred_list[i]
        else:
            _, predict_labels_pts, pred_sensor_output = self.tpv_aggregator(
                x_lidar_tpv, points=grid_ind_, voxel_label=train_voxel_label,
                point_labels=train_pts_label, dataset_flag=dataset_flag, return_loss=return_loss)
            predict_labels_pts = predict_labels_pts.squeeze(-1).squeeze(-1)
            predict_labels_pts = torch.argmax(predict_labels_pts, dim=1)  # bs, n
            predict_labels_pts = predict_labels_pts.detach().cpu()

        self._maybe_save_inference_preds(predict_labels_pts, pred_list, train_grid, kwargs)

        return {'pred': predict_labels_pts, 'pred_sensor_output': pred_sensor_output}

    def forward_test(self,
                     train_grid=None,
                     grid_ind=None,
                     grid_ind_vox=None,
                     train_voxel_label=None,
                     train_pts_label=None,
                     dataset_flag=None,
                     return_loss=False,
                     **kwargs):
        return self.simple_test(
            train_grid, grid_ind, grid_ind_vox, train_voxel_label, train_pts_label,
            dataset_flag, return_loss, **kwargs)

    def _unwrap_train_grid_for_save(self, train_grid):
        """Strip DataContainer / single-element list wrappers from collate."""
        if train_grid is None:
            return None
        x = train_grid
        while isinstance(x, DataContainer):
            x = x.data
        if isinstance(x, (list, tuple)) and len(x) == 1:
            x = x[0]
        return x

    def _maybe_save_inference_preds(self, predict_labels_pts, pred_list, train_grid, kwargs):
        """Write .label (uint32) and optional .ply (train_grid xyz) when enabled."""
        tc = getattr(self, 'test_cfg', None)
        if tc is None:
            return
        if hasattr(tc, 'get'):
            save = tc.get('save_inference_preds', False)
            out_root = tc.get('inference_pred_dir', './work_dirs/realdata_preds')
            save_ply = tc.get('save_inference_ply', True)
        else:
            save = getattr(tc, 'save_inference_preds', False)
            out_root = getattr(tc, 'inference_pred_dir', './work_dirs/realdata_preds')
            save_ply = getattr(tc, 'save_inference_ply', True)
        if not save:
            return
        img_metas = kwargs.get('img_metas', None)
        if img_metas is None:
            return
        metas = img_metas.data[0] if hasattr(img_metas, 'data') else img_metas
        if not isinstance(metas, (list, tuple)):
            metas = [metas]
        os.makedirs(out_root, exist_ok=True)
        pred_np = predict_labels_pts.detach().cpu().numpy()
        bs = pred_np.shape[0]
        tg_in = train_grid if train_grid is not None else kwargs.get('train_grid')
        tg = self._unwrap_train_grid_for_save(tg_in)
        for b in range(bs):
            meta = metas[b] if b < len(metas) else metas[0]
            stem = None
            if isinstance(meta, dict):
                tid = meta.get('lidar_token')
                if tid is not None:
                    stem = str(tid)
                if stem is None:
                    for key in ('pts_filename', 'filename'):
                        p = meta.get(key)
                        if p:
                            stem = osp.splitext(osp.basename(str(p)))[0]
                            break
                if stem is None and meta.get('sample_idx') is not None:
                    stem = str(meta['sample_idx'])
            if stem is None:
                stem = f'frame_{b:06d}'
            if pred_list is not None:
                n_i = pred_list[b].shape[0]
                labels = pred_np[b, :n_i].astype(np.uint32)
            else:
                labels = pred_np[b].astype(np.uint32)
                n_i = int(labels.shape[0])
            out_path = osp.join(out_root, f'{stem}.label')
            labels.tofile(out_path)
            if save_ply and tg is not None:
                rows = None
                if isinstance(tg, torch.Tensor):
                    if tg.dim() == 3:
                        rows = tg[b, :n_i]
                    elif tg.dim() == 2 and bs == 1 and b == 0:
                        rows = tg[:n_i]
                elif isinstance(tg, (list, tuple)) and b < len(tg):
                    tgb = tg[b]
                    if isinstance(tgb, torch.Tensor) and tgb.dim() == 2:
                        rows = tgb[:n_i]
                    elif isinstance(tgb, torch.Tensor) and tgb.dim() == 3:
                        rows = tgb[0, :n_i] if tgb.shape[0] == 1 else tgb[b, :n_i]
                if rows is not None and rows.shape[0] >= n_i:
                    rows = rows[:n_i]
                    ply_path = osp.join(out_root, f'{stem}.ply')
                    save_tensor_as_ply(rows, ply_path)


def train_grid_features_to_xyz_numpy(feature_2d):
    """XYZ from PointsegMapping ``train_grid`` layout (cols xy + z slot)."""
    if isinstance(feature_2d, torch.Tensor):
        arr = feature_2d.detach().float().cpu().numpy()
    else:
        arr = np.asarray(feature_2d, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if arr.shape[1] < 8:
        if arr.shape[1] >= 3:
            return arr[:, :3].astype(np.float64)
        raise ValueError(f'train_grid needs >=8 cols for polar layout, got {arr.shape[1]}')
    xyz = np.concatenate((arr[:, 6:8], arr[:, 5:6]), axis=1).astype(np.float64)
    return xyz


def save_tensor_as_ply(tensor, file_path):
    """Save ``train_grid``-style point features as PLY (xyz only)."""
    xyz = train_grid_features_to_xyz_numpy(tensor)
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(xyz)
    o3d.io.write_point_cloud(file_path, point_cloud)
