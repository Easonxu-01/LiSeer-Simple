"""Minimal framework-compat layer for inference.

Replaces the pieces of mmdet / mmdet3d / mmcv-1.x that the LiSeer inference
path used, so the code runs on the Code Ocean stack (mmengine + mmcv 2.x only,
no mmcv-full 1.x source build, no mmdet3d CUDA-op rebuild).
"""
import functools
import pickle

import numpy as np
import torch
from mmengine.registry import Registry, build_from_cfg
from mmengine.model import BaseModule

# ---- Registries -----------------------------------------------------------
# One registry is enough; component type names are globally unique.
MODELS = Registry('model')
DATASETS = Registry('dataset')
PIPELINES = Registry('pipeline')

# Aliases so the existing @DECORATOR.register_module() calls keep working.
DETECTORS = MODELS
BACKBONES = MODELS
NECKS = MODELS
MIDDLE_ENCODERS = MODELS
VOXEL_ENCODERS = MODELS


def build_backbone(cfg):
    return MODELS.build(cfg)


def build_neck(cfg):
    return MODELS.build(cfg)


def build_middle_encoder(cfg):
    return MODELS.build(cfg)


def build_voxel_encoder(cfg):
    return MODELS.build(cfg)


def build_model(cfg, test_cfg=None):
    cfg = dict(cfg)
    if test_cfg is not None:
        cfg['test_cfg'] = test_cfg
    return MODELS.build(cfg)


def build_dataset(cfg):
    return DATASETS.build(cfg)


# ---- Base detector --------------------------------------------------------
class BaseDetector(BaseModule):
    """Replaces mmdet3d CenterPoint; only the inference forward dispatch."""

    def forward(self, return_loss=False, **kwargs):
        return self.forward_test(**kwargs)


# ---- LiDARPoints shim -----------------------------------------------------
# Realdata uses dataset_flag=2 (SemanticKITTI style), which keeps points as a
# plain tensor and never constructs LiDARPoints; this shim only satisfies the
# imports and the isinstance() checks (which evaluate to False for tensors).
class LiDARPoints:
    def __init__(self, tensor, points_dim=None, attribute_dims=None):
        self.tensor = tensor if torch.is_tensor(tensor) else torch.as_tensor(tensor)

    @property
    def shape(self):
        return self.tensor.shape

    def __getitem__(self, item):
        return self.tensor[item]


def get_points_type(coord_type):
    return LiDARPoints


# ---- DataContainer stub ---------------------------------------------------
# The inference pipeline no longer wraps values in DataContainer; this stub
# only keeps the leftover isinstance() checks valid.
class DataContainer:
    def __init__(self, data, stack=False, padding_value=0, cpu_only=False, pad_dims=2):
        self._data = data

    @property
    def data(self):
        return self._data


# ---- weighted_loss (mmdet.models.losses.utils) ----------------------------
def weight_reduce_loss(loss, weight=None, reduction='mean', avg_factor=None):
    if weight is not None:
        loss = loss * weight
    if avg_factor is None:
        if reduction == 'mean':
            return loss.mean()
        if reduction == 'sum':
            return loss.sum()
        return loss
    if reduction == 'mean':
        return loss.sum() / avg_factor
    if reduction == 'none':
        return loss
    raise ValueError('avg_factor can not be used with reduction="sum"')


def weighted_loss(loss_func):
    @functools.wraps(loss_func)
    def wrapper(pred, target, weight=None, reduction='mean', avg_factor=None, **kwargs):
        loss = loss_func(pred, target, **kwargs)
        return weight_reduce_loss(loss, weight, reduction, avg_factor)
    return wrapper


# ---- mmcv file-IO shim (mmcv 2.x dropped FileClient / check_file_exist) ----
class _FileClient:
    def __init__(self, *args, **kwargs):
        pass

    def get(self, path):
        with open(path, 'rb') as f:
            return f.read()


class _MmcvCompat:
    FileClient = _FileClient

    @staticmethod
    def check_file_exist(path, msg='file does not exist: {}'):
        import os.path as _osp
        if not _osp.isfile(path):
            raise FileNotFoundError(msg.format(path))


mmcv = _MmcvCompat()


# ---- Pipeline Compose -----------------------------------------------------
class Compose:
    def __init__(self, transforms):
        self.transforms = []
        for t in transforms:
            if isinstance(t, dict):
                self.transforms.append(build_from_cfg(t, PIPELINES))
            elif callable(t):
                self.transforms.append(t)
            else:
                raise TypeError(f'transform must be dict or callable, got {type(t)}')

    def __call__(self, data):
        for t in self.transforms:
            data = t(data)
            if data is None:
                return None
        return data


# ---- Inference dataloader / collate ---------------------------------------
def infer_collate(batch):
    """Collate for samples_per_gpu=1 inference (no DataContainer, no dist).

    Produces list-of-per-sample tensors, which the tokenizer / aggregator
    iterate over, plus img_metas as a list of dicts.
    """
    out = {'img_metas': [s['img_metas'] for s in batch]}
    tensor_keys = [k for k in batch[0] if k not in ('img_metas', 'dataset_flag')]
    for k in tensor_keys:
        out[k] = [s[k] for s in batch]
    if 'dataset_flag' in batch[0]:
        out['dataset_flag'] = torch.tensor([int(s['dataset_flag']) for s in batch])
    return out


def batch_to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if k == 'img_metas':
            out[k] = v
        elif isinstance(v, list):
            out[k] = [t.to(device) if torch.is_tensor(t) else t for t in v]
        elif torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=4, **kwargs):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=samples_per_gpu,
        shuffle=False,
        num_workers=workers_per_gpu,
        collate_fn=infer_collate,
        pin_memory=False,
        drop_last=False,
    )
