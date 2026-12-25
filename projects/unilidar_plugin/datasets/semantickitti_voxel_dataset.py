import os
import pickle

import numpy as np
from torch.utils.data import Dataset

from ..registry import DATASETS, Compose


@DATASETS.register_module()
class SemantickittiVoxelDataset(Dataset):
    """Minimal SemanticKITTI-style dataset base for inference.

    Reads a pickled ``{'data_list': [...]}`` annotation, builds the transform
    pipeline, and drives ``get_data_info -> pre_pipeline -> pipeline`` per frame.
    Subclasses (e.g. RealBinSemantickittiVoxelDataset) override ``get_data_info``.
    """

    METAINFO = {
        'classes': ('unlabeled', 'car', 'bicycle', 'motorcycle', 'truck', 'bus',
                    'person', 'bicyclist', 'motorcyclist', 'road', 'parking',
                    'sidewalk', 'other-ground', 'building', 'fence', 'vegetation',
                    'trunck', 'terrian', 'pole', 'traffic-sign'),
    }

    def __init__(self,
                 occ_size,
                 seg_label_mapping,
                 classes,
                 pc_range,
                 occ_root,
                 random,
                 reset_random_prob=0.1,
                 dense7sparse=False,
                 repeat=1,
                 data_root=None,
                 ann_file=None,
                 pipeline=None,
                 modality=None,
                 test_mode=True,
                 filter_empty_gt=False,
                 box_type_3d='LiDAR',
                 **kwargs):
        super().__init__()
        self.data_root = data_root
        self.ann_file = ann_file
        self.test_mode = test_mode
        self.filter_empty_gt = filter_empty_gt
        self.box_type_3d = box_type_3d
        self.modality = modality or dict(use_lidar=True, use_camera=False)

        self.occ_size = occ_size
        self.seg_label_mapping = seg_label_mapping
        self.pc_range = pc_range
        self.classes = classes
        self.CLASSES = classes
        self.occ_root = occ_root
        self.random = random
        self.load_interval = 1

        raw = self.load_annotations(ann_file)
        data = raw['data_list'] if isinstance(raw, dict) else raw
        self.data_infos = list(sorted(data, key=lambda e: e['sample_id']))[::self.load_interval]

        self.pipeline = Compose(pipeline) if pipeline is not None else None

    def load_annotations(self, ann_file):
        with open(ann_file, 'rb') as f:
            return pickle.load(f)

    def pre_pipeline(self, results):
        results['img_fields'] = []
        results['bbox3d_fields'] = []
        results['pts_mask_fields'] = []
        results['pts_seg_fields'] = []
        results['bbox_fields'] = []
        results['mask_fields'] = []
        results['seg_fields'] = []
        results['box_type_3d'] = self.box_type_3d

    def get_data_info(self, index):
        info = self.data_infos[index]
        input_dict = dict(
            sample_idx=info['sample_id'],
            lidar_points=info['lidar_points'],
            pts_filename=info['lidar_points']['lidar_path'],
            num_pts_feats=info['lidar_points']['num_pts_feats'],
            seg_label_mapping=self.seg_label_mapping,
            classes=self.classes,
            curr=info,
        )
        if self.modality['use_lidar']:
            input_dict['pts_filename'] = os.path.join(self.data_root, input_dict['pts_filename'])
            input_dict['filename'] = input_dict['pts_filename']
        input_dict['occ_size'] = self.occ_size
        input_dict['pc_range'] = self.pc_range
        return input_dict

    def prepare_test_data(self, index):
        input_dict = self.get_data_info(index)
        if input_dict is None:
            return None
        self.pre_pipeline(input_dict)
        return self.pipeline(input_dict)

    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, idx):
        return self.prepare_test_data(idx)
