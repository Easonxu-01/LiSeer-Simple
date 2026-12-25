import glob
import os
import os.path as osp
import pickle
import tempfile

from ..registry import DATASETS

from .semantickitti_voxel_dataset import SemantickittiVoxelDataset


@DATASETS.register_module()
class RealBinSemantickittiVoxelDataset(SemantickittiVoxelDataset):
    """SemanticKITTI-style raw ``.bin`` scans for inference.

    Frame set is resolved in this order:
    1. ``bin_files``: an explicit list of ``.bin`` paths (single-file / custom).
    2. ``list_txt``: a text file under ``data_root`` with one name per line.
    3. otherwise: every ``*.bin`` under ``data_root``/``bin_subdir`` (sorted).
    """

    def __init__(
            self,
            occ_size,
            seg_label_mapping,
            classes,
            pc_range,
            occ_root,
            random,
            repeat=1,
            list_txt=None,
            list_format='with_ext',
            bin_subdir='bin',
            bin_files=None,
            **kwargs):
        data_root = kwargs.get('data_root', None)
        bin_dir = osp.join(data_root, bin_subdir) if (data_root and bin_subdir) else (data_root or '')

        # Resolve the list of bin file paths.
        if bin_files:
            entries = [(osp.abspath(p), osp.splitext(osp.basename(p))[0]) for p in bin_files]
        else:
            list_path = osp.join(data_root, list_txt) if (data_root and list_txt) else None
            if list_path and osp.isfile(list_path):
                entries = []
                with open(list_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith('#'):
                            continue
                        fname = line if line.endswith('.bin') else (line + '.bin')
                        stem = osp.splitext(osp.basename(fname))[0]
                        entries.append((osp.join(bin_subdir, fname), stem))
            else:
                # Auto-discover: infer every .bin in the folder.
                found = sorted(glob.glob(osp.join(bin_dir, '*.bin')))
                entries = [(osp.join(bin_subdir, osp.basename(p)), osp.splitext(osp.basename(p))[0])
                           for p in found]

        if not entries:
            raise ValueError(
                f'No .bin files found (data_root={data_root}, bin_subdir={bin_subdir}, '
                f'list_txt={list_txt}, bin_files={bin_files})')

        data_list = [{
            'sample_id': stem,
            'lidar_points': {'lidar_path': path, 'num_pts_feats': 4},
        } for path, stem in entries]

        fd, ann_path = tempfile.mkstemp(suffix='_realdata_infos.pkl')
        os.close(fd)
        with open(ann_path, 'wb') as pf:
            pickle.dump({'data_list': data_list}, pf)
        kwargs['ann_file'] = ann_path
        self._temp_ann_file = ann_path

        super().__init__(
            occ_size,
            seg_label_mapping,
            classes,
            pc_range,
            occ_root,
            random,
            repeat=repeat,
            **kwargs)

    def __del__(self):
        p = getattr(self, '_temp_ann_file', None)
        if p and osp.isfile(p):
            try:
                os.remove(p)
            except OSError:
                pass

    def get_data_info(self, index):
        info = self.data_infos[index]
        input_dict = dict(
            sample_idx=info['sample_id'],
            lidar_points=info['lidar_points'],
            pts_filename=info['lidar_points']['lidar_path'],
            pts_semantic_mask_path='__DUMMY__',
            num_pts_feats=info['lidar_points']['num_pts_feats'],
            seg_label_mapping=self.seg_label_mapping,
            classes=self.classes,
            curr=info,
        )
        if self.modality['use_lidar']:
            pts = input_dict['pts_filename']
            # bin_files store absolute paths; list/glob store paths relative to data_root.
            input_dict['pts_filename'] = pts if osp.isabs(pts) else osp.join(self.data_root, pts)
            input_dict['filename'] = input_dict['pts_filename']
            input_dict['voxel_path'] = None
            input_dict['voxel_semantic_mask_path'] = None
            input_dict['voxel_occ_mask_path'] = None
            input_dict['voxel_invalidation'] = None
        input_dict['occ_size'] = self.occ_size
        input_dict['pc_range'] = self.pc_range
        input_dict['scene_token'] = 'realdata'
        input_dict['lidar_token'] = str(info['sample_id'])
        return input_dict
