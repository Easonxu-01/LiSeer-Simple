# LiSeer real-vehicle inference config (self-contained, inference-only).
#
# Loads raw .bin scans listed in <root>/bin/list.txt, runs the trained LiSeer
# checkpoint, and writes per-frame <stem>.label (uint32) + <stem>.ply so the
# viewer (videoviewer.py) can display the predictions.
#
# Usage:
#   python infer.py projects/configs/pointocc/liseer_realdata_infer.py \
#       --checkpoint ckpts/LiSeer_SK_694.pth --real-data-name CS55

# ----- checkpoint (default; overridable on the CLI) -----
load_from = 'ckpts/LiSeer_SK_694.pth'

# ----- real-vehicle data selection -----
REAL_DATA_NAME = 'CS55'
REAL_DATA_ROOTS = dict(
    YHS='data/Real_data/YHS',
    Wildcat='data/Real_data/Wildcat',
    CS55='data/Real_data/CS55',
)
real_data_root = REAL_DATA_ROOTS[REAL_DATA_NAME]
# list_txt=None -> infer every *.bin under <data_root>/<bin_subdir>.
# Set it (or pass --list-txt) only to restrict to a subset of frames.
list_txt = None
list_format = 'with_ext'
bin_subdir = 'bin'

# ----- taxonomy / ranges (COLA 8-class, matches the trained checkpoint) -----
CLASS_NAMES_DG = ['Other', 'Driveable Ground', 'Structure', 'Vehicle', 'Nature',
                  'Living Being', 'Movable objects', 'Other Ground']
SEMANTICKITTI_TO_CL = {
    0: 0, 1: 0, 10: 3, 11: 6, 13: 3, 15: 6, 16: 3, 18: 3, 20: 3, 30: 5, 31: 5, 32: 5,
    40: 1, 44: 1, 48: 7, 49: 7, 50: 2, 51: 2, 52: 0, 60: 1, 70: 4, 71: 4, 72: 7, 80: 6, 81: 6,
    99: 0, 252: 3, 253: 5, 254: 5, 255: 5, 256: 3, 257: 3, 258: 3, 259: 3,
}
input_modality = dict(use_lidar=True, use_camera=False)

point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
ori_point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
occ_size = [256, 256, 32]
final_occ_size = [480, 360, 32]
empty_idx = 0
visible_mask = True
Random = True
RPR = True
consistency = True
sensor_film = True
coor_alignment = False
cylinder = False
occ_path = './data/semantickitti'
unique_label = [0, 1, 2, 3, 4, 5, 6, 7]
track_running_stats = False
dataset_flag = 2  # SemanticKITTI-style raw bins

_dim_ = 128
tpv_w_ = 240
tpv_h_ = 180
tpv_z_ = 16
scale_w = 2
scale_h = 2
scale_z = 2
cascade_ratio = 2
coarse_ratio = cascade_ratio
grid_size = final_occ_size
nbr_class = 8

sensor = dict(
    LiDAR_height=[1.5, 1.85],
    num_of_beams=[32, 64],
    horizontal_angular_resolution=[600, 1800],
    lower_vertical_field_of_view_bound=[-28, -22],
    upper_vertical_field_of_view_bound=[2, 15],
)

model = dict(
    type='PointTPV_Seg',
    tpv_aggregator=dict(
        type='TPVAggregator_Seg',
        tpv_h=tpv_h_,
        tpv_w=tpv_w_,
        tpv_z=tpv_z_,
        loss_weight=[1, 0.4],
        nbr_classes=nbr_class,
        in_dims=_dim_,
        hidden_dims=2 * _dim_,
        out_dims=_dim_,
        scale_h=scale_h,
        scale_w=scale_w,
        scale_z=scale_z,
        consistency=consistency,
        sensor_film=sensor_film,
    ),
    lidar_tokenizer=dict(
        type='CylinderEncoder_Seg',
        grid_size=grid_size,
        in_channels=8 if Random else 10,
        out_channels=256,
        fea_compre=None,
        base_channels=256,
        split=[16, 16, 16],
        track_running_stats=track_running_stats,
    ),
    lidar_backbone=dict(
        type='Swin',
        embed_dims=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4,
        in_channels=256,
        patch_size=4,
        strides=[1, 2, 2, 2],
        frozen_stages=-1,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.2,
        patch_norm=True,
        out_indices=[1, 2, 3],
        with_cp=False,
        convert_weights=True,
        init_cfg=None,  # weights come from the LiSeer checkpoint, not the ImageNet backbone
    ),
    lidar_neck=dict(
        type='GeneralizedLSSFPN',
        in_channels=[192, 384, 768],
        out_channels=_dim_,
        start_level=0,
        num_outs=3,
        norm_cfg=dict(type='BN2d', requires_grad=True, track_running_stats=track_running_stats),
        act_cfg=dict(type='ReLU', inplace=True),
        upsample_cfg=dict(mode='bilinear', align_corners=False),
    ),
    sensor=sensor,
    consistency=consistency,
)

infer_pipeline = [
    dict(
        type='LoadPointsFromFile_RPR',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=3 if Random else 4,
        shift_height=coor_alignment,
        RPR=RPR,
        point_cloud_range=point_cloud_range if RPR else ori_point_cloud_range,
        dataset_flag=dataset_flag,
        shift_coors=[0, 0, -0.2],
    ),
    dict(
        type='LoadVoxels',
        to_float32=True,
        use_semantic=True,
        cylinder=cylinder,
        occ_path=occ_path,
        grid_size=occ_size,
        use_vel=False,
        unoccupied=empty_idx,
        pc_range=point_cloud_range,
        cal_visible=visible_mask,
        dummy_pts_semantic=True,
        file_client_args=dict(backend='disk'),
    ),
    dict(type='VoxelClassMapping'),
    dict(
        type='PointsegMapping',
        grid_size=grid_size,
        grid_size_vox=[tpv_w_ * scale_w, tpv_h_ * scale_h, tpv_z_ * scale_z],
        coarse_ratio=coarse_ratio,
        pc_range=ori_point_cloud_range,
        fill_label=0,
        unique_label=unique_label,
        fixed_volume_space=True,
        # Must match the training PointsegMapping exactly: [0,-pi,-3.4]..[51.2,pi,3].
        # The old [0,-pi,-5]..[50,pi,3] shifts ground points ~5 z-bins up into the
        # obstacle-height band, making ground get predicted as movable objects.
        max_volume_space=[51.2, 3.1415926, 3],
        min_volume_space=[0, -3.1415926, -3.4],
        cal_visible=False,  # matches UniLiDAR; the mask is not collected at inference
        RPR=RPR,
        restrict_pc_range=point_cloud_range,
    ),
    dict(
        type='Collect3Dinput',
        keys=['train_grid', 'grid_ind', 'grid_ind_vox', 'train_voxel_label', 'train_pts_label', 'dataset_flag'],
        meta_keys=['pc_range', 'occ_size', 'scene_token', 'lidar_token', 'pts_filename'],
    ),
]

test_config = dict(
    type='RealBinSemantickittiVoxelDataset',
    occ_root=real_data_root,
    data_root=real_data_root,
    list_txt=list_txt,
    list_format=list_format,
    bin_subdir=bin_subdir,
    pipeline=infer_pipeline,
    modality=input_modality,
    classes=CLASS_NAMES_DG,
    occ_size=occ_size,
    seg_label_mapping=SEMANTICKITTI_TO_CL,
    pc_range=point_cloud_range,
    filter_empty_gt=False,
    random=False,
    test_mode=True,
)

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=4,
    test=test_config,
)

# Write predictions next to the raw scans so videoviewer.py finds them under
# data/Real_data/<vehicle>/pred_sk/.
test_cfg = dict(
    save_inference_preds=True,
    save_inference_ply=True,
    inference_pred_dir=real_data_root + '/pred_sk',
)
