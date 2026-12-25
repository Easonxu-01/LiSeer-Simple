"""LiSeer real-vehicle inference entry point (standalone, inference-only).

Reads raw .bin LiDAR scans, runs the trained LiSeer checkpoint, and writes,
per frame, a paired <stem>.label (uint32 point labels) + <stem>.ply. Both files
cover the SAME filtered point set the model actually consumed (the pipeline
range-filters the raw scan), so the viewer reads them as a matched pair.

Input modes (pick one):
  --real-data-name CS55|Wildcat|YHS   a bundled vehicle folder (all its bins)
  --data-root  <dir>                  any folder (infers every *.bin in <dir>/bin)
  --bin        <file.bin>             a single scan

Multi-GPU: frames are sharded across all visible GPUs by default (one process
per GPU). Restrict with --gpus 0,2  or  CUDA_VISIBLE_DEVICES.

Examples:
  # whole CS55 clip on every available GPU -> data/Real_data/CS55/pred_sk/
  python infer.py projects/configs/pointocc/liseer_realdata_infer.py \
      --checkpoint ckpts/LiSeer_SK_694.pth --real-data-name CS55

  # one frame (single process) -> written next to the .bin
  python infer.py projects/configs/pointocc/liseer_realdata_infer.py \
      --checkpoint ckpts/LiSeer_SK_694.pth --bin data/Real_data/CS55/bin/000000.bin
"""
import argparse
import os
import os.path as osp
import sys

import torch
import torch.multiprocessing as mp
from mmengine.config import Config
from mmengine.runner import load_checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Registers datasets / pipelines / models into the compat registries.
import projects.unilidar_plugin  # noqa: F401
from projects.unilidar_plugin.registry import (
    MODELS, build_dataset, build_dataloader, batch_to_device)


def parse_args():
    p = argparse.ArgumentParser(description='LiSeer real-vehicle inference')
    p.add_argument('config', help='inference config file')
    p.add_argument('--checkpoint', default='ckpts/LiSeer_SK_694.pth', help='checkpoint (overrides config load_from)')
    p.add_argument('--real-data-name', default=None, help='CS55 | Wildcat | YHS')
    p.add_argument('--data-root', default=None, help='arbitrary folder; infers every *.bin under <dir>/bin')
    p.add_argument('--bin', default=None, help='single .bin file to infer')
    p.add_argument('--list-txt', default=None, help='restrict to a frame list (relative to data_root)')
    p.add_argument('--pred-dir', default=None, help='override output directory')
    p.add_argument('--gpus', default=None,
                   help='comma-separated GPU ids to use (default: all visible GPUs)')
    p.add_argument('--workers-per-gpu', type=int, default=4, help='dataloader workers per process')
    return p.parse_args()


def resolve_bin_paths(test_cfg):
    """Build the dataset once (CPU-only) to resolve the full absolute .bin list."""
    ds = build_dataset(test_cfg)
    root = test_cfg.get('data_root', '')
    paths = []
    for info in ds.data_infos:
        p = info['lidar_points']['lidar_path']
        p = p if osp.isabs(p) else osp.join(root, p)
        paths.append(osp.abspath(p))
    return paths


def run_shard(gpu_id, config_path, data_root, shard_paths, out_dir, ckpt, workers_per_gpu, tag=''):
    """Run one process over its shard of frames on a single device."""
    cfg = Config.fromfile(config_path)
    test = cfg.data.test
    test.data_root = data_root
    test.occ_root = data_root
    test.bin_files = list(shard_paths)
    test.list_txt = None
    cfg.test_cfg['inference_pred_dir'] = out_dir

    if gpu_id is not None and torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        device = f'cuda:{gpu_id}'
    else:
        device = 'cpu'

    model = MODELS.build(dict(cfg.model, test_cfg=dict(cfg.test_cfg)))
    load_checkpoint(model, ckpt, map_location='cpu', strict=False)
    model = model.to(device).eval()

    dataset = build_dataset(test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=workers_per_gpu)
    n = len(dataset)
    for i, batch in enumerate(loader):
        batch = batch_to_device(batch, device)
        with torch.no_grad():
            model(return_loss=False, **batch)
        if (i + 1) % 50 == 0 or (i + 1) == n:
            print(f'[LiSeer]{tag} [{i + 1}/{n}]', flush=True)


def _worker(rank, gpu_ids, config_path, data_root, shards, out_dir, ckpt, workers_per_gpu):
    gid = gpu_ids[rank]
    run_shard(gid, config_path, data_root, shards[rank], out_dir, ckpt, workers_per_gpu, tag=f'[gpu{gid}]')


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    test = cfg.data.test

    # ---- resolve input mode + default output directory ----
    if args.bin is not None:
        binp = osp.abspath(args.bin)
        assert osp.isfile(binp), f'no such file: {binp}'
        test.data_root = osp.dirname(binp)
        test.occ_root = test.data_root
        test.bin_files = [binp]
        test.list_txt = None
        default_out = osp.dirname(binp)
    elif args.data_root is not None:
        root = osp.abspath(args.data_root)
        test.data_root = root
        test.occ_root = root
        test.list_txt = None
        default_out = osp.join(root, 'pred_sk')
    elif args.real_data_name is not None:
        roots = cfg.REAL_DATA_ROOTS
        assert args.real_data_name in roots, f'unknown real-data name: {args.real_data_name}'
        root = roots[args.real_data_name]
        test.data_root = root
        test.occ_root = root
        default_out = root + '/pred_sk'
    else:
        default_out = cfg.test_cfg['inference_pred_dir']

    if args.list_txt is not None:
        test.list_txt = args.list_txt
    out_dir = args.pred_dir or default_out
    cfg.test_cfg['inference_pred_dir'] = out_dir

    ckpt = args.checkpoint or cfg.get('load_from')
    assert ckpt is not None, 'no checkpoint: pass --checkpoint or set load_from in the config'

    # ---- which GPUs ----
    if args.gpus is not None:
        gpu_ids = [int(x) for x in args.gpus.split(',') if x.strip() != '']
    elif torch.cuda.is_available():
        gpu_ids = list(range(torch.cuda.device_count()))
    else:
        gpu_ids = []

    # ---- resolve the full frame list, then shard across GPUs ----
    paths = resolve_bin_paths(test)
    data_root = test.get('data_root', '')
    os.makedirs(out_dir, exist_ok=True)
    n = len(paths)
    nproc = min(len(gpu_ids), n) if gpu_ids else 1

    print(f'[LiSeer] frames: {n} | gpus: {gpu_ids or "cpu"} | checkpoint: {ckpt} | output: {out_dir}')

    if nproc <= 1:
        gid = gpu_ids[0] if gpu_ids else None
        run_shard(gid, args.config, data_root, paths, out_dir, ckpt, args.workers_per_gpu,
                  tag=(f'[gpu{gid}]' if gid is not None else '[cpu]'))
    else:
        gpu_ids = gpu_ids[:nproc]
        # Round-robin sharding balances load across GPUs.
        shards = [paths[r::nproc] for r in range(nproc)]
        print(f'[LiSeer] sharding {n} frames across {nproc} GPUs '
              f'(~{max(len(s) for s in shards)} frames/GPU)')
        mp.spawn(
            _worker,
            args=(gpu_ids, args.config, data_root, shards, out_dir, ckpt, args.workers_per_gpu),
            nprocs=nproc,
            join=True)

    print(f'[LiSeer] done. wrote {n} paired .label + .ply to {out_dir}')


if __name__ == '__main__':
    main()
