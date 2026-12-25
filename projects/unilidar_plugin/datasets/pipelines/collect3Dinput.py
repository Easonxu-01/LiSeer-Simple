from ...registry import PIPELINES


@PIPELINES.register_module()
class Collect3Dinput(object):
    """Collect the tensors + meta the model needs, as a plain dict.

    Inference-only: no DataContainer wrapping. ``keys`` become top-level
    entries and ``meta_keys`` are gathered into an ``img_metas`` dict.
    """

    def __init__(self,
                 keys,
                 meta_keys=('pc_range', 'occ_size', 'scene_token', 'lidar_token',
                            'pts_filename')):
        self.keys = keys
        self.meta_keys = meta_keys

    def __call__(self, results):
        data = {}
        img_metas = {k: results[k] for k in self.meta_keys if k in results}
        data['img_metas'] = img_metas
        for key in self.keys:
            if key == 'dataset_flag':
                df = results.get('dataset_flag')
                if isinstance(df, (list, tuple)):
                    df = df[0]
                data['dataset_flag'] = int(df) if df is not None else 2
            else:
                data[key] = results[key]
        return data

    def __repr__(self):
        return f'{self.__class__.__name__}(keys={self.keys}, meta_keys={self.meta_keys})'
