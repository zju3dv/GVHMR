from contextlib import closing
from itertools import islice

import torch
from hmr4d.network.hmr2 import load_hmr2, HMR2


from hmr4d.utils.video_io_utils import get_video_reader, read_video_np
import cv2
import numpy as np

from hmr4d.network.hmr2.utils.preproc import crop_and_resize, IMAGE_MEAN, IMAGE_STD
from tqdm import tqdm


def get_batch(input_path, bbx_xys, img_ds=0.5, img_dst_size=256, path_type="video"):
    if path_type == "video":
        imgs = read_video_np(input_path, scale=img_ds)
    elif path_type == "image":
        imgs = cv2.imread(str(input_path))[..., ::-1]
        imgs = cv2.resize(imgs, (0, 0), fx=img_ds, fy=img_ds)
        imgs = imgs[None]
    elif path_type == "np":
        assert isinstance(input_path, np.ndarray)
        assert img_ds == 1.0  # this is safe
        imgs = input_path

    return _crop_batch(imgs, bbx_xys, img_ds, img_dst_size)


def _crop_batch(imgs, bbx_xys, img_ds, img_dst_size=256):
    gt_center = bbx_xys[:, :2]
    gt_bbx_size = bbx_xys[:, 2]

    # Blur image to avoid aliasing artifacts
    if True:
        gt_bbx_size_ds = gt_bbx_size * img_ds
        ds_factors = ((gt_bbx_size_ds * 1.0) / img_dst_size / 2.0).numpy()
        imgs = np.stack(
            [
                # gaussian(v, sigma=(d - 1) / 2, channel_axis=2, preserve_range=True) if d > 1.1 else v
                cv2.GaussianBlur(v, (5, 5), (d - 1) / 2) if d > 1.1 else v
                for v, d in zip(imgs, ds_factors)
            ]
        )

    # Output
    imgs_list = []
    bbx_xys_ds_list = []
    for i in range(len(imgs)):
        img, bbx_xys_ds = crop_and_resize(
            imgs[i],
            gt_center[i] * img_ds,
            gt_bbx_size[i] * img_ds,
            img_dst_size,
            enlarge_ratio=1.0,
        )
        imgs_list.append(img)
        bbx_xys_ds_list.append(bbx_xys_ds)
    imgs = torch.from_numpy(np.stack(imgs_list))  # (F, 256, 256, 3), RGB
    bbx_xys = torch.from_numpy(np.stack(bbx_xys_ds_list)) / img_ds  # (F, 3)

    imgs = ((imgs / 255.0 - IMAGE_MEAN) / IMAGE_STD).permute(0, 3, 1, 2)  # (F, 3, 256, 256
    return imgs, bbx_xys


def iter_batches(video_path, bbx_xys, img_ds, batch_size=16, *, desc=None, leave=True):
    """Decode and crop at most one batch at a time, keeping boxes in frame order."""
    if isinstance(video_path, torch.Tensor):
        for start in tqdm(range(0, len(video_path), batch_size), desc=desc, leave=leave):
            batch = slice(start, start + batch_size)
            yield video_path[batch], bbx_xys[batch] if bbx_xys is not None else None
        return

    with closing(get_video_reader(video_path, scale=img_ds)) as reader:
        for start in tqdm(range(0, len(bbx_xys), batch_size), desc=desc, leave=leave):
            boxes = bbx_xys[start : start + batch_size]
            frames = list(islice(reader, len(boxes)))
            if len(frames) != len(boxes):
                raise ValueError(f"Decoded {start + len(frames)} frames for {len(bbx_xys)} boxes")
            yield _crop_batch(frames, boxes, img_ds)
        if next(reader, None) is not None:
            raise ValueError(f"Video has more frames than the {len(bbx_xys)} boxes")


class Extractor:
    def __init__(self, tqdm_leave=True):
        self.extractor: HMR2 = load_hmr2().cuda().eval()
        self.tqdm_leave = tqdm_leave

    def extract_video_features(self, video_path, bbx_xys, img_ds=0.5):
        """
        img_ds makes the image smaller, which is useful for faster processing
        """
        features = []
        batches = iter_batches(video_path, bbx_xys, img_ds, desc="HMR2 Feature", leave=self.tqdm_leave)
        for imgs_batch, _ in batches:
            with torch.no_grad():
                feature = self.extractor({"img": imgs_batch.cuda()})
                features.append(feature.detach().cpu())

        features = torch.cat(features, dim=0).clone()  # (F, 1024)
        return features
