import unittest
from unittest.mock import patch

import numpy as np
import torch

from hmr4d.utils.preproc import vitfeat_extractor as crops


class StreamedCropTest(unittest.TestCase):
    def test_frames_and_boxes_stay_aligned_across_batches(self):
        images = np.random.default_rng(0).integers(0, 256, (5, 64, 96, 3), dtype=np.uint8)
        boxes = torch.tensor([[40.0 + i, 30.0, 36.0 + i] for i in range(5)])
        expected = crops.get_batch(images, boxes, img_ds=1.0, path_type="np")
        consumed = []

        def reader():
            for i, image in enumerate(images):
                consumed.append(i)
                yield image

        with patch.object(crops, "get_video_reader", return_value=reader()) as decode:
            batches = crops.iter_batches("clip.mp4", boxes, img_ds=1.0, batch_size=2)
            first = next(batches)
            self.assertEqual(consumed, [0, 1])
            frames, centers = zip(first, *batches)
            decode.assert_called_once()
        self.assertEqual([len(batch) for batch in frames], [2, 2, 1])
        self.assertTrue(torch.equal(torch.cat(frames), expected[0]))
        self.assertTrue(torch.equal(torch.cat(centers), expected[1]))

    def test_length_mismatch_is_not_silently_truncated(self):
        frame = np.zeros((64, 96, 3), dtype=np.uint8)
        boxes = torch.tensor([[40.0, 30.0, 36.0]])
        for count in (0, 2):
            frames = (frame for _ in range(count))
            with self.subTest(count=count), patch.object(crops, "get_video_reader", return_value=frames):
                with self.assertRaisesRegex(ValueError, "frames"):
                    list(crops.iter_batches("clip.mp4", boxes, img_ds=1.0))
