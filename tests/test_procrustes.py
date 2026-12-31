import unittest

import numpy as np
import torch

from hmr4d.utils.eval.eval_utils import batch_compute_similarity_transform_torch, compute_camcoord_metrics


class TestProcrustes(unittest.TestCase):
    def test_short_batches_match_individual_frames(self):
        rng = torch.Generator().manual_seed(42)
        source = torch.randn(4, 14, 3, generator=rng)
        rotation = torch.tensor([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        target = 0.75 * (source @ rotation) + torch.tensor([1., 2., -1.])
        align = batch_compute_similarity_transform_torch
        individual = torch.cat([align(x[None], y[None]) for x, y in zip(source, target)])
        torch.testing.assert_close(individual, target, rtol=1e-5, atol=1e-5)

        for n in (2, 3, 4):
            with self.subTest(frames=n):
                x, y = source[:n], target[:n]
                torch.testing.assert_close(align(x, y), individual[:n], rtol=1e-5, atol=1e-5)
                transposed = align(x.transpose(1, 2), y.transpose(1, 2))
                torch.testing.assert_close(transposed.transpose(1, 2), individual[:n], rtol=1e-5, atol=1e-5)

    def test_camera_metrics_with_three_joints_and_masked_frames(self):
        source = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 2., 0.]]]).repeat(5, 1, 1)
        rotation = torch.tensor([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        target = 0.75 * (source @ rotation) + torch.tensor([1., 2., -1.])
        batch = dict(pred_j3d=source, target_j3d=target, pred_verts=source, target_verts=target)
        for n in (2, 3, 5):
            with self.subTest(frames=n):
                metrics = compute_camcoord_metrics(batch, mask=torch.arange(5) < n)
                np.testing.assert_allclose(metrics["pa_mpjpe"], np.zeros(n), atol=1e-3)
