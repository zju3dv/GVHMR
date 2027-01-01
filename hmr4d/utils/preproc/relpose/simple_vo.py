import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import imageio.v3 as iio
import numpy as np
from .utils import focal_length_from_mm
from .matcher_wrapper import Matcher
from .solver_two_view import TwoPairSolver, CameraParams, interpolate_missing_frames
from tqdm import tqdm


def _sample_frames(frames, step):
    """Yield the first frame, every step thereafter and the actual last frame."""
    if not isinstance(step, (int, np.integer)) or step <= 0:
        raise ValueError("SimpleVO step must be a positive integer")
    idx = -1
    for idx, frame in enumerate(frames):
        if idx % step == 0:
            yield idx, frame
    if idx >= 0 and idx % step:
        yield idx, frame


class SimpleVO:
    def __init__(self, video_path, scale=0.5, step=8, method="sift", f_mm=None, num_workers=1):
        self.video_path = video_path
        self.scale = scale
        self.step = step
        self.method = method
        self.f_mm = 24 if f_mm is None else f_mm  # fullframe camera focal length in mm
        self.num_workers = num_workers

    def compute(self):
        # Match the PyAV scaling used by read_video_np without stacking the video.
        filters = [] if self.scale == 1.0 else [("scale", f"iw*{self.scale}:ih*{self.scale}")]
        with iio.imopen(self.video_path, "r", plugin="pyav") as reader:
            samples = _sample_frames(reader.iter(filter_sequence=filters), self.step)
            idx, first = next(samples, (None, None))
            if first is None:
                raise ValueError(f"No video frames decoded from {self.video_path}")

            H, W = first.shape[:2]
            matcher = Matcher(self.method)
            camera_params = CameraParams(W, H, focal_length=focal_length_from_mm(W, H, self.f_mm))
            solver = TwoPairSolver(camera_params, solver="pycolmap")

            sample_idxs = [idx]

            def keyframes():
                yield first
                for frame_idx, frame in samples:
                    sample_idxs.append(frame_idx)
                    yield frame

            T_w2c_list = self.process_video_T_w2c_list_np(keyframes(), matcher, solver)

        return interpolate_missing_frames(T_w2c_list, sample_idxs)

    def process_video_T_w2c_list_np(self, frames, matcher: Matcher, solver: TwoPairSolver):
        pairs = pairwise(frames)
        if self.num_workers <= 1:
            T_w2c_list = [np.eye(4)]
            for prev_frame, curr_frame in tqdm(pairs):
                pts0, pts1 = matcher.match_np(prev_frame, curr_frame)
                T_delta = solver.solve(pts0, pts1)
                T_w2c_list.append(T_delta @ T_w2c_list[-1])
            return T_w2c_list

        # Parallel path: each thread owns its own Matcher/TwoPairSolver to avoid
        # sharing cv2.SIFT / pycolmap internals across threads. Per-thread
        # instances are cloned from the passed-in objects so configuration
        # (matcher type/args, solver backend, camera params) carries over.
        #
        # Note: this is NOT bit-for-bit equivalent to the serial path. pycolmap
        # RANSAC is non-deterministic, and accumulation is deferred until all
        # deltas are collected, so partial-failure behavior also differs.
        tls = threading.local()

        def get_worker_state():
            if not hasattr(tls, "matcher"):
                tls.matcher = matcher.clone()
                tls.solver = solver.clone()
            return tls.matcher, tls.solver

        def solve_pair(prev_frame, curr_frame):
            m, s = get_worker_state()
            pts0, pts1 = m.match_np(prev_frame, curr_frame)
            return s.solve(pts0, pts1)

        # Executor.map can eagerly consume the whole iterator. Bound the queue
        # and collect results in input order even when later pairs finish first.
        T_deltas = []
        pending = deque()
        with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
            for pair in tqdm(pairs):
                pending.append(ex.submit(solve_pair, *pair))
                if len(pending) >= 2 * self.num_workers:
                    T_deltas.append(pending.popleft().result())
            T_deltas.extend(future.result() for future in pending)

        T_w2c_list = [np.eye(4)]
        for T_delta in T_deltas:
            T_w2c_list.append(T_delta @ T_w2c_list[-1])
        return T_w2c_list
