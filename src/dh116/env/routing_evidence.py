"""Bounded observation recording for the routing simulator's RGB evidence."""

import hashlib
import io
import json
from pathlib import Path
from queue import Queue
from threading import Thread

from PIL import Image
import torch


class RoutingStereoEvidence:
    """Save display copies of one lane's actual estimator inputs.

    The control thread only schedules a copy of the decimated RGB pair. JPEG
    encoding and disk writes happen on a worker, and pressure drops whole pairs.
    """

    def __init__(self, directory: Path, *, queue_size: int = 4):
        if queue_size < 1:
            raise ValueError('stereo evidence needs a positive queue capacity')
        self.directory = directory
        self.directory.mkdir(exist_ok=False)
        self._queue = Queue(maxsize=queue_size)
        self._frames = []
        self._drops = []
        self._result = None
        self._worker = Thread(target=self._consume, name='routing-stereo-evidence', daemon=True)
        self._worker.start()

    def submit(self, left, right, identity, *, main=None):
        if self._result is not None:
            raise RuntimeError('stereo evidence has already been finalized')
        record = dict(identity)
        if self._queue.full():
            self._drops.append({**record, 'status': 'queue_full'})
            return False
        if (left.shape != right.shape or left.ndim != 3 or left.shape[0] != 3
                or left.dtype != right.dtype or left.device != right.device):
            raise ValueError('stereo evidence requires matching CHW RGB tensors')
        eye_panels = tuple(eye[:, ::2, ::2].permute(1, 2, 0) for eye in (left, right))
        rgb = torch.cat(eye_panels)
        if rgb.is_floating_point():
            rgb = rgb.mul(255.).round().clamp_(0., 255.).to(torch.uint8)
        if rgb.dtype != torch.uint8:
            raise ValueError('stereo evidence requires unit-range floats or uint8')
        ready = None
        if rgb.is_cuda:
            host = torch.empty_like(rgb, device='cpu', pin_memory=True)
            host.copy_(rgb, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(rgb.device))
            rgb = host
        main_rgb = None
        if main is not None:
            main_rgb = main.permute(1, 2, 0)
            if main_rgb.is_floating_point():
                main_rgb = main_rgb.mul(255.).round().clamp_(0., 255.).to(torch.uint8)
            main_rgb = main_rgb.contiguous().cpu()
        self._queue.put_nowait((rgb, main_rgb, ready, record))
        return True

    def _write_frame(self, pair, record, *, main=None):
        jpeg = io.BytesIO()
        Image.fromarray(pair.numpy()).save(jpeg, format='JPEG', quality=94, subsampling=0)
        data = jpeg.getbuffer()
        filename = f"trial{record['trial']:03d}_lane{record['lane']}_tick{record['policy_tick']:06d}.jpg"
        with (self.directory / filename).open('xb') as stream:
            stream.write(data)
        report = {**record, 'status': 'captured', 'file': filename,
                  'sha256': hashlib.sha256(data).hexdigest()}
        if main is not None:
            view = io.BytesIO()
            Image.fromarray(main.numpy()).save(view, format='JPEG', quality=94, subsampling=0)
            main_name = filename.removesuffix('.jpg') + '_main.jpg'
            with (self.directory / main_name).open('xb') as stream:
                stream.write(view.getbuffer())
            report.update(main_file=main_name, main_sha256=hashlib.sha256(view.getbuffer()).hexdigest())
        return report

    def _consume(self):
        while (item := self._queue.get()) is not None:
            rgb, main, ready, record = item
            try:
                if ready is not None:
                    ready.synchronize()
                if main is None:
                    self._frames.append(self._write_frame(rgb, record))
                else:
                    self._frames.append(self._write_frame(rgb, record, main=main))
            except Exception as error:
                self._frames.append({**record, 'status': 'write_error', 'error': str(error)})

    def finish(self):
        if self._result is not None:
            return self._result.copy()
        self._queue.put(None)
        self._worker.join()
        records = sorted(self._frames + self._drops, key=lambda row: row['capture_id'])
        frames = b''.join((json.dumps(row, sort_keys=True, allow_nan=False) + '\n').encode()
                          for row in records)
        with (self.directory / 'frames.jsonl').open('xb') as stream:
            stream.write(frames)
        archived = sum(row['status'] == 'captured' for row in records)
        manifest = {
            'schema': 'dh116-routing-estimator-rgb-evidence-v1',
            'layout': 'left above right, half resolution, JPEG display copy',
            'identity': 'exact estimator input capture, no geometry drawn',
            'frames_sha256': hashlib.sha256(frames).hexdigest(),
            'requested': len(records), 'archived': archived, 'dropped': len(records) - archived,
            'matched_native_main_frames': sum('main_file' in row for row in records),
        }
        encoded = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
        with (self.directory / 'manifest.json').open('xb') as stream:
            stream.write(encoded)
        self._result = {**manifest, 'manifest_sha256': hashlib.sha256(encoded).hexdigest(),
                        'directory': self.directory.name}
        return self._result.copy()
