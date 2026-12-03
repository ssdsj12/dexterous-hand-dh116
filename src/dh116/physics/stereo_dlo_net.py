"""Appearance-invariant stereo features for thin cables and unmarked routing fixtures."""

import torch
from torch import nn
from torch.nn import functional as F


LANDMARKS = ('wire_tip', 'peg_base', 'peg_tip', 'bore_entry', 'bore_exit')
DLO_INPUT_HEIGHT = 96
DLO_INPUT_WIDTH = 128
DLO_CHECKPOINT_SCHEMA = 'dh116-stereo-dlo-fixture-v1'


def _block(input_channels, output_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(4, output_channels),
        nn.SiLU(),
        nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, output_channels),
        nn.SiLU(),
    )


class _EpipolarFusion(nn.Module):
    """Compare leftward features in one eye and rightward features in the other."""

    def __init__(self, channels, max_shift):
        super().__init__()
        self.max_shift = max_shift
        self.embed = nn.Conv2d(channels, 8, 1, bias=False)
        self.update = _block(channels + max_shift + 1, channels)
        self.disparity_logits = nn.Conv2d(channels, max_shift + 1, 1)

    def forward(self, paired):
        left, right = paired.unbind(1)
        aligned = torch.cat((left, right.flip(-1)))
        opposite = torch.cat((right, left.flip(-1)))
        reference = F.normalize(self.embed(aligned), dim=1)
        lookup = F.normalize(self.embed(opposite), dim=1)
        shifts = self.max_shift + 1
        windows = F.pad(lookup, (self.max_shift, 0)).unfold(-1, shifts, 1)
        corr = (reference.unsqueeze(-1) * windows).sum(1).flip(-1).permute(0, 3, 1, 2)
        features = aligned + self.update(torch.cat((aligned, corr), dim=1))
        lags = torch.arange(shifts, device=corr.device).view(1, -1, 1, 1)
        columns = torch.arange(corr.shape[-1], device=corr.device).view(1, 1, 1, -1)
        logits = (4. * corr + self.disparity_logits(features)).masked_fill(lags > columns, -100.)
        disparity = (logits.softmax(1) * lags).sum(1, keepdim=True)
        left, right = features.chunk(2)
        depth_left, depth_right = disparity.chunk(2)
        return torch.stack((left, right.flip(-1)), dim=1), torch.stack((depth_left, depth_right.flip(-1)), dim=1)


class StereoDLOFixtureNet(nn.Module):
    """Predict cable support, tangents and fixture landmarks from a rectified RGB pair."""

    def __init__(self, *, fuse_epipolar=True):
        super().__init__()
        self.fuse_epipolar = bool(fuse_epipolar)
        self.fine = _block(4, 12)
        self.half_res = _block(12, 16, 2)
        self.quarter_res = _block(16, 24, 2)
        self.eighth_res = _block(24, 32, 2)
        if self.fuse_epipolar:
            self.quarter_stereo = _EpipolarFusion(24, 8)
            self.eighth_stereo = _EpipolarFusion(32, 4)
        self.decode_quarter = _block(56, 24)
        self.decode_half = _block(40, 16)
        self.decode_fine = _block(28, 12)
        self.head = nn.Conv2d(12, 10, 1)

    @staticmethod
    def _join(low, skip):
        high = F.interpolate(low, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return torch.cat((high, skip), dim=1)

    def forward(self, rgb):
        if rgb.ndim != 5 or rgb.shape[1:3] != (2, 3) or not rgb.is_floating_point():
            raise ValueError('stereo DLO input must be float [B, 2, 3, H, W] RGB')
        b, _, _, h, w = rgb.shape
        if min(h, w) < 16 or h % 8 or w % 8:
            raise ValueError('stereo DLO input spatial dimensions must be multiples of eight')
        x = rgb.flatten(0, 1)
        intensity = x.mean(1, keepdim=True)
        highpass = intensity - F.avg_pool2d(intensity, 7, stride=1, padding=3, count_include_pad=False)
        fine = self.fine(torch.cat((2. * x - 1., (12. * highpass).clamp(-2., 2.)), dim=1))
        half = self.half_res(fine)
        quarter = self.quarter_res(half)
        if self.fuse_epipolar:
            quarter, disparity4 = self.quarter_stereo(quarter.unflatten(0, (b, 2)))
            quarter = quarter.flatten(0, 1)
        eighth = self.eighth_res(quarter)
        if self.fuse_epipolar:
            eighth, disparity8 = self.eighth_stereo(eighth.unflatten(0, (b, 2)))
            eighth = eighth.flatten(0, 1)
        decoded = self.decode_quarter(self._join(eighth, quarter))
        decoded = self.decode_half(self._join(decoded, half))
        decoded = self.decode_fine(self._join(decoded, fine))
        prediction = self.head(decoded).unflatten(0, (b, 2))
        disparity = 32. * prediction[:, :, 9].sigmoid()
        if self.fuse_epipolar:
            coarse = [
                scale * F.interpolate(value.flatten(0, 1), size=(h, w), mode='bilinear', align_corners=False)
                for scale, value in ((4, disparity4), (8, disparity8))
            ]
            disparity = .45 * disparity + .55 * (.75 * coarse[0] + .25 * coarse[1]).reshape(b, 2, h, w)
        return dict(wire=prediction[:, :, 0], reliability=prediction[:, :, 1],
                    tangent=prediction[:, :, 2:4], landmarks=prediction[:, :, 4:9], disparity=disparity)


def _balanced_binary(prediction, target):
    positive = (F.softplus(-prediction) * target).sum() / target.sum().clamp_min(1.)
    negative_target = 1. - target
    negative = (F.softplus(prediction) * negative_target).sum() / negative_target.sum().clamp_min(1.)
    return positive + negative


def stereo_dlo_loss(prediction, targets):
    """Joint pixel, landmark, axis and optional metric disparity supervision."""
    wire = targets['wire'].to(prediction['wire'])
    reliability = targets['reliability'].to(prediction['wire'])
    tangent = F.normalize(targets['tangent'].to(prediction['tangent']), dim=2, eps=1e-4)
    predicted_tangent = F.normalize(prediction['tangent'], dim=2, eps=1e-4)
    tangent_support = wire * reliability
    tangent_error = 1. - (predicted_tangent * tangent).sum(2).abs()
    tangent_loss = (tangent_error * tangent_support).sum() / tangent_support.sum().clamp_min(1.)
    landmarks = targets['landmarks'].to(prediction['landmarks'])
    landmark_valid = targets.get('landmark_valid')
    if landmark_valid is not None:
        landmarks = landmarks * landmark_valid[..., None, None].to(landmarks)
    target_mass = landmarks.flatten(-2).sum(-1)
    distribution = landmarks.flatten(-2) / target_mass[..., None].clamp_min(1e-5)
    spatial_loss = -(distribution * prediction['landmarks'].flatten(-2).log_softmax(-1)).sum()
    spatial_loss = spatial_loss / (target_mass > 0.).sum().clamp_min(1)
    loss = (
        _balanced_binary(prediction['wire'], wire)
        + .45 * _balanced_binary(prediction['reliability'], reliability)
        + .30 * tangent_loss
        + .50 * _balanced_binary(prediction['landmarks'], landmarks)
        + .25 * spatial_loss
    )
    if 'disparity' in targets:
        truth = targets['disparity'].to(prediction['disparity'])
        support = targets.get('disparity_valid', tangent_support).to(truth)
        error = F.smooth_l1_loss(prediction['disparity'], truth, reduction='none', beta=1.)
        loss = loss + .20 * (support * error).sum() / support.sum().clamp_min(1.)
    return loss
