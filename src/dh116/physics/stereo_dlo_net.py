"""Appearance-invariant stereo features for thin cables and unmarked routing fixtures."""

import torch
from torch import nn
from torch.nn import functional as F


LANDMARKS = ('wire_tip', 'peg_base', 'peg_tip', 'bore_entry', 'bore_exit')
DLO_INPUT_HEIGHT = 96
DLO_INPUT_WIDTH = 128
DLO_V3_INPUT_SHAPE = (360, 480)
DLO_CHECKPOINT_SCHEMA = 'dh116-stereo-dlo-fixture-v1'
DLO_CHECKPOINT_SCHEMA_V2 = 'dh116-stereo-dlo-fixture-v2'
DLO_CHECKPOINT_SCHEMA_V3 = 'dh116-stereo-dlo-fixture-v3'
DLO_CHECKPOINT_SCHEMA_V4 = 'dh116-stereo-dlo-fixture-v4'
DLO_CHECKPOINT_SCHEMA_V5 = 'dh116-stereo-dlo-fixture-v5'


def _block(input_channels, output_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(4, output_channels),
        nn.SiLU(),
        nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, output_channels),
        nn.SiLU(),
    )



def _separable(input_channels, output_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(input_channels, input_channels, 3, stride=stride, padding=1,
                  groups=input_channels, bias=False),
        nn.Conv2d(input_channels, output_channels, 1, bias=False),
        nn.GroupNorm(4, output_channels),
        nn.SiLU(),
    )


def _local_soft_argmax(heatmap, *, scale):
    """Refine each strongest landmark mode in calibrated pixel-center coordinates."""
    height, width = heatmap.shape[-2:]
    scores = heatmap.flatten(-2)
    peak = scores.argmax(-1)
    y, x = peak // width, peak % width
    grid = torch.arange(-2, 3, device=heatmap.device)
    xx = x[..., None, None] + grid
    yy = y[..., None, None] + grid[:, None]
    valid = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
    pos = (yy.clamp(0, height - 1) * width + xx.clamp(0, width - 1)).flatten(-2)
    local = scores.gather(-1, pos).masked_fill(~valid.flatten(-2), -torch.inf)
    weights = local.float().softmax(-1).unflatten(-1, (5, 5))
    xy = torch.stack(((weights * xx).sum((-2, -1)), (weights * yy).sum((-2, -1))), -1)
    return scale * (xy + .5), scores.gather(-1, peak[..., None]).squeeze(-1).sigmoid()


class _EpipolarFusion(nn.Module):
    """Compare leftward features in one eye and rightward features in the other."""

    def __init__(self, channels, max_shift, *, lightweight=False):
        super().__init__()
        self.max_shift = max_shift
        self.embed = nn.Conv2d(channels, 8, 1, bias=False)
        self.lightweight = lightweight
        if lightweight:
            self.update = nn.Sequential(_separable(channels + max_shift + 1, channels),
                                        _separable(channels, channels))
        else:
            self.update = _block(channels + max_shift + 1, channels)
        self.disparity_logits = nn.Conv2d(channels, max_shift + 1, 1)

    def forward(self, paired, *, predict_disparity=True):
        left, right = paired.unbind(1)
        aligned = torch.cat((left, right.flip(-1)))
        opposite = torch.cat((right, left.flip(-1)))
        reference = F.normalize(self.embed(aligned), dim=1)
        lookup = F.normalize(self.embed(opposite), dim=1)
        shifts = self.max_shift + 1
        windows = F.pad(lookup, (self.max_shift, 0)).unfold(-1, shifts, 1)
        corr = (reference.unsqueeze(-1) * windows).sum(1).flip(-1).permute(0, 3, 1, 2)
        features = aligned + self.update(torch.cat((aligned, corr), dim=1))
        left, right = features.chunk(2)
        paired_features = torch.stack((left, right.flip(-1)), dim=1)
        if not predict_disparity:
            return paired_features, None
        lags = torch.arange(shifts, device=corr.device).view(1, -1, 1, 1)
        columns = torch.arange(corr.shape[-1], device=corr.device).view(1, 1, 1, -1)
        logits = (4. * corr + self.disparity_logits(features)).masked_fill(lags > columns, -100.)
        if self.lightweight:
            logits = logits.float()
        disparity = (logits.softmax(1) * lags).sum(1, keepdim=True)
        depth_left, depth_right = disparity.chunk(2)
        return paired_features, torch.stack((depth_left, depth_right.flip(-1)), dim=1)


class StereoDLOFixtureNet(nn.Module):
    """Predict cable support, tangents and fixture landmarks from a rectified RGB pair.

    V5 uses the disparity volume for feature fusion. Its deployed output is
    independent of regressed disparity and predicts the bore center directly.
    """

    def __init__(self, *, fuse_epipolar=True, version=1):
        super().__init__()
        self.fuse_epipolar = bool(fuse_epipolar)
        self.version = version
        if version in (3, 4, 5):
            self.input_shape = DLO_V3_INPUT_SHAPE
            self.inference_amp = 'bfloat16'
        if version in (2, 3, 4, 5):
            self._setup_native()
            return
        if version != 1:
            raise ValueError('unknown stereo DLO model version')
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

    def _setup_native(self):
        self.half_res = nn.Sequential(
            nn.Conv2d(4, 32, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            _separable(32, 32),
        )
        self.quarter_res = nn.Sequential(_separable(32, 48, 2), _block(48, 48))
        self.eighth_res = nn.Sequential(_separable(48, 96, 2), _block(96, 96), _block(96, 96))
        if self.fuse_epipolar:
            self.quarter_stereo = _EpipolarFusion(48, 16, lightweight=self.version in (3, 4, 5))
            self.eighth_stereo = _EpipolarFusion(96, 8, lightweight=self.version in (3, 4, 5))
        self.decode_quarter = nn.Sequential(_separable(144, 48), _separable(48, 48))
        self.decode_half = nn.Sequential(_separable(80, 32), _separable(32, 32))
        self.head = nn.Conv2d(32, 10, 1)

    def _native_output(self, paired, size, coarse, *, deploy_half=False, with_landmark_coordinates=True):
        half_logits = self.head(paired)
        half_landmarks = half_logits.unflatten(0, (-1, 2))[:, :, 4:9]
        if self.version == 5:
            raster = half_logits if deploy_half else F.interpolate(
                half_logits, size=size, mode='bilinear', align_corners=False,
            )
            raster = raster.unflatten(0, (-1, 2))
            output = dict(wire=raster[:, :, 0], reliability=raster[:, :, 1],
                          tangent=raster[:, :, 2:4], landmarks=raster[:, :, 4:9])
            if with_landmark_coordinates:
                xy, confidence = _local_soft_argmax(half_landmarks, scale=2.)
                output.update(landmark_xy=xy, landmark_confidence=confidence)
            return output
        xy, confidence = _local_soft_argmax(half_landmarks, scale=2.)
        if self.version in (3, 4):
            return self._half_grid_output(half_logits, size, coarse, xy, confidence, deploy_half=deploy_half)
        predictions = F.interpolate(half_logits, size=size, mode='bilinear', align_corners=False)
        predictions = predictions.unflatten(0, (-1, 2))
        if coarse:
            disp_4, disp_8 = [
                scale * F.interpolate(value.flatten(0, 1), size=size, mode='bilinear', align_corners=False)
                for scale, value in zip((4, 8), coarse, strict=True)
            ]
            disparity = .75 * disp_4 + .25 * disp_8
            disparity = (disparity.unflatten(0, (-1, 2))[:, :, 0]
                         + 12. * predictions[:, :, 9].tanh()).clamp(.05, 76.)
        else:
            disparity = 76. * predictions[:, :, 9].sigmoid()
        return dict(wire=predictions[:, :, 0], reliability=predictions[:, :, 1],
                    tangent=predictions[:, :, 2:4], landmarks=predictions[:, :, 4:9], disparity=disparity,
                    landmark_xy=xy, landmark_confidence=confidence)

    def _half_grid_output(self, half_logits, size, coarse, xy, confidence, *, deploy_half):
        # Work in the landmark grid for inference, with disparity in the raster's
        # pixel units. Landmark locations remain in input-image pixel units.
        raster = half_logits.unflatten(0, (-1, 2))
        half_size = half_logits.shape[-2:]
        residual = raster[:, :, 9].float()
        if coarse:
            disparity = sum(
                weight * stride * F.interpolate(value.flatten(0, 1), size=half_size,
                                                mode='bilinear', align_corners=False)
                for weight, stride, value in zip((.75, .25), (2, 4), coarse, strict=True)
            )
            disparity = (disparity.unflatten(0, (-1, 2))[:, :, 0] + 6. * residual.tanh()).clamp(.025, 38.)
        else:
            disparity = 38. * residual.sigmoid()
        if not deploy_half:
            raster = F.interpolate(half_logits, size=size, mode='bilinear', align_corners=False)
            raster = raster.unflatten(0, (-1, 2))
            disparity = 2. * F.interpolate(disparity.flatten(0, 1)[:, None], size=size, mode='bilinear',
                                             align_corners=False)[:, 0].unflatten(0, (-1, 2))
        return dict(wire=raster[:, :, 0], reliability=raster[:, :, 1], tangent=raster[:, :, 2:4],
                    landmarks=raster[:, :, 4:9], disparity=disparity,
                    landmark_xy=xy, landmark_confidence=confidence)

    @staticmethod
    def _join(low, skip):
        high = F.interpolate(low, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return torch.cat((high, skip), dim=1)

    def forward(self, rgb):
        return self._forward(rgb, deploy_half=False)

    def forward_half(self, rgb, *, with_landmark_coordinates=True):
        """Half-grid maps, with independent peaks optional for V5 joint stereo decoding."""
        if self.version not in (3, 4, 5):
            raise ValueError('half-grid inference requires V3–V5 stereo')
        return self._forward(rgb, deploy_half=True, with_landmark_coordinates=with_landmark_coordinates)

    def _forward(self, rgb, *, deploy_half, with_landmark_coordinates=True):
        if rgb.ndim != 5 or rgb.shape[1:3] != (2, 3) or not rgb.is_floating_point():
            raise ValueError('stereo DLO input must be float [B, 2, 3, H, W] RGB')
        b, _, _, h, w = rgb.shape
        if min(h, w) < 16 or h % 8 or w % 8:
            raise ValueError('stereo DLO input spatial dimensions must be multiples of eight')
        x = rgb.flatten(0, 1)
        intensity = x.mean(1, keepdim=True)
        highpass = intensity - F.avg_pool2d(intensity, 7, stride=1, padding=3, count_include_pad=False)
        features = torch.cat((2. * x - 1., (12. * highpass).clamp(-2., 2.)), dim=1)
        fine = self.fine(features) if self.version == 1 else features
        half = self.half_res(fine)
        quarter = self.quarter_res(half)
        if self.fuse_epipolar:
            quarter, disparity4 = self.quarter_stereo(quarter.unflatten(0, (b, 2)), predict_disparity=self.version != 5)
            quarter = quarter.flatten(0, 1)
        eighth = self.eighth_res(quarter)
        if self.fuse_epipolar:
            eighth, disparity8 = self.eighth_stereo(eighth.unflatten(0, (b, 2)), predict_disparity=self.version != 5)
            eighth = eighth.flatten(0, 1)
        decoded = self.decode_quarter(self._join(eighth, quarter))
        decoded = self.decode_half(self._join(decoded, half))
        if self.version in (2, 3, 4, 5):
            coarse = (disparity4, disparity8) if self.fuse_epipolar else ()
            return self._native_output(decoded, (h, w), coarse, deploy_half=deploy_half,
                                       with_landmark_coordinates=with_landmark_coordinates)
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
    if 'landmark_xy' in prediction and 'landmark_xy' in targets:
        delta = prediction['landmark_xy'] - targets['landmark_xy'].to(prediction['landmark_xy'])
        # Landmark classification handles a displaced mode. The subpixel head refines
        # a located one without pulling mass towards an unrelated mode in the image.
        refine = (target_mass > 0.) & (delta.detach().abs().amax(-1) <= 6.)
        position = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction='none', beta=.5).sum(-1)
        loss = loss + .20 * (refine * position).sum() / refine.sum().clamp_min(1)
    if 'disparity' in targets:
        truth = targets['disparity'].to(prediction['disparity'])
        support = targets.get('disparity_valid', tangent_support).to(truth)
        error = F.smooth_l1_loss(prediction['disparity'], truth, reduction='none', beta=1.)
        loss = loss + .20 * (support * error).sum() / support.sum().clamp_min(1.)
    return loss
