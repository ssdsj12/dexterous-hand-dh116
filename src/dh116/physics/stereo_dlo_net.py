"""Appearance-invariant stereo features for thin cables and unmarked routing fixtures."""

import torch
from torch import nn
from torch.nn import functional as F


LANDMARKS = ('wire_tip', 'peg_base', 'peg_tip', 'bore_entry', 'bore_exit')
DLO_INPUT_HEIGHT = 96
DLO_INPUT_WIDTH = 128
DLO_V3_INPUT_SHAPE = (360, 480)
DLO_V8_INPUT_SHAPE = (720, 1280)
DLO_V8_NATIVE_MAX_DISPARITY = 256
DLO_V9_LANDMARK_SEARCH_RADIUS_PX = 10
DLO_CHECKPOINT_SCHEMA = 'dh116-stereo-dlo-fixture-v1'
DLO_CHECKPOINT_SCHEMA_V2 = 'dh116-stereo-dlo-fixture-v2'
DLO_CHECKPOINT_SCHEMA_V3 = 'dh116-stereo-dlo-fixture-v3'
DLO_CHECKPOINT_SCHEMA_V4 = 'dh116-stereo-dlo-fixture-v4'
DLO_CHECKPOINT_SCHEMA_V5 = 'dh116-stereo-dlo-fixture-v5'
DLO_CHECKPOINT_SCHEMA_V6 = 'dh116-stereo-dlo-fixture-v6'
DLO_CHECKPOINT_SCHEMA_V7 = 'dh116-stereo-dlo-fixture-v7'
DLO_CHECKPOINT_SCHEMA_V8 = 'dh116-stereo-dlo-fixture-v8'
DLO_CHECKPOINT_SCHEMA_V9 = 'dh116-stereo-dlo-fixture-v9'


def _block(input_channels, output_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(4, output_channels),
        nn.SiLU(),
        nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, output_channels),
        nn.SiLU(),
    )



def _separable(input_channels, output_channels, stride=1, *, dilation=1):
    return nn.Sequential(
        nn.Conv2d(input_channels, input_channels, 3, stride=stride, padding=dilation,
                  dilation=dilation, groups=input_channels, bias=False),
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


def _sample_native(values, pixels, *, use_grid=False):
    """Bilinear sample sparse full-resolution camera pixels, retaining float32 geometry."""
    batch, eyes, channels, height, width = values.shape
    if use_grid:
        xy = pixels.float()
        xy = xy * xy.new_tensor([2. / width, 2. / height]) - 1.
        sampled = F.grid_sample(values.flatten(0, 1).float(), xy.reshape(batch * eyes, 1, -1, 2),
                                mode='bilinear', padding_mode='border', align_corners=False)
        return sampled.reshape(batch, eyes, channels, *pixels.shape[2:-1])
    x, y = (pixels.float() - .5).reshape(batch * eyes, -1, 2).unbind(-1)
    x, y = x.clamp(0., width - 1.), y.clamp(0., height - 1.)
    left, top = x.floor().long(), y.floor().long()
    right, bottom = (left + 1).clamp_max(width - 1), (top + 1).clamp_max(height - 1)
    fraction_x, fraction_y = x - left, y - top
    indices = torch.stack((top * width + left, top * width + right,
                           bottom * width + left, bottom * width + right), dim=-1)
    rank = indices.flatten(1)[:, None].expand(-1, channels, -1)
    neighbors = values.flatten(0, 1).flatten(2).gather(2, rank).reshape(batch * eyes, channels, -1, 4)
    weights = torch.stack(((1. - fraction_x) * (1. - fraction_y), fraction_x * (1. - fraction_y),
                           (1. - fraction_x) * fraction_y, fraction_x * fraction_y), dim=-1)
    return (neighbors.float() * weights[:, None]).sum(-1).reshape(batch, eyes, channels, *pixels.shape[2:-1])


def _keypoint_values(landmark_maps, pixels, *, use_grid=False):
    # Each sampled landmark uses its own heatmap channel.
    return _sample_native(landmark_maps, pixels, use_grid=use_grid).diagonal(dim1=2, dim2=3).movedim(-1, 2)


def _local_pixel_offsets(radius, device):
    delta = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    rows, columns = torch.meshgrid(delta, delta, indexing='ij')
    return torch.stack((columns, rows), dim=-1).flatten(0, 1)


class _EpipolarFusion(nn.Module):
    """Compare leftward features in one eye and rightward features in the other."""

    def __init__(self, channels, max_shift, *, lightweight=False, row_correlation=False):
        super().__init__()
        self.max_shift = max_shift
        self.embed = nn.Conv2d(channels, 8, 1, bias=False)
        self.lightweight = lightweight
        self.row_correlation = row_correlation
        if lightweight:
            self.update = nn.Sequential(_separable(channels + max_shift + 1, channels),
                                        _separable(channels, channels))
        else:
            self.update = _block(channels + max_shift + 1, channels)
        self.disparity_logits = nn.Conv2d(channels, max_shift + 1, 1)

    def forward(self, paired, *, predict_disparity=True):
        left, right = paired.unbind(1)
        aligned = torch.cat((left, right.flip(-1)))
        reference = F.normalize(self.embed(aligned), dim=1)
        shifts = self.max_shift + 1
        if self.row_correlation:
            left_reference, flipped_right_reference = reference.chunk(2)
            lookup = torch.cat((flipped_right_reference.flip(-1), left_reference.flip(-1)))
            eyes, _, height, width = lookup.shape
            query = reference.permute(0, 2, 3, 1).flatten(0, 1).contiguous()
            keys = lookup.permute(0, 2, 3, 1).flatten(0, 1).contiguous()
            scores = query.bmm(keys.transpose(1, 2))
            columns = torch.arange(width, device=scores.device)
            lags = torch.arange(shifts, device=scores.device)
            opposite_columns = columns[:, None] - lags
            gathered = scores.gather(-1, opposite_columns.clamp_min(0).expand(eyes * height, -1, -1))
            corr = gathered.masked_fill(opposite_columns < 0, 0.).reshape(eyes, height, width, shifts)
            corr = corr.permute(0, 3, 1, 2)
        else:
            opposite = torch.cat((right, left.flip(-1)))
            lookup = F.normalize(self.embed(opposite), dim=1)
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


class _WideResidualFusion(nn.Module):
    """Search the 1/4-scale epipolar neighborhood of a coarse disparity prediction."""

    def __init__(self, channels):
        super().__init__()
        self.radius = 8
        self.embed = nn.Conv2d(channels, 4, 1, bias=False)
        shifts = 2 * self.radius + 1
        self.update = _separable(channels + shifts, channels)
        self.disparity_logits = nn.Conv2d(channels, shifts, 1)
        nn.init.zeros_(self.disparity_logits.weight)
        nn.init.zeros_(self.disparity_logits.bias)

    def forward(self, paired, prior):
        left, right = paired.unbind(1)
        aligned = torch.cat((left, right.flip(-1)))
        left_prior, right_prior = prior.unbind(1)
        aligned_prior = torch.cat((left_prior, right_prior.flip(-1)))[:, 0].float()
        reference = F.normalize(self.embed(aligned), dim=1)
        left_reference, flipped_right_reference = reference.chunk(2)
        lookup = torch.cat((flipped_right_reference.flip(-1), left_reference.flip(-1)))

        eyes, _, height, width = lookup.shape
        columns = torch.arange(width, device=lookup.device, dtype=torch.float32)
        rows = torch.arange(height, device=lookup.device, dtype=torch.float32)
        offsets = torch.arange(-self.radius, self.radius + 1, device=lookup.device, dtype=torch.float32)
        center = torch.minimum(aligned_prior.clamp_min(0.), columns)
        lags = center[..., None] + offsets
        valid = (lags >= 0.) & (lags <= columns[:, None]) & (lags <= DLO_V8_NATIVE_MAX_DISPARITY / 4)
        x = columns[:, None] - lags
        grid = torch.stack(((x + .5) * (2. / width) - 1.,
                            ((rows[None, :, None, None] + .5) * (2. / height) - 1.).expand_as(x)), dim=-1)
        samples = F.grid_sample(lookup.float(), grid.reshape(eyes, height, -1, 2),
                                mode='bilinear', padding_mode='zeros', align_corners=False)
        corr = (reference.float().unsqueeze(-1) * samples.unflatten(-1, (width, offsets.numel()))).sum(1)
        evidence = corr.masked_fill(~valid, 0.).permute(0, 3, 1, 2).to(aligned.dtype)
        features = aligned + self.update(torch.cat((aligned, evidence), dim=1))
        logits = (14. * corr + self.disparity_logits(features).permute(0, 2, 3, 1).float()).masked_fill(~valid, -100.)
        disparity = (logits.softmax(-1) * lags).sum(-1, keepdim=False)[:, None]

        fused_left, fused_right = features.chunk(2)
        disp_left, disp_right = disparity.chunk(2)
        return (torch.stack((fused_left, fused_right.flip(-1)), dim=1),
                torch.stack((disp_left, disp_right.flip(-1)), dim=1))


class StereoDLOFixtureNet(nn.Module):
    """Predict cable support, tangents and fixture landmarks from a rectified RGB pair.

    V5 uses the disparity volume for feature fusion. Its deployed output is
    independent of regressed disparity and predicts the bore center directly.
    """

    def __init__(self, *, fuse_epipolar=True, version=1):
        super().__init__()
        self.fuse_epipolar = bool(fuse_epipolar)
        self.version = version
        if version in (8, 9):
            self.input_shape = DLO_V8_INPUT_SHAPE
            self.inference_amp = 'bfloat16'
            self._setup_wide()
            return
        if version in (3, 4, 5, 6, 7):
            self.input_shape = DLO_V3_INPUT_SHAPE
            self.inference_amp = 'bfloat16'
        if version in (2, 3, 4, 5, 6, 7):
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
            self.quarter_stereo = _EpipolarFusion(48, 16, lightweight=self.version in (3, 4, 5, 6, 7))
            self.eighth_stereo = _EpipolarFusion(96, 8, lightweight=self.version in (3, 4, 5, 6, 7))
        self.decode_quarter = nn.Sequential(_separable(144, 48), _separable(48, 48))
        self.decode_half = nn.Sequential(_separable(80, 32), _separable(32, 32))
        self.head = nn.Conv2d(32, 10, 1)
        if self.version in (6, 7):
            self.native_full = nn.Sequential(nn.Conv2d(4, 16, 3, padding=1, bias=False), nn.SiLU())
            self.native_context = nn.Conv2d(32, 16, 1)
            self.native_residual = nn.Conv2d(16, 9, 1)
            self.native_matching = nn.Conv2d(16, 4, 1)
            # A V5 warm start retains its coarse predictions while learning native detail.
            nn.init.zeros_(self.native_residual.weight)
            nn.init.zeros_(self.native_residual.bias)
        if self.version == 7 and self.fuse_epipolar:
            self._setup_native_disparity(16)

    def _setup_wide(self):
        expanded = self.version == 9
        half, quarter, eighth, native = (24, 40, 64, 12) if expanded else (16, 24, 32, 8)
        self.half_res = nn.Sequential(nn.Conv2d(4, half, 3, stride=2, padding=1, bias=False),
                                      nn.GroupNorm(4, half), nn.SiLU())
        self.quarter_res = _separable(half, quarter, 2)
        self.eighth_res = nn.Sequential(_separable(quarter, eighth, 2), _separable(eighth, eighth))
        if expanded:
            # Spend the extra spatial context at 1/8 resolution.
            self.wide_context = nn.Sequential(
                _separable(eighth, eighth, dilation=2), _separable(eighth, eighth),
            )
        if self.fuse_epipolar:
            self.eighth_stereo = _EpipolarFusion(eighth, DLO_V8_NATIVE_MAX_DISPARITY // 8,
                                                lightweight=True, row_correlation=True)
            self.quarter_stereo = _WideResidualFusion(quarter)
        self.decode_quarter = _separable(eighth + quarter, quarter)
        self.decode_half = _separable(quarter + half, half)
        self.head = nn.Conv2d(half, 10, 1)
        self.native_full = nn.Sequential(nn.Conv2d(4, native, 3, padding=1, bias=False), nn.SiLU())
        self.native_context = nn.Conv2d(half, native, 1)
        self.native_residual = nn.Conv2d(native, 9, 1)
        self.native_matching = nn.Conv2d(native, 4, 1)
        nn.init.zeros_(self.native_residual.weight)
        nn.init.zeros_(self.native_residual.bias)
        if self.fuse_epipolar:
            radius = DLO_V9_LANDMARK_SEARCH_RADIUS_PX if expanded else 4
            self._setup_native_disparity(native, landmark_radius=radius)

    def _setup_native_disparity(self, channels, *, landmark_radius=4):
        self.native_v7_disparity = nn.Conv2d(channels, 1, 1)
        self.native_v7_foreground = nn.Linear(5, 3)
        residual_inputs = 2 * (2 * landmark_radius + 1) + 2 + 2 + len(LANDMARKS)
        self.native_v7_landmark_residual = nn.Sequential(
            nn.Linear(residual_inputs, 24), nn.SiLU(), nn.Linear(24, 3),
        )
        # Keep the correspondence prior at initialization. Only the sparse
        # attention and residual heads learn how to correct it.
        nn.init.zeros_(self.native_v7_disparity.weight)
        nn.init.zeros_(self.native_v7_disparity.bias)
        nn.init.zeros_(self.native_v7_foreground.weight)
        nn.init.zeros_(self.native_v7_foreground.bias)
        nn.init.zeros_(self.native_v7_landmark_residual[-1].weight)
        nn.init.zeros_(self.native_v7_landmark_residual[-1].bias)

    def _native_v6_output(self, decoded, features, intensity, *, with_landmark_coordinates, coarse=()):
        half_logits = self.head(decoded)[:, :9]
        size = features.shape[-2:]
        context = F.interpolate(self.native_context(decoded), size=size, mode='bilinear', align_corners=False)
        fine = self.native_full(features)
        high = F.interpolate(half_logits, size=size, mode='bilinear', align_corners=False)
        native = F.silu(fine + context)
        raster = (high + self.native_residual(native)).unflatten(0, (-1, 2))
        # Include measured gray texture so stereo refinement does not rely solely on learned descriptors.
        match_features = native if self.version == 9 else fine
        matching = torch.cat((intensity.to(fine), .5 * self.native_matching(match_features).tanh()), dim=1)
        half_landmarks = half_logits.unflatten(0, (-1, 2))[:, :, 4:9]
        result = dict(wire=raster[:, :, 0], reliability=raster[:, :, 1], tangent=raster[:, :, 2:4],
                      landmarks=half_landmarks, native_landmarks=raster[:, :, 4:9],
                      native_features=matching.unflatten(0, (-1, 2)))
        if self.version in (7, 8, 9) and self.fuse_epipolar:
            # Keep the probability used by sparse tip attention in the GPU map.
            result['native_features'] = torch.cat(
                (result['native_features'], raster[:, :, :1].sigmoid()), dim=2,
            )
            # Stereo volume values are quarter/eighth-grid pixels. Convert the
            # native residual and both priors into the same calibrated units.
            if self.version in (8, 9):
                prior = 4. * F.interpolate(coarse[0].flatten(0, 1), size=size, mode='bilinear', align_corners=False)
                upper = DLO_V8_NATIVE_MAX_DISPARITY
            else:
                half_prior = sum(
                    scale * F.interpolate(d.flatten(0, 1), size=half_logits.shape[-2:],
                                          mode='bilinear', align_corners=False)
                    for scale, d in zip((3., 2.), coarse, strict=True)
                )
                prior = F.interpolate(half_prior, size=size, mode='bilinear', align_corners=False)
                upper = 70.
            residual = 6. * self.native_v7_disparity(native).float().tanh()
            result['disparity'] = (prior + residual)[:, 0].unflatten(0, (-1, 2)).clamp(.05, upper)
        if with_landmark_coordinates:
            xy, confidence = _local_soft_argmax(half_landmarks, scale=2.)
            result.update(landmark_xy=xy, landmark_confidence=confidence)
        return result

    def refine_landmarks(self, prediction, coarse_xy_full, *, return_support=False, return_semantic=False):
        """Refine native wire/fixture pixels via local evidence and rectified patch correlation."""
        if self.version not in (6, 7, 8, 9):
            raise ValueError('full-resolution landmark refinement requires V6 or later stereo')
        maps = prediction['native_landmarks']
        seeds = coarse_xy_full.float()
        if seeds.shape != (*maps.shape[:3], 2):
            raise ValueError('landmark seeds must have shape [B, 2, 5, 2]')
        offsets = _local_pixel_offsets(3, seeds.device)
        use_grid = self.version == 7 and not self.training and maps.is_cuda
        if self.version == 9:
            # Use two small semantic windows instead of a dense HD crop.
            wide_offsets = 2. * offsets
            wide_search = seeds[..., None, :] + wide_offsets
            wide_scores = _keypoint_values(maps, wide_search)
            wide_weights = (2. * wide_scores).softmax(-1)
            seeds = seeds + (wide_weights[..., None] * wide_offsets).sum(-2)
        search = seeds[..., None, :] + offsets
        semantic = _keypoint_values(maps, search, use_grid=use_grid)
        local_weights = (2. * semantic).softmax(-1)
        local_shift = (local_weights[..., None] * offsets).sum(-2)
        semantic_xy = seeds + local_shift
        if self.fuse_epipolar and self.version in (7, 8, 9):
            confidence = _keypoint_values(maps, semantic_xy, use_grid=use_grid).sigmoid()
            xy, support = self._refine_v7_epipolar(prediction['native_features'], semantic_xy, confidence,
                                                  use_grid=use_grid)
        elif self.fuse_epipolar:
            xy, support = self._refine_epipolar(prediction['native_features'], semantic_xy)
        else:
            xy = semantic_xy
            support = xy.new_zeros(xy.shape[0], xy.shape[2], 3)
        low = xy.new_tensor([.5, .5])
        high = xy.new_tensor([maps.shape[-1] - .5, maps.shape[-2] - .5])
        xy = torch.minimum(torch.maximum(xy, low), high)
        if return_semantic:
            semantic_xy = torch.minimum(torch.maximum(semantic_xy, low), high)
            return (xy, support, semantic_xy) if return_support else (xy, semantic_xy)
        return (xy, support) if return_support else xy

    @staticmethod
    def _refine_epipolar(descriptors, xy):
        # Evaluate the same disparity perturbations with each eye as the stationary anchor.
        row = xy[..., 1:2].mean(dim=1, keepdim=True).expand(-1, 2, -1, -1)
        centers = torch.cat((xy[..., :1], row), dim=-1)
        shifts = torch.arange(-4, 5, device=xy.device, dtype=torch.float32)
        oriented = shifts[None] * xy.new_tensor([[1.], [-1.]])
        shift_xy = torch.stack((oriented, torch.zeros_like(oriented)), dim=-1)
        patch = _local_pixel_offsets(4, xy.device)
        pixels = centers[..., None, None, :] + shift_xy[None, :, None, :, None, :] + patch
        raw = _sample_native(descriptors, pixels)
        centered = raw - raw.mean(dim=-1, keepdim=True)
        vectors = F.normalize(centered.permute(0, 1, 3, 4, 2, 5).flatten(-2), dim=-1, eps=1.e-4)
        left, right = vectors.unbind(1)
        midpoint = shifts.numel() // 2
        # Left/right estimates use disjoint reference anchors. Steering both eyes by
        # half the mean correction preserves the semantic midpoint.
        left_scores = (left * right[..., midpoint:midpoint + 1, :]).sum(-1)
        right_scores = (right * left[..., midpoint:midpoint + 1, :]).sum(-1)
        left_delta = ((12. * left_scores).softmax(-1) * shifts).sum(-1)
        right_delta = ((12. * right_scores).softmax(-1) * shifts).sum(-1)
        peak = torch.minimum(left_scores.amax(-1), right_scores.amax(-1))
        agreement_error = (left_delta - right_delta).abs()
        texture = ((peak - .30) / .45).clamp(0., 1.)
        agreement = (1. - .25 * agreement_error).clamp(0., 1.)
        correction = .5 * (left_delta + right_delta) * texture * agreement
        refined_x = centers[..., 0] + .5 * correction[:, None] * xy.new_tensor([1., -1.])[None, :, None]
        support = torch.stack((peak, agreement_error, correction.abs()), dim=-1)
        return torch.stack((refined_x, centers[..., 1]), dim=-1), support

    def _refine_v7_epipolar(self, descriptors, xy, semantic_confidence, *, use_grid=False):
        """Foreground-weighted reciprocal 5x5 feature matching and subpixel residual."""
        shared_row = xy[..., 1:2].mean(dim=1, keepdim=True).expand(-1, 2, -1, -1)
        centers = torch.cat((xy[..., :1], shared_row), dim=-1)
        radius = DLO_V9_LANDMARK_SEARCH_RADIUS_PX if self.version == 9 else 4
        offsets = torch.arange(-radius, radius + 1, device=xy.device, dtype=torch.float32)
        signs = xy.new_tensor([1., -1.])
        oriented = offsets[None] * signs[:, None]
        shift_xy = torch.stack((oriented, torch.zeros_like(oriented)), dim=-1)
        patch = _local_pixel_offsets(2, xy.device)
        pixels = centers[..., None, None, :] + shift_xy[None, :, None, :, None, :] + patch
        raw = _sample_native(descriptors, pixels, use_grid=use_grid).permute(0, 1, 3, 4, 5, 2)
        features, wire = raw[..., :5], raw[..., 5]
        # Learned sparse attention shares descriptors but distinguishes the
        # wire, peg and bore families. The tip additionally requires cable
        # foreground so a nearby hand edge does not dominate correlation.
        family = torch.tensor([0, 1, 1, 2, 2], device=xy.device)
        selectors = F.one_hot(family, num_classes=3).to(xy)
        learned = (self.native_v7_foreground(features).float() * selectors[None, None, :, None, None]).sum(-1)
        foreground = .15 + .85 * learned.sigmoid()
        foreground = foreground * torch.where(
            (family == 0)[None, None, :, None, None], .05 + .95 * wire, 1.,
        )
        left, right = features.unbind(1)
        weight_l, weight_r = foreground.unbind(1)
        center = offsets.numel() // 2

        def correlation(reference, other, w_reference, w_other):
            weights = (w_reference * w_other).sqrt()[..., None]
            inverse_mass = 1. / weights.sum(-2, keepdim=True).clamp_min(.1)
            mean_ref = (weights * reference).sum(-2, keepdim=True) * inverse_mass
            mean_other = (weights * other).sum(-2, keepdim=True) * inverse_mass
            ref, target = reference - mean_ref, other - mean_other
            numerator = (weights * ref * target).sum((-2, -1))
            energy_ref = (weights * ref.square()).sum((-2, -1))
            energy_other = (weights * target.square()).sum((-2, -1))
            energy = (energy_ref * energy_other).clamp_min(1.e-8).sqrt()
            # Thin foreground with negligible texture retains its semantic ray.
            coverage = (weights.mean((-2, -1)) / .14).clamp(0., 1.)
            return (numerator / energy).clamp(-1., 1.) * coverage

        l_cost = correlation(right[..., center:center + 1, :, :], left,
                             weight_r[..., center:center + 1, :], weight_l)
        r_cost = correlation(left[..., center:center + 1, :, :], right,
                             weight_l[..., center:center + 1, :], weight_r)
        delta_l = ((12. * l_cost).softmax(-1) * offsets).sum(-1)
        delta_r = ((12. * r_cost).softmax(-1) * offsets).sum(-1)
        peak = torch.minimum(l_cost.amax(-1), r_cost.amax(-1))
        disagreement = (delta_l - delta_r).abs()
        association = ((peak - .30) / .45).clamp(0., 1.) * (1. - .25 * disagreement).clamp(0., 1.)
        correction = .5 * (delta_l + delta_r) * association
        identity = torch.eye(5, device=xy.device, dtype=xy.dtype).expand(len(xy), -1, -1)
        disparity_scale = 192. if self.version in (8, 9) else 48.
        geometry = torch.stack(((xy[:, 0, :, 0] - xy[:, 1, :, 0]) / disparity_scale,
                                (xy[:, 0, :, 1] - xy[:, 1, :, 1]) / 4.), dim=-1)
        descriptor = torch.cat((l_cost, r_cost, semantic_confidence.transpose(1, 2), geometry, identity), dim=-1)
        local = self.native_v7_landmark_residual(descriptor).float().tanh()
        midpoint_delta, disparity_delta, row_delta = local.unbind(-1)
        correction = correction + .75 * disparity_delta
        refined_x = centers[..., 0] + .5 * midpoint_delta[:, None] + .5 * correction[:, None] * signs[None, :, None]
        refined_y = centers[..., 1] + .5 * row_delta[:, None]
        support = torch.stack((peak, disagreement, correction.abs()), dim=-1)
        return torch.stack((refined_x, refined_y), dim=-1), support

    def native_tip_support(self, prediction, refined_xy):
        """Local bilateral wire probability and neural tangent at the learned wire tip."""
        tip = refined_xy[:, :, 0:1].float()
        points = tip[..., None, :] + _local_pixel_offsets(1, tip.device)
        contour = torch.minimum(prediction['wire'], prediction['reliability'] + 2.)
        use_grid = self.version == 7 and not self.training and contour.is_cuda
        prob = _sample_native(contour[:, :, None], points, use_grid=use_grid).amax(-1)[:, :, 0].sigmoid()
        tangent = _sample_native(prediction['tangent'], tip, use_grid=use_grid)[..., 0]
        return torch.cat((prob, tangent), dim=-1)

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
        if self.version not in (3, 4, 5, 6, 7, 8, 9):
            raise ValueError('half-grid inference requires V3 or later stereo')
        return self._forward(rgb, deploy_half=True, with_landmark_coordinates=with_landmark_coordinates)

    def _forward(self, rgb, *, deploy_half, with_landmark_coordinates=True):
        if self.version in (6, 7, 8, 9) and rgb.dtype == torch.uint8:
            wide_amp = self.version in (8, 9) and rgb.is_cuda and torch.is_autocast_enabled()
            dtype = torch.bfloat16 if wide_amp else torch.float32
            rgb = rgb.to(dtype).mul_(1. / 255.)
        if rgb.ndim != 5 or rgb.shape[1:3] != (2, 3) or not rgb.is_floating_point():
            raise ValueError('stereo DLO input must be float [B, 2, 3, H, W] RGB (or uint8 in V6 or later)')
        b, _, _, h, w = rgb.shape
        if min(h, w) < 16 or h % 8 or w % 8:
            raise ValueError('stereo DLO input spatial dimensions must be multiples of eight')
        x = rgb.flatten(0, 1)
        intensity = x.mean(1, keepdim=True)
        if self.version in (8, 9):
            horizontal = F.avg_pool2d(intensity, (1, 7), stride=1, padding=(0, 3), count_include_pad=False)
            smooth = F.avg_pool2d(horizontal, (7, 1), stride=1, padding=(3, 0), count_include_pad=False)
        else:
            smooth = F.avg_pool2d(intensity, 7, stride=1, padding=3, count_include_pad=False)
        highpass = intensity - smooth
        features = torch.cat((2. * x - 1., (12. * highpass).clamp(-2., 2.)), dim=1)
        fine = self.fine(features) if self.version == 1 else features
        half = self.half_res(fine)
        quarter = self.quarter_res(half)
        if self.version in (8, 9):
            return self._forward_wide(half, quarter, features, intensity, b,
                                      with_landmark_coordinates=with_landmark_coordinates)
        if self.fuse_epipolar:
            quarter, disparity4 = self.quarter_stereo(quarter.unflatten(0, (b, 2)), predict_disparity=self.version not in (5, 6))
            quarter = quarter.flatten(0, 1)
        eighth = self.eighth_res(quarter)
        if self.fuse_epipolar:
            eighth, disparity8 = self.eighth_stereo(eighth.unflatten(0, (b, 2)), predict_disparity=self.version not in (5, 6))
            eighth = eighth.flatten(0, 1)
        decoded = self.decode_quarter(self._join(eighth, quarter))
        decoded = self.decode_half(self._join(decoded, half))
        if self.version in (6, 7):
            coarse = (disparity4, disparity8) if self.version == 7 and self.fuse_epipolar else ()
            return self._native_v6_output(decoded, features, intensity,
                                          with_landmark_coordinates=with_landmark_coordinates, coarse=coarse)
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


    def _forward_wide(self, half, quarter, features, intensity, batch, *, with_landmark_coordinates):
        eighth = self.eighth_res(quarter)
        if self.version == 9:
            eighth = eighth + self.wide_context(eighth)
        coarse = ()
        if self.fuse_epipolar:
            eighth, disparity = self.eighth_stereo(eighth.unflatten(0, (batch, 2)))
            # Convert eighth-grid disparity to quarter-grid pixels before the local search.
            prior = 2. * F.interpolate(disparity.flatten(0, 1), size=quarter.shape[-2:],
                                      mode='bilinear', align_corners=False)
            quarter, local = self.quarter_stereo(quarter.unflatten(0, (batch, 2)), prior.unflatten(0, (batch, 2)))
            coarse = (local,)
            eighth, quarter = eighth.flatten(0, 1), quarter.flatten(0, 1)
        decoded = self.decode_quarter(self._join(eighth, quarter))
        decoded = self.decode_half(self._join(decoded, half))
        return self._native_v6_output(decoded, features, intensity,
                                      with_landmark_coordinates=with_landmark_coordinates, coarse=coarse)


def _balanced_binary(prediction, target, valid=None):
    negative_target = 1. - target
    if valid is not None:
        target = target * valid
        negative_target = negative_target * valid
    positive = (F.softplus(-prediction) * target).sum() / target.sum().clamp_min(1.)
    negative = (F.softplus(prediction) * negative_target).sum() / negative_target.sum().clamp_min(1.)
    return positive + negative


def stereo_dlo_loss(prediction, targets):
    """Joint pixel, landmark, axis and optional metric disparity supervision."""
    wire = targets['wire'].to(prediction['wire'])
    reliability = targets['reliability'].to(prediction['wire'])
    tangent = F.normalize(targets['tangent'].to(prediction['tangent']), dim=2, eps=1e-4)
    predicted_tangent = F.normalize(prediction['tangent'], dim=2, eps=1e-4)
    pixel_valid = targets.get('pixel_valid')
    if pixel_valid is not None:
        pixel_valid = pixel_valid.to(wire)
    tangent_support = wire * reliability
    if pixel_valid is not None:
        tangent_support = tangent_support * pixel_valid
    tangent_error = 1. - (predicted_tangent * tangent).sum(2).abs()
    tangent_loss = (tangent_error * tangent_support).sum() / tangent_support.sum().clamp_min(1.)
    landmarks = targets['landmarks'].to(prediction['landmarks'])
    landmark_valid = targets.get('landmark_valid')
    if landmark_valid is not None:
        landmarks = landmarks * landmark_valid[..., None, None].to(landmarks)
    landmark_map_valid = targets.get('landmark_map_valid')
    logits = prediction['landmarks']
    if landmark_map_valid is not None:
        landmark_map_valid = landmark_map_valid[..., None, :, :].bool()
        landmarks = landmarks * landmark_map_valid
        logits = logits.masked_fill(~landmark_map_valid, -1.e4)
    target_mass = landmarks.flatten(-2).sum(-1)
    distribution = landmarks.flatten(-2) / target_mass[..., None].clamp_min(1e-5)
    spatial_loss = -(distribution * logits.flatten(-2).log_softmax(-1)).sum()
    spatial_loss = spatial_loss / (target_mass > 0.).sum().clamp_min(1)
    loss = (
        _balanced_binary(prediction['wire'], wire, pixel_valid)
        + .45 * _balanced_binary(prediction['reliability'], reliability, pixel_valid)
        + .30 * tangent_loss
        + .50 * _balanced_binary(prediction['landmarks'], landmarks, landmark_map_valid)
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
        if pixel_valid is not None and 'disparity_valid' in targets:
            support = support * pixel_valid
        error = F.smooth_l1_loss(prediction['disparity'], truth, reduction='none', beta=1.)
        loss = loss + .20 * (support * error).sum() / support.sum().clamp_min(1.)
    return loss


class RoutingStereoDepthHead(nn.Module):
    """Calibrate full-resolution hardware-style stereo matching in a native disparity band."""

    schema = 'dh116-routing-stereo-depth-v1'
    min_disparity = 64
    max_disparity = 160

    def __init__(self):
        super().__init__()
        self.refiner = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.refiner[-1].weight)
        nn.init.zeros_(self.refiner[-1].bias)

    def forward(self, features):
        prediction = self.refiner(features)
        return prediction[..., 0].tanh()*4., prediction[..., 1]

    @staticmethod
    def _gray(pair):
        import cv2
        import numpy as np

        array = np.asarray(pair)
        if array.ndim != 4 or array.shape[0] != 2:
            raise ValueError('depth requires the calibrated left/right RGB pair')
        if array.shape[1] == 3:
            array = array.transpose(0, 2, 3, 1)
        if array.shape[-1] != 3 or array.dtype != np.uint8:
            raise ValueError('depth requires native uint8 RGB')
        return tuple(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in array)

    @classmethod
    def matching_features(cls, pair):
        """Generate native-raster matches without moving or resizing the inputs."""
        import cv2
        import numpy as np

        left, right = cls._gray(pair)
        matcher = cv2.StereoSGBM_create(
            minDisparity=cls.min_disparity, numDisparities=112, blockSize=5, P1=160, P2=700,
            disp12MaxDiff=1, uniquenessRatio=9, preFilterCap=31, speckleWindowSize=24, speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        disparity = matcher.compute(left, right).astype(np.float32)/16.
        valid = (disparity >= cls.min_disparity) & (disparity <= cls.max_disparity)
        yy, xx = np.nonzero(valid)
        features = cls._features(left, right, xx, yy, disparity[yy, xx])
        return left.shape, yy, xx, disparity[yy, xx], features

    @staticmethod
    def _features(left, right, x, y, disparity):
        import numpy as np

        h, w = left.shape
        ry = y.astype(np.intp).clip(0, h-1)
        lx = x.astype(np.intp).clip(1, w-2)
        rx = np.rint(x-disparity).astype(np.intp).clip(1, w-2)
        base = left[ry, lx].astype(np.float32)
        difference = base-right[ry, rx].astype(np.float32)
        left_edge = left[ry, lx+1].astype(np.float32)-left[ry, lx-1]
        right_edge = right[ry, rx+1].astype(np.float32)-right[ry, rx-1]
        return np.column_stack(((disparity-112.)/48., base/255., difference/255.,
                                left_edge/255., right_edge/255., ry/h)).astype(np.float32)

    @torch.inference_mode()
    def refine(self, features, disparity):
        import numpy as np

        if not len(disparity):
            return np.empty(0, np.float32), np.empty(0, np.float32)
        device = next(self.parameters()).device
        delta, quality = self(torch.from_numpy(features).to(device))
        delta, quality = torch.stack((delta, quality.sigmoid())).cpu().numpy()
        return np.clip(disparity+delta, self.min_disparity, self.max_disparity), quality

    def dense(self, pair):
        import numpy as np

        shape, y, x, disparity, features = self.matching_features(pair)
        refined, quality = self.refine(features, disparity)
        output = np.full(shape, np.nan, np.float32)
        output[y, x] = np.where(quality >= .35, refined, np.nan)
        return output

    def sparse(self, pair, pixels, prior_disparity):
        """Match only measured wire neighborhoods, preserving their native sampling."""
        import cv2
        import numpy as np

        left, right = self._gray(pair)
        uv = np.array(pixels, dtype=np.float32, copy=True)
        if not len(uv):
            return np.empty(0, np.float32), np.empty(0, np.float32)
        uv -= .5
        prior = np.asarray(prior_disparity, dtype=np.float32).clip(self.min_disparity+9, self.max_disparity-9)
        candidates = prior[:, None] + np.arange(-9, 10, dtype=np.float32)
        py, px = np.mgrid[-2:3, -2:3].astype(np.float32).reshape(2, -1)
        def patches(image, samples):
            x = (samples[..., None]+px).reshape(-1, len(px))
            y = np.broadcast_to(uv[:, 1, None, None]+py, (*samples.shape, len(py))).reshape(x.shape)
            return cv2.remap(image, x, y.astype(np.float32), cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE).reshape(*samples.shape, len(px)).astype(np.float32)
        reference = patches(left, uv[:, 0:1])
        matches = patches(right, uv[:, 0:1]-candidates)
        reference -= reference.mean(axis=-1, keepdims=True)
        matches -= matches.mean(axis=-1, keepdims=True)
        scale = np.linalg.norm(reference, axis=-1)*np.linalg.norm(matches, axis=-1)
        correlation = (reference*matches).sum(axis=-1)/np.maximum(scale, 10.)
        score = correlation - .0015*((candidates-prior[:, None])**2)
        winner = score.argmax(axis=1)
        batch = np.arange(len(uv))
        best = score[batch, winner]
        previous = score[batch, (winner-1).clip(0)]
        following = score[batch, (winner+1).clip(max=18)]
        subpixel = (following-previous)/(2.*np.maximum(2.*best-previous-following, .001))
        subpixel[(winner==0)|(winner==18)] = 0.
        disparity = candidates[batch, winner]+subpixel.clip(-.5, .5)
        features = self._features(left, right, uv[:, 0], uv[:, 1], disparity)
        refined, quality = self.refine(features, disparity.astype(np.float32))
        quality *= np.where((best >= .55) & (np.linalg.norm(reference[:, 0], axis=-1) >= 9.), best.clip(0., 1.), 0.)
        return refined, quality
