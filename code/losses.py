# coding=utf-8
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import atlas_utils

###############################################################################
# Functions
###############################################################################


class Loss(object):
    """
    implementation of loss function
    current support list:
    "l1": Lasso
    "mse": mean square error
    'ncc': normalize cross correlation
    'lncc': localized normalized lncc (here, we implement the multi-kernel localized normalized lncc)
    """

    def __init__(self, opt):
        super(Loss, self).__init__()
        cont_loss_type = opt["tsk_set"]["loss"]["type"]
        class_num = opt["tsk_set"]["seg"]["class_num"]

        if cont_loss_type == "l1":
            self.criterion = nn.L1Loss()
        elif cont_loss_type == "mse":
            self.criterion = nn.MSELoss(size_average=True)
        elif cont_loss_type == "ncc":
            self.criterion = NCCLoss()
        elif cont_loss_type == "lncc":
            lncc = LNCCLoss()
            lncc.initialize()
            self.criterion = lncc
        elif cont_loss_type == "empty":
            self.criterion = None
        elif cont_loss_type == "ce":
            ce_opt = opt["tsk_set"]["loss"]["ce"]
            ce_opt["class_num"] = class_num
            self.criterion = CrossEntropyLoss(ce_opt)
        elif cont_loss_type == "focal_loss":
            focal_loss = FocalLoss()
            focal_loss.initialize(class_num, alpha=None, gamma=2, size_average=True)
            self.criterion = focal_loss
        elif cont_loss_type == "dice_loss":
            dice_loss = DiceLoss()
            dice_loss.initialize(class_num, None)
            self.criterion = dice_loss
        elif cont_loss_type == "gdice_loss":
            dice_loss = GeneralizedDiceLoss()
            dice_loss.initialize(class_num, None)
            self.criterion = dice_loss
        elif cont_loss_type == "tdice_loss":
            dice_loss = TverskyLoss()
            dice_loss.initialize(class_num, None)
            self.criterion = dice_loss
        else:
            raise ValueError("Model [%s] not recognized." % opt.model)

    def get_loss(self, output, gt, inst_weights=None, train=False):
        if self.criterion is not None:
            return self.criterion(output, gt)


class MSELoss(nn.MSELoss):
    def __init__(self):
        super().__init__(size_average=True)

    def forward(self, inputTensor, target):
        mseLoss = super().forward(inputTensor, target)
        return mseLoss / inputTensor.shape[0]


class AbstractLabelLoss(nn.Module):
    def __init__(self):
        super(AbstractLabelLoss, self).__init__()
        self.ignoreBackground = False
        self.backgroundValueThresholdLow = None
        self.backgroundValueThresholdHigh = None

    def setIgnoreBackground(
        self, ignoreBackground, backgroundValueThresholdLow=None, backgroundValueThresholdHigh=None
    ):
        self.ignoreBackground = ignoreBackground
        self.backgroundValueThresholdLow = backgroundValueThresholdLow
        if backgroundValueThresholdHigh is None:
            self.backgroundValueThresholdHigh = backgroundValueThresholdLow
        else:
            self.backgroundValueThresholdHigh = backgroundValueThresholdHigh

    def forward(self, input, target):
        pass


class EncodedLabelDistanceLoss(AbstractLabelLoss):
    """Categorical correspondence and fractional-distance loss, decoded before sampling.

    Volumes contain label + 1 + normalized distance in one channel. Grids use
    (B, 3, X, Y, Z) normalized index coordinates, align_corners=True, and border
    padding, like Transformation.sampleImage. Either volume can be a list of
    (1, X, Y, Z) tensors. An omitted grid means an already aligned, unwarped
    volume, not a trilinearly interpolated encoded volume.

    The categorical term is half the squared distance between interpolated
    label-membership vectors, computed without materializing one-hot channels.
    The distance term compares label-conditioned interpolated mean distances,
    weighted by the product of source and target memberships for each label.
    Each anchor label receives equal weight per sample,
    averaged over the two anchor directions. Background is label zero.
    Chunk checkpointing bounds saved sampling intermediates independently of
    the number of labels. This is a local surrogate, not ASSD or a topology loss.
    """

    def __init__(self, label_weight=1.0, distance_weight=0.25, chunk_size=8192,
                 coarse_weight=0.0, coarse_sigmas=(2.0, 4.0), coarse_downsample=2):
        super().__init__()
        if not np.isfinite(label_weight) or label_weight <= 0:
            raise ValueError("label_weight must be finite and positive")
        if not np.isfinite(distance_weight) or not 0 <= distance_weight < label_weight:
            raise ValueError("distance_weight must be nonnegative and smaller than label_weight")
        if not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        self.label_weight = label_weight
        self.distance_weight = distance_weight
        self.chunk_size = chunk_size
        if not np.isfinite(coarse_weight) or coarse_weight < 0:
            raise ValueError("coarse_weight must be finite and nonnegative")
        if not isinstance(coarse_downsample, int) or isinstance(coarse_downsample, bool) or coarse_downsample < 1:
            raise ValueError("coarse_downsample must be a positive integer")
        if not isinstance(coarse_sigmas, (tuple, list)) or not coarse_sigmas:
            raise ValueError("coarse_sigmas must be a nonempty sequence")
        if any(not np.isfinite(sigma) or sigma <= 0 for sigma in coarse_sigmas):
            raise ValueError("coarse_sigmas must contain finite positive values")
        self.coarse_weight = coarse_weight
        self.coarse_sigmas = tuple(coarse_sigmas)
        self.coarse_downsample = coarse_downsample

    @staticmethod
    def _volume(volumes, batch_index):
        volume = volumes[batch_index]
        if volume.ndim != 4 or volume.shape[0] != 1 or not volume.is_floating_point():
            raise ValueError("Encoded volumes must have shape (B, 1, X, Y, Z) or be a list of (1, X, Y, Z) floats")
        return volume[0]

    @staticmethod
    def _corners(volume, grid, start, stop):
        flat_volume = volume.reshape(-1)
        if grid is None:
            encoded = flat_volume[start:stop][None]
            weights = torch.ones_like(encoded)
        else:
            sizes = grid.new_tensor(volume.shape)[:, None]
            position = (grid.clamp(-1, 1) + 1) * ((sizes - 1) / 2)
            lower = position.floor().long()
            fraction = position - lower
            values, corner_weights = [], []
            for first in (0, 1):
                for second in (0, 1):
                    for third in (0, 1):
                        offsets = lower.new_tensor((first, second, third))[:, None]
                        indices = torch.minimum(lower + offsets, (sizes.long() - 1))
                        flat_indices = (indices[0] * volume.shape[1] + indices[1]) * volume.shape[2] + indices[2]
                        values.append(flat_volume[flat_indices])
                        corner_weights.append(torch.where(offsets.bool(), fraction, 1 - fraction).prod(dim=0))
            encoded = torch.stack(values)
            weights = torch.stack(corner_weights)
        integer = encoded.floor()
        return integer - 1, encoded - integer, weights

    def _chunk_loss(self, source, target, source_grid, target_grid, weights, start, stop):
        source_labels, source_distance, source_weights = self._corners(source, source_grid, start, stop)
        target_labels, target_distance, target_weights = self._corners(target, target_grid, start, stop)
        matching = source_labels[:, None] == target_labels[None, :]
        probability = source_weights[:, None] * target_weights[None, :]
        cross_membership = (probability * matching).sum(dim=(0, 1))
        source_norm = self._membership_squared_norm(source_labels, source_weights)
        target_norm = self._membership_squared_norm(target_labels, target_weights)
        categorical = (0.5 * (source_norm + target_norm) - cross_membership).clamp_min(0)
        source_mean = self._conditional_distance(source_labels, source_distance, source_weights)
        target_mean = self._conditional_distance(target_labels, target_distance, target_weights)
        distance = (source_mean[:, None] - target_mean[None, :]).square()
        distance_loss = (probability * matching * distance).sum(dim=(0, 1))
        return ((self.label_weight * categorical + self.distance_weight * distance_loss) * weights).sum()

    @staticmethod
    def _conditional_distance(labels, distances, weights):
        matching = labels[:, None] == labels[None, :]
        label_weights = matching * weights[None, :]
        membership = label_weights.sum(dim=1)
        numerator = (label_weights * distances[None, :]).sum(dim=1)
        denominator = torch.where(membership > 0, membership, torch.ones_like(membership))
        return numerator / denominator

    @staticmethod
    def _membership_squared_norm(labels, weights):
        matching = labels[:, None] == labels[None, :]
        return (weights[:, None] * weights[None, :] * matching).sum(dim=(0, 1))

    def _anchor_weights(self, volume, grid, shape, mask):
        with torch.no_grad():
            if grid is None:
                encoded = volume.reshape(-1)
            else:
                encoded = F.grid_sample(
                    volume[None, None], grid.reshape(1, 3, *shape).movedim(1, -1).flip(-1),
                    mode="nearest", padding_mode="border", align_corners=True,
                ).reshape(-1)
            labels = encoded.floor() - 1
            active = torch.ones_like(labels, dtype=torch.bool) if mask is None else mask.bool()
            if self.ignoreBackground:
                active = active & (labels != 0)
            weights = torch.zeros_like(encoded)
            if active.any():
                unique, inverse, counts = torch.unique(labels[active], return_inverse=True, return_counts=True)
                weights[active] = 1 / (counts[inverse].to(encoded.dtype) * unique.numel())
            return weights

    @staticmethod
    def _sample_mask(volume, grid, mode="bilinear"):
        if grid is None:
            return volume[None, None]
        return F.grid_sample(
            volume[None, None], grid[None].movedim(1, -1).flip(-1),
            mode=mode, padding_mode="border", align_corners=True,
        )

    @staticmethod
    def _smooth_mask(volume, sigma):
        radius = int(np.ceil(3 * sigma))
        coordinates = torch.arange(-radius, radius + 1, device=volume.device, dtype=volume.dtype)
        kernel = torch.exp(-0.5 * (coordinates / sigma).square())
        kernel = kernel / kernel.sum()
        for axis in range(3):
            shape = [1, 1, 1, 1, 1]
            shape[axis + 2] = kernel.numel()
            padding = [0, 0, 0, 0, 0, 0]
            padding[2 * (2 - axis):2 * (2 - axis) + 2] = [radius, radius]
            volume = F.conv3d(F.pad(volume, padding, mode="replicate"), kernel.reshape(shape))
        return volume

    @staticmethod
    def _registration_grid(volume, base_grid, warped_grid, shape):
        if base_grid is None:
            if warped_grid is None:
                axes = [torch.linspace(-1, 1, size, device=volume.device, dtype=volume.dtype) for size in shape]
                return torch.stack(torch.meshgrid(*axes, indexing="ij"))
            return F.interpolate(warped_grid[None], size=shape, mode="trilinear", align_corners=True)[0]
        if min(base_grid.shape[1:]) < 2:
            raise ValueError("Coarse base grids must have at least two points per axis")
        origin = base_grid[:, 0, 0, 0]
        basis = torch.stack((
            base_grid[:, -1, 0, 0] - origin,
            base_grid[:, 0, -1, 0] - origin,
            base_grid[:, 0, 0, -1] - origin,
        ), dim=1) / 2
        coordinates = F.interpolate(warped_grid[None], size=shape, mode="trilinear", align_corners=True)[0]
        return torch.linalg.solve(basis, (coordinates - origin[:, None, None, None]).reshape(3, -1)).reshape(3, *shape) - 1

    def _coarse_label_loss(self, source, target, source_base, target_base,
                           source_grid, target_grid, label, shape, mask):
        source_mask = self._sample_mask((source.floor() - 1 == label).to(source.dtype), source_base)
        target_mask = self._sample_mask((target.floor() - 1 == label).to(target.dtype), target_base)
        source_coordinates = self._registration_grid(source, source_base, source_grid, shape)
        target_coordinates = self._registration_grid(target, target_base, target_grid, shape)
        total = source.reshape(-1)[0] * 0 + target.reshape(-1)[0] * 0
        for sigma in self.coarse_sigmas:
            source_coarse = F.interpolate(self._smooth_mask(source_mask, sigma), size=shape, mode="trilinear", align_corners=True)
            target_coarse = F.interpolate(self._smooth_mask(target_mask, sigma), size=shape, mode="trilinear", align_corners=True)
            sampled_source = self._sample_mask(source_coarse[0, 0], source_coordinates)
            sampled_target = self._sample_mask(target_coarse[0, 0], target_coordinates)
            numerator = ((sampled_source - sampled_target).square() * mask).sum()
            denominator = ((sampled_source.square() + sampled_target.square()) * mask).sum()
            total = total + numerator / denominator.clamp_min(1e-6)
        return total / len(self.coarse_sigmas)

    def _coarse_loss(self, source, target, source_grid, target_grid, source_base, target_base, output_shape, mask):
        if source_base is None and source.shape != output_shape:
            raise ValueError("Coarse loss requires source_base_grid for native-sized sources")
        if target_base is None and target.shape != output_shape:
            raise ValueError("Coarse loss requires target_base_grid for native-sized targets")
        shape = tuple(max(2, (size - 1 + self.coarse_downsample - 1) // self.coarse_downsample + 1) for size in output_shape)
        with torch.no_grad():
            source_labels = self._sample_mask(source, source_base, mode="nearest").floor() - 1
            target_labels = self._sample_mask(target, target_base, mode="nearest").floor() - 1
            labels = torch.unique(torch.cat((source_labels.reshape(-1), target_labels.reshape(-1))))
            if self.ignoreBackground:
                labels = labels[labels != 0]
            coarse_mask = source.new_ones((1, 1, *shape)) if mask is None else F.interpolate(
                mask.reshape(1, 1, *output_shape).to(source.dtype), size=shape, mode="nearest"
            )
        total = source.reshape(-1)[0] * 0 + target.reshape(-1)[0] * 0
        for label in labels:
            total = total + checkpoint(
                self._coarse_label_loss, source, target, source_base, target_base,
                source_grid, target_grid, label, shape, coarse_mask, use_reentrant=False,
            )
        return total / max(labels.numel(), 1)

    def forward(self, source, target, mask=None, source_grid=None, target_grid=None,
                source_base_grid=None, target_base_grid=None):
        batch_size = len(source)
        if batch_size == 0 or len(target) != batch_size:
            raise ValueError("Source and target batches must be nonempty and have the same length")
        for grid in (source_grid, target_grid):
            if grid is not None and (grid.ndim != 5 or grid.shape[:2] != (batch_size, 3)):
                raise ValueError("Sampling grids must have shape (B, 3, X, Y, Z)")
        losses = []
        for batch_index in range(batch_size):
            source_volume = self._volume(source, batch_index).contiguous()
            target_volume = self._volume(target, batch_index).contiguous()
            source_shape = source_volume.shape if source_grid is None else source_grid.shape[2:]
            target_shape = target_volume.shape if target_grid is None else target_grid.shape[2:]
            if source_shape != target_shape:
                raise ValueError("Sampled source and target shapes must agree")
            source_coordinates = None if source_grid is None else source_grid[batch_index].reshape(3, -1)
            target_coordinates = None if target_grid is None else target_grid[batch_index].reshape(3, -1)
            sample_mask = None
            if mask is not None:
                sample_mask = torch.broadcast_to(mask, (batch_size, 1, *source_shape))[batch_index].reshape(-1)
            weights = (
                self._anchor_weights(source_volume, source_coordinates, source_shape, sample_mask)
                + self._anchor_weights(target_volume, target_coordinates, target_shape, sample_mask)
            ) / 2
            weights = weights / weights.sum().clamp_min(torch.finfo(weights.dtype).eps)
            sample_loss = source_volume.reshape(-1)[0] * 0 + target_volume.reshape(-1)[0] * 0
            for start in range(0, weights.numel(), self.chunk_size):
                stop = min(start + self.chunk_size, weights.numel())
                source_chunk = None if source_coordinates is None else source_coordinates[:, start:stop]
                target_chunk = None if target_coordinates is None else target_coordinates[:, start:stop]
                sample_loss = sample_loss + checkpoint(
                    self._chunk_loss, source_volume, target_volume, source_chunk, target_chunk,
                    weights[start:stop], start, stop, use_reentrant=False,
                )
            if getattr(self, "coarse_weight", 0.0) > 0:
                source_base = None if source_base_grid is None else source_base_grid[batch_index]
                target_base = None if target_base_grid is None else target_base_grid[batch_index]
                sample_loss = sample_loss + self.coarse_weight * self._coarse_loss(
                    source_volume, target_volume,
                    None if source_grid is None else source_grid[batch_index],
                    None if target_grid is None else target_grid[batch_index],
                    source_base, target_base, source_shape, sample_mask,
                )
            losses.append(sample_loss)
        return torch.stack(losses).mean()


class NCCLoss(AbstractLabelLoss):
    """
    A implementation of the normalized cross correlation (NCC)
    """

    def forward(self, input, target, mask=None):
        finalMask = torch.ones_like(input, dtype=torch.bool)

        input = input.view(input.shape[0], -1)
        target = target.view(target.shape[0], -1)
        finalMask = finalMask.view(finalMask.shape[0], -1)

        if self.ignoreBackground:
            if self.backgroundValueThresholdLow is not None:
                bgMask = (
                    (input >= self.backgroundValueThresholdLow) & (input <= self.backgroundValueThresholdHigh)
                ) | ((target >= self.backgroundValueThresholdLow) & (target <= self.backgroundValueThresholdHigh))
                bgMask = ~bgMask
            else:
                bgMask = (input != 0) & (target != 0)

            finalMask = finalMask & bgMask

        if mask is not None:
            finalMask = mask.view(finalMask.shape[0], -1) * finalMask

        inputMasked = input * finalMask
        targetMasked = target * finalMask

        input_sum = inputMasked.sum(dim=1)
        target_sum = targetMasked.sum(dim=1)
        mask_sum = finalMask.sum(dim=1)

        meanInput = input_sum / mask_sum
        meanTarget = target_sum / mask_sum

        input_minus_mean = (input - meanInput.view(input.shape[0], 1)) * finalMask
        target_minus_mean = (target - meanTarget.view(target.shape[0], 1)) * finalMask

        nccSqr = ((input_minus_mean * target_minus_mean).sum(1)) / torch.sqrt(
            (((input_minus_mean**2).sum(1)) * ((target_minus_mean**2).sum(1))) + 1e-10
        )
        nccSqr = nccSqr.mean()

        return 1 - nccSqr


class NCCLoss3(AbstractLabelLoss):
    """
    A implementation of the normalized cross correlation (NCC)
    """

    def forward(self, input, target, mask=None):
        input = input.view(input.shape[0], -1)
        target = target.view(target.shape[0], -1)
        input_minus_mean = input - torch.mean(input, 1).view(input.shape[0], 1)
        target_minus_mean = target - torch.mean(target, 1).view(input.shape[0], 1)
        nccSqr = ((input_minus_mean * target_minus_mean).sum(1)) / torch.sqrt(
            (((input_minus_mean**2).sum(1)) * ((target_minus_mean**2).sum(1))) + 1e-10
        )
        nccSqr = nccSqr.mean()

        return 1 - nccSqr


class NCCLoss2(AbstractLabelLoss):
    def __init__(self, valueToIgnore=None):
        super(NCCLoss2, self).__init__()
        self.valueToIgnore = valueToIgnore

    ## images must have the same shape
    def forward(self, origImg, defImg):
        results = torch.empty(origImg.shape[0] * origImg.shape[1], device=origImg.device)
        for imgIdx in range(origImg.shape[0]):
            for chanIdx in range(origImg.shape[1]):
                x = origImg[
                    imgIdx,
                    chanIdx,
                ]
                y = defImg[
                    imgIdx,
                    chanIdx,
                ]
                if self.valueToIgnore is not None:
                    valuesToConsider = (x != self.valueToIgnore) & (y != self.valueToIgnore)
                    x = x[valuesToConsider]
                    y = y[valuesToConsider]
                else:
                    x = torch.reshape(x, (-1,))
                    y = torch.reshape(y, (-1,))
                x = torch.nn.functional.normalize(x, 2, -1)
                y = torch.nn.functional.normalize(y, 2, -1)
                dotProd = torch.dot(x, y) + 1
                results[imgIdx * origImg.shape[0] + chanIdx] = dotProd
        return 1 - (torch.sum(results) / (2 * origImg.shape[0] * origImg.shape[1]))


class LocalNCCLoss(nn.Module):
    """Masked signed local correlation, averaged over valid windows per sample.

    The mask excludes samples from local statistics as well as window centers.
    Constant/undersupported windows are omitted. Window sizes are registration
    voxels. Loss is (1-correlation)/2; anticorrelation costs one. Optional clipping
    limits high-error windows but is not a substitute for a tumour exclusion mask.
    """

    def __init__(self, window_size=9, min_valid_fraction=0.25, variance_epsilon=1e-5,
                 foreground_mask=True, max_window_loss=1.0):
        super().__init__()
        if isinstance(window_size, int) and not isinstance(window_size, bool):
            window_size = (window_size,) * 3
        if not isinstance(window_size, (tuple, list)) or len(window_size) != 3 or any(
            isinstance(size, bool) or not isinstance(size, int) or size < 3 or size % 2 == 0
            for size in window_size
        ):
            raise ValueError("window_size must be an odd integer >=3 or three such integers")
        if not np.isfinite(min_valid_fraction) or not 0 < min_valid_fraction <= 1:
            raise ValueError("min_valid_fraction must be in (0,1]")
        if not np.isfinite(variance_epsilon) or variance_epsilon <= 0:
            raise ValueError("variance_epsilon must be finite and positive")
        if not np.isfinite(max_window_loss) or not 0 < max_window_loss <= 1:
            raise ValueError("max_window_loss must be in (0,1]")
        if not isinstance(foreground_mask, bool):
            raise ValueError("foreground_mask must be boolean")
        self.window_size = tuple(window_size)
        self.min_valid_fraction = min_valid_fraction
        self.variance_epsilon = variance_epsilon
        self.foreground_mask = foreground_mask
        self.max_window_loss = max_window_loss

    def _average(self, values):
        for axis, size in enumerate(self.window_size):
            kernel = [1, 1, 1]
            kernel[axis] = size
            padding = [0] * 6
            padding[2 * (2 - axis):2 * (2 - axis) + 2] = [size // 2] * 2
            values = F.avg_pool3d(F.pad(values, padding), kernel_size=kernel, stride=1)
        return values

    def forward(self, source, target, mask=None):
        if source.shape != target.shape or source.ndim != 5:
            raise ValueError("LocalNCC expects matching (B,C,X,Y,Z) tensors")
        dtype = torch.float64 if source.dtype == torch.float64 else torch.float32
        source, target = source.to(dtype), target.to(dtype)
        with torch.no_grad():
            weights = torch.ones_like(source) if mask is None else torch.broadcast_to(mask, source.shape).to(dtype).detach()
            if not torch.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
                raise ValueError("LocalNCC mask must be finite and in [0,1]")
        mass = self._average(weights)
        denominator = mass.clamp_min(torch.finfo(dtype).eps)
        source = torch.where(weights > 0, source, 0)
        target = torch.where(weights > 0, target, 0)
        source_mean = self._average(source * weights) / denominator
        target_mean = self._average(target * weights) / denominator
        source_variance = (self._average(source.square() * weights) / denominator - source_mean.square()).clamp_min(0)
        target_variance = (self._average(target.square() * weights) / denominator - target_mean.square()).clamp_min(0)
        covariance = self._average(source * target * weights) / denominator - source_mean * target_mean
        correlation = covariance / torch.sqrt(
            source_variance.clamp_min(self.variance_epsilon) * target_variance.clamp_min(self.variance_epsilon)
        )
        valid = ((mass >= self.min_valid_fraction) & (weights > 0)
                 & (source_variance > self.variance_epsilon) & (target_variance > self.variance_epsilon)).detach()
        window_loss = ((1 - correlation.clamp(-1, 1)) / 2).clamp_max(self.max_window_loss)
        numerator = (window_loss * valid).flatten(1).sum(1)
        count = valid.flatten(1).sum(1)
        return (numerator / count.clamp_min(1)).mean()


class LNCCLoss(nn.Module):
    """This is an generalized LNCC; we implement multi-scale (means resolution)
    multi kernel (means size of neighborhood) LNCC.

    :param: resol_bound : type list,  resol_bound[0]> resol_bound[1] >... resol_bound[end]
    :param: kernel_size_ratio: type list,  the ratio of the current input size
    :param: kernel_weight_ratio: type list,  the weight ratio of each kernel size, should sum to 1
    :param: stride: type_list, the stride between each pixel that would compute its lncc
    :param: dilation: type_list

    Settings in json::

        "similarity_measure": {
                "develop_mod_on": false,
                "sigma": 0.5,
                "type": "lncc",
                "lncc":{
                    "resol_bound":[-1],
                    "kernel_size_ratio":[[0.25]],
                    "kernel_weight_ratio":[[1.0]],
                    "stride":[0.25,0.25,0.25],
                    "dilation":[1]
                }

    For multi-scale multi kernel, e.g.,::

        "resol_bound":[64,32],
        "kernel_size_ratio":[[0.0625,0.125, 0.25], [0.25,0.5], [0.5]],
        "kernel_weight_ratio":[[0.1,0.3,0.6],[0.3,0.7],[1.0]],
        "stride":[0.25,0.25,0.25],
        "dilation":[1,2,2] #[2,1,1]

    or for single-scale single kernel, e.g.,::

        "resol_bound":[-1],
        "kernel_size_ratio":[[0.25]],
        "kernel_weight_ratio":[[1.0]],
        "stride":[0.25],
        "dilation":[1]


    Multi-scale is controlled by "resol_bound", e.g resol_bound = [128, 64], it means if input size>128, then it would compute multi-kernel
    lncc designed for large image size,  if 64<input_size<128, then it would compute multi-kernel lncc desiged for mid-size image, otherwise,
    it would compute the multi-kernel lncc designed for small image.
    Attention! we call it multi-scale just because it is designed for multi-scale registration or segmentation problem.
    ONLY ONE scale would be activated during computing the similarity, which depends on the current input size.

    At each scale, corresponding multi-kernel lncc is implemented, here multi-kernel means lncc with different window sizes
    Loss = w1*lncc_win1 + w2*lncc_win2 ... + wn*lncc_winn, where /sum(wi) =1
    for example. when (image size) S>128, three windows sizes can be used, namely S/16, S/8, S/4.
    for easy notation, we use img_ratio to refer window size, the example here use the parameter [1./16,1./8,1.4]

    In implementation, we compute lncc by calling convolution function, so in this case, the [S/16, S/8, S/4] refers
    to the kernel size of convolution function.  Intuitively,  we would have another two parameters,
    stride and dilation. For each window size (W), we recommend using W/4 as stride. In extreme case the stride can be 1, but
    can large increase computation.   The dilation expand the reception field, set dilation as 2 would physically twice the window size.
    """

    def initialize(self, kernel_sz=[9, 9, 9], voxel_weights=None):
        pass

    def __stepup(self, img_sz, use_multi_scale=True):
        max_scale = min(img_sz)
        if use_multi_scale:
            if max_scale > 128:
                self.scale = [int(max_scale / 16), int(max_scale / 8), int(max_scale / 4)]
                self.scale_weight = [0.1, 0.3, 0.6]
                self.dilation = [2, 2, 2]
            elif max_scale > 64:
                self.scale = [int(max_scale / 4), int(max_scale / 2)]
                self.scale_weight = [0.3, 0.7]
                self.dilation = [2, 2]
            else:
                self.scale = [int(max_scale / 2)]
                self.scale_weight = [1.0]
                self.dilation = [1]
        else:
            self.scale_weight = [int(max_scale / 4)]
            self.scale_weight = [1.0]
        self.num_scale = len(self.scale)
        self.kernel_sz = [[scale for _ in range(3)] for scale in self.scale]
        self.step = [
            [max(int((ksz + 1) / 4), 1) for ksz in self.kernel_sz[scale_id]] for scale_id in range(self.num_scale)
        ]
        self.filter = [torch.ones([1, 1] + self.kernel_sz[scale_id]).cuda() for scale_id in range(self.num_scale)]

        self.conv = F.conv3d

    def forward(self, input, target):
        self.__stepup(img_sz=list(input.shape[2:]))
        input_2 = input**2
        target_2 = target**2
        input_target = input * target
        lncc_total = 0.0
        for scale_id in range(self.num_scale):
            input_local_sum = self.conv(
                input, self.filter[scale_id], padding=0, dilation=self.dilation[scale_id], stride=self.step[scale_id]
            ).view(input.shape[0], -1)
            target_local_sum = self.conv(
                target, self.filter[scale_id], padding=0, dilation=self.dilation[scale_id], stride=self.step[scale_id]
            ).view(input.shape[0], -1)
            input_2_local_sum = self.conv(
                input_2, self.filter[scale_id], padding=0, dilation=self.dilation[scale_id], stride=self.step[scale_id]
            ).view(input.shape[0], -1)
            target_2_local_sum = self.conv(
                target_2, self.filter[scale_id], padding=0, dilation=self.dilation[scale_id], stride=self.step[scale_id]
            ).view(input.shape[0], -1)
            input_target_local_sum = self.conv(
                input_target,
                self.filter[scale_id],
                padding=0,
                dilation=self.dilation[scale_id],
                stride=self.step[scale_id],
            ).view(input.shape[0], -1)

            input_local_sum = input_local_sum.contiguous()
            target_local_sum = target_local_sum.contiguous()
            input_2_local_sum = input_2_local_sum.contiguous()
            target_2_local_sum = target_2_local_sum.contiguous()
            input_target_local_sum = input_target_local_sum.contiguous()

            numel = float(np.array(self.kernel_sz[scale_id]).prod())

            input_local_mean = input_local_sum / numel
            target_local_mean = target_local_sum / numel

            cross = (
                input_target_local_sum
                - target_local_mean * input_local_sum
                - input_local_mean * target_local_sum
                + target_local_mean * input_local_mean * numel
            )
            input_local_var = input_2_local_sum - 2 * input_local_mean * input_local_sum + input_local_mean**2 * numel
            target_local_var = (
                target_2_local_sum - 2 * target_local_mean * target_local_sum + target_local_mean**2 * numel
            )

            lncc = cross * cross / (input_local_var * target_local_var + 1e-5)
            lncc = 1 - lncc.mean()
            lncc_total += lncc * self.scale_weight[scale_id]

        return lncc_total


class FocalLoss(nn.Module):
    """
    This criterion is a implemenation of Focal Loss, which is proposed in
    Focal Loss for Dense Object Detection.

        Loss(x, class) = - \alpha (1-softmax(x)[class])^gamma \log(softmax(x)[class])

    The losses are averaged across observations for each minibatch.
    Args:
        alpha(1D Tensor, Variable) : the scalar factor for this criterion
        gamma(float, double) : gamma > 0; reduces the relative loss for well-classiﬁed examples (p > .5),
                               putting more focus on hard, misclassiﬁed examples
        size_average(bool): size_average(bool): By default, the losses are averaged over observations for each minibatch.
                            However, if the field size_average is set to False, the losses are
                            instead summed for each minibatch.
    """

    def initialize(self, class_num, alpha=None, gamma=2, size_average=True, verbose=True):
        if alpha is None:
            self.alpha = torch.ones(class_num, 1)
        else:
            self.alpha = alpha

        self.alpha = torch.squeeze(self.alpha)
        if verbose:
            print("the alpha of focal loss is  {}".format(alpha))
        self.gamma = gamma
        self.class_num = class_num
        self.size_average = size_average

    def forward(self, inputs, targets, weight=None, inst_weights=None, train=None):
        """

        :param inputs: Bxn_classxXxYxZ
        :param targets: Bx.....  , range(0,n_class)
        :return:
        """
        inputs = inputs.permute(0, 2, 3, 4, 1).contiguous().view(-1, inputs.size(1))
        targets = targets.view(-1)

        P = F.softmax(inputs, dim=1)
        ids = targets.view(-1)

        if inputs.is_cuda and not self.alpha.is_cuda:
            self.alpha = self.alpha.cuda()

        alpha = self.alpha[ids.data.view(-1)]

        log_p = -F.cross_entropy(inputs, targets, reduce=False)
        probs = F.nll_loss(P, targets, reduce=False)
        # print(probs)
        # print(log_p)
        # print(torch.pow((1 - probs), self.gamma))
        # print(alpha)
        batch_loss = -alpha * (torch.pow((1 - probs), self.gamma)) * log_p

        if self.size_average:
            loss = batch_loss.mean()
        else:
            loss = batch_loss.sum()
        return loss


class ForegroundJacobianLowerBoundLoss(nn.Module):
    """Mean foreground relu(margin-det(I+du/dx)) squared, in both directions.

    Flows and derivatives use normalized registration coordinates. The determinant
    equals the physical-space determinant under the shared linear coordinate
    change, including anisotropic spacing. Centered differences omit outer voxels.
    """

    def __init__(self, margin=0.05):
        super().__init__()
        if isinstance(margin, bool) or not np.isfinite(margin) or not 0 <= margin < 1:
            raise ValueError("Jacobian margin must be finite and in [0,1)")
        self.margin = margin

    @staticmethod
    def determinant(flow):
        if flow.ndim != 5 or flow.shape[1] != 3 or min(flow.shape[2:]) < 3:
            raise ValueError("Jacobian flows must have shape (B,3,X,Y,Z) with spatial sizes >=3")
        dtype = torch.float64 if flow.dtype == torch.float64 else torch.float32
        flow = flow.to(dtype)
        derivative_first = (flow[:, :, 2:, 1:-1, 1:-1] - flow[:, :, :-2, 1:-1, 1:-1]) * ((flow.shape[2] - 1) / 4)
        derivative_second = (flow[:, :, 1:-1, 2:, 1:-1] - flow[:, :, 1:-1, :-2, 1:-1]) * ((flow.shape[3] - 1) / 4)
        derivative_third = (flow[:, :, 1:-1, 1:-1, 2:] - flow[:, :, 1:-1, 1:-1, :-2]) * ((flow.shape[4] - 1) / 4)
        return (
            (1 + derivative_first[:, 0]) * ((1 + derivative_second[:, 1]) * (1 + derivative_third[:, 2])
                                           - derivative_third[:, 1] * derivative_second[:, 2])
            - derivative_second[:, 0] * (derivative_first[:, 1] * (1 + derivative_third[:, 2])
                                        - derivative_third[:, 1] * derivative_first[:, 2])
            + derivative_third[:, 0] * (derivative_first[:, 1] * derivative_second[:, 2]
                                       - (1 + derivative_second[:, 1]) * derivative_first[:, 2])
        )

    def directional_loss(self, flow, foreground):
        determinant = self.determinant(flow)
        expected_shape = (flow.shape[0], 1, *flow.shape[2:])
        if foreground.shape != expected_shape:
            raise ValueError("Jacobian foreground masks must have shape (B,1,X,Y,Z)")
        mask = foreground.detach().bool()[:, 0, 1:-1, 1:-1, 1:-1]
        penalty = F.relu(self.margin - determinant).square()
        numerator = torch.where(mask, penalty, 0).flatten(1).sum(1)
        denominator = mask.flatten(1).sum(1)
        return (numerator / denominator.clamp_min(1)).mean()

    def forward(self, pos_flow, neg_flow, subject_foreground, atlas_foreground):
        if pos_flow.shape != neg_flow.shape:
            raise ValueError("Jacobian flows must have matching shapes")
        return (self.directional_loss(pos_flow, subject_foreground)
                + self.directional_loss(neg_flow, atlas_foreground)) / 2


class JacobianLoss(nn.Module):
    def __init__(self, flowFieldShape):
        super(JacobianLoss, self).__init__()
        self.flowFieldSpacing = [(2.0 / (flowFieldShape[i] - 1)) for i in range(len(flowFieldShape))]

    def forward(self, defField):
        jacobian = atlas_utils.jacobianDeterminant(defField, self.flowFieldSpacing)

        # Penalize areas where the Jacobian determinant is negative or deviates from 1
        loss = torch.mean(torch.abs(jacobian - 1))

        return loss


class VolumePreservationLoss(nn.Module):
    def __init__(self, flowFieldShape, maxDistanceInDistanceMaps=None):
        super(VolumePreservationLoss, self).__init__()
        self.flowFieldSpacing = [(2.0 / (flowFieldShape[i] - 1)) for i in range(len(flowFieldShape))]
        self.maxDistanceInDistanceMaps = maxDistanceInDistanceMaps
        self.sigmoid = torch.nn.Sigmoid()

    def getDeviationFromMeanJacobyMask(self, defField, labelMap, timesMeanValue=1.5):
        jacobian = atlas_utils.jacobianDeterminant(defField, self.flowFieldSpacing)
        with torch.no_grad():
            if self.maxDistanceInDistanceMaps:
                jacobyMeanValue = torch.zeros_like(labelMap)
                labelMap = atlas_utils.convertDistanceMapToLabelMap(labelMap)
                labels = torch.unique(labelMap)
                for label in labels:
                    jacobyMeanValue[labelMap == label] = jacobian[labelMap == label].mean()
            else:
                jacobyMeanValue = jacobian.mean()

        jacobian = torch.nn.functional.avg_pool3d(jacobian, kernel_size=3, stride=1, padding=1)
        diff = torch.abs(jacobian) / torch.abs(jacobyMeanValue)

        diff[diff == 0.0] = 0.0000001
        absDiff = torch.max(diff, 1.0 / diff)
        absDiff = self.sigmoid(5 * (absDiff - timesMeanValue))
        return absDiff

    def forward(self, defField, labelMap):
        deviationMask = self.getDeviationFromMeanJacobyMask(defField, labelMap)
        loss = torch.mean(deviationMask)

        return loss, deviationMask


class DiceLoss(nn.Module):
    def initialize(self, class_num, weight=None):
        self.class_num = class_num
        if weight is None:
            self.weight = torch.ones(class_num, 1) / self.class_num
        else:
            self.weight = weight
        self.weight = torch.squeeze(self.weight)

    def forward(self, input, target, inst_weights=None, train=None):
        """
        input is a torch variable of size BatchxnclassesxHxWxD representing log probabilities for each class
        target is a Bx....   range 0,1....N_label
        """
        in_sz = input.size()
        from functools import reduce

        extra_dim = reduce(lambda x, y: x * y, in_sz[2:])
        targ_one_hot = torch.zeros(in_sz[0], in_sz[1], extra_dim).cuda()
        targ_one_hot.scatter_(1, target.view(in_sz[0], 1, extra_dim), 1.0)
        target = targ_one_hot.view(in_sz).contiguous()
        probs = F.softmax(input, dim=1)
        num = probs * target
        num = num.view(num.shape[0], num.shape[1], -1)
        num = torch.sum(num, dim=2)

        den1 = probs  # *probs
        den1 = den1.view(den1.shape[0], den1.shape[1], -1)
        den1 = torch.sum(den1, dim=2)

        den2 = target  # *target
        den2 = den1.view(den2.shape[0], den2.shape[1], -1)
        den2 = torch.sum(den2, dim=2)
        # print("den1:{}".format(sum(sum(den1))))
        # print("den2:{}".format(sum(sum(den2/den1))))

        dice = 2 * (num / (den1 + den2))
        dice = self.weight.expand_as(dice) * dice
        dice_eso = dice
        # dice_eso = dice[:, 1:]  # we ignore bg dice val, and take the fg
        dice_total = -1 * torch.sum(dice_eso) / dice_eso.size(0)  # divide by batch_sz
        return dice_total


class MultiClassMultiChannelDiceCalculator(nn.Module):
    # only for 2 labels
    def dice_coeff(self, y_true, y_pred):
        smooth = 0.0000000001
        # Flatten

        y_true = y_true.view(y_true.shape[0], y_true.shape[1], -1)
        y_pred = y_pred.view(y_pred.shape[0], y_pred.shape[1], -1)

        intersection = torch.sum(y_true * y_pred, dim=2)

        score = 2.0 * intersection / (torch.sum(y_true, dim=2) + torch.sum(y_pred, dim=2) + smooth)

        return score.mean()

    def forward(self, reference, prediction, valueToIgnore: torch.tensor = None) -> torch.tensor:
        dice = self.dice_coeff(reference, prediction)
        loss = 1 - dice
        return loss


## to be used when the different labels are not in separate channel
## careful with warped or resampled labels, although nearest neighbor interpolation is used there are slight variations behind the comma
class MultiClassSingleChannelDiceCalculator(AbstractLabelLoss):
    def getDscValues(self, reference, prediction):
        smooth = 0.0000000001
        uniqueValsRef = torch.unique(reference.detach(), sorted=True)
        uniqueValsPred = torch.unique(prediction.detach(), sorted=True)
        uniqueVals = uniqueValsRef[(uniqueValsRef.view(1, -1) == uniqueValsPred.view(-1, 1)).any(dim=0)]

        if self.ignoreBackground:
            uniqueVals = uniqueVals[uniqueVals != 0]

        distanceToUniqueValsPred = uniqueVals[:, None] - uniqueValsPred[None, :]
        labelIdxToTakePred = torch.argmin(distanceToUniqueValsPred.abs(), dim=0)

        distanceToUniqueValsRef = uniqueVals[:, None] - uniqueValsRef[None, :]
        labelIdxToTakeRef = torch.argmin(distanceToUniqueValsRef.abs(), dim=0)

        dscValues = torch.zeros(uniqueVals.shape)
        for labelIdx, _ in enumerate(uniqueVals):
            referenceLabelVol = torch.zeros_like(reference, dtype=torch.float)
            referenceLabelVol[torch.isin(reference, uniqueValsRef[labelIdxToTakeRef == labelIdx])] = (
                reference[torch.isin(reference, uniqueValsRef[labelIdxToTakeRef == labelIdx])] + 1.0
            ) / (reference[torch.isin(reference, uniqueValsRef[labelIdxToTakeRef == labelIdx])] + 1.0)

            predictionLabelVol = torch.zeros_like(prediction, dtype=torch.float)
            predictionLabelVol[torch.isin(prediction, uniqueValsPred[labelIdxToTakePred == labelIdx])] = (
                prediction[torch.isin(prediction, uniqueValsPred[labelIdxToTakePred == labelIdx])] + 1.0
            ) / (prediction[torch.isin(prediction, uniqueValsPred[labelIdxToTakePred == labelIdx])] + 1.0)

            intersection = torch.sum(referenceLabelVol * predictionLabelVol)

            labelSum = torch.sum(predictionLabelVol) + torch.sum(referenceLabelVol)

            dice = 2.0 * intersection / (labelSum + smooth)

            dscValues[labelIdx] = dice

        return dscValues

    def forward(self, reference, prediction) -> torch.tensor:
        dscValues = self.getDscValues(reference, prediction)
        loss = 1 - dscValues.mean()

        return loss


class DiceLossMultiClass(nn.Module):
    """Dice loss from two inputs of segmentation (between a mask and a probability map)"""

    def __init__(self, n_class=None, weight_type="Uniform", no_bg=False, softmax=False, eps=1e-7):
        super(DiceLossMultiClass, self).__init__()
        self.weight_type = weight_type
        self.n_class = n_class
        self.eps = eps
        self.no_bg = no_bg
        self.softmax = softmax  # if the source inputs are in 0~1 range
        # self.source_one_hot = nn.Parameter()
        # self.target_one_hot = nn.Parameter()

    def forward(self, source, target):
        """

        :param source: Tensor of size BxCxDxMxN, One-hot encoding mask /class-wise probability of prediction
        :param target: Tensor, ground truth mask when of size BxDxMxN;
                             or class-wise probability of prediction when of size BxCxDxMxN
        :return:
        """
        if source.shape[-3:] == target.squeeze().shape[-3:]:
            a = 0
        assert source.shape[0] == target.shape[0]
        assert source.shape[-3:] == target.squeeze().shape[-3:]

        if self.n_class is None:
            self.n_class = max(torch.unique(target).max(), torch.unique(source).max()).long().item() + 1

        shape = list(source.shape)

        if self.softmax:
            source = F.softmax(source, dim=1)

        # flat the spatial dimensions
        source_flat = source.view(shape[0], shape[1], -1)

        # flat the spatial dimensions and transform it into one-hot coding
        if len(target.shape) == len(shape) - 1:
            target_flat = mask_to_one_hot(target.view(shape[0], 1, -1), self.n_class)
        elif target.shape[1] == shape[1]:
            target_flat = target.view(shape[0], shape[1], -1)
        else:
            target_flat = None
            raise ValueError(
                "Incorrect size of target tensor: {}, should be {} or []".format(
                    target.shape,
                    shape,
                    shape[:1]
                    + [
                        1,
                    ]
                    + shape[2:],
                )
            )

        # does not consider background
        if self.no_bg:
            source_flat = source_flat[:, 1:, :]
            target_flat = target_flat[:, 1:, :]

        #
        source_volume = source_flat.sum(2)
        target_volume = target_flat.sum(2)

        if self.weight_type == "Simple":
            # weights = (target_volume.float().sqrt() + self.eps).reciprocal()
            weights = (target_volume.float() ** (1.0 / 3.0) + self.eps).reciprocal()
            # temp_weights = torch.where(torch.isinf(weights), torch.ones_like(weights), weights)
            # max_weights = temp_weights.max(dim=1, keepdim=True)[0]
            # weights = torch.where(torch.isinf(weights), torch.ones_like(weights)*max_weights, weights)
        elif self.weight_type == "Volume":
            weights = (target_volume + self.eps).float().reciprocal()
            # weights = 1/(target_volume ** 2+self.eps)
            temp_weights = torch.where(torch.isinf(weights), torch.ones_like(weights), weights)
            max_weights = temp_weights.max(dim=1, keepdim=True)[0]
            weights = torch.where(torch.isinf(weights), torch.ones_like(weights) * max_weights, weights)
        elif self.weight_type == "Uniform":
            weights = torch.ones(shape[0], shape[1] - int(self.no_bg))
        else:
            raise ValueError("Class weighting type {} does not exists!".format(self.weight_type))
        weights = weights / weights.max()
        # print(weights)
        weights = weights.to(source.device)

        intersection = (source_flat * target_flat).sum(2)
        scores = (2.0 * (intersection.float()) + self.eps) / (
            (source_volume.float() + target_volume.float()) + 2 * self.eps
        )

        return 1 - (weights * scores).sum() / weights.sum()


class GeneralizedDiceLoss(nn.Module):
    def initialize(self, class_num, weight=None):
        self.class_num = class_num
        if weight is None:
            self.weight = torch.ones(class_num, 1)
        else:
            self.weight = weight

        self.weight = torch.squeeze(self.weight)

    def forward(self, input, target, inst_weights=None, train=None):
        """
        input is a torch variable of size BatchxnclassesxHxWxD representing log probabilities for each class
        target is a Bx....   range 0,1....N_label
        """
        in_sz = input.size()
        from functools import reduce

        extra_dim = reduce(lambda x, y: x * y, in_sz[2:])
        targ_one_hot = torch.zeros(in_sz[0], in_sz[1], extra_dim).cuda()
        targ_one_hot.scatter_(1, target.view(in_sz[0], 1, extra_dim), 1.0)
        target = targ_one_hot.view(in_sz).contiguous()
        probs = F.softmax(input, dim=1)
        num = probs * target
        num = num.view(num.shape[0], num.shape[1], -1)
        num = torch.sum(num, dim=2)  # batch x ch

        den1 = probs
        den1 = den1.view(den1.shape[0], den1.shape[1], -1)
        den1 = torch.sum(den1, dim=2)  # batch x ch

        den2 = target
        den2 = den1.view(den2.shape[0], den2.shape[1], -1)
        den2 = torch.sum(den2, dim=2)  # batch x ch
        # print("den1:{}".format(sum(sum(den1))))
        # print("den2:{}".format(sum(sum(den2/den1))))
        weights = self.weight.expand_as(den1)

        dice = 2 * (torch.sum(weights * num, dim=1) / torch.sum(weights * (den1 + den2), dim=1))
        dice_eso = dice
        # dice_eso = dice[:, 1:]  # we ignore bg dice val, and take the fg
        dice_total = -1 * torch.sum(dice_eso) / dice_eso.size(0)  # divide by batch_sz

        return dice_total


class TverskyLoss(nn.Module):
    def initialize(self, class_num, weight=None, alpha=0.5, beta=0.5):
        self.class_num = class_num
        if weight is None:
            self.weight = torch.ones(class_num, 1) / self.class_num
        else:
            self.weight = weight

        self.weight = torch.squeeze(self.weight)
        self.alpha = alpha
        self.beta = beta
        print("the weight of Tversky loss is  {}".format(weight))

    def forward(self, input, target, inst_weights=None, train=None):
        """
        input is a torch variable of size BatchxnclassesxHxWxD representing log probabilities for each class
        target is a Bx....   range 0,1....N_label
        """
        in_sz = input.size()
        from functools import reduce

        extra_dim = reduce(lambda x, y: x * y, in_sz[2:])
        targ_one_hot = torch.zeros(in_sz[0], in_sz[1], extra_dim).cuda()
        targ_one_hot.scatter_(1, target.view(in_sz[0], 1, extra_dim), 1.0)
        target = targ_one_hot.view(in_sz).contiguous()
        probs = F.softmax(input, dim=1)
        num = probs * target
        num = num.view(num.shape[0], num.shape[1], -1)
        num = torch.sum(num, dim=2)

        den1 = probs * (1 - target)
        den1 = den1.view(den1.shape[0], den1.shape[1], -1)
        den1 = torch.sum(den1, dim=2)

        den2 = (1 - probs) * target
        den2 = den1.view(den2.shape[0], den2.shape[1], -1)
        den2 = torch.sum(den2, dim=2)
        # print("den1:{}".format(sum(sum(den1))))
        # print("den2:{}".format(sum(sum(den2/den1))))

        dice = 2 * (num / (num + self.alpha * den1 + self.beta * den2))
        dice = self.weight.expand_as(dice) * dice

        dice_eso = dice
        # dice_eso = dice[:, 1:]  # we ignore bg dice val, and take the fg

        dice_total = -1 * torch.sum(dice_eso) / dice_eso.size(0)  # divide by batch_sz

        return dice_total


class CrossEntropyLoss(nn.Module):
    def __init__(self, opt, imd_weight=None):
        # To Do,  add dynamic weight
        super(CrossEntropyLoss, self).__init__()
        no_bg = opt[("no_bg", False, "exclude background")]
        weighted = opt[("weighted", False, "  weighted the class")]
        reduced = opt[("reduced", True, "  reduced the class")]
        self.mask = None  # opt[('mask',None, 'masked other label')]
        class_num = opt["class_num"]

        if no_bg:
            self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        if weighted:
            class_weight = opt["class_weight"] if imd_weight is None else imd_weight
            if class_weight is not None and not (len(class_weight) < class_num):
                self.loss_fn = nn.CrossEntropyLoss(weight=class_weight, reduce=reduced)
                self.mask = None
            else:  # this is the case for using random mask, the class weight here refers to the label need be masked
                self.mask = class_weight
                print("the current mask is {}".format(self.mask))
                self.loss_fn = nn.CrossEntropyLoss()
        else:
            self.loss_fn = nn.CrossEntropyLoss(reduce=reduced)
        self.n_class = class_num

    def forward(self, input, gt, inst_weights=None, train=False):
        """
        :param inputs: Bxn_classxXxYxZ
        :param targets: Bx.....  , range(0,n_class)
        :return:
        """
        if self.mask is not None and train:
            for m in self.mask:
                gt[gt == m] = 0
        if len(input.shape) == 5:
            output_flat = input.permute(0, 2, 3, 4, 1).contiguous().view(-1, self.n_class)
        else:
            output_flat = input
        truths_flat = gt.view(-1)
        if inst_weights is None:
            return self.loss_fn(output_flat, truths_flat)
        else:
            return torch.mean(inst_weights.view(-1) * self.loss_fn(output_flat, truths_flat))


class GradLoss(nn.Module):
    """
    N-D gradient loss.
    """

    def __init__(self, penalty="l2", loss_mult=None):
        super(GradLoss, self).__init__()
        self.penalty = penalty
        self.loss_mult = loss_mult

    def forward(self, y_pred, mask=None):
        dy = torch.abs(y_pred[:, :, 1:, :, :] - y_pred[:, :, :-1, :, :])
        dx = torch.abs(y_pred[:, :, :, 1:, :] - y_pred[:, :, :, :-1, :])
        dz = torch.abs(y_pred[:, :, :, :, 1:] - y_pred[:, :, :, :, :-1])

        if self.penalty == "l2":
            dy = dy * dy
            dx = dx * dx
            dz = dz * dz

        if mask is not None and self.loss_mult is not None:
            maskToMultiply = torch.ones_like(mask) + (mask * self.loss_mult)
            dy = dy * maskToMultiply[:, :, 1:, :, :]
            dx = dx * maskToMultiply[:, :, :, 1:, :]
            dz = dz * maskToMultiply[:, :, :, :, 1:]

        d = torch.mean(dx) + torch.mean(dy) + torch.mean(dz)
        grad = d / 3.0

        return grad


class DummyLoss(nn.Module):
    def __init__(self):
        super(DummyLoss, self).__init__()

    def forward(self, *args):
        return torch.tensor(1.0)


class BendingEnergyLoss(nn.Module):
    """
    regularization loss of bending energy of a 3d deformation field
    """

    def __init__(self, norm="L2", spacing=(1, 1, 1), normalize=True):
        super(BendingEnergyLoss, self).__init__()
        self.norm = norm
        self.spacing = torch.tensor(spacing).float()
        self.normalize = normalize
        if self.normalize:
            self.spacing /= self.spacing.min()

    def forward(self, input):
        """
        :param norm: 'L1' or 'L2'
        :param input: Nx3xDxHxW
        :return:
        """
        self.spacing = self.spacing.to(input.device)
        spatial_dims = torch.tensor(input.shape[2:]).float().to(input.device)
        if self.normalize:
            spatial_dims /= spatial_dims.min()

        # according to
        # f''(x) = [f(x+h) + f(x-h) - 2f(x)] / h^2
        # f_{x, y}(x, y) = [df(x+h, y+k) + df(x-h, y-k) - df(x+h, y-k) - df(x-h, y+k)] / 2hk

        ddx = torch.abs(
            input[:, :, 2:, 1:-1, 1:-1] + input[:, :, :-2, 1:-1, 1:-1] - 2 * input[:, :, 1:-1, 1:-1, 1:-1]
        ).view(input.shape[0], input.shape[1], -1)

        ddy = torch.abs(
            input[:, :, 1:-1, 2:, 1:-1] + input[:, :, 1:-1, :-2, 1:-1] - 2 * input[:, :, 1:-1, 1:-1, 1:-1]
        ).view(input.shape[0], input.shape[1], -1)

        ddz = torch.abs(
            input[:, :, 1:-1, 1:-1, 2:] + input[:, :, 1:-1, 1:-1, :-2] - 2 * input[:, :, 1:-1, 1:-1, 1:-1]
        ).view(input.shape[0], input.shape[1], -1)

        dxdy = torch.abs(
            input[:, :, 2:, 2:, 1:-1]
            + input[:, :, :-2, :-2, 1:-1]
            - input[:, :, 2:, :-2, 1:-1]
            - input[:, :, :-2, 2:, 1:-1]
        ).view(input.shape[0], input.shape[1], -1)

        dydz = torch.abs(
            input[:, :, 1:-1, 2:, 2:]
            + input[:, :, 1:-1, :-2, :-2]
            - input[:, :, 1:-1, 2:, :-2]
            - input[:, :, 1:-1, :-2, 2:]
        ).view(input.shape[0], input.shape[1], -1)

        dxdz = torch.abs(
            input[:, :, 2:, 1:-1, 2:]
            + input[:, :, :-2, 1:-1, :-2]
            - input[:, :, 2:, 1:-1, :-2]
            - input[:, :, :-2, 1:-1, 2:]
        ).view(input.shape[0], input.shape[1], -1)

        if self.norm == "L2":
            ddx = (ddx**2).mean(2) * (spatial_dims * self.spacing / (self.spacing[0] ** 2)) ** 2
            ddy = (ddy**2).mean(2) * (spatial_dims * self.spacing / (self.spacing[1] ** 2)) ** 2
            ddz = (ddz**2).mean(2) * (spatial_dims * self.spacing / (self.spacing[2] ** 2)) ** 2
            dxdy = (dxdy**2).mean(2) * (spatial_dims * self.spacing / (self.spacing[0] * self.spacing[1])) ** 2
            dydz = (dydz**2).mean(2) * (spatial_dims * self.spacing / (self.spacing[1] * self.spacing[2])) ** 2
            dxdz = (dxdz**2).mean(2) * (spatial_dims * self.spacing / (self.spacing[2] * self.spacing[0])) ** 2

        d = (ddx.mean() + ddy.mean() + ddz.mean() + 2 * dxdy.mean() + 2 * dydz.mean() + 2 * dxdz.mean()) / 9.0
        return d


class ForegroundInverseConsistencyLoss(nn.Module):
    """Bidirectional Huber penalty on valid foreground composition norms in mm."""

    def __init__(self, spacing, delta_mm=1.0):
        super().__init__()
        if not isinstance(spacing, (list, tuple)) or len(spacing) != 3 or any(not np.isfinite(value) or value <= 0 for value in spacing):
            raise ValueError("Inverse-consistency spacing must contain three positive finite values")
        if not np.isfinite(delta_mm) or delta_mm <= 0:
            raise ValueError("delta_mm must be finite and positive")
        self.spacing = tuple(spacing)
        self.delta_mm = delta_mm

    def forward(self, pos_flow, neg_flow, subject_foreground, atlas_foreground):
        if pos_flow.shape != neg_flow.shape or pos_flow.ndim != 5 or pos_flow.shape[1] != 3:
            raise ValueError("Inverse-consistency flows must have matching (B,3,X,Y,Z) shapes")
        if min(pos_flow.shape[2:]) < 2:
            raise ValueError("Inverse-consistency grids require at least two points per axis")
        dtype = torch.float64 if pos_flow.dtype == torch.float64 else torch.float32
        positive, negative = pos_flow.to(dtype), neg_flow.to(dtype)
        axes = [torch.linspace(-1, 1, size, device=positive.device, dtype=dtype) for size in positive.shape[2:]]
        identity = torch.stack(torch.meshgrid(*axes, indexing="ij"))[None]
        scale = positive.new_tensor([
            (size - 1) * spacing / 2 for size, spacing in zip(positive.shape[2:], self.spacing)
        ])[None, :, None, None, None]
        losses = []
        for first, second, foreground in (
            (positive, negative, subject_foreground), (negative, positive, atlas_foreground),
        ):
            grid = identity + first
            with torch.no_grad():
                valid = (grid.abs() <= 1).all(dim=1, keepdim=True)
                valid = valid & foreground.detach().bool().reshape_as(valid)
            sampled = F.grid_sample(
                second, grid.movedim(1, -1).flip(-1),
                mode="bilinear", padding_mode="zeros", align_corners=True,
            )
            norm = torch.linalg.vector_norm((first + sampled) * scale, dim=1, keepdim=True)
            penalty = torch.where(
                norm <= self.delta_mm, 0.5 * norm.square(),
                self.delta_mm * (norm - 0.5 * self.delta_mm),
            )
            numerator = torch.where(valid, penalty, 0).flatten(1).sum(1)
            count = valid.flatten(1).sum(1)
            losses.append((numerator / count.clamp_min(1)).mean())
        return (losses[0] + losses[1]) / 2


class MissingCorrespondencesLoss(nn.Module):
    def __init__(self, transformer):
        super(MissingCorrespondencesLoss, self).__init__()
        self.transformer = transformer

    def forward(self, pos_flow, neg_flow):
        missingCorrespondences0 = torch.abs(atlas_utils.getMissingCorrespondence(pos_flow, neg_flow, self.transformer))
        missingCorrespondences1 = torch.abs(atlas_utils.getMissingCorrespondence(neg_flow, pos_flow, self.transformer))

        loss = (missingCorrespondences0.mean() + missingCorrespondences1.mean()) / 2.0
        return loss


class LaplaceOperator(nn.Module):
    """
    regularization loss of Laplace of a 3d velocity field
    """

    def __init__(self):
        super(LaplaceOperator, self).__init__()

    def forward(self, input):
        """
        :param norm: 'L1' or 'L2'
        :param input: Nx3xDxHxW
        :return:
        """

        # according to
        # f''(x) = [f(x+h) + f(x-h) - 2f(x)] / h^2
        # f_{x, y}(x, y) = [df(x+h, y+k) + df(x-h, y-k) - df(x+h, y-k) - df(x-h, y+k)] / 2hk

        input = F.pad(input, (1, 1, 1, 1, 1, 1), mode="replicate")

        ddx = input[:, :, 2:, 1:-1, 1:-1] + input[:, :, :-2, 1:-1, 1:-1] - 2 * input[:, :, 1:-1, 1:-1, 1:-1]

        ddy = input[:, :, 1:-1, 2:, 1:-1] + input[:, :, 1:-1, :-2, 1:-1] - 2 * input[:, :, 1:-1, 1:-1, 1:-1]

        ddz = input[:, :, 1:-1, 1:-1, 2:] + input[:, :, 1:-1, 1:-1, :-2] - 2 * input[:, :, 1:-1, 1:-1, 1:-1]

        return ddx + ddy + ddz


class LossFactory(object):
    lossMap = {
        "SSD": MSELoss,
        "MSE": MSELoss,
        "NCC": NCCLoss,
        "EncodedLabelDistance": EncodedLabelDistanceLoss,
        "NCC2": NCCLoss2,
        "LNCC": LNCCLoss,
        "LocalNCC": LocalNCCLoss,
        "BendingEnergy": BendingEnergyLoss,
        "GradLoss": GradLoss,
        "Dummy": DummyLoss,
        "DiceLossMultiClass": DiceLossMultiClass,
        "MultiClassSingleChannelDiceCalculator": MultiClassSingleChannelDiceCalculator,
        "MultiClassMultiChannelDiceCalculator": MultiClassMultiChannelDiceCalculator,
        "GeneralDice": GeneralizedDiceLoss,
        "MissingCorrespondences": MissingCorrespondencesLoss,
        "ForegroundInverseConsistency": ForegroundInverseConsistencyLoss,
        "JacobianLoss": JacobianLoss,
        "ForegroundJacobianLowerBound": ForegroundJacobianLowerBoundLoss,
        "VolumePreservationLoss": VolumePreservationLoss,
    }
