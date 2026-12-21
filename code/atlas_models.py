import logging
import math

import torch.nn as nn
import torch
import torch.nn.functional as F
from atlas_utils import *
import imageTransformation
from EncoderBrick import EncoderBrick
from DecoderBrick import DecoderBrick
from SelfSupervisionBrick import SelfSupervisionBrick
from numpy import power


class ScalingAndSquaring(nn.Module):
    def __init__(self, num_steps=0):
        super(ScalingAndSquaring, self).__init__()
        self.set_num_steps(num_steps)
        self.bilinear = imageTransformation.Transformation()
        self.velocity_repair = None

    def set_num_steps(self, num_steps):
        """Update the composition count and initial velocity scale together."""
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 0:
            raise ValueError("scalingAndSquaringIterations must be a nonnegative integer")
        self.num_steps = num_steps
        self.scale = 2.0 ** (-num_steps)

    def set_velocity_repair(self, enabled, *, min_determinant=0.0001,
                            retry_scales=(0.9, 0.8, 0.7, 0.6, 0.5),
                            strategy="global_scale", smoothing_sigmas=(0.75, 1.5, 2.5),
                            mask_radius=2, max_iterations=8):
        if not isinstance(enabled, bool):
            raise ValueError("velocityRepair must be true or false")
        if not enabled:
            self.velocity_repair = None
            return
        if type(min_determinant) not in (int, float) or not 0 < min_determinant < 1:
            raise ValueError("velocityRepairOptions.min_determinant must be in (0, 1)")
        if strategy not in ("global_scale", "local_smoothing", "local_then_global"):
            raise ValueError("velocityRepairOptions.strategy must be global_scale, local_smoothing, or local_then_global")
        if (not isinstance(retry_scales, (list, tuple)) or not retry_scales
                or any(type(scale) not in (int, float) or not 0 < scale < 1 for scale in retry_scales)
                or any(first <= second for first, second in zip(retry_scales, retry_scales[1:]))):
            raise ValueError("velocityRepairOptions.retry_scales must be decreasing values in (0, 1)")
        if (not isinstance(smoothing_sigmas, (list, tuple)) or not smoothing_sigmas
                or any(type(sigma) not in (int, float) or not 0 < sigma < math.inf for sigma in smoothing_sigmas)
                or any(first >= second for first, second in zip(smoothing_sigmas, smoothing_sigmas[1:]))):
            raise ValueError("velocityRepairOptions.smoothing_sigmas must be increasing positive finite values")
        if type(mask_radius) is not int or mask_radius < 1:
            raise ValueError("velocityRepairOptions.mask_radius must be a positive integer")
        if type(max_iterations) is not int or max_iterations < 1:
            raise ValueError("velocityRepairOptions.max_iterations must be a positive integer")
        self.velocity_repair = dict(min_determinant=min_determinant, retry_scales=tuple(retry_scales),
                                    strategy=strategy, smoothing_sigmas=tuple(smoothing_sigmas),
                                    mask_radius=mask_radius, max_iterations=max_iterations)

    def forward(self, flow):
        if not self.training and self.velocity_repair is not None:
            return self._integrate_with_repair(flow)
        return self._integrate(flow)

    def _integrate(self, flow):
        pos_flow = flow * self.scale
        neg_flow = -flow * self.scale
        for _ in range(self.num_steps):
            pos_deform_field = self.bilinear.getDeformationField(pos_flow)
            neg_deform_field = self.bilinear.getDeformationField(neg_flow)
            pos_flow_1 = self.bilinear.sampleImage(pos_flow, pos_deform_field, paddMode="zeros")
            neg_flow_1 = self.bilinear.sampleImage(neg_flow, neg_deform_field, paddMode="zeros")
            pos_flow = pos_flow_1 + pos_flow
            neg_flow = neg_flow_1 + neg_flow

        return pos_flow, neg_flow

    @staticmethod
    def _gaussian_smooth(field, sigma):
        radius = math.ceil(3 * sigma)
        offsets = torch.arange(-radius, radius + 1, dtype=field.dtype, device=field.device)
        kernel = torch.exp(-0.5 * (offsets / sigma).square())
        kernel = kernel / kernel.sum()
        channels = field.shape[1]
        for axis in range(3):
            shape = [1, 1, 1]
            shape[axis] = kernel.numel()
            weights = kernel.reshape(1, 1, *shape).expand(channels, 1, *shape).contiguous()
            padding = [0] * 6
            padding[2 * (2 - axis):2 * (2 - axis) + 2] = [radius, radius]
            field = F.conv3d(F.pad(field, padding, mode="replicate"), weights, groups=channels)
        return field

    def _smooth_around_violations(self, velocity, failed, sigma):
        radius = self.velocity_repair["mask_radius"]
        expanded = F.max_pool3d(failed.to(velocity.dtype), 2 * radius + 1, stride=1, padding=radius)
        blend = self._gaussian_smooth(expanded, 1.0).clamp_(0, 1)
        return velocity.lerp(self._gaussian_smooth(velocity, sigma), blend)

    def _repair_case(self, velocity, failed, failed_voxels):
        options = self.velocity_repair
        strategy = options["strategy"]
        if strategy != "global_scale":
            sigmas = options["smoothing_sigmas"]
            candidate = velocity
            for iteration in range(options["max_iterations"]):
                sigma = sigmas[min(iteration, len(sigmas) - 1)]
                candidate = self._smooth_around_violations(candidate, failed, sigma)
                positive, negative = self._integrate(candidate)
                failed = failed_voxels(positive, negative)
                if not failed.any():
                    return positive, negative, f"local smoothing sigma {sigma:g} voxels after {iteration + 1} pass(es)"
        if strategy != "local_smoothing":
            for scale in options["retry_scales"]:
                positive, negative = self._integrate(velocity * scale)
                if not failed_voxels(positive, negative).any():
                    return positive, negative, f"scale {scale:g}"
        return None

    @torch.no_grad()
    def _integrate_with_repair(self, flow):
        min_determinant = self.velocity_repair["min_determinant"]
        if min(flow.shape[2:]) < 3:
            raise ValueError("Velocity repair needs at least three voxels along each axis")
        spacing = tuple(2.0 / (size - 1) for size in flow.shape[2:])

        def violations(displacement):
            determinant = jacobianDeterminant(displacement, spacing)
            return (~torch.isfinite(displacement).all(dim=1, keepdim=True)
                    | ~torch.isfinite(determinant) | (determinant < min_determinant))

        def failed_voxels(positive, negative):
            return violations(positive) | violations(negative)

        pos_flow, neg_flow = self._integrate(flow)
        accepted = []
        for case_index in range(flow.shape[0]):
            case = slice(case_index, case_index + 1)
            failed = failed_voxels(pos_flow[case], neg_flow[case])
            if not failed.any():
                accepted.append(case_index)
                continue
            if not torch.isfinite(flow[case]).all():
                continue
            repaired = self._repair_case(flow[case], failed, failed_voxels)
            if repaired is not None:
                pos_flow[case], neg_flow[case], description = repaired
                accepted.append(case_index)
                logging.warning("Velocity repair accepted %s for batch item %d", description, case_index)
        if len(accepted) == flow.shape[0]:
            return pos_flow, neg_flow, accepted
        return pos_flow[accepted], neg_flow[accepted], accepted


dim = 3
Conv = nn.Conv2d if dim == 2 else nn.Conv3d
MaxPool = nn.MaxPool2d if dim == 2 else nn.MaxPool3d
ConvTranspose = nn.ConvTranspose2d if dim == 2 else nn.ConvTranspose3d
BatchNorm = nn.BatchNorm2d if dim == 2 else nn.BatchNorm3d
conv = F.conv2d if dim == 2 else F.conv3d


class conv_bn_rel(nn.Module):
    """
    conv + bn (optional) + relu

    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        active_unit="relu",
        same_padding=False,
        bn=False,
        reverse=False,
        group=1,
        dilation=1,
    ):
        super(conv_bn_rel, self).__init__()
        padding = int((kernel_size - 1) / 2) if same_padding else 0
        if not reverse:
            self.conv = Conv(
                in_channels, out_channels, kernel_size, stride, padding=padding, groups=group, dilation=dilation
            )
        else:
            self.conv = ConvTranspose(
                in_channels, out_channels, kernel_size, stride, padding=padding, groups=group, dilation=dilation
            )

        self.bn = BatchNorm(out_channels) if bn else None  # , eps=0.0001, momentum=0, affine=True
        if active_unit == "relu":
            self.active_unit = nn.ReLU(inplace=True)
        elif active_unit == "elu":
            self.active_unit = nn.ELU(inplace=True)
        elif active_unit == "leaky_relu":
            self.active_unit = nn.LeakyReLU(inplace=True)
        else:
            self.active_unit = None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.active_unit is not None:
            x = self.active_unit(x)
        return x


class FcRel(nn.Module):
    """
    fc+ relu(option)
    """

    def __init__(self, in_features, out_features, active_unit="relu"):
        super(FcRel, self).__init__()
        self.fc = nn.Linear(in_features, out_features)
        if active_unit == "relu":
            self.active_unit = nn.ReLU(inplace=True)
        elif active_unit == "elu":
            self.active_unit = nn.ELU(inplace=True)
        else:
            self.active_unit = None

    def forward(self, x):
        x = self.fc(x)
        if self.active_unit is not None:
            x = self.active_unit(x)
        return x


class Dummy(nn.Module):
    def __init__(self):
        super(Dummy, self).__init__()
        self.x = torch.nn.Parameter(torch.randn([1]))

    def forward(self, x):
        xShape = list(x.shape)
        pos_flow = torch.zeros([xShape[0], 3] + xShape[2:], device=x.device)
        neg_flow = torch.zeros([xShape[0], 3] + xShape[2:], device=x.device)
        return pos_flow, neg_flow

    def getShapeForModel(self, shape):
        return torch.tensor(shape)


class SVF_resid(nn.Module):
    def __init__(
        self,
        bn=False,
        scaleSquare=7,
    ):
        super(SVF_resid, self).__init__()
        self.imageSizeModuloVal = 16

        self.scaleAndSquare = ScalingAndSquaring(scaleSquare)

        self.down_path_1 = conv_bn_rel(2, 16, 3, stride=1, active_unit="relu", same_padding=True, bn=False, group=2)
        self.down_path_2_1 = conv_bn_rel(16, 32, 2, stride=2, active_unit="relu", same_padding=False, bn=False, group=2)
        self.down_path_2_2 = conv_bn_rel(32, 32, 3, stride=1, active_unit="relu", same_padding=True, bn=False, group=2)
        self.down_path_2_3 = conv_bn_rel(32, 32, 3, stride=1, active_unit="relu", same_padding=True, bn=bn)
        self.down_path_4_1 = conv_bn_rel(32, 64, 2, stride=2, active_unit="relu", same_padding=False, bn=bn)
        self.down_path_4_2 = conv_bn_rel(64, 64, 3, stride=1, active_unit="relu", same_padding=True, bn=bn)
        self.down_path_4_3 = conv_bn_rel(64, 64, 3, stride=1, active_unit="relu", same_padding=True, bn=bn)
        self.down_path_8_1 = conv_bn_rel(64, 128, 2, stride=2, active_unit="relu", same_padding=False, bn=bn)
        self.down_path_8_2 = conv_bn_rel(128, 128, 3, stride=1, active_unit="relu", same_padding=True, bn=bn)
        self.down_path_8_3 = conv_bn_rel(128, 128, 3, stride=1, active_unit="relu", same_padding=True, bn=bn)
        self.down_path_16_1 = conv_bn_rel(128, 256, 2, stride=2, active_unit="relu", same_padding=False, bn=bn)
        self.down_path_16_2 = conv_bn_rel(256, 256, 3, stride=1, active_unit="relu", same_padding=True, bn=bn)

        # output_size = strides * (input_size-1) + kernel_size - 2*padding
        self.up_path_8_1 = conv_bn_rel(
            256, 128, 2, stride=2, active_unit="leaky_relu", same_padding=False, bn=bn, reverse=True
        )
        self.up_path_8_2 = conv_bn_rel(128 + 128, 128, 3, stride=1, active_unit="leaky_relu", same_padding=True, bn=bn)
        self.up_path_8_3 = conv_bn_rel(128, 128, 3, stride=1, active_unit="leaky_relu", same_padding=True, bn=bn)
        self.up_path_4_1 = conv_bn_rel(
            128, 64, 2, stride=2, active_unit="leaky_relu", same_padding=False, bn=bn, reverse=True
        )
        self.up_path_4_2 = conv_bn_rel(64 + 64, 32, 3, stride=1, active_unit="leaky_relu", same_padding=True, bn=bn)
        self.up_path_4_3 = conv_bn_rel(32, 32, 3, stride=1, active_unit="leaky_relu", same_padding=True, bn=bn)
        self.up_path_2_1 = conv_bn_rel(
            32, 32, 2, stride=2, active_unit="leaky_relu", same_padding=False, bn=bn, reverse=True
        )

        self.up_path_2_2 = conv_bn_rel(32 + 32, 16, 3, stride=1, active_unit="None", same_padding=True)
        self.up_path_2_3 = conv_bn_rel(16, 16, 3, stride=1, active_unit="None", same_padding=True)
        self.up_path_1_1 = conv_bn_rel(16, 16, 2, stride=2, active_unit="None", same_padding=False, bn=bn, reverse=True)
        self.up_path_1_2 = conv_bn_rel(16, 3, 3, stride=1, active_unit="None", same_padding=True)

        self.weights_init()

    def getShapeForModel(self, shape):
        shape = torch.tensor(shape)
        remainderVals = torch.remainder(shape, self.imageSizeModuloVal)
        newShape = shape + ((self.imageSizeModuloVal - remainderVals) * ((remainderVals != 0.0)))
        return newShape

    def weights_init(self):
        for m in self.modules():
            classname = m.__class__.__name__
            if classname.find("Conv") != -1:
                if not m.weight is None:
                    nn.init.xavier_normal_(m.weight.data)
                if not m.bias is None:
                    m.bias.data.zero_()
            # elif classname.find("BatchNorm") != -1:
            #     nn.init.constant_(m.weight, 1)
            #     nn.init.constant_(m.bias, 0)

    def forward(self, x):
        d1 = self.down_path_1(x)
        d2_1 = self.down_path_2_1(d1)
        d2_2 = self.down_path_2_2(d2_1)
        d2_2 = d2_1 + d2_2
        d2_3 = self.down_path_2_3(d2_2)
        d2_3 = d2_2 + d2_3
        d4_1 = self.down_path_4_1(d2_3)
        d4_2 = self.down_path_4_2(d4_1)
        d4_2 = d4_1 + d4_2
        d4_3 = self.down_path_4_3(d4_2)
        d4_3 = d4_2 + d4_3
        d8_1 = self.down_path_8_1(d4_3)
        d8_2 = self.down_path_8_2(d8_1)
        d8_2 = d8_1 + d8_2
        d8_3 = self.down_path_8_3(d8_2)
        d8_3 = d8_2 + d8_3
        d16_1 = self.down_path_16_1(d8_3)
        d16_2 = self.down_path_16_2(d16_1)
        d16_2 = d16_1 + d16_2

        u8_1 = self.up_path_8_1(d16_2)
        u8_2 = self.up_path_8_2(torch.cat((d8_3, u8_1), 1))
        u8_3 = self.up_path_8_3(u8_2)
        u8_3 = u8_2 + u8_3
        u4_1 = self.up_path_4_1(u8_3)
        u4_2 = self.up_path_4_2(torch.cat((d4_3, u4_1), 1))
        u4_3 = self.up_path_4_3(u4_2)
        u4_3 = u4_2 + u4_3
        u2_1 = self.up_path_2_1(u4_3)
        u2_2 = self.up_path_2_2(torch.cat((d2_3, u2_1), 1))
        output = self.up_path_2_3(u2_2)

        flow = self.up_path_1_2(self.up_path_1_1(output))
        return self.scaleAndSquare(flow)


class UNet(nn.Module):
    def __init__(
        self,
        in_channels=2,
        bn=True,
        concatLayer=True,
        depth=5,
        numberOfFiltersFirstLayer=32,
        useDeepSelfSupervision=False,
        padImg=True,
        scaleSquare=7,
    ):
        super(UNet, self).__init__()

        if depth < 2:
            raise ValueError("minimum depth is 2")

        self.scaleAndSquare = ScalingAndSquaring(scaleSquare)

        self.useBatchNorm = bn
        self.concatLayer = concatLayer
        self.in_channels = in_channels
        self.useDeepSelfSupervision = useDeepSelfSupervision

        self.encoders = []
        self.decoders = []
        self.pools = []
        self.selfSupervisions = []

        self.depth = depth
        for i in range(self.depth):
            currentNumberOfInputChannels = self.in_channels if i == 0 else outputFilterNumber
            outputFilterNumber = numberOfFiltersFirstLayer * (2**i)
            self.encoders.append(
                EncoderBrick(
                    outputFilterNumber, currentNumberOfInputChannels, self.useBatchNorm, self.concatLayer, padImg
                )
            )
            if i < self.depth - 1:
                self.pools.append(nn.AvgPool3d(2, 2))
                self.decoders.append(
                    DecoderBrick(
                        outputFilterNumber, outputFilterNumber * 2, self.useBatchNorm, self.concatLayer, padImg
                    )
                )
            if self.useDeepSelfSupervision:
                self.selfSupervisions.append(SelfSupervisionBrick(in_channels, outputFilterNumber, i, padImg))

        if not self.useDeepSelfSupervision:
            self.selfSupervisions.append(SelfSupervisionBrick(in_channels, numberOfFiltersFirstLayer, 0, padImg))

        self.encoders = nn.ModuleList(self.encoders)
        self.decoders = nn.ModuleList(self.decoders)
        self.pools = nn.ModuleList(self.pools)
        self.selfSupervisions = nn.ModuleList(self.selfSupervisions)

        self.imageSizeModuloVal = 2 ** (self.depth - 1)

        self.receptiveFieldOffsets = [0] * (depth - 1)
        if not padImg:
            offsetBase = 2
            offsetCenter = 2
            for i in range(depth - 1):
                offsetCenter = offsetBase * offsetCenter
                offset = offsetCenter
                for j in range(i):
                    offset += 2 * power(offsetBase, 2 + j)
                self.receptiveFieldOffsets[i] = offset

        self.reset_params()

    def getShapeForModel(self, shape):
        shape = torch.tensor(shape)
        remainderVals = torch.remainder(shape, self.imageSizeModuloVal)
        newShape = shape + ((self.imageSizeModuloVal - remainderVals) * ((remainderVals != 0.0)))
        return newShape

    def forward(self, x):
        encoder_outs = []
        supervisionInputs = list(range(len(self.encoders)))  # python3
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            rFOffSet = self.receptiveFieldOffsets[self.depth - 2 - i]
            encoder_outs.append(
                x[
                    :,
                    :,
                    rFOffSet : x.shape[2] - rFOffSet,
                    rFOffSet : x.shape[3] - rFOffSet,
                    rFOffSet : x.shape[4] - rFOffSet,
                ]
            )
            if i < self.depth - 1:
                x = self.pools[i](x)
            else:
                supervisionInputs[i] = x

        for i in range(len(self.decoders) - 1, -1, -1):
            decoder = self.decoders[i]
            encOut = encoder_outs[i]
            x = decoder(x, encOut)
            supervisionInputs[i] = x

        outputFields = []
        for i in range(len(self.selfSupervisions) - 1, -1, -1):
            decOut = supervisionInputs[i]
            selfSupervision = self.selfSupervisions[i]
            outputFields.append(selfSupervision(decOut))

        x = torch.stack(outputFields)
        flow = torch.sum(x, dim=0)
        return self.scaleAndSquare(flow)

    def reset_params(self):
        for _, m in enumerate(self.modules()):
            if isinstance(m, nn.Conv3d):
                torch.nn.init.xavier_normal_(m.weight)
                torch.nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose3d):
                torch.nn.init.xavier_normal_(m.weight)
                torch.nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0)
