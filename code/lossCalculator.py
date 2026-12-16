"""
Created on Apr 28, 2023

@author: fechter
"""

from losses import LossFactory, EncodedLabelDistanceLoss, LocalNCCLoss, ForegroundInverseConsistencyLoss, ForegroundJacobianLowerBoundLoss
from imageTransformation import Transformation
import torch
from LossWrapper import LossWrapper


class LossCalculator:
    def __init__(self, config):
        self.transformer = Transformation()
        self.labelsAreEncodedDistances = bool(config.getParam("convertToDistanceMaps"))

        self.lossWrapper = LossWrapper()

        labelSimilarityFactor = config.getParam("labelSimilarityFactor")
        if labelSimilarityFactor is not None:
            self.lossWrapper.setLossFactor("labelSimilarityLoss", labelSimilarityFactor)

        labelSimilarityFactorAtlasSpace = config.getParam(
            "labelSimilarityFactorAtlasSpace"
        )
        if labelSimilarityFactorAtlasSpace is not None:
            self.lossWrapper.setLossFactor(
                "labelSimilarityLossAtlasSpace", labelSimilarityFactorAtlasSpace
            )

        sim_factor = config.getParam("similarityFactor")
        if sim_factor is not None and sim_factor != 0.0:
            similartiyLossName = config.getParam("similarityLoss")
            options = (config.getParam("localNCCOptions") or {}) if similartiyLossName == "LocalNCC" else {}
            self.similarityLoss = LossFactory.lossMap[similartiyLossName](**options)
            self.lossWrapper.setLossFactor("sim_loss", sim_factor)
        else:
            self.similarityLoss = LossFactory.lossMap["Dummy"]()

        diceLoss = config.getParam("labelLoss")
        if diceLoss is not None and diceLoss in LossFactory.lossMap:
            if diceLoss == "EncodedLabelDistance":
                if not config.getParam("convertToDistanceMaps"):
                    raise ValueError("EncodedLabelDistance requires convertToDistanceMaps=true")
                self.diceLoss = EncodedLabelDistanceLoss(
                    **(config.getParam("encodedLabelDistanceOptions") or {})
                )
            else:
                self.diceLoss = LossFactory.lossMap[diceLoss]()
            ignoreBackground = config.getParam("ignoreBackground")
            if ignoreBackground:
                upperThreshold = 0
                if config.getParam("maxDistanceForDistanceMaps") is not None:
                    upperThreshold = config.getParam("maxDistanceForDistanceMaps")
                self.diceLoss.setIgnoreBackground(ignoreBackground, 0, upperThreshold)
        else:
            self.diceLoss = LossFactory.lossMap["Dummy"]()

        reg_factor = config.getParam("regularizationFactor")
        if reg_factor is not None and reg_factor != 0.0:
            regularizationLossName = config.getParam("regularizationLoss")
            if regularizationLossName is None:
                regularizationLossName = "BendingEnergy"
            lossMultiplier = config.getParam("regularizationLossMultiplier")
            self.regularizationLoss = LossFactory.lossMap[regularizationLossName](
                loss_mult=lossMultiplier
            )
            self.lossWrapper.setLossFactor("reg_loss", reg_factor)
        else:
            self.regularizationLoss = LossFactory.lossMap["Dummy"]()

        imagePairSimilarityFactor = config.getParam("imagePairSimFactor")
        if imagePairSimilarityFactor is not None:
            self.lossWrapper.setLossFactor("pair_sim_loss", imagePairSimilarityFactor)

        imageSpaceLabelSimFactor = config.getParam("imageSpaceLabelSimFactor")
        if imageSpaceLabelSimFactor is not None:
            self.lossWrapper.setLossFactor(
                "imgSpaceLabelLoss", imageSpaceLabelSimFactor
            )

        atlasPairSimilarityFactor = config.getParam("atlasPairSimFactor")
        if atlasPairSimilarityFactor is not None:
            self.lossWrapper.setLossFactor(
                "atlas_pair_sim_loss", atlasPairSimilarityFactor
            )

        atlasSpaceLabelSimFactor = config.getParam("atlasSpaceLabelSimFactor")
        if atlasSpaceLabelSimFactor is not None:
            self.lossWrapper.setLossFactor(
                "atlasSpaceLabelLoss", atlasSpaceLabelSimFactor
            )

        smooth_factor = config.getParam("smoothingFactor")
        if smooth_factor is not None and smooth_factor != 0.0:
            self.smoothLoss = LossFactory.lossMap["GradLoss"](penalty="l2")
            self.lossWrapper.setLossFactor("smooth_loss", smooth_factor)
        else:
            self.smoothLoss = LossFactory.lossMap["Dummy"]

        defFieldInverseConsistencyLossFactor = config.getParam(
            "defDieldInverseConsistencyLossFactor"
        )
        if defFieldInverseConsistencyLossFactor is not None:
            self.lossWrapper.setLossFactor(
                "defFieldInverseConsistencyLoss", defFieldInverseConsistencyLossFactor
            )
            # self.defFieldInverseConsistencyLoss = LossFactory.lossMap["Dummy"]()
        # else:
        self.defFieldInverseConsistencyLoss = LossFactory.lossMap[
            "MissingCorrespondences"
        ](self.transformer)
        inverse_name = config.getParam("inverseConsistencyLoss")
        if inverse_name == "ForegroundInverseConsistency":
            self.defFieldInverseConsistencyLoss = ForegroundInverseConsistencyLoss(
                config.getParam("registrationGridSpacing"),
                **(config.getParam("inverseConsistencyOptions") or {}),
            )
        elif inverse_name not in (None, "MissingCorrespondences"):
            raise ValueError("Unknown inverseConsistencyLoss: " + str(inverse_name))

        jacobianLossFactor = config.getParam("jacobianLossFactor")
        if jacobianLossFactor is not None:
            self.lossWrapper.setLossFactor("jacobianLoss", jacobianLossFactor)
        registrationGridsize = config.getParam("registrationGridsize")
        self.defFieldJacobianLoss = LossFactory.lossMap["JacobianLoss"](
            registrationGridsize
        )
        jacobian_name = config.getParam("jacobianLoss")
        if jacobian_name == "ForegroundJacobianLowerBound":
            self.defFieldJacobianLoss = ForegroundJacobianLowerBoundLoss(
                **(config.getParam("jacobianLossOptions") or {})
            )
        elif jacobian_name not in (None, "JacobianLoss"):
            raise ValueError("Unknown jacobianLoss: " + str(jacobian_name))

        maximalDistanceForDitanceMaps = None
        if config.getParam("convertToDistanceMaps") is not None and config.getParam(
            "convertToDistanceMaps"
        ):
            maximalDistanceForDitanceMaps = config.getParam(
                "maxDistanceForDistanceMaps"
            )
        volumePreservationLossFactor = config.getParam("volumePreservationLossFactor")
        if volumePreservationLossFactor is not None:
            self.lossWrapper.setLossFactor(
                "volumePreservationLoss", volumePreservationLossFactor
            )
        self.volumePreservationLoss = LossFactory.lossMap["VolumePreservationLoss"](
            registrationGridsize, maximalDistanceForDitanceMaps
        )

    def _getDefomredImages(
        self,
        posDeformationField,
        neg_flow,
        images,
        meshes,
        paddMode="border",
        interpolationType="bilinear",
    ):
        if isinstance(images, list):
            sec_src_imgs = images[::-1]
        else:
            sec_src_imgs = torch.flip(images, dims=[0])
        negFlowAndMesh = self.transformer.combineMeshesAndFlowField(meshes, neg_flow)
        secNegFlowAndMesh = torch.flip(negFlowAndMesh, dims=[0])
        transforemdImageMeshToOtherImageSpace = self.transformer.sampleImage(
            secNegFlowAndMesh, posDeformationField
        )
        return self.transformer.sampleImage(
            sec_src_imgs,
            transforemdImageMeshToOtherImageSpace,
            paddMode=paddMode,
            interpolationType=interpolationType,
        )

    def _getDiceloss(self, label0, label1, mask=None):
        dscLoss = self.diceLoss(label0, label1, mask)
        return dscLoss

    @staticmethod
    def _reverseBatch(values):
        return values[::-1] if isinstance(values, list) else values.flip(0)

    def _getOtherSubjectGrid(self, meshes, neg_flow, posDeformationField):
        source_grid = self.transformer.combineMeshesAndFlowField(meshes, neg_flow)
        return self.transformer.sampleImage(self._reverseBatch(source_grid), posDeformationField)

    def _getImageSpaceSimilarityLoss(self, imgs0, imgs1, mask=None):
        imgSpaceSimLoss = self.similarityLoss(imgs0, imgs1, mask)
        if isinstance(self.similarityLoss, LocalNCCLoss):
            return imgSpaceSimLoss
        return imgSpaceSimLoss / imgs0.shape[0]

    def _intensityForegroundMask(self, atlasLabels, labels, meshes, atlas_grid):
        if not isinstance(self.similarityLoss, LocalNCCLoss) or not self.similarityLoss.foreground_mask:
            return None
        with torch.no_grad():
            source = self.transformer.sampleImage(atlasLabels, atlas_grid, interpolationType="nearest")
            target = self.transformer.sampleImage(labels, meshes, interpolationType="nearest")
            if self.labelsAreEncodedDistances:
                source, target = source.floor() - 1, target.floor() - 1
                return (source > 0) & (target > 0)
            if source.shape[1] > 1:
                return (source.argmax(1, keepdim=True) > 0) & (target.argmax(1, keepdim=True) > 0)
            raise ValueError("LocalNCC foreground masking requires encoded distance maps or one-hot labels")

    def getLoss(self):
        lossValues = self.getLosses()
        return sum(lossValues)

    def _inverseConsistencyLoss(self, pos_flow, neg_flow, labels, meshes, atlasLabels):
        if not isinstance(self.defFieldInverseConsistencyLoss, ForegroundInverseConsistencyLoss):
            return self.defFieldInverseConsistencyLoss(pos_flow, neg_flow)
        subject_foreground, atlas_foreground = self._fixedForegroundMasks(labels, meshes, atlasLabels)
        return self.defFieldInverseConsistencyLoss(pos_flow, neg_flow, subject_foreground, atlas_foreground)

    def _fixedForegroundMasks(self, labels, meshes, atlasLabels):
        with torch.no_grad():
            subject = self.transformer.sampleImage(labels, meshes, interpolationType="nearest")
            if self.labelsAreEncodedDistances:
                subject = subject.floor() - 1
                atlas = atlasLabels.floor() - 1
            elif subject.shape[1] > 1:
                subject = subject.argmax(1, keepdim=True)
                atlas = atlasLabels.argmax(1, keepdim=True)
            else:
                subject, atlas = subject, atlasLabels
            subject_foreground, atlas_foreground = subject > 0, atlas > 0
        return subject_foreground, atlas_foreground

    def _jacobianLoss(self, pos_flow, neg_flow, labels, meshes, atlasLabels):
        if not isinstance(self.defFieldJacobianLoss, ForegroundJacobianLowerBoundLoss):
            return self.defFieldJacobianLoss(pos_flow)
        foregrounds = self._fixedForegroundMasks(labels, meshes, atlasLabels)
        return self.defFieldJacobianLoss(pos_flow, neg_flow, *foregrounds)

    def calculateLoss(
        self,
        pos_flow,
        neg_flow,
        images,
        meshes,
        atlasImages,
        atlasMeshes,
        atlasLabels,
        labels,
    ):
        # Build sampling grids and warped tensors only when an active loss
        # needs them. Reuse tensors shared by multiple losses in this call.
        tensors = {}

        def get_tensor(name):
            if name not in tensors:
                tensors[name] = builders[name]()
            return tensors[name]

        builders = {
            "posDeformationFieldAtlas": lambda: (
                self.transformer.combineMeshesAndFlowField(atlasMeshes, pos_flow)
            ),
            "posDeformationField": lambda: (
                self.transformer.getDeformationField(pos_flow)
            ),
            "negDeformationFieldImages": lambda: (
                self.transformer.combineMeshesAndFlowField(meshes, neg_flow)
            ),
            "warpedAtlas": lambda: self.transformer.sampleImage(
                atlasImages, get_tensor("posDeformationFieldAtlas")
            ),
            "warpedAtlasLabels": lambda: self.transformer.sampleImage(
                atlasLabels, get_tensor("posDeformationFieldAtlas")
            ),
            "warpedLabels": lambda: self.transformer.sampleImage(
                labels, get_tensor("negDeformationFieldImages")
            ),
            "warpedImages": lambda: self.transformer.sampleImage(
                images, get_tensor("negDeformationFieldImages")
            ),
            "deformedImages": lambda: self._getDefomredImages(
                get_tensor("posDeformationField"), neg_flow, images, meshes
            ),
            "deformedLabels": lambda: self._getDefomredImages(
                get_tensor("posDeformationField"), neg_flow, labels, meshes
            ),
            "sampledImages": lambda: self.transformer.sampleImage(images, meshes),
            "intensityForegroundMask": lambda: self._intensityForegroundMask(
                atlasLabels, labels, meshes, get_tensor("posDeformationFieldAtlas")
            ),
            "sampledLabels": lambda: self.transformer.sampleImage(
                labels, meshes, interpolationType="nearest"
            ),
        }

        zero = pos_flow.new_zeros(())

        encoded_builders = {}
        if isinstance(self.diceLoss, EncodedLabelDistanceLoss):
            encoded_builders = {
                "labelSimilarityLoss": lambda: self.diceLoss(
                    atlasLabels, labels,
                    source_grid=get_tensor("posDeformationFieldAtlas"), target_grid=meshes,
                    source_base_grid=atlasMeshes, target_base_grid=meshes,
                ),
                "labelSimilarityLossAtlasSpace": lambda: self.diceLoss(
                    labels, atlasLabels, source_grid=get_tensor("negDeformationFieldImages"),
                    source_base_grid=meshes,
                ),
                "imgSpaceLabelLoss": lambda: self.diceLoss(
                    self._reverseBatch(labels), labels,
                    source_grid=self._getOtherSubjectGrid(
                        meshes, neg_flow, get_tensor("posDeformationField")
                    ), target_grid=meshes,
                    source_base_grid=self._reverseBatch(meshes), target_base_grid=meshes,
                ),
                "atlasSpaceLabelLoss": lambda: self.diceLoss(
                    labels[:half], labels[half:],
                    source_grid=get_tensor("negDeformationFieldImages")[:half],
                    target_grid=get_tensor("negDeformationFieldImages")[half:],
                    source_base_grid=meshes[:half], target_base_grid=meshes[half:],
                ),
            }

        def set_active_loss(name, calculate):
            if self.lossWrapper.getLossFactor(name) != 0.0:
                value = encoded_builders.get(name, calculate)()
            else:
                value = zero
            self.lossWrapper.setLoss(name, value)

        set_active_loss("reg_loss", lambda: self.regularizationLoss(pos_flow))

        set_active_loss(
            "volumePreservationLoss",
            lambda: self.volumePreservationLoss(pos_flow, atlasLabels)[0],
        )

        set_active_loss(
            "sim_loss",
            lambda: self._getImageSpaceSimilarityLoss(
                get_tensor("warpedAtlas"), get_tensor("sampledImages"),
                get_tensor("intensityForegroundMask"),
            ),
        )

        set_active_loss(
            "labelSimilarityLoss",
            lambda: self._getDiceloss(
                get_tensor("sampledLabels"), get_tensor("warpedAtlasLabels")
            ),
        )

        set_active_loss(
            "labelSimilarityLossAtlasSpace",
            lambda: self._getDiceloss(atlasLabels, get_tensor("warpedLabels")),
        )

        set_active_loss(
            "pair_sim_loss",
            lambda: self._getImageSpaceSimilarityLoss(
                get_tensor("deformedImages"), get_tensor("sampledImages")
            ),
        )

        set_active_loss(
            "imgSpaceLabelLoss",
            lambda: self._getDiceloss(
                get_tensor("sampledLabels"), get_tensor("deformedLabels")
            ),
        )

        batch_size = meshes.shape[0]
        if batch_size % 2 == 0:
            half = batch_size // 2
            set_active_loss(
                "atlas_pair_sim_loss",
                lambda: self._getImageSpaceSimilarityLoss(
                    get_tensor("warpedImages")[:half],
                    get_tensor("warpedImages")[half:],
                ),
            )
            set_active_loss(
                "atlasSpaceLabelLoss",
                lambda: self._getDiceloss(
                    get_tensor("warpedLabels")[:half],
                    get_tensor("warpedLabels")[half:],
                ),
            )
        else:
            self.lossWrapper.setLoss("atlas_pair_sim_loss", zero)
            self.lossWrapper.setLoss("atlasSpaceLabelLoss", zero)

        set_active_loss(
            "defFieldInverseConsistencyLoss",
            lambda: self._inverseConsistencyLoss(pos_flow, neg_flow, labels, meshes, atlasLabels),
        )
        set_active_loss(
            "jacobianLoss",
            lambda: self._jacobianLoss(pos_flow, neg_flow, labels, meshes, atlasLabels),
        )

        # Break the get_tensor -> builders -> lambdas -> get_tensor cycle.
        # Autograd retains tensors required by the stored active losses.
        builders.clear()
        encoded_builders.clear()
        tensors.clear()

    def getLosses(self):
        return self.lossWrapper

    def getDiceLosses(self, pos_flow, neg_flow, labels, meshes):
        if isinstance(self.diceLoss, EncodedLabelDistanceLoss):
            pos_grid = self.transformer.getDeformationField(pos_flow)
            neg_grid = self.transformer.combineMeshesAndFlowField(meshes, neg_flow)
            image_loss = self.diceLoss(
                self._reverseBatch(labels), labels,
                source_grid=self._getOtherSubjectGrid(meshes, neg_flow, pos_grid),
                target_grid=meshes,
                source_base_grid=self._reverseBatch(meshes), target_base_grid=meshes,
            )
            half = len(labels) // 2
            atlas_loss = pos_flow.new_zeros(())
            if len(labels) % 2 == 0:
                atlas_loss = self.diceLoss(
                    labels[:half], labels[half:], source_grid=neg_grid[:half], target_grid=neg_grid[half:],
                    source_base_grid=meshes[:half], target_base_grid=meshes[half:],
                )
            return image_loss, atlas_loss

        sampledLabels = self.transformer.sampleImage(
            labels, meshes, interpolationType="nearest"
        )

        posDeformationField = self.transformer.getDeformationField(pos_flow)
        negDeformationFieldImages = self.transformer.combineMeshesAndFlowField(
            meshes, neg_flow
        )

        deformedLabels = self._getDefomredImages(
            posDeformationField, neg_flow, labels, meshes
        )
        imgSpaceDiceloss = self._getDiceloss(deformedLabels, sampledLabels)

        warpedLabels = self.transformer.sampleImage(labels, negDeformationFieldImages)
        batch_size = labels.shape[0]
        atlasSpaceDiceLoss = self._getDiceloss(
            warpedLabels[: int(batch_size / 2)], warpedLabels[int(batch_size / 2) :]
        )

        return imgSpaceDiceloss, atlasSpaceDiceLoss
