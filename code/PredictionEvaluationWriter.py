"""
Created on Jul 10, 2023

@author: fechter
"""
from pytorch_lightning.callbacks import Callback
import os

from imageTransformation import Transformation
import atlas_utils
import torchio as tio
import torch
import numpy as np
import csv
import SimpleITK as sitk


class PredictionEvaluationWriter(Callback):
    def __init__(self, config):
        # super().__init__(write_interval)
        self.output_dir = config.getParam("outputPath")
        self.csvDelimiter = config.getParam("csvDelimiter")

        if config.getParam("convertToDistanceMaps"):
            self.transformDistanceMaps = True
        else:
            self.transformDistanceMaps = False

        self.transformer = Transformation()
        _fileType = config.getParam("fileTypeToWrite")
        if _fileType is None:
            self.fileType = ".mha"  ##would prefer nrrd, but had difficulties with vector orientation in Slicer
        else:
            self.fileType = _fileType

        atlasLabelName = config.getParam("atlasLabel")
        atlasImageName = config.getParam("atlasImage")
        meshName = os.path.splitext(atlasImageName)[0] + "Mesh.pt"
        sampleMesh, _, _ = torch.load(meshName)
        sitkLabel = sitk.ReadImage(atlasLabelName, sitk.sitkInt64)
        self.atlasLabelImage = tio.LabelMap.from_sitk(sitkLabel)
        self.atlasLabelValues = torch.unique(
            self.atlasLabelImage[tio.DATA], sorted=True
        ).cpu().tolist()
        imgShape = list(sampleMesh.shape)
        imgShape[0] = 1
        imgShape = [1] + imgShape
        transformer = Transformation(imgShape)
        tmpImg = self.atlasLabelImage[tio.DATA].unsqueeze(0).type(torch.FloatTensor)
        self.atlasLabelImage = transformer.sampleImage(tmpImg, sampleMesh.unsqueeze(0), interpolationType="nearest")

        self.finalResultList = []
        self.header = None
        self.meshSpacing = config.getParam("registrationGridSpacing")

    @torch.no_grad()
    def _getAtlasLabelDscValues(self, reference, prediction):
        """Compute evaluation-only Dice scores, using NaN if either input lacks a label."""
        scores = torch.full(
            (len(self.atlasLabelValues),), float("nan"), dtype=torch.float32
        )

        for index, label in enumerate(self.atlasLabelValues):
            referenceMask = reference == label
            predictionMask = prediction == label

            referenceCount = referenceMask.sum()
            predictionCount = predictionMask.sum()

            if referenceCount.item() == 0 or predictionCount.item() == 0:
                continue

            intersection = (referenceMask & predictionMask).sum().float()
            total = referenceCount + predictionCount
            scores[index] = (2.0 * intersection / total).cpu()

        return scores

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self.write_on_batch_end(trainer, pl_module, outputs, None, batch, batch_idx, dataloader_idx)

    def on_test_epoch_end(self, trainer, pl_module) -> None:
        self.write_on_epoch_end(trainer, pl_module, None, None)

    def on_predict_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx,
    ) -> None:
        self.write_on_batch_end(trainer, pl_module, outputs, None, batch, batch_idx, dataloader_idx)

    def on_predict_epoch_end(self, trainer, pl_module, outputs):
        self.write_on_epoch_end(trainer, pl_module, outputs, None)

    def write_on_epoch_end(self, trainer, pl_module, predictions, batch_indices):
        if self.header is not None:
            outputFile = os.path.join(self.output_dir, "EvaluationFigures.csv")
            with open(outputFile, "w", encoding="UTF8") as f:
                writer = csv.writer(f, delimiter=self.csvDelimiter)
                writer.writerow(self.header)
                for lineToWrite in self.finalResultList:
                    writer.writerow(lineToWrite)

    def write_on_batch_end(self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx):
        _, meshes, _ = pl_module.prepare_batch(batch)

        atlasImages = pl_module.getInputAtlasImage(meshes.shape[0])
        atlasMeshes = pl_module.getInputAtlasMesh(meshes.shape[0])
        # atlasLabels = pl_module.getInputAtlasLabel(images.shape[0])
        atlasLabels = (
            self.atlasLabelImage.data.expand(meshes.shape[0], -1, -1, -1, -1).to(torch.float32).to(meshes.device)
        )

        labels = []
        for labelIdx in range(len(batch["labelPath"])):
            labelFileName = batch["labelPath"][labelIdx]
            # transformationFileName = batch["preTransformaton"][labelIdx]
            sitkLabel = sitk.ReadImage(labelFileName, sitk.sitkInt64)

            # as long as we deal only with affine registrations we do not need to consider them here
            # because they are only applied to the header and the information is already considered in the provided mesh
            # if transformationFileName is not None:
            #     transform = sitk.ReadTransform(transformationFileName)
            #     atlas_Utils.applyRigidRegistrationToImgHeader(sitkLabel, transform)
            labels.append(tio.LabelMap.from_sitk(sitkLabel).data.to(torch.float32).to(meshes.device))

        # if self.transformDistanceMaps:
        #     labels = atlas_utils.convertDistanceMapToLabelMap(labels)
        #     atlasLabels = atlas_utils.convertDistanceMapToLabelMap(atlasLabels)

        sampledLabels = self.transformer.sampleImage(labels, meshes, interpolationType="nearest")

        pos_flow = prediction[0]
        neg_flow = prediction[1]

        flowFieldSpacing = [(2.0 / (pos_flow.shape[i + 2] - 1)) for i in range(len(self.meshSpacing))]

        posDeformationFieldAtlas = self.transformer.combineMeshesAndFlowField(atlasMeshes, pos_flow)
        warpedAtlas = self.transformer.sampleImage(
            atlasImages,
            posDeformationFieldAtlas,
        )
        warpedAtlasLabels = self.transformer.sampleImage(
            atlasLabels, posDeformationFieldAtlas, interpolationType="nearest"
        )

        negDeformationFieldImages = self.transformer.combineMeshesAndFlowField(meshes, neg_flow)
        warpedLabels = self.transformer.sampleImage(labels, negDeformationFieldImages, interpolationType="nearest")

        imageNames = batch["imagePath"]

        # atlasLabels = torch.argmax(atlasLabels, dim=1, keepdim=True)
        # sampledLabels = torch.argmax(sampledLabels, dim=1, keepdim=True)
        # warpedLabels = torch.argmax(warpedLabels, dim=1, keepdim=True)
        # warpedAtlasLabels = torch.argmax(warpedAtlasLabels, dim=1, keepdim=True)

        for i in range(0, warpedAtlas.shape[0]):
            fileName = imageNames[i]
            originalDscValues = self._getAtlasLabelDscValues(
                sampledLabels[i, None, ...], atlasLabels[i, None, ...]
            )
            warpedLabelDscInAtlasSpace = self._getAtlasLabelDscValues(
                warpedLabels[i, None, ...], atlasLabels[i, None, ...]
            )

            warpedLabelsInImgSpace = self._getAtlasLabelDscValues(
                sampledLabels[i, None, ...], warpedAtlasLabels[i, None, ...]
            )

            jacobiDetNegFlow = atlas_utils.jacobianDeterminant(neg_flow[i, None, ...], flowFieldSpacing)

            fractionOfFoldingsNegFlow = torch.sum(jacobiDetNegFlow < 0) / jacobiDetNegFlow.numel()

            jacobiDetPosFlow = atlas_utils.jacobianDeterminant(
                pos_flow[i, None, ...], flowFieldSpacing
            )  # Atlas to Image DefField
            fractionOfFoldingsPosFlow = torch.sum(jacobiDetPosFlow < 0) / jacobiDetPosFlow.numel()

            result = (
                [
                    fileName,
                ]
                + originalDscValues.numpy().astype(str).tolist()
                + warpedLabelDscInAtlasSpace.numpy().astype(str).tolist()
                + warpedLabelsInImgSpace.numpy().astype(str).tolist()
                + [
                    str(fractionOfFoldingsNegFlow.item()),
                ]
                + [
                    str(fractionOfFoldingsPosFlow.item()),
                ]
            )

            if self.header is None:
                self.header = (
                    ["Case"]
                    + [f"Original Dsc Label {label:g}" for label in self.atlasLabelValues]
                    + [f"Atlas Space Dsc Label {label:g}" for label in self.atlasLabelValues]
                    + [f"Img Space Dsc Label {label:g}" for label in self.atlasLabelValues]
                    + ["Img To Atlas FoF", "Atlas To Img FoF"]
                )

            self.finalResultList.append(result)
