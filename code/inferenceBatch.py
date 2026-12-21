def select_inference_cases(batch, accepted):
    return {
        **batch,
        "samplingMesh": batch["samplingMesh"][accepted],
        **{key: [batch[key][index] for index in accepted]
           for key in ("image", "label", "imagePath", "labelPath")},
    }
