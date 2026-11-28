# Third-Party Model & Dataset Notices

Noppl's source code is licensed under the **Apache License 2.0** (`LICENSE`).
Runtime ONNX weights fetched by `noppl/models.py` from Noppl GitHub Releases (`v1.1.0+`) carry the following permissive upstream licenses:

## 1. RTMDet-Ins-tiny (`rtmdet_ins_tiny_80x80.onnx`)
- **Upstream Project:** [OpenMMLab MMDetection](https://github.com/open-mmlab/mmdetection) & [MMDeploy](https://github.com/open-mmlab/mmdeploy)
- **Upstream ONNX Conversion Mirror:** [tori29umai/rtmdet-ins-onnx-person-masks](https://huggingface.co/tori29umai/rtmdet-ins-onnx-person-masks)
- **License:** **Apache License 2.0**
- **Training Dataset:** MS COCO 2017 (`person` + 80 object categories).

## 2. MI-GAN (`migan_pipeline_v2.onnx`)
- **Upstream Project:** [Picsart-AI-Research/MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) (*"MI-GAN: A Simple Baseline for Image Inpainting on Mobile Devices"*, ICCV 2023)
- **License:** **MIT License**
- **Dataset Terms Notice:** Pre-trained Places2 checkpoints inherit the [Places2 dataset terms](http://places2.csail.mit.edu/) (academic/research/educational terms apply to the underlying Places2 training data; verify checkpoint licensing before commercial redistribution).

## 3. Optional User-Supplied Backends (Not Distributed by Noppl)
- `noppl/segmenter.py` retains optional compatibility with user-supplied `YOLO11-seg` ONNX files (`--seg-onnx path/to/model.onnx`). **Noppl does NOT host or distribute Ultralytics AGPL-3.0 weights.** Users who choose to export and run Ultralytics models locally are subject to Ultralytics' AGPL-3.0 or enterprise license terms.

## 4. Benchmark Datasets (Downloaded On-Demand Locally, Not Redistributed in Git)
- **ICAR-CNR Scene Background Initialization (SBI) Dataset:** Maddalena & Petrosino, *SBMI 2015 Workshop / Pattern Recognition Letters* (`https://sbmi2015.na.icar.cnr.it/SBIdataset.html`). Downloaded locally into `benchmarks/.cache/sbi/` when running `python benchmarks/eval_sbi_real_gt.py`.
