# Robot action prediction with HumanWAM-Vanilla and OpenVINO

HumanWAM-Vanilla is a world-action model (WAM) released as part of the Open-HumanScale project. It is built on top of the [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) video generation model and pretrained on 50,000 hours of egocentric human video. Given the current camera frame, a text context and the robot proprioception, the model predicts a chunk of future actions for a two-arm robot.

Action prediction consists of the following stages:

- **VAE encoder**: the Wan2.2 VAE encodes the input image into latents.
- **Video DiT trunk**: the 30-layer Wan2.2 video transformer runs once over the image latents and the text context and produces per-layer key/value (KV) caches.
- **Action expert**: a 30-layer action transformer denoises a chunk of 16 future actions in 20 flow-matching steps, attending to the cached video and text KV.

You can find more details about the model in the [model card](https://huggingface.co/DAGroup-PKU/HumanWAM-Vanilla-Base) and the [original repository](https://github.com/ucasmjc/OpenHumanScale).

![Open-HumanScale overview](https://raw.githubusercontent.com/ucasmjc/OpenHumanScale/5ac7abdd111a520b3257b8417949ed4d551026c4/assets/teaser.png)

> **Note**: The model code and the Wan2.2-TI2V-5B base model are distributed under the Apache-2.0 license. The HumanWAM-Vanilla-Base checkpoint does not declare a license on its model card at the time of writing. Please check the model card and make sure that your use of the checkpoint is permitted before downloading it.

## Notebook contents
This tutorial consists of the following steps:
- Prerequisites
- Clone model repository and download weights
- Build PyTorch model and capture sub-network inputs
- Convert model to OpenVINO Intermediate Representation
- Compress model weights using NNCF
- Select inference device
- Run OpenVINO model inference and compare results with PyTorch
- Visualize predicted action chunk

In this tutorial we consider how to convert, optimize and run the HumanWAM-Vanilla model for robot action prediction using OpenVINO.

> **Warning**: The notebook downloads ~15 GB of model weights. Building the PyTorch model and converting it to OpenVINO IR requires ~40 GB of RAM.

## Installation instructions
This is a self-contained example that relies solely on its own code.</br>
We recommend running the notebook in a virtual environment. You only need a Jupyter server to start.
For details, please refer to [Installation Guide](../../README.md).

⚠️ **EXPERIMENTAL NOTEBOOK**

This notebook demonstrates a model that has not been fully validated with OpenVINO. It may be fully supported and validated in the future.

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/humanwam-vanilla-action/README.md" />
