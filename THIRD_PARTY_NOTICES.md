# Licensing and third-party notices

## Project license proposal

The included LICENSE contains the unmodified GNU Affero General Public License, version 3. It is the proposed license (SPDX: AGPL-3.0-only) for the project's original eligible code, documentation and demonstration assets. Copyright in original contributions remains with their respective rights holders, including Abhishek Nagar for his own contributions. Adopt the license only for materials you have the right to license.

The project uses Ultralytics YOLO. Its [published licensing guidance](https://www.ultralytics.com/license) describes AGPL-3.0 open-source and separate enterprise licensing routes. AGPL-3.0 was chosen for the public educational portfolio rather than assuming a permissive license is appropriate for the integrated application. Review corresponding-source obligations, the actual dependency relationship and rights in all inherited files before publication. This note is not legal certification. Project licensing does not grant rights to third-party footage, model weights or datasets.

## External components

These components are installed separately; their upstream terms and notices remain applicable.

| Component | Role | Upstream source |
|---|---|---|
| Ultralytics YOLO | Person detection and tracker integration | [Licensing](https://www.ultralytics.com/license) · [repository](https://github.com/ultralytics/ultralytics) |
| ByteTrack | Multi-object tracking | [Original repository](https://github.com/ifzhang/ByteTrack); app uses Ultralytics' integration |
| PyTorch / torchvision | Local inference runtime | [PyTorch](https://github.com/pytorch/pytorch) · [torchvision](https://github.com/pytorch/vision) |
| OpenCV | Frame acquisition and scene analysis | [OpenCV](https://github.com/opencv/opencv) |
| Transformers / CLIP | Optional semantic appearance matching | [Transformers](https://github.com/huggingface/transformers) · [CLIP model card](https://huggingface.co/openai/clip-vit-base-patch32) |
| SAM (optional) | Mask-based background effect | [SAM 2](https://github.com/facebookresearch/sam2) |
| Pillow | Image processing | [Pillow](https://github.com/python-pillow/Pillow) |
| FastAPI / Uvicorn | Local service | [FastAPI](https://github.com/fastapi/fastapi) · [Uvicorn](https://github.com/encode/uvicorn) |
| FFmpeg / FFprobe | Encoding, probing and muxing | [FFmpeg legal information](https://ffmpeg.org/legal.html); build options affect licensing |
| Graphviz | Architecture PNG generation | [Graphviz](https://graphviz.org/) |

Check terms and notices of the actual package versions, selected FFmpeg build and model weights you use/distribute.

## Demo assets

The animated source, synthesized tone, actual rendered crops and comparison montage are original programmatically produced fixtures. No external footage, music, or identifiable person is included. Font files are not distributed. Any additional portfolio footage must be owned or appropriately licensed. Historical benchmark data is anonymized aggregate evidence; original clip content and private coordinates are excluded.
