# LoRATv2

This is the official repository for **NeurIPS 2025 Spotlight** [LoRATv2: Enabling Low-Cost Temporal Modeling in One-Stream Trackers](https://openreview.net/pdf?id=q06YjUj0FB).

[[Paper](https://openreview.net/pdf?id=q06YjUj0FB)]
[[Supplementary Material](https://openreview.net/attachment?id=q06YjUj0FB&name=supplementary_material)]
[[Code](https://github.com/LitingLin/LoRAT)]
[[Models](https://drive.google.com/drive/folders/1w9y1CTFsiGOaaxISySDd0uTvROj11z5h?usp=drive_link)]

<img src="https://raw.githubusercontent.com/LitingLin/LoRATv2/7f104fe262555e3b29ba3d0bc7fbda2a0c366713/poster.svg" alt="LoRATv2 poster">

## Code
The code of LoRATv2 is part of the [LoRAT repository](https://github.com/LitingLin/LoRAT): the method `LoRATv2`, with its
configs in `config/LoRATv2`. This page covers the datasets, training and evaluation of LoRATv2; for the environment and
everything else, see the [LoRAT README](https://github.com/LitingLin/LoRAT#readme).

```shell
git clone https://github.com/LitingLin/LoRAT.git
cd LoRAT
```
Set up the environment as in the LoRAT README ([Prerequisites](https://github.com/LitingLin/LoRAT#prerequisites)).
The LoRATv2 configs use FlashAttention (`pip install flash-attn`, NVIDIA GPUs only). Without it, add
`--mixin disable_flashattn` to the commands below.

## Datasets
- Training: LaSOT, GOT-10k, TrackingNet and COCO 2017 (`config/_dataset/train.yaml`).
- Evaluation: the LaSOT, TNL2K and VastTrack test sets (`config/_dataset/test-LoRATv2.yaml`), and the GOT-10k test set
  with the GOT-10k protocol.

### Download
- [LaSOT](https://huggingface.co/datasets/l-lt/LaSOT)
- [GOT-10k](http://got-10k.aitestunion.com/downloads)
- [TrackingNet](https://github.com/SilvioGiancola/TrackingNet-devkit)
- [COCO 2017](https://cocodataset.org/#download)
- [TNL2K](https://github.com/wangxiao5791509/TNL2K_evaluation_toolkit)
- [VastTrack](https://github.com/HengLan/VastTrack) (test set)

### Unzip
The paths should be organized as follows:
```
LaSOT
├── airplane
├── basketball
...
├── training_set.txt
└── testing_set.txt

GOT-10k
├── train
│   ├── GOT-10k_Train_000001
│   ...
├── val
│   ├── GOT-10k_Val_000001
│   ...
└── test
    ├── GOT-10k_Test_000001
    ...

TrackingNet
├── TEST
├── TRAIN_0
...
└── TRAIN_11

COCO
├── annotations
│   ├── instances_train2017.json
│   └── instances_val2017.json
└── images
    ├── train2017
    │   ├── 000000000009.jpg
    │   ├── 000000000025.jpg
    │   ...
    └── val2017
        ├── 000000000139.jpg
        ├── 000000000285.jpg
        ...

TNL2K_TEST
├── advSamp_Baseball_game_002-Done
├── advSamp_Baseball_video_01-Done
...

VastTrack_TEST
├── Aardwolf
│   ├── Aardwolf-1
│   │   ├── Groundtruth.txt
│   │   ├── nlp.txt
│   │   └── imgs
│   │       ├── 00001.jpg
│   │       ...
│   ...
...
```

### Prepare ```consts.yaml```
Copy ```consts.yaml.template``` as ```consts.yaml``` (the first run does this if it is missing) and fill in the paths.
```yaml
LaSOT_PATH: '/path/to/lasot'
GOT10k_PATH: '/path/to/got10k'
TrackingNet_PATH: '/path/to/trackingnet'
COCO_2017_PATH: '/path/to/coco2017'
TNL2K_TEST_PATH: '/path/to/tnl2k_test'
VastTrack_TEST_PATH: '/path/to/vasttrack_test'
```

## Training
LoRATv2 is trained in two phases. Phase 1 trains the model with a 224x224 search region. Phase 2 adds a 378x378 search
region and starts from the phase 1 weights; only the parameters of the new search region are trained.

```shell
# Phase 1: train and evaluate p1-B-224 / p1-L-224 on all GPUs
./run.sh LoRATv2 p1-B-224 --output_dir /path/to/output
./run.sh LoRATv2 p1-L-224 --output_dir /path/to/output
# Phase 2: train and evaluate p2-B-378 / p2-L-378 on all GPUs, starting from the phase 1 weights
./run.sh LoRATv2 p2-B-378 --output_dir /path/to/output --weight_path /path/to/output/phase_1_run_id/checkpoint/epoch_{last}/model.safetensors
./run.sh LoRATv2 p2-L-378 --output_dir /path/to/output --weight_path /path/to/output/phase_1_run_id/checkpoint/epoch_{last}/model.safetensors
# GOT-10k protocol: add --mixin got10k to both phases
./run.sh LoRATv2 p1-B-224 --output_dir /path/to/output --mixin got10k
./run.sh LoRATv2 p2-B-378 --output_dir /path/to/output --mixin got10k --weight_path /path/to/output/phase_1_run_id/checkpoint/epoch_{last}/model.safetensors
```
- Evaluation runs automatically when training is complete.
- **Model weight** is saved in ```/path/to/output/run_id/checkpoint/epoch_{last}/model.safetensors```.
- **Tracking results** are saved in ```/path/to/output/run_id/eval/epoch_{last}/```.
- `run.sh` logs to wandb by default; add `--disable_wandb` to turn it off.
- For more `run.sh` options (specific GPUs, multiple nodes) and calling `main.py` directly, see the LoRAT README
  ([Training & Evaluation](https://github.com/LitingLin/LoRAT#training--evaluation)).

## Evaluation
The [model weights](https://drive.google.com/drive/folders/1w9y1CTFsiGOaaxISySDd0uTvROj11z5h?usp=drive_link) of
phase 2 are two files: the stage 2 file holds only the parameters added in phase 2, so pass the stage 1 file first and
then the stage 2 file.

| Config | Weights (`--weight_path`, in this order) |
|---|---|
| `p1-B-224` | `base_stage_1.bin` |
| `p2-B-378` | `base_stage_1.bin`, `base_stage_2.bin` |
| `p1-L-224` | `large_stage_1.bin` |
| `p2-L-378` | `large_stage_1.bin`, `large_stage_2.bin` |
| `p1-B-224 --mixin got10k` | `got_base/base_got_stage_1.bin` |
| `p2-B-378 --mixin got10k` | `got_base/base_got_stage_1.bin`, `got_base/base_got_stage_2.bin` |
| `p2-L-378 --mixin got10k` | `got_large_378/large_got_stage_1.bin`, `got_large_378/large_got_stage_2.bin` |

```shell
# evaluation only, on the LaSOT, TNL2K and VastTrack test sets (config/_dataset/test-LoRATv2.yaml)
./run.sh LoRATv2 p1-B-224 --output_dir /path/to/output --mixin evaluation --weight_path /path/to/base_stage_1.bin
./run.sh LoRATv2 p2-B-378 --output_dir /path/to/output --mixin evaluation --weight_path /path/to/base_stage_1.bin --weight_path /path/to/base_stage_2.bin
# evaluation only, on the GOT-10k test set
./run.sh LoRATv2 p2-B-378 --output_dir /path/to/output --mixin got10k --mixin evaluation --weight_path /path/to/got_base/base_got_stage_1.bin --weight_path /path/to/got_base/base_got_stage_2.bin
```
- Results are saved in ```/path/to/output/run_id/eval/epoch_{last}/```.
- GOT-10k: as defined in ```config/LoRATv2/_mixin/got10k.yaml```, the test set is evaluated three times. Submit
  ```/path/to/output/run_id/eval/epoch_{last}/GOT10k-test.zip``` to the
  [GOT-10k evaluation server](http://got-10k.aitestunion.com/).
- Other test sets, e.g. LaSOT_ext and TrackingNet, have their own evaluation mixins in `config/_mixin`
  (`eval_lasotext`, `eval_trackingnet`, `eval_all_datasets`); see the LoRAT README for these datasets and the
  TrackingNet evaluation server.

## Citation
```bibtex
@inproceedings{loratv2,
  title={Lo{RAT}v2: Enabling Low-Cost Temporal Modeling in One-Stream Trackers},
  author={Lin, Liting and Fan, Heng and Zhang, Zhipeng and Huang, Yuqing and Wang, Yaowei and Xu, Yong and Ling, Haibin},
  booktitle={NeurIPS},
  year={2025}
}
```
