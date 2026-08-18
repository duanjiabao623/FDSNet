## Requirements

```
torch >= 1.10
torchvision
timm
tqdm
numpy
scipy
matplotlib
Pillow
```

Install dependencies:

```bash
pip install torch torchvision timm tqdm numpy scipy matplotlib Pillow
```

## Pretrained Backbone

The ViT-B/16 backbone pretrained on ImageNet-21K (`vit_base_patch16_224_in21k.pth`) is required for training. It will be downloaded automatically on the first run if not present in the project root directory.

To manually place the file, put it at:

```
VITFDS/vit_base_patch16_224_in21k.pth
```

## Data Preparation

Datasets should follow this directory structure:

```
data/
└── <dataset_name>/
    ├── train/
    │   ├── class_001/
    │   │   ├── img1.jpg
    │   │   └── ...
    │   └── class_002/
    ├── val/
    │   └── ...
    └── test/
        └── ...
```

Supported datasets include CUB-200-2011, Stanford Dogs, and any fine-grained dataset organized in the above format.

## Training

```bash
python train.py \
  --dataset CUB \
  --dataset_dir ./data/CUB_fewshot_cropped \
  --way_num 5 \
  --shot_num 1 \
  --query_num 15 \
  --epochs 1200 \
  --outf_base ./results/
```

Key arguments:

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `CUB` | Dataset name |
| `--dataset_dir` | `./data/CUB_fewshot_cropped` | Path to dataset root |
| `--way_num` | `5` | N-way classification |
| `--shot_num` | `1` | K-shot support samples |
| `--query_num` | `15` | Query samples per class |
| `--epochs` | `1200` | Total training epochs |
| `--lr_backbone` | `5e-6` | Learning rate for ViT backbone |
| `--lr_head` | `1e-3` | Learning rate for metric head |
| `--nt_num` | `5` | Number of nonlinear transformations in FDS |
| `--vit_pretrained_path` | `./vit_base_patch16_224_in21k.pth` | Path to ViT pretrained weights |

## Evaluation

```bash
python test.py \
  --dataset CUB \
  --dataset_dir ./data/CUB_fewshot_cropped \
  --model_path ./results/CUB_BiFRN_ProtoFDS/5W_1S_nt5/model_best.pth.tar \
  --way_num 5 \
  --shot_num 1 \
  --query_num 15 \
  --episode_test_num 1000
```

Key arguments:

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `StanfordDog` | Dataset name |
| `--dataset_dir` | `./data/CUB200/Images` | Path to test images |
| `--model_path` | *(required)* | Path to trained model weights |
| `--way_num` | `5` | N-way classification |
| `--shot_num` | `5` | K-shot support samples |
| `--query_num` | `15` | Query samples per class |
| `--episode_test_num` | `1000` | Number of test episodes |

The script reports mean accuracy and 95% confidence interval over all test episodes.
