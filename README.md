# SAR2SAR PyTorch Reproduction

This repository provides a PyTorch reproduction of a SAR image denoising paper.https://openaccess.thecvf.com/content/CVPR2025/html/Li_Positive2Negative_Breaking_the_Information-Lossy_Barrier_in_Self-Supervised_Single_Image_Denoising_CVPR_2025_paper.html
The project supports both grayscale and RGB images and can be used for training and inference on custom datasets.

---

# Features

- PyTorch implementation
- Supports grayscale and RGB images
- Easy dataset organization
- Configurable training parameters
- Direct inference on noisy images
- Automatic checkpoint saving

---

# Requirements

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Example `requirements.txt`:

```txt
torch
opencv-python
numpy
tqdm
```

---

# Dataset Structure

Place all datasets inside the `dataset` folder.

Each dataset should contain three subfolders:

- `train`
- `val`
- `test`

Example:

```text
dataset/
│
├── Dataset1/
│   ├── train/
│   ├── val/
│   └── test/
│
├── Dataset2/
│   ├── train/
│   ├── val/
│   └── test/
│
└── Dataset3/
    ├── train/
    ├── val/
    └── test/
```

Both grayscale and RGB images are supported.

---

# Configuration

You can modify training and inference parameters in:

```text
config/p2n.yaml
```

Typical configurable parameters include:

- batch size
- learning rate
- number of epochs
- image size
- dataset path
- checkpoint path

---

# Training

Run the training script:

```bash
python train.py
```

After training, model checkpoints will be automatically saved in:

```text
checkpoints/
```

---

# Inference

Run the inference script to denoise noisy images:

```bash
python infer.py
```

The script will load the trained model and generate denoised results automatically.

---

# Project Structure

```text
project/
│
├── checkpoints/
├── config/
│   └── p2n.yaml
│
├── dataset/
├── models/
├── train.py
├── infer.py
├── requirements.txt
└── README.md
```

---

# Notes

- Make sure the dataset paths in `p2n.yaml` are correct.
- Checkpoints must exist before running inference.
- Input images can be either grayscale or RGB format.

---

# Citation

If you use this project in your research, please cite the original paper.