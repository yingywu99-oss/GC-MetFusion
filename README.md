# CT-Histology Fusion Model

This repository contains the code for a deep learning model that fuses CT and histology data for medical image analysis.

## Project Structure

```
opencodebase/
├── model.py          # Main model definition
├── dataset.py        # Data loading and preprocessing
├── resnet2p1d.py     # 3D ResNet implementation
├── attn.py           # Attention mechanism implementation
├── main.py           # Main training script
├── eval.py           # Evaluation script
├── util.py           # Utility functions
├── create_split.py   # Data splitting script
├── README.md         # This file
└── requirements.txt  # Dependencies
```

## Model Architecture

The `CTHist` model combines CT and histology data through:
- 3D ResNet for CT feature extraction
- Attention mechanism for histology feature extraction
- Multi-head attention for feature fusion
- OVO (One-vs-One) attention for improved classification

## Requirements

- Python 3.8+
- PyTorch 1.8+
- torchvision
- numpy
- pandas
- nibabel
- scipy

## Usage

### Data Preparation

1. Prepare your CT and histology data
2. Create a CSV file with data paths and labels
3. Use `create_split.py` to generate data splits

### Training

```bash
python main.py --ct_root /path/to/ct/data --hist_root /path/to/histology/data --mask_root /path/to/mask/data --csv_file data.csv --split splits/split_0.csv
```

### Evaluation

```bash
python eval.py --ct_root /path/to/ct/data --hist_root /path/to/histology/data --mask_root /path/to/mask/data --csv_file data.csv --split splits/split_0.csv --model_path model_best.pth
```

## Data Format

- CT data: NIfTI files (.nii.gz)
- Histology data: PyTorch tensors (.pt)
- Mask data: NIfTI files (.nii.gz)
- CSV file format:
  ```csv
  ct,hist,label
  patient1,patient1_hist,0
  patient2,patient2_hist,1
  ```

## Model Performance

The model achieves an AUC of 83.97% on the test set.

## License

MIT License

## Citation

If you use this code in your research, please cite our paper:

```
@article{yourpaper2026,
  title={CT-Histology Fusion for Medical Image Analysis},
  author={Your Name and Collaborators},
  journal={Medical Image Analysis},
  year={2026}
}
```