# FPA-Net: Pneumothorax Segmentation with Feature Pyramid Attention

Course project for EEE438 Artificial Intelligence, COMSATS University Islamabad, Lahore Campus (topic 12).

FPA-Net segments pneumothorax on chest radiographs. It builds a feature pyramid on an EfficientNet-B4 encoder and refines each pyramid level with a channel attention step followed by a spatial attention step. We compare it with a U-Net trained from scratch on a fixed 80/10/10 split of the SIIM-ACR dataset, run an ablation over the decoder parts, and explain the predictions with Seg-Grad-CAM.

![FPA-Net block diagram](diagram/fpanet_block_diagram.png)

## Results

Validation scores of the selected checkpoints (threshold 0.5, 1,205 images):

| Metric | U-Net | FPA-Net |
|---|---|---|
| Class balanced Dice | 0.5163 | **0.6669** |
| Dice, all images | 0.7328 | **0.8043** |
| Dice, positive images | 0.1275 | **0.4202** |
| IoU, positive images | 0.0879 | **0.3253** |
| Parameters (M) | 7.76 | 17.84 |

Test results (1,205 images, 267 positive), after tuning the threshold and minimum region on validation (0.30 and 512 pixels for both models). Brackets give 95% bootstrap confidence intervals.

| Metric | U-Net | FPA-Net |
|---|---|---|
| Dice, positive images | 0.130 [0.103, 0.159] | **0.468** [0.425, 0.511] |
| IoU, positive images | 0.091 [0.070, 0.113] | **0.371** [0.335, 0.408] |
| Dice, all images | 0.791 [0.768, 0.812] | **0.847** [0.829, 0.865] |
| Class balanced Dice | 0.554 | **0.711** |
| Image level F1 | 0.449 | **0.777** |
| Sensitivity | 0.311 | **0.738** |
| Specificity | **0.979** | 0.954 |
| AUC | 0.797 | **0.920** |
| GFLOPs (one 512 x 512 image) | 96.6 | 25.8 |
| Latency, T4, batch 1 (ms) | 13.90 | 23.95 |

Every difference in segmentation quality favours FPA-Net with p < 0.001 (paired Wilcoxon on per image Dice and IoU, exact McNemar on image level decisions).

Ablation on the test set, each variant trained for 8 epochs on the same EfficientNet-B4 encoder:

| Variant | Params (M) | Dice, positive images [95% CI] | Holm adjusted p vs full |
|---|---|---|---|
| EfficientNet-B4 + U-Net decoder | 19.41 | 0.470 [0.432, 0.509] | 1.00 |
| EfficientNet-B4 + FPN | 17.83 | **0.473** [0.433, 0.512] | 1.00 |
| FPN + channel attention | 17.84 | 0.454 [0.413, 0.496] | 1.00 |
| FPN + spatial attention | 17.83 | 0.448 [0.407, 0.488] | 0.77 |
| FPA-Net (full) | 17.84 | 0.458 [0.417, 0.498] | reference |

No variant differs significantly from the full model, so the gain over the U-Net baseline comes from the pretrained encoder, and the attention steps add no measurable benefit in this setting. The paper (`paper/`) discusses this result, the effect of lesion size and the Seg-Grad-CAM and attention maps.

## Repository layout

```
src/            reusable Python package
  data.py       dataset discovery, CLAHE preprocessing, split, augmentation, balanced sampler
  models.py     U-Net, EfficientNet-B4 U-Net, FPN variants and FPA-Net
  losses.py     BCE + Dice loss, per image Dice and IoU
  train.py      training loop with resume, mixed precision and checkpoint selection
  evaluate.py   prediction, threshold tuning, metrics, bootstrap, Wilcoxon, McNemar, Holm
  explain.py    Seg-Grad-CAM, attention maps, error overlays
notebooks/
  task2_data_pipeline.ipynb   data pipeline and Data Summary Grid
  task3_models.ipynb          trains U-Net and FPA-Net (30 epochs each)
  task4_evaluation.ipynb      test metrics, significance tests, ablation, explainability
diagram/        architecture block diagram (SVG and PNG)
figures/        figures used in the paper
paper/          IEEE conference paper (LaTeX source and PDF)
tests/          synthetic data generator used to test the notebooks without the real dataset
weights/        link to the trained checkpoints
```

## Dataset

We use the PNG version of the SIIM-ACR Pneumothorax training set on Kaggle: <https://www.kaggle.com/datasets/vbookshelf/pneumothorax-chest-xray-images-and-masks> (12,047 radiographs with one mask each, 2,669 positive). The data are not redistributed here. The notebooks also accept the original DICOM release with its run length encoded CSV.

The split is stratified by label with seed 42: 9,637 training, 1,205 validation and 1,205 test images. `prepare_dataset` in `src/data.py` writes the split to `splits/{train,val,test}.csv`, so every run uses the same images.

## How to run

Get the code:

```bash
git clone https://github.com/Ibraif/fpanet.git
cd fpanet
```


The notebooks were run on Kaggle with two T4 GPUs and internet access switched on.

1. Create a Kaggle notebook, add the dataset above as input, and choose GPU T4 x2.
2. Upload `notebooks/task2_data_pipeline.ipynb` and run all cells. It caches the 512 x 512 CLAHE images and writes the split.
3. Upload `notebooks/task3_models.ipynb` and run all cells. Training takes about 5 hours for U-Net and 7 hours for FPA-Net. If the session stops, run all cells again: training resumes from `last.pt`.
4. Upload `notebooks/task4_evaluation.ipynb` and run all cells. It needs the checkpoints from step 3 and trains the five ablation variants (about 10 hours in total).

Each notebook writes the `src/` files it needs with `%%writefile`, so the notebooks run on their own. To use the package locally:

```bash
pip install -r requirements.txt
python -c "from src.models import build_model; m = build_model('fpanet', pretrained=False); print(sum(p.numel() for p in m.parameters()))"
```

## Trained weights

The checkpoints are too large for GitHub. Download them from [Google Drive](https://drive.google.com/drive/folders/1CS-xPCM5pfh2XeplQw9wIa-QMZKlmeE0?usp=sharing); [`weights/README.md`](weights/README.md) explains which file holds which model.

## Method summary

| Part | Setting |
|---|---|
| Input | 512 x 512, CLAHE (clip 2.0, 8 x 8 tiles), ImageNet normalisation |
| Augmentation | flip, affine, elastic, brightness and contrast, gamma (Albumentations) |
| Sampling | each epoch: all positives plus an equal number of fresh negatives |
| Loss | 0.5 BCE + 0.5 (1 - soft Dice over the batch) |
| Optimiser | AdamW, weight decay 1e-4, 1 epoch warm up, cosine decay, 30 epochs |
| Learning rate | FPA-Net 3e-4 decoder, 1e-4 encoder; U-Net 1e-3 |
| Selection | best validation class balanced Dice |
| Test protocol | flip averaging; threshold and minimum region tuned on validation; test scored once |

## Citation

If you use this code, please cite the paper in `paper/`:

```
S. I. Saif and M. Tayyab, "FPA-Net: Spatial and channel attention on a feature pyramid
for pneumothorax segmentation in chest radiographs," course project report,
COMSATS University Islamabad, Lahore Campus, 2026.
https://github.com/Ibraif/fpanet
```

## Licence

MIT, see `LICENSE`. The SIIM-ACR data keep their own licence and terms of use.
