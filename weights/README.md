# Trained weights

The checkpoints are stored on Google Drive because GitHub limits file size.

**Download: [AI_CEP_WEIGHTS on Google Drive](https://drive.google.com/drive/folders/1CS-xPCM5pfh2XeplQw9wIa-QMZKlmeE0?usp=sharing)**

The folder holds two zip files:

| Zip file | Contents | Size |
|---|---|---|
| `task3_outputs.zip` | the two main models, with their training histories and settings | 95 MB |
| `ablation_weights.zip` | the five ablation variants | 324 MB |

Inside `task3_outputs.zip`:

| File | Model | Size | Selected at |
|---|---|---|---|
| `checkpoints/unet/best.pt` | U-Net, trained from scratch | 31.1 MB | epoch 16 of 30 |
| `checkpoints/fpanet/best.pt` | FPA-Net, EfficientNet-B4 encoder | 72.1 MB | epoch 26 of 30 |

Each model folder also holds `history.csv` (loss and validation scores per epoch), `config.json` (training settings) and `val_per_image.csv` (validation scores per image).

Inside `ablation_weights.zip`, `checkpoints_ablation/<variant>/best.pt` for `effb4_unet`, `effb4_fpn`, `effb4_fpn_ca`, `effb4_fpn_sa` and `fpanet`, each trained for 8 epochs and selected at its best validation epoch.

Load a checkpoint after unzipping:

```python
import torch
from src.models import build_model

model = build_model("fpanet", pretrained=False)
state = torch.load("checkpoints/fpanet/best.pt", map_location="cpu")
model.load_state_dict(state["model"] if "model" in state else state)
model.eval()
```

Use `build_model("unet")` with `checkpoints/unet/best.pt` for the baseline, and the variant name (for example `build_model("effb4_fpn")`) for an ablation checkpoint.
