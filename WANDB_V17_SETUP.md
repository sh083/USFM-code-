# V17 W&B workflow

## Security first

The API key posted in chat must be revoked and replaced. Never place a W&B key
in Python source, a shell script, Notion, a log file, or a command argument.

After creating a new key, log in interactively on the server:

```bash
ssh fetal-server
source /home/guozhong/miniconda3/bin/activate USFM
read -s WANDB_API_KEY
printf '\n'
export WANDB_API_KEY
wandb login --relogin
unset WANDB_API_KEY
```

`read -s` prevents terminal echo. Calling `wandb login` without putting the key
on the command line keeps it out of shell history.

## Script

```text
/home/guozhong/mydirectory/USFM-master/
train_heart_sci_level_v17_deid_convnext_patient_balanced_wandb.py
```

W&B is disabled by default. Existing V17 jobs therefore remain unchanged.

## Offline smoke test

Use this before the first online experiment:

```bash
cd /home/guozhong/mydirectory/USFM-master
CUDA_VISIBLE_DEVICES=3 python3 -u \
  train_heart_sci_level_v17_deid_convnext_patient_balanced_wandb.py \
  --mode frame --img_size 448 --batch_size 2 --grad_accum 1 \
  --seeds 999 --epochs 1 --patience 1 --skip_test \
  --debug_max_train_batches 2 --debug_max_eval_batches 4 \
  --wandb_mode offline --wandb_project fetal-echo-3class \
  --run_dir checkpoints/v17_wandb_offline_smoke
```

This uses only train and validation data. Offline runs can later be uploaded
with `wandb sync <offline-run-directory>`.

## Final online run

Run only after image size and ablations are locked on validation data:

```bash
cd /home/guozhong/mydirectory/USFM-master
CUDA_VISIBLE_DEVICES=0 python3 -u \
  train_heart_sci_level_v17_deid_convnext_patient_balanced_wandb.py \
  --mode frame --img_size 448 --batch_size 6 --grad_accum 2 \
  --frames_per_patient_epoch 16 --seeds 42 123 2026 --tta_hflip \
  --wandb_mode online --wandb_project fetal-echo-3class \
  --wandb_group v17-final-deid-frame \
  --wandb_tags deidentified top-only patient-balanced final \
  --run_dir checkpoints/v17_final_deid_frame_448_three_seed
```

Do not add `--wandb_log_model` until ordinary metric logging is verified. Each
ConvNeXt-B checkpoint is roughly 340 MB, so model artifact upload is optional.

## Logged results

Each seed is a separate W&B run and records:

- Full non-secret configuration and split counts.
- Training loss, training accuracy, encoder/head learning rates and epoch time.
- Validation patient Macro F1, Macro AUC, accuracy and selection score.
- Normal, Simple and Complex patient recall for every epoch.
- Best epoch and all best validation metrics in the run summary.
- Training-history CSV as a metrics artifact.
- Final patient prediction table, confusion matrix and bootstrap files.
- Optional best-checkpoint model artifact.

The aggregate run records three-seed mean and standard deviation, the
same-architecture ensemble, patient predictions and the final report artifact.
No frame path, original patient identifier, external-validation result or API
key is sent to W&B.
