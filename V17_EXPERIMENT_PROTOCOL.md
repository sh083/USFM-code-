# V17 experiment protocol

## 1. Locked patient split

Do not reshuffle the current split. The de-identification key preserves each
patient pseudonym, and the V17 script aborts if a pseudonym occurs in more than
one split.

| Split | Normal | Simple | Complex | Total patients |
|---|---:|---:|---:|---:|
| Train | 430 | 430 | 421 | 1,281 |
| Validation | 143 | 144 | 141 | 428 |
| Internal test | 144 | 144 | 140 | 428 |

The external cohort remains physically and analytically locked. It must not be
passed to the V17 training script, used to choose image size, or used to choose
the hierarchical loss.

## 2. Development comparison: validation only

Use a development-only seed that is not one of the three final seeds. Both
runs use identical settings except image size and write a validation-only
report. `--skip_test` prevents internal-test inference.

```bash
cd /home/guozhong/mydirectory/USFM-master

CUDA_VISIBLE_DEVICES=0 python3 -u train_heart_sci_level_v17_deid_convnext_patient_balanced.py \
  --mode frame --img_size 448 --batch_size 6 --grad_accum 2 \
  --seeds 3407 --skip_test \
  --run_dir checkpoints/v17_dev_frame_448_seed3407 \
  2>&1 | tee train_v17_dev_frame_448_seed3407.log

CUDA_VISIBLE_DEVICES=1 python3 -u train_heart_sci_level_v17_deid_convnext_patient_balanced.py \
  --mode frame --img_size 512 --batch_size 4 --grad_accum 3 \
  --seeds 3407 --skip_test \
  --run_dir checkpoints/v17_dev_frame_512_seed3407 \
  2>&1 | tee train_v17_dev_frame_512_seed3407.log
```

Choose the size with the higher validation `selection_score`. If the scores
differ by less than 0.005, use 448 because it is cheaper and less prone to
overfitting. Do not inspect internal-test results during this choice.

## 3. Optional hierarchical-head ablation

After locking the image size, repeat one validation-only development run with
`--hierarchical`. Adopt it only if the validation selection score improves and
no class recall decreases by more than 0.02. This is an ablation, not an
automatic final setting.

## 4. Final single-frame experiment

Run all three prespecified seeds from scratch in one final directory. Replace
`448` only if the 512 development run won under the rule above. Add
`--hierarchical` only if its validation-only ablation passed.

```bash
CUDA_VISIBLE_DEVICES=0 python3 -u train_heart_sci_level_v17_deid_convnext_patient_balanced.py \
  --mode frame --img_size 448 --batch_size 6 --grad_accum 2 \
  --seeds 42 123 2026 --tta_hflip \
  --run_dir checkpoints/v17_final_frame_448_three_seed \
  2>&1 | tee train_v17_final_frame_448_three_seed.log
```

The final report contains individual-seed metrics, mean and sample standard
deviation, per-seed patient bootstrap intervals, and the secondary three-seed
ConvNeXt-B ensemble with patient bootstrap 95% confidence intervals.

## 5. Patient-level MIL experiment

MIL starts only after the frame model is stable. Use one prespecified frame
checkpoint, 12 uniformly/randomly sampled frames per patient, a frozen
ConvNeXt-B encoder, and attention pooling. This is a patient-level model and is
reported as a separate experiment rather than silently replacing frame
averaging.

```bash
CUDA_VISIBLE_DEVICES=0 python3 -u train_heart_sci_level_v17_deid_convnext_patient_balanced.py \
  --mode mil --img_size 448 --seeds 42 123 2026 --frames_per_patient 12 \
  --frame_checkpoint checkpoints/v17_final_frame_448_three_seed/seed_42/best_patient_score.pth \
  --run_dir checkpoints/v17_final_mil_448_three_seed \
  2>&1 | tee train_v17_final_mil_448_three_seed.log
```

Do not enable `--train_encoder_in_mil` on a 12 GB GPU until the frozen-encoder
MIL result is established. If fine-tuning is later tested, treat it as another
validation-only ablation and use `--mil_frame_chunk 1` with batch size 1.

## 6. Reporting hierarchy

1. Primary: three prespecified ConvNeXt-B seed results, patient-level mean and
   standard deviation.
2. Secondary: same-architecture three-seed probability ensemble and bootstrap
   95% confidence intervals.
3. Innovation analysis: attention MIL versus simple patient mean aggregation.
4. Final confirmatory evidence: one-time locked external validation with no
   recalibration or threshold tuning.

Prespecified targets (`Macro F1 >= 0.86`, `Simple recall >= 0.78`) are useful
engineering gates, but they are not a guarantee of publication. Leakage-free
splits, uncertainty, external transportability, and clinically coherent error
analysis are equally important.
