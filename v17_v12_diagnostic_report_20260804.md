# V17 validation and V12 reproducibility diagnostic

## Technical summary

The de-identified 448-pixel V17 run is the best configuration to carry forward. Relative to the original-image 448-pixel control, it preserved the checkpoint-selection score (0.77802 in both runs), reduced Macro F1 by 0.89 percentage points, and increased minimum class recall by 2.08 points. The 512-pixel run did not improve the selection score or Macro F1. These results do not support the claim that top-only de-identification caused a large general performance loss.

The historical V12 value of test patient Macro F1 0.8878 is reproducible as inference from the currently archived checkpoint, but the training provenance is not yet complete. The V12 log reports test patient Macro F1 0.7773 for its fourth model, while the same checkpoint path later produced 0.8878. The checkpoint file was modified on 17 May 2026, after the 25 April training log, so 0.8878 should not be described as a clean reproduction of the 25 April run until the overwrite or continuation history is resolved.

## V17 comparison

![V17 validation comparison](/Users/hhh/Documents/Codex/2026-06-15/vscode-ssh/v17_validation_comparison_20260804.png)

All three V17 values are patient-level internal-validation results from the same 428-patient split and seed 3407. Test data were not evaluated.

| Configuration | Selection score | Macro F1 | Macro AUC | Accuracy | Normal recall | Simple recall | Complex recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original, 448 | 0.7780 | 0.8079 | 0.9234 | 0.8084 | 0.9021 | 0.7083 | 0.8156 |
| De-identified, 448 | 0.7780 | 0.7990 | 0.9205 | 0.7991 | 0.9161 | 0.7292 | 0.7518 |
| De-identified, 512 | 0.7675 | 0.7925 | 0.9208 | 0.7921 | 0.9091 | 0.7569 | 0.7092 |

The 448 de-identified run trades 6.38 points of Complex recall for gains of 1.40 points in Normal recall and 2.08 points in Simple recall. The unchanged composite score indicates a class-boundary shift rather than a broad loss of discrimination. At 512 pixels, Simple recall rises but Complex recall falls further, reducing the minimum recall and composite score.

## Why V17 does not reproduce V12

V17 changes multiple variables simultaneously. It uses letterbox resizing, mild ultrasound augmentation, patient-balanced frame sampling, a different classifier head, reduced focal weighting, no EMA, no supervised contrastive loss, no AugMix/MixUp, and no five-view TTA. The old V12 branch used square resizing, CBAM and projection heads, focal weights `[1.0, 1.5, 2.0]`, supervised contrastive loss, AugMix, MixUp, EMA, all available frames, and five-view TTA including vertical flipping. Therefore V17's original-image control is not an exact V12 control.

Patient-balanced V17 samples 8 frames per 1,281 training patients, or 10,248 frames per epoch, compared with 46,764 available training frames. This improves patient balance but changes optimization exposure substantially. It is a plausible contributor to the lower validation ceiling and should be tested by increasing the sampled frames per patient without changing other settings.

## V12 provenance limitation

The current checkpoint has SHA-256 `d586edf7ad8067396d0ce10df44d462a141c75ceda8ad8f46bc617e93922a30b`. Its file modification time is 17 May 2026 at 23:28, while the named V12 run began on 25 April 2026. The 17 May V13 log evaluated this checkpoint at test patient Macro F1 0.8878, and a later paper package independently reproduced that inference result. This supports the metric for the frozen file, but not the claim that the file is the untouched output of the 25 April training run.

## Recommended experiment sequence

1. Freeze the V17 selection: de-identified top-only data, 448 pixels, frame mode, and no test evaluation during development.
2. Run seeds 42, 123, and 2026 with the current V17 configuration. Report mean, standard deviation, per-class recall, and patient bootstrap confidence intervals. Do not select the best seed as the paper result.
3. Run a separate V12 provenance reproduction using seed 42 and the exact V12 loss, architecture, augmentation, EMA, and sampling settings. Save to a new directory and prohibit old checkpoint loading.
4. If V17 remains near 0.80 across seeds, perform one-variable ablations in this order: 16 frames per patient per epoch, EMA, then hierarchical loss. Select changes using validation only.
5. After locking the complete configuration, evaluate the internal test set once. Keep the external validation cohort untouched until the final model and decision rule are frozen.

## Interpretation limits

- V17 metrics are validation results; V12 0.8878 is a test result. They are not directly comparable as final performance estimates.
- One seed cannot estimate training variance.
- The V12 checkpoint's training lineage is incomplete despite reproducible inference.
- Hyperparameter or seed selection based on test performance would invalidate the test set for confirmatory reporting.

## Evidence sources

- Three V17 logs and their run-directory `config.json`, `data_split_audit.json`, and development reports.
- V12 training log and original `test_results.json`.
- Frozen V12 audit archive and the later single-model paper package.
- Exact V17 source snapshots stored in each run directory.
