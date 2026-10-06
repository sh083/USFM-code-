# Full-frame feature MIL controls

The complete standalone training source is train_heart_sci_level_v18_3_fullframe_feature_mil.py, derived from V18.2. Version metadata is 18.3.0; the paper_v18_2 profile preserves the existing loss recipe. It does not import an older training script. Training has not been launched by this change.

## Scientific comparison

Keep the existing V18.2 frame probability-average result as baseline A. The launcher runs B: trainable mean-feature pooling and C: trainable gated-attention pooling. Both B/C use ALL frames, the same frozen completed frame checkpoint, feature cache, projection/head structure, seed, loss, schedule and selection score. The old maximum branch is replaced with the aggregated vector in both controls; comparing directly with the older attention-plus-max implementation changes more than one factor. Mean-feature classification is not the same as averaging frame probabilities. Attention weights indicate model contributions, not proof of lesion localization.

Only deterministic letterbox/RGB/ImageNet normalization is used when extracting cached features. No random image augmentation, feature subsampling or encoder fine-tuning occurs. One examination is one batch item; gradient accumulation combines eight patients. The encoder remains in the checkpoint for standalone evaluation, although its forward pass is bypassed for cached bags.

## Execution

Wait until the frame model's development_validation_only_report.json exists. The supplied launcher checks this before running. In a server tmux session run:

```bash
bash /home/guozhong/mydirectory/USFM-master/run_v18_3_fullframe_controls.sh
```

GPU0 is used. This sequentially trains mean and attention controls and uploads the source and routine training results to W&B using the existing login. It does not start a test evaluation. Repeating the launcher resumes initialized runs. Do not launch the same run twice. Cache creation can take time and prints patient progress. Feature extraction is float32 in small batches; reduce --feature_batch_size to 2 for an extraction OOM. This does not change the number of frames used by MIL.

Each control writes to checkpoints/heart_v18_3_fullframe_{mean,attention}_seed42. Local prediction files include validation_predictions_seed_42.npz and validation_frame_weights_seed_42.csv; manifests preserve the original frame paths for clinical review. These patient-level files are not added to W&B artifacts automatically. Features and manifests are sensitive derived data and remain on the server.

## Provenance and limitations

The source checkpoint path and content hash are pinned per MIL run; a changed source checkpoint fails rather than silently changing features. Cache keys include checkpoint hash, transform, input size, torch version and per-image content hashes. Both initialization and cache extraction require the same data_dir, architecture and input size recorded in the frame checkpoint. Matching a path does not prove cohort integrity: keep split manifests immutable and verify that the source encoder was never trained on internal/external test patients. Raw-byte hashing cannot detect all near-duplicates or confirm clinical diagnoses.

The inherited test lock is per run directory, not a study-wide registry. Keep testing locked while comparing B/C; select the final pipeline on development data. Do not test all candidate configurations and select the best test result. During development no test feature extraction occurs, although the leakage audit hashes test image bytes. The test loader is only constructed after explicit test authorization flags and the run's test-status file are present.

The 60 epochs, no EMA and 1e-4 head LR in the launcher are a prespecified pilot recipe, not established optimal values. Inspect loss and validation trajectories before deciding a final schedule. After the pilot, repeat the chosen recipe using multiple seeds and corresponding same-split frame encoders, then freeze the protocol for testing. Do not infer algorithmic improvement from a different split, checkpoint or frame-filtering policy.

## Checks completed

CPU tests with a small substitute encoder verify complete bags, cache reuse and invalidation, disabled development test loader, pooling permutation invariance, backward computation and rejection of changed source checkpoints. Syntax/import checks pass. Full ConvNeXt feature extraction, full training, GPU memory limits and performance gains have not been verified by this test suite.
