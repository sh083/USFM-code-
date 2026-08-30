# V18 code audit and locked development protocol

Date: 2026-08-30

## Scope

- Source audited: `train_heart_sci_level_v17_deid_convnext_auditable.py`
- Publication candidate: `train_heart_sci_level_v18_deid_convnext_hierarchical_mil.py`
- Primary unit of inference and reporting: patient
- Development data: de-identified top-only, all-frame dataset
- Internal test and future external validation: locked during development

## Material findings corrected in V18

1. The V17 patient sampler emitted all sampled frames from one patient consecutively. With batch size 2, many batches contained one patient and one class. V18 globally disperses sampled indices after equal per-patient selection.
2. V17 MIL used only 12 deterministic validation/test frames. V18 can use all available patient frames at validation and test while retaining 8-16 sampled frames for training.
3. V17 MIL transferred only the frame encoder and discarded trained task heads. V18 initializes both the encoder and task heads from the corresponding seed's frame checkpoint.
4. V17 used simple tanh attention. V18 uses gated attention and combines attention-weighted and max-pooled patient evidence.
5. V17 hierarchical heads affected training but not final probabilities. V18 fuses the direct three-class probability with a coherent Normal-vs-CHD and Simple-vs-Complex decomposition.
6. V17 offered optional TTA only at final evaluation. V18 applies a predeclared TTA setting consistently to validation and final evaluation.
7. V17 allowed repeated internal-test execution. V18 requires explicit one-time acknowledgement and writes a permanent test-status record.
8. V17 bootstrap sampling was not stratified and reported the bootstrap mean as the estimate. V18 reports the observed point estimate with patient-level stratified percentile intervals.
9. V18 records source hash, source snapshot, runtime versions, GPU information, split audit, config, predictions, and W&B metadata.

## Remaining scientific risks not solved by model code

- Near-duplicate images across splits require perceptual-hash review; exact byte duplicate audit alone is insufficient.
- Simple/Complex labels need a written clinical taxonomy and blinded adjudication of ambiguous cases.
- Ultrasound view, acquisition device, gestational age, and image quality may confound predictions and should be audited.
- Horizontal flipping requires clinical justification or a validation ablation because laterality can be meaningful.
- External validation must remain untouched until the model and analysis protocol are frozen.
- No code change can guarantee every class metric exceeds 0.90. Report confidence intervals and all prespecified outcomes even when the target is missed.

## Prespecified development sequence

1. Complete the ongoing V12 de-identified reproduction as a historical control.
2. Run the exact-duplicate and split audit once.
3. Run one-seed V18 frame development on validation only.
4. Perform limited prespecified ablations: plain vs CBAM, hierarchy off vs on, focal vs cross-entropy, horizontal flip off vs on.
5. Freeze one configuration before opening the internal test.
6. Retrain seeds 42, 123, and 2026 from ImageNet initialization and report individual results plus mean and standard deviation.
7. Train one MIL model per corresponding frame seed and compare patient-level frame averaging against MIL.
8. Open the internal test once. Preserve all predictions and stratified bootstrap intervals.
9. Evaluate the untouched external cohort without changing weights, thresholds, fusion weights, or preprocessing.

## Primary reporting

- Primary: patient-level macro F1 with 95% CI.
- Key secondary: per-class sensitivity/recall, per-class F1, macro ROC-AUC, macro PR-AUC, specificity, calibration, and confusion matrix.
- Model selection: `0.7 * patient macro F1 + 0.3 * minimum class recall` on validation only.
- The single ConvNeXt-B model is the primary result; the three-seed ensemble is secondary.
