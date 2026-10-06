# Software verification — 2026-09-25

**17 unittest checks passed.** Final suite runtime: 6.336 seconds in the available CPU environment, with pretrained weight downloads disabled for tests.

Environment: local `/opt/miniconda3/envs/USFM/bin/python`; torch 2.6.0; torchvision 0.21.0; NumPy 2.0.2; scikit-learn 1.6.1; Matplotlib 3.9.4. Test data are synthetic RGB images. No result in this report estimates fetal echocardiography performance.

Verified:

1. Changed image contents detected even when file/patient counts are unchanged.
2. Cross-class patient-folder exchange detected with unchanged class counts.
3. Known label-review prefixes cannot conceal cross-split patient overlap.
4. Exact image duplication across splits rejected.
5. Protocol tampering and premature final freeze rejected.
6. Patient ID sorting and rejection of mismatched paired patients.
7. Identical-model paired differences yield zero; known positive differences have the expected sign and magnitude.
8. Nontrivial mean per-seed macro-F1 differences agree with independently computed sklearn metrics.
9. Ablation configs isolate the documented changes; gamma-zero CE matches its weighted, label-smoothed definition.
10. Hierarchical loss and prediction normalization work for all-normal and all-abnormal microbatches.
11. Patient-balanced sampling and patient frame-mean aggregation.
12. Actual ConvNeXt-B + CBAM, standard ConvNeXt-B, ResNet-50 and Swin-T forward passes on CPU, with random weights and 64×64 inputs.
13. Tiny-model train → validation selection → freeze → internal test cache; training prohibited after freeze; tampered test cache rejected.
14. Epoch-boundary resume matches uninterrupted tiny-model parameters exactly on CPU.
15. Complete synthetic validation matrix exports PNG/PDF/SVG; incomplete matrices and smoke-mode final test reports rejected.
16. Mocked W&B offline artifact flow never waits for online completion and never claims a successful upload.
17. Patient-level NPZ upload rejected by the artifact helper.

Also checked: Python compilation; entry-point and init `--help`; shell launcher syntax; visual inspection of all four panels for eight methods using an explicitly watermarked synthetic layout preview. That preview is not included as a paper result.

Not verified in this session: full-resolution CUDA training/backpropagation of the real experiment matrix; scanning the live server dataset; downloadable pretrained weights; W&B online authentication/artifact upload. The actual `publish-code` attempt failed with `ModuleNotFoundError` because this local environment has no W&B SDK. SSH to the configured server was unavailable due to DNS resolution failure. No real model was trained and no real Figure 4 was produced here.
