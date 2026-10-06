# V18.4: return to the V18.2 frame baseline

The controlled development question is whether smoothed cross entropy improves
patient-level generalization compared with focal loss during frame training.
This is NOT frozen-feature MIL or a warm-start from a previously selected task
checkpoint. The encoder is initialized using the same ImageNet procedure as
V18.2 and trained with the classification heads.

Keep the patient-grouped data directory, 448 letterbox preprocessing,
ConvNeXt-B+CBAM, eight sampled frames per patient per epoch, class weights
[1,1.05,1.05], auxiliary objectives, EMA0.999 and validation fusion procedure.
No assumption is made that the auxiliary-loss ablation on frozen MIL transfers
to end-to-end frame training. Both arms use FP32 loss operations; comparison
against historical V18.2 alone does not isolate the loss intervention.

## Runs on the server

Use run_v18_4_frame.sh focal 42 for the matched baseline, then
run_v18_4_frame.sh cross_entropy 42 for the candidate. Both default to GPU0.
Run in tmux after checking GPU0 availability. The launcher prevents duplicate
V18.4 launchers, skips completed runs and resumes incomplete ones. It cannot
prevent other training scripts from occupying GPU0. tmux does not survive reboot.

After evaluating the pair on validation, keep the selected recipe fixed before
running seeds123 and2026. For example, if CE is selected:
run_v18_4_frame.sh cross_entropy 123 2026
The launcher accepts seeds as separate space-delimited integers.

Each seed has its own run directory, last checkpoint, best checkpoint, history
CSV, best validation predictions, final validation predictions and report.
W&B uploads code and numeric metrics at startup/training. Patient predictions
stay local unless the existing explicitly enabled artifact policy includes them.

## Interpretation

Patient NLL/ECE and error confidence complement F1 and all three recalls.
Frame NLL is also recorded, but frame and patient losses have different
weighting and must not be treated as identical quantities. Train loss includes
auxiliary terms; do not directly compare its value to patient NLL.

The checkpoint score remains 0.7 macro F1 + 0.3 minimum class recall.
Checkpoint selection uses the configured fusion0.25; final validation can
select among the prespecified fusion grid. The consistency report compares
the SAME weight, before that final selection. A mismatch halts final reporting.

If CE does not improve generalization, next isolate regularization (one change
such as weight decay) or expert-guided training frame/view quality, not both.
Review difficult Simple cases for visible diagnostic evidence and consistent
labels. Never remove difficult validation/test cases to inflate performance.
No guaranteed 85% threshold or publication outcome follows from these changes.
Keep test/external validation out of tuning; report multi-seed variation and
patient-level confidence intervals only after the final evaluation protocol.
