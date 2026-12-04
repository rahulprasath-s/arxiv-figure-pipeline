# Inspect small panels conservatively

`check_zoomed_suitability.py` uses a full figure plus four overlapping crops to
inspect diagrams, multiple panels and uncertain first-pass results. Crops exist
only in memory. Start with `--check-only`, then run on a GPU with the same model
and environment as first-pass screening.

```bash
python scripts/check_zoomed_suitability.py \
  --raw /path/to/raw --model /path/to/models/Qwen2.5-VL-7B-Instruct \
  --first-pass /path/to/outputs/first-pass/screening.jsonl \
  --calibration-labels /path/to/manual-labels.jsonl \
  --output /path/to/outputs/zoom-new --check-only
```

The initial aggressive zoom policy wrongly excluded 21 manually accepted
scientific figures. The corrected `zoom-v2-conservative` policy treats render-only
flags as advisory; other zoom-only objections lead to review rather than automatic
exclusion. Existing first-pass exclusions are preserved and still need auditing.

Saved first-pass and zoom responses can be reconciled on CPU without rerunning
inference:

```bash
python scripts/reconcile_suitability.py \
  --first-pass /path/to/outputs/first-pass/screening.jsonl \
  --zoom-results /path/to/outputs/zoom-old/screening.jsonl \
  --calibration-labels /path/to/manual-labels.jsonl \
  --output /path/to/outputs/reconciled-new
```

The script preserves source results, recomputes model proposals, and records manual
overrides separately from model decisions. Rescuing known examples by manual
override does not demonstrate improved accuracy on unseen figures. Audit fresh
papers before broad filtering. Outputs must be separate from source inputs.
