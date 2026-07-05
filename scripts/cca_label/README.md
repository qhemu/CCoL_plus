# CCA Hand-Labeling for Future Validation

Goal: produce a small set of high-quality CCA segmentation masks on v0
(1500-frame phantom corpus) so we can later **fine-tune MedSAM/SAM2** on
them and run inference on the full corpus. The fine-tuned model's output
becomes "GT for future validation"; **the current model architecture is
not touched** — we only write masks to a new zarr group `data/cca_mask`
when fine-tuning lands.

## Workflow

```
┌────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
│ sample_reference_  │    │ sam2_label.py        │    │ (later)              │
│ frames.py          │ →  │ click + SAM2         │ →  │ finetune_medsam2     │
│                    │    │ → masks/*.npy        │    │ → run on full v0     │
│ 38 stratified PNG  │    │ ~1.5 h human work    │    │ → write data/cca_mask│
└────────────────────┘    └──────────────────────┘    └──────────────────────┘
```

## Step 1: stratified sampling (already done; ~5 s)

```bash
cd /path/to/CCoL_plus
conda activate dp3_tmm
python scripts/cca_label/sample_reference_frames.py
```

Picks **38 frames** from v0 (5 demo ep + 1 val ep), stratified per episode by:
- `transverse_a` (frames 0–83 of each ep, 2 frames spanning brightness)
- `transverse_b` (frames 83–166, same)
- `longitudinal` (frames 166–250, same)
- `contact_loss`  (1 darkest-mean frame per episode if below threshold)

Output:
- `scripts/cca_label/frames/<source>_ep<ep>_idx<gi>.png` — 224×224 RGB US frames
- `scripts/cca_label/manifest.csv` — frame metadata

## Step 2: hand label with SAM2 (~1.5 h human, on RTX 5090)

The SAM2 checkpoint (`sam2.1-hiera-tiny`, ~150 MB) is already snapshotted
to `scripts/cca_label/checkpoints/sam2.1-hiera-tiny/`. The labeler loads
from that local path — **no network call**, ~0.3 s to instantiate.

```bash
conda activate dp3_tmm
python scripts/cca_label/sam2_label.py
```

If you ever delete the local checkpoint and want to re-fetch from HF, you
need `unset ALL_PROXY all_proxy` because `httpx` doesn't speak `socks://`
(the user shell has both http and socks proxy set; only socks is broken).

Per frame UI:
- Window pops up with a US frame.
- **Left-click** = positive point (inside CCA lumen — the dark roundish region).
- **Right-click** = negative point (exclude tissue / outside CCA).
- **Middle-click** = undo last click.
- **Close the window** when done placing points.
- SAM2 runs → mask shown in green overlay.
- Close that window → terminal asks `[y]accept [r]redo [s]skip [q]quit`.

Tips:
- **1 positive click usually works** for transverse (CCA is a clean dark blob).
- **Longitudinal** (a horizontal dark stripe): try 2 positive clicks at the
  endpoints + 1 negative in the surrounding bright tissue if SAM picks the
  wrong band.
- **Contact-loss** frames have no visible CCA → press 's' (skip) immediately,
  no clicks. These are negatives in the eventual training set.
- **Skip cost is zero** — you can skip ambiguous frames; the fine-tune
  doesn't need 38/38, ~25–30 high-quality is enough.

Resume support: re-running the script skips already-labeled frames.

Filtering: `python scripts/cca_label/sam2_label.py --filter "phase==longitudinal"`
to label one phase at a time.

Output:
- `scripts/cca_label/masks/<frame_stem>.npy` — 224×224 bool
- `scripts/cca_label/labels.csv` — audit trail (status, click counts, iou_score)

## Step 3 (later, after labeling done): fine-tune

I'll write `finetune_medsam2_lora.py` once the masks/ dir has ≥25 entries.
Plan: 80/20 split on the hand labels, LoRA on MedSAM2 prompt encoder + mask
decoder, eval IoU on held-out 20 %. Target: IoU ≥ 0.75 → cleared to run on
all 1500 frames.

## Step 4 (later): write masks to zarr without disturbing training

```python
# Sketch — don't run yet
import zarr
z = zarr.open(<demo.zarr>, 'a')
z.create_dataset('data/cca_mask', shape=(1250, 224, 224), dtype='bool',
                 chunks=(50, 224, 224), overwrite=False)  # new group, isolated
# fill from inference, never touch data/img / data/state / data/action
```

The current dataloader (`carotid_dataset.py`) does **not** read `data/cca_mask`,
so adding it has no effect on M0 / M1+ training runs. Future aux-head experiments
just need one extra line in `__getitem__`.

## Rationale (short)

- aaai2027 already runs SAM with centered bbox; ~50 % of frames produce a
  plausible mask (`summary.csv`, 5 ok / ~60 frames). The failure mode is
  **prompt strategy**, not SAM capability.
- We replace "centered bbox" (works only for transverse) with **user-supplied
  click points** for the seed set. SAM2 multi-mask output + IoU score selects
  the best of 3 candidates, so a single click usually suffices.
- 30–50 hand labels is the standard threshold for SAM-family fine-tune (LoRA
  on prompt-enc + mask-dec) — well within reach in one labeling session.

## File layout

```
scripts/cca_label/
├── README.md                    (this file)
├── sample_reference_frames.py   (Step 1)
├── sam2_label.py                (Step 2)
├── manifest.csv                 (38 rows after Step 1)
├── frames/                      (38 PNGs after Step 1)
├── masks/                       (.npy after Step 2)
└── labels.csv                   (audit trail after Step 2)
```
