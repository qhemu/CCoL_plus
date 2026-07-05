from pathlib import Path
HERE = Path('.')
OUTDIR = HERE / 'viz' / 'figs_20p3_main'
OUTDIR.mkdir(parents=True, exist_ok=True)
print('out folder:', OUTDIR.resolve())
REPL = [('carocid_data/carotid_val.zarr', 'carocid_data/v1/split_20p3/carotid_val.zarr'), ('figs_23demo_data', 'figs_20p3_main'), ('M3_23demo_dp3_baseline_20260521', 'M3_dp3_baseline_20p3_20260530'), ('M3_23demo_dp3_us_20260521', 'M3_dp3_us_20p3_20260530'), ('M3_23demo_A_vim_p1_20260521', 'M3_A_vim_p1_20p3_20260530'), ('M3_23demo_B_resnet18_p1_20260521', 'M3_B_resnet18_p1_20p3_20260530'), ('\ndef main():', '\nimport eval_task_aligned_metrics_23demo_20260521 as _eta\n_eta.VAL_ZARR = VAL_ZARR  # 20p3 override\n\n\ndef main():')]
SCRIPTS = [('eval_corruption_v1_20260524.py', 'eval_corruption_v1_20p3_20260531.py'), ('eval_per_phase_v1_20260524.py', 'eval_per_phase_v1_20p3_20260531.py')]
for src, dst in SCRIPTS:
    t = Path(src).read_text()
    for a, b in REPL:
        n = t.count(a)
        assert n >= 1, f'[{src}] missing {a!r}'
        t = t.replace(a, b)
    Path(dst).write_text(t)
    assert 'figs_20p3_main' in t and 'split_20p3' in t and ('M3_A_vim_p1_20p3_20260530' in t)
    assert 'figs_23demo_data' not in t and 'M3_23demo' not in t, f'[{dst}] stale refs remain'
    print(f'wrote {dst}  (VAL_ZARR/OUT_DIR/ARCHS -> 20/3)')
print('done')
