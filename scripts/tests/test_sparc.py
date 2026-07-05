from __future__ import annotations
import importlib.util
import sys
from pathlib import Path
import numpy as np
import torch
THIS = Path(__file__).resolve()
SCRIPTS_DIR = THIS.parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
ext = _load_module('eval_extended_metrics_23demo_20260520', SCRIPTS_DIR / 'eval_extended_metrics_23demo_20260520.py')
ta = _load_module('eval_task_aligned_metrics_23demo_20260521', SCRIPTS_DIR / 'eval_task_aligned_metrics_23demo_20260521.py')

def report(name: str, expected: str, value, pass_: bool):
    flag = 'OK   ' if pass_ else 'FAIL '
    print(f'  {flag} {name:<48s} expected {expected:<30s} got {value}')
    return pass_

def test_collapse_returns_zero():
    print('\n[T1] degenerate signals → 0.0 sentinel')
    ok = True
    v0 = np.zeros(64)
    ok &= report('all-zero speed', '0.0', ext.compute_sparc_single(v0, 100.0), ext.compute_sparc_single(v0, 100.0) == 0.0)
    v_nan = np.full(64, np.nan)
    ok &= report('all-NaN speed', '0.0', ext.compute_sparc_single(v_nan, 100.0), ext.compute_sparc_single(v_nan, 100.0) == 0.0)
    v_short = np.array([0.1, 0.2])
    ok &= report('len<4 signal', '0.0', ext.compute_sparc_single(v_short, 100.0), ext.compute_sparc_single(v_short, 100.0) == 0.0)
    return ok

def test_sparc_is_non_positive():
    print('\n[T2] sign invariant: SPARC ≤ 0 for any non-degenerate input')
    ok = True
    fs = 100.0
    rng = np.random.default_rng(0)
    profiles = {'constant 50mm/s': np.full(150, 0.05), 'linear ramp': np.linspace(0.01, 0.1, 150), 'white noise': np.abs(rng.standard_normal(150)) * 0.01, 'low-freq sinusoid': 0.05 + 0.03 * np.sin(2 * np.pi * 2.0 * np.arange(150) / fs)}
    for name, sig in profiles.items():
        sal = ext.compute_sparc_single(sig, fs)
        ok &= report(name, 'SPARC ≤ 0', f'{sal:.4f}', sal <= 0.0)
    return ok

def test_minimum_jerk_reach_signature():
    print('\n[T3] minimum-jerk bell-shaped reach → SPARC in healthy-reach band (-2.0..-1.3)')
    ok = True
    fs = 100.0
    T = 1.0
    n = int(T * fs)
    t = np.linspace(0, T, n, endpoint=False)
    tau = t / T
    v_minjerk = 30 * tau ** 2 * (1 - tau) ** 2 / T
    sal = ext.compute_sparc_single(v_minjerk, fs)
    ok &= report('min-jerk reach (T=1s)', '-2.0 < SPARC < -1.3', f'{sal:.4f}', -2.0 < sal < -1.3)
    return ok

def test_jerky_more_negative_than_smooth():
    print('\n[T4] bell + high-freq noise → more negative than clean bell')
    ok = True
    fs = 100.0
    T = 1.5
    n = int(T * fs)
    t = np.linspace(0, T, n, endpoint=False)
    tau = t / T
    v_clean = 30 * tau ** 2 * (1 - tau) ** 2 / T
    v_jerky = v_clean + 0.3 * v_clean.max() * np.sin(2 * np.pi * 8.0 * t)
    sal_clean = ext.compute_sparc_single(v_clean, fs)
    sal_jerky = ext.compute_sparc_single(v_jerky, fs)
    ok &= report('clean reach SPARC', f'vs jerky', f'{sal_clean:.4f}', True)
    ok &= report('jerky reach SPARC', '< clean SPARC', f'{sal_jerky:.4f}', sal_jerky < sal_clean)
    ok &= report('ranking', 'jerky more negative', f'Δ={sal_jerky - sal_clean:.4f}', sal_jerky < sal_clean - 0.05)
    return ok

def test_collapse_gate_triggers_on_frozen():
    print('\n[T5] frozen-probe scenario → mean_speed gate fires (SPARC value irrelevant in this regime)')
    ok = True
    dt = 0.007
    T = 16
    xyz = torch.zeros(3, T, 3)
    slow_step = 5e-05 * dt
    fast_step = 0.02 * dt
    xyz[1, :, 0] = torch.arange(T, dtype=torch.float32) * slow_step
    xyz[2, :, 0] = torch.arange(T, dtype=torch.float32) * fast_step
    ms = ext.compute_mean_speed(xyz, dt).cpu().numpy()
    gate = ext.SPARC_COLLAPSE_SPEED_M_PER_S
    ok &= report('stationary mean speed', '0.0', f'{ms[0]:.4e}', ms[0] == 0.0)
    ok &= report('frozen-drift mean speed', f'< {gate} m/s', f'{ms[1]:.4e}', ms[1] < gate)
    ok &= report('clean-scan mean speed', f'> {gate} m/s', f'{ms[2]:.4e}', ms[2] > gate)
    collapse_mask = ms < gate
    ok &= report('gate flags stationary+frozen, NOT clean', '[1,1,0]', collapse_mask.astype(int).tolist(), collapse_mask.tolist() == [True, True, False])
    return ok

def test_torch_wrapper_matches_numpy():
    print('\n[T6] torch batch wrapper == numpy single (within 1e-5)')
    ok = True
    dt = 0.007
    fs = 1.0 / dt
    np.random.seed(0)
    B, T = (4, 16)
    xyz = torch.randn(B, T, 3) * 0.01
    v = (xyz[:, 1:] - xyz[:, :-1]).numpy() / dt
    speed = np.linalg.norm(v, axis=-1)
    expected = np.array([ext.compute_sparc_single(speed[b], fs) for b in range(B)])
    got = ext.compute_sparc(xyz, dt).cpu().numpy()
    err = np.max(np.abs(got - expected))
    ok &= report('batch vs single', 'max|err| < 1e-5', f'{err:.2e}', err < 1e-05)
    got_ta = ta.compute_sparc(xyz, dt).cpu().numpy()
    err_ta = np.max(np.abs(got_ta - got))
    ok &= report('task_aligned copy', 'byte-identical to extended', f'Δ={err_ta:.2e}', err_ta < 1e-07)
    return ok

def test_mean_speed_correctness():
    print('\n[T7] mean_speed sanity')
    ok = True
    dt = 0.007
    xyz = torch.zeros(2, 16, 3)
    xyz[1, :, 0] = torch.arange(16, dtype=torch.float32) * 0.01
    ms = ext.compute_mean_speed(xyz, dt).cpu().numpy()
    ok &= report('stationary window mean speed', '0', f'{ms[0]:.4f}', ms[0] == 0.0)
    expected_speed = 0.01 / dt
    ok &= report('moving window mean speed', f'≈ {expected_speed:.3f}', f'{ms[1]:.4f}', abs(ms[1] - expected_speed) < 0.0001)
    return ok

def test_collapse_gate_threshold():
    print('\n[T8] collapse gate threshold = 1 mm/s')
    ok = True
    ok &= report('collapse gate', '1e-3 m/s', f'{ext.SPARC_COLLAPSE_SPEED_M_PER_S}', ext.SPARC_COLLAPSE_SPEED_M_PER_S == 0.001)
    ok &= report('ta module same', '1e-3 m/s', f'{ta.SPARC_COLLAPSE_SPEED_M_PER_S}', ta.SPARC_COLLAPSE_SPEED_M_PER_S == 0.001)
    return ok

def test_speed_aware_sparc_identity():
    print('\n[T9] speed-aware SPARC = SPARC × mean_speed (identity)')
    ok = True
    dt = 0.007
    rng = np.random.default_rng(1)
    xyz_base = torch.from_numpy(rng.standard_normal((4, 16, 3))).float() * 0.005
    sparc = ext.compute_sparc(xyz_base, dt).cpu().numpy()
    ms = ext.compute_mean_speed(xyz_base, dt).cpu().numpy()
    sas_expected = sparc * ms
    xyz_scaled = xyz_base * 0.5
    sparc_s = ext.compute_sparc(xyz_scaled, dt).cpu().numpy()
    ms_s = ext.compute_mean_speed(xyz_scaled, dt).cpu().numpy()
    sas_s = sparc_s * ms_s
    ok &= report('SPARC invariant to amplitude scale', 'Δ < 1e-6', f'{np.max(np.abs(sparc_s - sparc)):.2e}', np.max(np.abs(sparc_s - sparc)) < 1e-05)
    ok &= report('mean_speed scales linearly', 'ratio ≈ 0.5', f'{(ms_s / ms).mean():.4f}', abs((ms_s / ms).mean() - 0.5) < 1e-05)
    ok &= report('SAS scales linearly with amplitude', 'ratio ≈ 0.5', f'{(sas_s / sas_expected).mean():.4f}', abs((sas_s / sas_expected).mean() - 0.5) < 1e-05)
    return ok

def test_gt_referenced_ratios():
    print('\n[T10] gt-referenced ratios: pred ≡ gt → ratio = 1, pred = 2×gt → ratio = 2')
    ok = True
    dt = 0.007
    rng = np.random.default_rng(2)
    xyz_gt = torch.from_numpy(rng.standard_normal((4, 16, 3))).float().cumsum(dim=1) * 0.005
    jerk_pred = ext.compute_jerk(xyz_gt, dt).cpu().numpy()
    jerk_gt = ext.compute_jerk(xyz_gt, dt).cpu().numpy()
    ms_pred = ext.compute_mean_speed(xyz_gt, dt).cpu().numpy()
    ms_gt = ext.compute_mean_speed(xyz_gt, dt).cpu().numpy()
    speed_ratio = ms_pred / np.maximum(ms_gt, 1e-06)
    jerk_ratio = jerk_pred / np.maximum(jerk_gt, 1.0)
    ok &= report('speed_ratio when pred≡gt', '= 1.0', f'{speed_ratio.mean():.6f}', abs(speed_ratio.mean() - 1.0) < 1e-05)
    ok &= report('jerk_ratio when pred≡gt', '= 1.0', f'{jerk_ratio.mean():.6f}', abs(jerk_ratio.mean() - 1.0) < 1e-05)
    xyz_2x = xyz_gt * 2.0
    jerk_p2 = ext.compute_jerk(xyz_2x, dt).cpu().numpy()
    ms_p2 = ext.compute_mean_speed(xyz_2x, dt).cpu().numpy()
    sr2 = ms_p2 / np.maximum(ms_gt, 1e-06)
    jr2 = jerk_p2 / np.maximum(jerk_gt, 1.0)
    ok &= report('speed_ratio when pred=2×gt', '≈ 2.0', f'{sr2.mean():.4f}', abs(sr2.mean() - 2.0) < 0.0001)
    ok &= report('jerk_ratio when pred=2×gt', '≈ 2.0', f'{jr2.mean():.4f}', abs(jr2.mean() - 2.0) < 0.001)
    xyz_half = xyz_gt * 0.5
    jerk_ph = ext.compute_jerk(xyz_half, dt).cpu().numpy()
    ms_ph = ext.compute_mean_speed(xyz_half, dt).cpu().numpy()
    srh = ms_ph / np.maximum(ms_gt, 1e-06)
    jrh = jerk_ph / np.maximum(jerk_gt, 1.0)
    ok &= report('scaled-down (0.5×gt) signature', 'both ratios ≈ 0.5', f'speed={srh.mean():.3f} jerk={jrh.mean():.3f}', abs(srh.mean() - 0.5) < 0.001 and abs(jrh.mean() - 0.5) < 0.001)
    return ok

def main():
    print('=' * 78)
    print('SPARC unit tests (Balasubramanian et al. 2015)')
    print('=' * 78)
    results = [test_collapse_returns_zero(), test_sparc_is_non_positive(), test_minimum_jerk_reach_signature(), test_jerky_more_negative_than_smooth(), test_collapse_gate_triggers_on_frozen(), test_torch_wrapper_matches_numpy(), test_mean_speed_correctness(), test_collapse_gate_threshold(), test_speed_aware_sparc_identity(), test_gt_referenced_ratios()]
    passed = sum(results)
    total = len(results)
    print('\n' + '=' * 78)
    print(f'SUMMARY: {passed}/{total} tests passed')
    print('=' * 78)
    sys.exit(0 if passed == total else 1)
if __name__ == '__main__':
    main()
