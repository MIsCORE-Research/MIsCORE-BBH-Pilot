from __future__ import annotations

import os
import sys
import warnings

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"
warnings.filterwarnings("ignore")

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import signal
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DALI_DIR = Path(os.environ["ALLSTAR16_DALI_DIR"])
SUR_H5 = Path(os.environ["ALLSTAR16_NRHybSur3dq8"])

M_SUN_SEC = 4.925490947e-6
MODE_LIST: List[Tuple[int, int]] = [(2, m) for m in range(-2, 3)] + [(3, m) for m in range(-3, 4)]


class _Timeout(Exception):
    pass


def _alarm_hdl(signum: int, frame: Any) -> None:
    raise _Timeout("timeout")


def _compact_u(u_lo: float, u_hi: float) -> np.ndarray:
    a = max(float(u_lo), -26000.0)
    b = min(float(u_hi), 95.0)
    if a < -120.0:
        return np.concatenate([np.arange(a, -120.0, 1.0), np.arange(-120.0, b + 1e-9, 0.25)])
    return np.arange(a, b + 1e-9, 0.25)


def _interp_h12(u_src: np.ndarray, h12_src: np.ndarray, u_dst: np.ndarray) -> np.ndarray:
    out = np.empty((len(u_dst), 12), dtype=np.complex64)
    for j in range(12):
        out[:, j] = (
            np.interp(u_dst, u_src, h12_src[:, j].real, left=0.0, right=0.0)
            + 1j * np.interp(u_dst, u_src, h12_src[:, j].imag, left=0.0, right=0.0)
        ).astype(np.complex64)
    return out


def _effective_start_om_p1(gi: Dict[str, Any]) -> float:
    """Pure-IC P1 start frequency using only generator_ic metadata."""
    om_ref = float(gi["om_ref"])
    f_ref = float(gi["f_ref_hz"])
    f_low = float(gi["f_low"])
    M_tot = float(gi["M_tot"])
    if f_ref < 0.5 * f_low:
        f_tgt = 0.70 * f_low
        om_tgt = f_tgt * math.pi * M_tot * M_SUN_SEC
        return max(om_ref, min(om_tgt, 0.017))
    return om_ref


def _write_json_strict(path: Path, obj: Any) -> None:
    def _clean(x: Any) -> Any:
        if isinstance(x, dict):
            return {str(k): _clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_clean(v) for v in x]
        if isinstance(x, (np.bool_, bool)):
            return bool(x)
        if isinstance(x, (np.integer, int)):
            return int(x)
        if isinstance(x, (np.floating, float)):
            fv = float(x)
            return fv if math.isfinite(fv) else None
        return x

    txt = json.dumps(_clean(obj), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)


def _extract_dali_forked(EOBRun_module: Any, ev: Dict[str, Any], shm: Path, timeout_s: int = 60):
    if shm.exists():
        shm.unlink()
    err_f = shm.with_suffix(".err")
    if err_f.exists():
        err_f.unlink()
    gi = ev["generator_ic"]
    q = max(float(gi["q"]), 1.0)
    nu = q / ((1.0 + q) ** 2)
    c1 = gi["c1_lvk"]
    c2 = gi["c2_lvk"]
    cp = float(gi["chi_p"])
    is_prec = cp > 1e-4
    om_use = _effective_start_om_p1(gi)
    f0 = max(0.95 * om_use / math.pi, 0.0012)
    t0 = time.perf_counter()
    pid = os.fork()
    if pid == 0:
        try:
            dn = os.open(os.devnull, os.O_WRONLY)
            os.dup2(dn, 1)
            os.dup2(dn, 2)
            os.close(dn)
            signal.signal(signal.SIGALRM, _alarm_hdl)
            signal.alarm(timeout_s)
            pars = {
                "M": 1.0, "q": q,
                "chi1x": float(c1[0]) if is_prec else 0.0, "chi1y": float(c1[1]) if is_prec else 0.0, "chi1z": float(c1[2]),
                "chi2x": float(c2[0]) if is_prec else 0.0, "chi2y": float(c2[1]) if is_prec else 0.0, "chi2z": float(c2[2]),
                "chi1": float(c1[2]), "chi2": float(c2[2]),
                "LambdaAl2": 0.0, "LambdaBl2": 0.0, "ecc": 0.0, "distance": 1.0, "domain": 0,
                "use_spins": 2 if is_prec else 1, "use_geometric_units": "yes",
                "initial_frequency": f0, "interp_uniform_grid": "yes", "dt_interp": 0.5, "dt": 0.5,
                "use_mode_lm": [0, 1, 2, 3, 4], "arg_out": "yes", "output_hpc": "no", "errors_to_warnings": "yes",
            }
            if is_prec:
                pars["spin_flx"] = "EOB"
            t, _, _, hlm, _ = EOBRun_module.EOBRunPy(pars)
            t_arr = np.asarray(t, float)
            n_t = len(t_arr)
            z0 = np.zeros(n_t, complex)

            def mp(k: int):
                ks = str(k)
                if ks not in hlm:
                    return z0
                a, ph = hlm[ks]
                return nu * np.asarray(a, float) * np.exp(-1j * np.asarray(ph, float))

            def mn(k: int, lv: int):
                if is_prec:
                    ks = f"-{k}"
                    if ks not in hlm:
                        return z0
                    a, ph = hlm[ks]
                    return nu * np.asarray(a, float) * np.exp(-1j * np.asarray(ph, float))
                return ((-1) ** lv) * np.conj(mp(k))

            def m0(lv: int):
                ks = f"{lv}0"
                if is_prec and ks in hlm:
                    a, ph = hlm[ks]
                    return nu * np.asarray(a, float) * np.exp(-1j * np.asarray(ph, float))
                return z0

            h12 = np.column_stack([
                mn(1, 2), mn(0, 2), m0(2), mp(0), mp(1),
                mn(4, 3), mn(3, 3), mn(2, 3), m0(3), mp(2), mp(3), mp(4),
            ])
            assert np.all(np.isfinite(h12)), "non-finite h12"
            p2 = np.sum(np.abs(h12[:, :5]) ** 2, axis=1)
            u_src = t_arr - float(t_arr[int(np.argmax(p2))])
            ug = _compact_u(u_src[0], u_src[-1])
            hg = _interp_h12(u_src, h12, ug)
            np.savez(shm, u=ug, h12=hg, u_start=np.array([float(u_src[0])]), u_end=np.array([float(u_src[-1])]))
            signal.alarm(0)
            os._exit(0)
        except _Timeout:
            os._exit(124)
        except BaseException as exc:
            err_f.write_text(f"{type(exc).__name__}:{str(exc)[:120]}", encoding="utf-8")
            signal.alarm(0)
            os._exit(1)
    _, st = os.waitpid(pid, 0)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rc = os.WEXITSTATUS(st) if os.WIFEXITED(st) else -1
    if rc == 0 and shm.exists():
        with np.load(shm, allow_pickle=False) as z:
            return True, z["u"].copy(), z["h12"].copy(), float(z["u_start"][0]), float(z["u_end"][0]), ms, "OK"
    err = "TIMEOUT" if rc == 124 else (err_f.read_text(encoding="utf-8") if err_f.exists() else f"rc={rc}")
    return False, None, None, 0.0, 0.0, ms, err


def _extract_phase_a_dali(events: List[Dict[str, Any]], shm: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    sys.path.insert(0, str(DALI_DIR))
    import EOBRun_module
    arrays: Dict[str, np.ndarray] = {}
    meta: Dict[str, Any] = {}
    n_ok = 0
    for ev in events:
        ek = f"{ev['dataset']}__{ev['sid']}"
        gi = ev["generator_ic"]
        official = bool(float(gi["q"]) <= 10.05 and float(gi["ecc"]) <= 0.35)
        ok, ug, hg, us, ue, ms, msg = _extract_dali_forked(EOBRun_module, ev, shm, timeout_s=60)
        if ok:
            arrays[f"{ek}__TEOBResumS_Dali__u"] = ug
            arrays[f"{ek}__TEOBResumS_Dali__h12"] = hg
            n_ok += 1
        meta[ek] = {
            "ok": ok,
            "official": official,
            "status": ("OK_OFFICIAL" if (ok and official) else ("OK_EXTRAP" if ok else f"FAIL:{msg}")),
            "u_start": round(us, 1),
            "u_end": round(ue, 1),
            "ms": ms,
            "msg": msg,
        }
    print(f"  [Phase A] TEOBResumS_Dali: {n_ok}/{len(events)} OK", flush=True)
    return arrays, meta


def _extract_pyseobnr_one(generate_modes_opt: Any, ev: Dict[str, Any], model_name: str, fs: float = 4096.0):
    gi = ev["generator_ic"]
    q = max(float(gi["q"]), 1.0)
    M_tot = float(gi["M_tot"])
    om_ref = _effective_start_om_p1(gi)
    om_start = max(om_ref * 0.90, 0.0012)
    c1 = [float(x) for x in gi["c1_lvk"]]
    c2 = [float(x) for x in gi["c2_lvk"]]
    settings: Dict[str, Any] = {"dt": 1.0 / fs, "M": M_tot, "lmax_nyquist": 3, "postadiabatic": True}
    kw: Dict[str, Any] = {"omega_ref": om_ref, "settings": settings}
    if model_name == "SEOBNRv5PHM_asym":
        approx = "SEOBNRv5PHM"
        settings["enable_antisymmetric_modes"] = True
        chi1, chi2 = c1, c2
    elif model_name == "SEOBNRv5PHM_sym":
        approx = "SEOBNRv5PHM"
        settings["enable_antisymmetric_modes"] = False
        chi1, chi2 = c1, c2
    elif model_name == "SEOBNRv5HM":
        approx = "SEOBNRv5HM"
        chi1, chi2 = float(c1[2]), float(c2[2])
    elif model_name == "SEOBNRv5EHM_e0":
        approx = "SEOBNRv5EHM"
        chi1, chi2 = float(c1[2]), float(c2[2])
        kw["eccentricity"] = 0.0
        kw["rel_anomaly"] = 0.0
    else:
        raise ValueError(model_name)

    t0 = time.perf_counter()
    try:
        t_arr, modes = generate_modes_opt(q, chi1, chi2, om_start, approximant=approx, **kw)
    except Exception:
        settings["postadiabatic"] = False
        t_arr, modes = generate_modes_opt(q, chi1, chi2, om_start, approximant=approx, **kw)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    t_m = np.asarray(t_arr, dtype=np.float64)
    h12 = np.zeros((len(t_m), 12), dtype=np.complex128)
    for j, (ell, m) in enumerate(MODE_LIST):
        k1, k2 = f"{ell},{m}", (ell, m)
        if k1 in modes:
            h12[:, j] = np.asarray(modes[k1], dtype=np.complex128)
        elif k2 in modes:
            h12[:, j] = np.asarray(modes[k2], dtype=np.complex128)
        elif model_name in ("SEOBNRv5HM", "SEOBNRv5EHM_e0"):
            kn1, kn2 = f"{ell},{-m}", (ell, -m)
            if kn1 in modes:
                h12[:, j] = ((-1) ** ell) * np.conj(np.asarray(modes[kn1], dtype=np.complex128))
            elif kn2 in modes:
                h12[:, j] = ((-1) ** ell) * np.conj(np.asarray(modes[kn2], dtype=np.complex128))
    norm2 = np.sum(np.abs(h12) ** 2, axis=1)
    k_pk = int(np.argmax(norm2))
    u_src = t_m - float(t_m[k_pk])
    ug = _compact_u(u_src[0], u_src[-1])
    hg = _interp_h12(u_src, h12, ug)
    del modes, t_arr
    return ug, hg, float(u_src[0]), float(u_src[-1]), ms


def _extract_fd_modes(
    lal: Any, lalsim: Any, ev: Dict[str, Any], approx: Any,
    pv: Optional[int] = None, set_l0: bool = True, use_xphm_fn: bool = False, al_only: bool = False,
):
    gi = ev["generator_ic"]
    q = float(gi["q"])
    M_tot = float(gi["M_tot"])
    c1 = [0.0, 0.0, float(gi["c1_lvk"][2])] if al_only else gi["c1_lvk"]
    c2 = [0.0, 0.0, float(gi["c2_lvk"][2])] if al_only else gi["c2_lvk"]
    M_sec = M_tot * M_SUN_SEC
    dist = 100.0 * 1e6 * lal.PC_SI
    geom_scale = dist / (M_sec * lal.C_SI)
    m1 = (q / (1.0 + q)) * M_tot * lal.MSUN_SI
    m2 = (1.0 / (1.0 + q)) * M_tot * lal.MSUN_SI
    om_use = _effective_start_om_p1(gi)
    f_ref = om_use / (math.pi * M_sec)
    f_min = max(0.88 * f_ref, 3.0)
    df = 0.015625
    f_nyq = 2048.0
    f_max = 1024.0
    d_x = lal.CreateDict()
    if pv is not None:
        lalsim.SimInspiralWaveformParamsInsertPhenomXPrecVersion(d_x, int(pv))
    if set_l0:
        lalsim.SimInspiralWaveformParamsInsertPhenomXPHMModesL0Frame(d_x, 1)
    t0 = time.perf_counter()
    if use_xphm_fn:
        hlm_fd = lalsim.SimIMRPhenomXPHMModes(
            m1, m2, float(c1[0]), float(c1[1]), float(c1[2]),
            float(c2[0]), float(c2[1]), float(c2[2]),
            df, f_min, f_max, f_ref, 0.0, dist, 0.0, d_x,
        )
    else:
        hlm_fd = lalsim.SimInspiralChooseFDModes(
            m1, m2, float(c1[0]), float(c1[1]), float(c1[2]),
            float(c2[0]), float(c2[1]), float(c2[2]),
            df, f_min, f_max, f_ref, 0.0, dist, 0.0, d_x, approx,
        )
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    m22_f = lalsim.SphHarmFrequencySeriesGetMode(hlm_fd, 2, 2)
    mid = len(m22_f.data.data) // 2
    n_half = int(round(f_nyq / df))
    n_fft = 2 * n_half
    dt = 1.0 / (n_fft * df)
    h12_full = np.zeros((n_fft, 12), dtype=np.complex128)
    for j, (ell, m) in enumerate(MODE_LIST):
        md = lalsim.SphHarmFrequencySeriesGetMode(hlm_fd, ell, m)
        if md is None:
            continue
        arr = np.asarray(md.data.data, dtype=np.complex128) * (geom_scale * np.exp(1j * m * (math.pi / 2.0)))
        spec = np.zeros(n_fft, dtype=np.complex128)
        n_pos = min(len(arr) - mid, n_half)
        spec[:n_pos] = arr[mid:mid + n_pos]
        n_neg = min(mid, n_half - 1)
        if n_neg > 0:
            spec[n_fft - n_neg:] = arr[mid - n_neg:mid]
        h12_full[:, j] = np.roll(np.fft.ifft(spec) * (n_fft * df), n_fft // 2)
    norm2 = np.sum(np.abs(h12_full) ** 2, axis=1)
    hw = min(int(4.0 / dt), n_fft // 4)
    c0 = n_fft // 2
    k_pk = c0 - hw + int(np.argmax(norm2[c0 - hw:c0 + hw]))
    u_all = ((np.arange(n_fft, dtype=np.float64) - k_pk) * dt) / M_sec
    nu = (q / (1.0 + q)) * (1.0 / (1.0 + q))
    v0 = max(om_use, 1e-4) ** (1.0 / 3.0)
    t_chirp_est = 1.4 * 5.0 / (256.0 * max(nu, 1e-4) * (v0 ** 8))
    u_lo = max(-26000.0, -max(t_chirp_est, 6000.0))
    ug = _compact_u(u_lo, 95.0)
    hg = _interp_h12(u_all, h12_full, ug)
    return ug, hg, float(u_lo), 95.0, ms


def _extract_td_modes_forked(lal: Any, lalsim: Any, ev: Dict[str, Any], approx_name: str, shm_td: Path, timeout_s: int = 60, al_only: bool = False):
    if shm_td.exists():
        shm_td.unlink()
    err_f = shm_td.with_suffix(".err")
    if err_f.exists():
        err_f.unlink()
    gi = ev["generator_ic"]
    q = float(gi["q"])
    M_tot = float(gi["M_tot"])
    c1 = [0.0, 0.0, float(gi["c1_lvk"][2])] if al_only else gi["c1_lvk"]
    c2 = [0.0, 0.0, float(gi["c2_lvk"][2])] if al_only else gi["c2_lvk"]
    M_sec = M_tot * M_SUN_SEC
    dist = 100.0 * 1e6 * lal.PC_SI
    geom_scale = dist / (M_sec * lal.C_SI)
    m1 = (q / (1.0 + q)) * M_tot * lal.MSUN_SI
    m2 = (1.0 / (1.0 + q)) * M_tot * lal.MSUN_SI
    om_use = _effective_start_om_p1(gi)
    f_ref = om_use / (math.pi * M_sec)
    f_min = max(0.92 * f_ref, 3.0)
    dt = 1.0 / 4096.0
    approx = getattr(lalsim, approx_name)
    t0 = time.perf_counter()
    pid = os.fork()
    if pid == 0:
        try:
            dn = os.open(os.devnull, os.O_WRONLY)
            os.dup2(dn, 1)
            os.dup2(dn, 2)
            os.close(dn)
            signal.signal(signal.SIGALRM, _alarm_hdl)
            signal.alarm(timeout_s)
            hlm_td = lalsim.SimInspiralChooseTDModes(
                0.0, dt, m1, m2,
                float(c1[0]), float(c1[1]), float(c1[2]),
                float(c2[0]), float(c2[1]), float(c2[2]),
                f_min, f_ref, dist, None, 3, approx,
            )
            m22 = lalsim.SphHarmTimeSeriesGetMode(hlm_td, 2, 2)
            n_pts = len(m22.data.data)
            h12 = np.zeros((n_pts, 12), dtype=np.complex128)
            for j, (ell, m) in enumerate(MODE_LIST):
                md = lalsim.SphHarmTimeSeriesGetMode(hlm_td, ell, m)
                if md is not None:
                    h12[:, j] = np.asarray(md.data.data, dtype=np.complex128) * (geom_scale * np.exp(1j * m * (math.pi / 2.0)))
            k_pk = int(np.argmax(np.sum(np.abs(h12) ** 2, axis=1)))
            u_src = ((np.arange(n_pts, dtype=np.float64) - k_pk) * dt) / M_sec
            ug = _compact_u(u_src[0], u_src[-1])
            hg = _interp_h12(u_src, h12, ug)
            np.savez(shm_td, u=ug, h12=hg, u_start=np.array([float(u_src[0])]), u_end=np.array([float(u_src[-1])]))
            signal.alarm(0)
            os._exit(0)
        except _Timeout:
            os._exit(124)
        except BaseException as exc:
            err_f.write_text(f"{type(exc).__name__}:{str(exc)[:120]}", encoding="utf-8")
            signal.alarm(0)
            os._exit(1)
    _, st = os.waitpid(pid, 0)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rc = os.WEXITSTATUS(st) if os.WIFEXITED(st) else -1
    if rc == 0 and shm_td.exists():
        with np.load(shm_td, allow_pickle=False) as z:
            return True, z["u"].copy(), z["h12"].copy(), float(z["u_start"][0]), float(z["u_end"][0]), ms, "OK"
    err = "TIMEOUT" if rc == 124 else (err_f.read_text(encoding="utf-8") if err_f.exists() else f"rc={rc}")
    return False, None, None, 0.0, 0.0, ms, err


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-prefix", type=str, default="holdout100_wsl_16models")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    events = man["events"]
    n_ev = len(events)
    n_aligned = sum(1 for e in events if e["frontier"] == "QC_Aligned")

    t_all = time.perf_counter()
    print(f"=== 16-model standalone regeneration (n={n_ev}, aligned={n_aligned}, Strict P1) ===", flush=True)
    arrays: Dict[str, np.ndarray] = {}
    meta: Dict[str, Any] = {
        "schema": "allstar16_regeneration_v1",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "manifest": str(args.manifest),
        "n_events": n_ev,
        "n_aligned": n_aligned,
        "events": {f"{e['dataset']}__{e['sid']}": {} for e in events},
        "models_roster": [],
    }

    shm_d = Path(f"/dev/shm/m5_dali_{os.getpid()}.npz")
    a_dali, m_dali = _extract_phase_a_dali(events, shm_d)
    arrays.update(a_dali)
    for ek, info in m_dali.items():
        meta["events"][ek]["TEOBResumS_Dali"] = info
    if shm_d.exists():
        shm_d.unlink()
    if shm_d.with_suffix(".err").exists():
        shm_d.with_suffix(".err").unlink()

    print("\n[Phase B] Loading LALSuite, pyseobnr, gwsurrogate...", flush=True)
    import lal
    import lalsimulation as lalsim
    import gwsurrogate
    from pyseobnr.generate_waveform import generate_modes_opt

    for m_name, al_only in [
        ("SEOBNRv5PHM_asym", False),
        ("SEOBNRv5PHM_sym", False),
        ("SEOBNRv5HM", True),
        ("SEOBNRv5EHM_e0", True),
    ]:
        n_ok = 0
        for ev in events:
            ek = f"{ev['dataset']}__{ev['sid']}"
            if al_only and ev["frontier"] != "QC_Aligned":
                meta["events"][ek][m_name] = {"ok": False, "official": False, "status": "UNSUPPORTED_PRECESSING", "msg": "aligned-only model"}
                continue
            try:
                ug, hg, us, ue, ms = _extract_pyseobnr_one(generate_modes_opt, ev, m_name)
                arrays[f"{ek}__{m_name}__u"] = ug
                arrays[f"{ek}__{m_name}__h12"] = hg
                meta["events"][ek][m_name] = {
                    "ok": True, "official": True, "status": "OK_OFFICIAL",
                    "u_start": round(us, 1), "u_end": round(ue, 1), "ms": ms, "msg": "OK",
                }
                n_ok += 1
            except Exception as exc:
                meta["events"][ek][m_name] = {
                    "ok": False, "official": True, "status": "FAIL_GEN",
                    "u_start": 0.0, "u_end": 0.0, "ms": 0.0, "msg": f"{type(exc).__name__}:{str(exc)[:120]}",
                }
        gc.collect()
        denom = n_aligned if al_only else n_ev
        print(f"  {m_name:24s}: {n_ok}/{denom} OK ({time.perf_counter()-t_all:.1f}s)", flush=True)

    fd_specs = [
        ("IMRPhenomXO4a", lalsim.IMRPhenomXO4a, None, True, False, False),
        ("IMRPhenomXPNR", lalsim.IMRPhenomXPNR, None, True, False, False),
        ("IMRPhenomXPHM", lalsim.IMRPhenomXPHM, 223, True, True, False),
        ("IMRPhenomXPHM_SpinTaylor", lalsim.IMRPhenomXPHM, 320, True, True, False),
        ("IMRPhenomXHM", lalsim.IMRPhenomXHM, None, False, False, True),
    ]
    for m_name, ap, pv, l0, use_xfn, al_only in fd_specs:
        n_ok = 0
        for ev in events:
            ek = f"{ev['dataset']}__{ev['sid']}"
            gi = ev["generator_ic"]
            if al_only and ev["frontier"] != "QC_Aligned":
                meta["events"][ek][m_name] = {"ok": False, "official": False, "status": "UNSUPPORTED_PRECESSING", "msg": "aligned-only model"}
                continue
            off = True
            if m_name == "IMRPhenomXPNR":
                off = bool(float(gi["q"]) <= 8.05 and float(np.linalg.norm(gi["c1_lvk"])) <= 0.81 and float(np.linalg.norm(gi["c2_lvk"])) <= 0.81)
            try:
                ug, hg, us, ue, ms = _extract_fd_modes(lal, lalsim, ev, ap, pv=pv, set_l0=l0, use_xphm_fn=use_xfn, al_only=al_only)
                arrays[f"{ek}__{m_name}__u"] = ug
                arrays[f"{ek}__{m_name}__h12"] = hg
                meta["events"][ek][m_name] = {
                    "ok": True, "official": off,
                    "status": ("OK_OFFICIAL" if off else "OK_EXTRAP"),
                    "u_start": round(us, 1), "u_end": round(ue, 1), "ms": ms, "msg": "OK",
                }
                n_ok += 1
            except Exception as exc:
                meta["events"][ek][m_name] = {
                    "ok": False, "official": off, "status": "FAIL_GEN",
                    "u_start": 0.0, "u_end": 0.0, "ms": 0.0, "msg": f"{type(exc).__name__}:{str(exc)[:120]}",
                }
        denom = n_aligned if al_only else n_ev
        print(f"  {m_name:24s}: {n_ok}/{denom} OK ({time.perf_counter()-t_all:.1f}s)", flush=True)

    shm_td = Path(f"/dev/shm/m5_td_{os.getpid()}.npz")
    for m_name, al_only in [
        ("IMRPhenomTPHM", False),
        ("SEOBNRv4PHM", False),
        ("IMRPhenomTHM", True),
        ("SEOBNRv4HM_PA", True),
    ]:
        n_ok = 0
        for ev in events:
            ek = f"{ev['dataset']}__{ev['sid']}"
            if al_only and ev["frontier"] != "QC_Aligned":
                meta["events"][ek][m_name] = {"ok": False, "official": False, "status": "UNSUPPORTED_PRECESSING", "msg": "aligned-only model"}
                continue
            ok, ug, hg, us, ue, ms, msg = _extract_td_modes_forked(lal, lalsim, ev, m_name, shm_td, timeout_s=60, al_only=al_only)
            if ok:
                arrays[f"{ek}__{m_name}__u"] = ug
                arrays[f"{ek}__{m_name}__h12"] = hg
                n_ok += 1
            meta["events"][ek][m_name] = {
                "ok": ok, "official": True, "status": ("OK_OFFICIAL" if ok else f"FAIL:{msg}"),
                "u_start": round(us, 1), "u_end": round(ue, 1), "ms": ms, "msg": msg,
            }
        denom = n_aligned if al_only else n_ev
        print(f"  {m_name:24s}: {n_ok}/{denom} OK ({time.perf_counter()-t_all:.1f}s)", flush=True)
    if shm_td.exists():
        shm_td.unlink()
    if shm_td.with_suffix(".err").exists():
        shm_td.with_suffix(".err").unlink()

    sur3 = gwsurrogate.LoadSurrogate(str(SUR_H5))
    n_ok = 0
    for ev in events:
        ek = f"{ev['dataset']}__{ev['sid']}"
        gi = ev["generator_ic"]
        if ev["frontier"] != "QC_Aligned":
            meta["events"][ek]["NRHybSur3dq8"] = {"ok": False, "official": False, "status": "UNSUPPORTED_PRECESSING", "msg": "aligned-only surrogate"}
            continue
        q = float(gi["q"])
        off = bool(q <= 8.01 and abs(gi["c1_lvk"][2]) <= 0.81 and abs(gi["c2_lvk"][2]) <= 0.81)
        om_use = _effective_start_om_p1(gi)
        f_ref = om_use / math.pi
        f_low_s = max(0.92 * f_ref, 0.0012)
        t0 = time.perf_counter()
        try:
            kw = {"dt": 0.5, "f_low": f_low_s, "f_ref": f_ref, "units": "dimensionless"}
            if not off:
                kw["unlimited_extrapolation"] = True
            t_s, h_d, _ = sur3(q, [0.0, 0.0, float(gi["c1_lvk"][2])], [0.0, 0.0, float(gi["c2_lvk"][2])], **kw)
            h12 = np.zeros((len(t_s), 12), dtype=np.complex128)
            for j, (ell, m) in enumerate(MODE_LIST):
                if (ell, m) in h_d:
                    h12[:, j] = h_d[(ell, m)]
                elif (ell, -m) in h_d:
                    h12[:, j] = ((-1) ** ell) * np.conj(h_d[(ell, -m)])
            k_pk = int(np.argmax(np.sum(np.abs(h12[:, :5]) ** 2, axis=1)))
            u_src = np.asarray(t_s, float) - float(t_s[k_pk])
            ug = _compact_u(u_src[0], u_src[-1])
            hg = _interp_h12(u_src, h12, ug)
            arrays[f"{ek}__NRHybSur3dq8__u"] = ug
            arrays[f"{ek}__NRHybSur3dq8__h12"] = hg
            meta["events"][ek]["NRHybSur3dq8"] = {
                "ok": True, "official": off,
                "status": ("OK_OFFICIAL" if off else "OK_EXTRAP"),
                "u_start": round(float(u_src[0]), 1), "u_end": round(float(u_src[-1]), 1),
                "ms": round((time.perf_counter() - t0) * 1000.0, 2), "msg": "OK",
            }
            n_ok += 1
        except Exception as exc:
            meta["events"][ek]["NRHybSur3dq8"] = {
                "ok": False, "official": off, "status": "FAIL_GEN",
                "u_start": 0.0, "u_end": 0.0, "ms": 0.0, "msg": f"{type(exc).__name__}:{str(exc)[:120]}",
            }
    del sur3
    gc.collect()
    print(f"  {'NRHybSur3dq8':24s}: {n_ok}/{n_aligned} aligned OK ({time.perf_counter()-t_all:.1f}s)", flush=True)

    sur7 = gwsurrogate.LoadSurrogate("NRSur7dq4")
    n_ok = 0
    for ev in events:
        ek = f"{ev['dataset']}__{ev['sid']}"
        gi = ev["generator_ic"]
        q = float(gi["q"])
        if q > 4.05:
            meta["events"][ek]["NRSur7dq4"] = {"ok": False, "official": False, "status": "UNSUPPORTED_HIGHQ", "msg": f"q={q:.2f}>4.0"}
            continue
        c1 = gi["c1_lvk"]
        c2 = gi["c2_lvk"]
        off = bool(q <= 4.01 and float(np.linalg.norm(c1)) <= 0.81 and float(np.linalg.norm(c2)) <= 0.81)
        f_ref = float(gi["om_ref"]) / math.pi
        t0 = time.perf_counter()
        try:
            try:
                t_s, h_d, _ = sur7(q, c1, c2, dt=0.5, f_low=0.0, f_ref=f_ref, units="dimensionless")
            except Exception:
                t_s, h_d, _ = sur7(q, c1, c2, dt=0.5, f_low=0.0, units="dimensionless")
            h12 = np.zeros((len(t_s), 12), dtype=np.complex128)
            for j, (ell, m) in enumerate(MODE_LIST):
                if (ell, m) in h_d:
                    h12[:, j] = h_d[(ell, m)]
            k_pk = int(np.argmax(np.sum(np.abs(h12[:, :5]) ** 2, axis=1)))
            u_src = np.asarray(t_s, float) - float(t_s[k_pk])
            ug = _compact_u(u_src[0], u_src[-1])
            hg = _interp_h12(u_src, h12, ug)
            arrays[f"{ek}__NRSur7dq4__u"] = ug
            arrays[f"{ek}__NRSur7dq4__h12"] = hg
            meta["events"][ek]["NRSur7dq4"] = {
                "ok": True, "official": off,
                "status": ("OK_OFFICIAL" if off else "OK_EXTRAP"),
                "u_start": round(float(u_src[0]), 1), "u_end": round(float(u_src[-1]), 1),
                "ms": round((time.perf_counter() - t0) * 1000.0, 2), "msg": "OK",
            }
            n_ok += 1
        except Exception as exc:
            meta["events"][ek]["NRSur7dq4"] = {
                "ok": False, "official": off, "status": "FAIL_GEN",
                "u_start": 0.0, "u_end": 0.0, "ms": 0.0, "msg": f"{type(exc).__name__}:{str(exc)[:120]}",
            }
    del sur7
    gc.collect()
    print(f"  {'NRSur7dq4':24s}: {n_ok} q<=4.05 OK ({time.perf_counter()-t_all:.1f}s)", flush=True)

    meta["models_roster"] = [
        "SEOBNRv5PHM_asym", "SEOBNRv5PHM_sym", "IMRPhenomXO4a", "IMRPhenomXPNR",
        "IMRPhenomXPHM", "IMRPhenomXPHM_SpinTaylor", "IMRPhenomTPHM", "SEOBNRv4PHM",
        "TEOBResumS_Dali",
        "SEOBNRv5HM", "SEOBNRv5EHM_e0", "IMRPhenomXHM", "IMRPhenomTHM", "SEOBNRv4HM_PA",
        "NRHybSur3dq8", "NRSur7dq4",
    ]
    out_npz = out_dir / f"{args.out_prefix}_nopickle.npz"
    out_meta = out_dir / f"{args.out_prefix}_meta.json"
    np.savez_compressed(out_npz, **arrays)
    with np.load(out_npz, allow_pickle=False) as zchk:
        for k in zchk.files:
            assert zchk[k].dtype != object and zchk[k].dtype.kind != "O"
    meta["wall_sec"] = round(time.perf_counter() - t_all, 1)
    meta["npz_bytes"] = int(out_npz.stat().st_size)
    _write_json_strict(out_meta, meta)
    print(f"\n[STEP 3 DONE] {out_npz.name} ({out_npz.stat().st_size/1e6:.1f} MB) + {out_meta.name} in {meta['wall_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())