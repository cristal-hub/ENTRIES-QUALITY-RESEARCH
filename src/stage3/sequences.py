# -*- coding: utf-8 -*-
"""Поиск повторяющихся последовательностей (ТЗ раздел 11).

Два кодирования:
1) символ свечи: направление (green/red/doji) x размер тела в ATR (S/M/L)
   x относительный объём (L/N/H) — 27 символов;
2) событийный код из 4 флагов: зелёная, RVOL>=1.5, расширение диапазона,
   пробой максимума 20 свечей — 16 символов.

Последовательность длиной k заканчивается на баре решения (все бары до сигнала).
Сравниваются частоты перед ростом (fwd_ret_30 >= +0.2%), падением (<= -0.2%),
боковым движением и «ложным ростом» (рост >= 0.2% за 30 мин, но <= 0 за 120 мин).
Поддержка >= 30 на IS+VAL. Редкие последовательности не используются как доказательства.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scipy import stats as sps


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (center - half, center + half)


def candle_codes(df: pd.DataFrame) -> np.ndarray:
    body_atr = df["body_atr"].to_numpy()
    green = df["c_green"].to_numpy() == 1
    red = df["c_red"].to_numpy() == 1
    doji = (~green) & (~red)
    rvol = df["rvol_20"].to_numpy()
    dir_c = np.where(green, 2, np.where(red, 0, 1))
    size = np.where(body_atr < 0.3, 0, np.where(body_atr <= 1.2, 1, 2))
    volc = np.where(rvol < 0.7, 0, np.where(rvol <= 1.5, 1, 2))
    return dir_c * 9 + size * 3 + volc


def flag_codes(df: pd.DataFrame) -> np.ndarray:
    f1 = df["c_green"].to_numpy() == 1
    f2 = df["rvol20_ge_1_5"].to_numpy() == 1
    f3 = df["p_range_expansion"].to_numpy() == 1
    f4 = df["p_bo_high_20"].to_numpy() == 1
    return (f1.astype(int) * 8 + f2.astype(int) * 4 + f3.astype(int) * 2 + f4.astype(int))


def ngram_masks(codes: np.ndarray, k: int, base_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Хэши n-грамм, заканчивающихся в баре i (окно [i-k+1..i])."""
    n = len(codes)
    if k > n:
        return np.full(n, -1), np.zeros(n, dtype=np.int64)
    w = np.lib.stride_tricks.sliding_window_view(codes, k)  # (n-k+1, k)
    pow_ = (float(base_n) ** np.arange(k))
    hashes = (w * pow_).sum(axis=1)
    out = np.full(n, -1)
    out[k - 1:] = hashes
    return out, hashes


def run(df: pd.DataFrame, cfg: dict, runner) -> pd.DataFrame:
    base = ((df[f"label_valid_30"].to_numpy() == 1) & (~df["embargo"].to_numpy(dtype=bool))
            & (((df["split"] == "IS") | (df["split"] == "VAL")).to_numpy()))
    ret30 = df["fwd_ret_30"].to_numpy()
    ret120 = df["fwd_ret_120"].to_numpy()
    growth = base & (ret30 >= 0.002)
    fall = base & (ret30 <= -0.002)
    fake = base & (ret30 >= 0.002) & (ret120 <= 0.0)
    p_growth = float(growth[base].mean())
    p_fall = float(fall[base].mean())
    p_fake = float(fake[base].mean())

    encoders = {
        "candle_symbol": (candle_codes(df), 27),
        "event_flags": (flag_codes(df), 16),
    }
    min_sup = cfg["sequences"]["min_support_isval"]
    rows = []
    masks_by_name = {}
    for enc_name, (codes, base_n) in encoders.items():
        for k in cfg["sequences"]["lens"]:
            if enc_name == "event_flags" and k > 6:
                continue
            full, hashes = ngram_masks(codes, k, base_n)
            valid_pos = base & (full >= 0)
            iv_hashes = hashes[valid_pos[k - 1:]]
            iv_pos = np.where(valid_pos)[0]
            uniq, inv = np.unique(iv_hashes, return_inverse=True)
            g_cnt = np.bincount(inv, weights=growth[iv_pos].astype(float), minlength=len(uniq))
            f_cnt = np.bincount(inv, weights=fake[iv_pos].astype(float), minlength=len(uniq))
            d_cnt = np.bincount(inv, weights=fall[iv_pos].astype(float), minlength=len(uniq))
            t_cnt = np.bincount(inv, minlength=len(uniq))
            sup = t_cnt.astype(int)
            ok = sup >= min_sup
            if not ok.any():
                continue
            lift = (g_cnt[ok] / sup[ok]) / p_growth
            order = np.argsort(-lift)
            top = np.where(ok)[0][order[: cfg["sequences"]["max_reported_per_len"]]]
            for ui in top:
                h = uniq[ui]
                mask_full = (full == h)
                n_iv = int(sup[ui])
                k_growth = int(g_cnt[ui])
                k_fake = int(f_cnt[ui])
                k_fall = int(d_cnt[ui])
                lo, hi = _wilson_ci(k_growth, n_iv)
                # MWU: доходность после n-граммы против остальных базовых строк ISVAL
                sig_net = ret30[mask_full & base]
                oth_net = ret30[base & ~mask_full]
                sig_f = sig_net[np.isfinite(sig_net)]
                oth_f = oth_net[np.isfinite(oth_net)]
                p_val = np.nan
                if len(sig_f) >= 10 and len(oth_f) >= 10:
                    try:
                        p_val = float(sps.mannwhitneyu(sig_f, oth_f, alternative="two-sided").pvalue)
                    except ValueError:
                        p_val = np.nan
                sym = _decode(codes, k, h, enc_name)
                name = f"seq_{enc_name}_{k}g_{sym}"
                masks_by_name[name] = mask_full
                rows.append({
                    "hypothesis": name,
                    "family": "sequence",
                    "condition": f"последовательность {k} символов ({enc_name}): {sym}",
                    "tf": "5m",
                    "horizon_min": 30,
                    "encoding": enc_name,
                    "length": k,
                    "symbol": sym,
                    "n_isval": n_iv,
                    "n_growth": k_growth,
                    "n_fake_growth": k_fake,
                    "n_fall": k_fall,
                    "p_growth_seq": k_growth / n_iv,
                    "growth_ci_lo": lo,
                    "growth_ci_hi": hi,
                    "lift_growth": (k_growth / n_iv) / p_growth,
                    "lift_fake": (k_fake / n_iv) / p_fake if p_fake > 0 else np.nan,
                    "lift_fall": (k_fall / n_iv) / p_fall if p_fall > 0 else np.nan,
                    "mean_fwd_ret_30": float(np.nanmean(sig_net)),
                    "p_mwu_vs_rest": p_val,
                    "n_oos": int((mask_full & base_oos(df)).sum()),
                })
    seq_df = pd.DataFrame(rows).sort_values("lift_growth", ascending=False)
    seq_df.to_csv("data/stage3/sequences_top.csv", index=False)
    # топ по lift с поддержкой >= 30 — в движок гипотез (контроль + FDR на OOS и т.д.)
    top_names = seq_df.head(40)["hypothesis"].tolist()
    for name in top_names:
        mask = masks_by_name[name]
        runner.run_mask(name, "sequence", mask & ((df["split"] != "XXX").to_numpy()),
                        meta={"condition": seq_df.loc[seq_df["hypothesis"] == name, "condition"].iloc[0]})
        runner.rows[-1]["month_pos_share"] = runner.month_pos_share(mask)
    return seq_df


def base_oos(df: pd.DataFrame) -> np.ndarray:
    return ((df[f"label_valid_30"].to_numpy() == 1) & (~df["embargo"].to_numpy(dtype=bool))
            & (df["split"] == "OOS").to_numpy())


def _decode(codes: np.ndarray, k: int, h: float, enc_name: str) -> str:
    digits = []
    base = 27 if enc_name == "candle_symbol" else 16
    x = int(round(h))
    for _ in range(k):
        digits.append(x % base)
        x //= base
    digits = digits[::-1]
    if enc_name == "candle_symbol":
        dirs = {0: "r", 1: "d", 2: "g"}
        sizes = {0: "S", 1: "M", 2: "L"}
        vols = {0: "l", 1: "n", 2: "h"}
        return "".join(dirs[d // 9] + sizes[(d % 9) // 3] + vols[d % 3] for d in digits)
    flags = ["g", "V", "X", "B"]
    return "".join("".join(flags[j] for j in range(4) if d & (1 << (3 - j))) for d in digits)
