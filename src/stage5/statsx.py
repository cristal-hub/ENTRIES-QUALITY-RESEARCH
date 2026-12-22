# -*- coding: utf-8 -*-
"""Статистика (ТЗ п.15): блочный bootstrap по торговым дням, FDR, эффекты.

- Нулевые гипотезы формулируются явно.
- Наблюдения внутри дня не считаются независимыми: ресемплируем ДНИ.
- Множественные проверки: Benjamini-Hochberg.
"""
import numpy as np
import pandas as pd


def bootstrap_diff_by_day(pairs_df, value_col="diff", day_col="date",
                          n_iter=1000, seed=42):
    """pairs_df: строки = парные наблюдения (событие-контроль), value = разность.

    Возвращает mean_diff, ci_low, ci_high, p_two_sided (доля ресемплов,
    где среднее по другую сторону нуля дальше, чем наблюдаемое)."""
    rng = np.random.default_rng(seed)
    d = pairs_df.dropna(subset=[value_col])
    if len(d) == 0:
        return {"mean_diff": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "p_two_sided": np.nan, "n_pairs": 0, "n_days": 0}
    per_day = d.groupby(day_col)[value_col].mean().values
    n = len(per_day)
    obs = float(np.mean(per_day))
    boots = np.empty(n_iter)
    for i in range(n_iter):
        sample = per_day[rng.integers(0, n, n)]
        boots[i] = sample.mean()
    ci_low, ci_high = np.percentile(boots, [2.5, 97.5])
    # двухсторонний p: как часто |boot mean| >= |obs| (объективная перестановочная логика)
    p = float(np.mean(np.abs(boots - boots.mean()) >= abs(obs))) if obs != 0 else 1.0
    return {"mean_diff": obs, "ci_low": float(ci_low), "ci_high": float(ci_high),
            "p_two_sided": p, "n_pairs": int(len(d)), "n_days": int(n)}


def bootstrap_mean_by_day(pairs_df, value_col, day_col="date", n_iter=1000, seed=42):
    """Bootstrap среднего значения против нуля (отдельно от сравнения с контролем)."""
    rng = np.random.default_rng(seed)
    d = pairs_df.dropna(subset=[value_col])
    if len(d) == 0:
        return {"mean": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_obs": 0, "n_days": 0}
    per_day = d.groupby(day_col)[value_col].mean().values
    n = len(per_day)
    obs = float(np.mean(per_day))
    boots = np.array([per_day[rng.integers(0, n, n)].mean() for _ in range(n_iter)])
    ci_low, ci_high = np.percentile(boots, [2.5, 97.5])
    p = float(np.mean(np.abs(boots - boots.mean()) >= abs(obs)))
    return {"mean": obs, "ci_low": float(ci_low), "ci_high": float(ci_high),
            "p_two_sided": p, "n_obs": int(len(d)), "n_days": int(n)}


def benjamini_hoffberg(pvals):
    """BH-FDR: возвращает скорректированные q-значения."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.minimum(q, 1.0)
    out = np.empty(n)
    out[order] = q
    return out


def matched_control_pool(bar_index, event_positions, match_keys, atr_values=None,
                         exclude_window=10, max_uses=2, seed=42, fallback_keys=None):
    """Сопоставление контрольных баров.

    bar_index: DataFrame всех возможных decision-баров ТФ (позиция = номер строки).
    event_positions: позиции баров-событий в bar_index.
    match_keys: список колонок полного ключа сопоставления.
    fallback_keys: ослабленный ключ (если полный не дал пары).
    Возвращает DataFrame event_pos -> control_pos (или -1).
    """
    n_bars = len(bar_index)
    blocked = np.zeros(n_bars, dtype=bool)
    for p in event_positions:
        lo, hi = max(0, p - exclude_window), min(n_bars, p + exclude_window + 1)
        blocked[lo:hi] = True
    uses = np.zeros(n_bars, dtype=int)
    atr_arr = bar_index["atr"].values.astype(float)

    def build_by_key(cols):
        if len(cols) == 0:
            k = pd.Series([""] * n_bars)
        else:
            k = bar_index[cols[0]].astype(str)
            for col in cols[1:]:
                k = k + "|" + bar_index[col].astype(str)
        kv = list(k.values)
        by_key = {}
        for i in range(n_bars):
            by_key.setdefault(kv[i], []).append(i)
        for kk in by_key:
            arr = np.array(by_key[kk])
            order = np.argsort(atr_arr[arr], kind="stable")
            by_key[kk] = arr[order]
        return by_key, kv

    by_key, keys = build_by_key(match_keys)
    by_key_fb, keys_fb = build_by_key(fallback_keys) if fallback_keys else (None, None)
    matches = []
    for p in event_positions:
        best, best_d = None, np.inf
        for byk, kk in ((by_key, keys[p]),):
            idxs = byk.get(kk)
            if idxs is None or len(idxs) == 0:
                continue
            avail = ~blocked[idxs] & (uses[idxs] < max_uses)
            cand = idxs[avail]
            if len(cand) == 0:
                continue
            d = np.abs(atr_arr[cand] - atr_arr[p]) / max(atr_arr[p], 1e-9)
            k_best = int(np.argmin(d))
            best, best_d = int(cand[k_best]), float(d[k_best])
            break
        if best is None and by_key_fb is not None:
            idxs = by_key_fb.get(keys_fb[p])
            if idxs is not None and len(idxs):
                avail = ~blocked[idxs] & (uses[idxs] < max_uses)
                cand = idxs[avail]
                if len(cand):
                    d = np.abs(atr_arr[cand] - atr_arr[p]) / max(atr_arr[p], 1e-9)
                    k_best = int(np.argmin(d))
                    best, best_d = int(cand[k_best]), float(d[k_best])
        if best is not None:
            uses[best] += 1
            matches.append({"event_pos": p, "control_pos": best, "atr_dist": best_d})
        else:
            matches.append({"event_pos": p, "control_pos": -1, "atr_dist": np.nan})
    return pd.DataFrame(matches)
