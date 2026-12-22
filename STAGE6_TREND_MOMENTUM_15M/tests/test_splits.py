# -*- coding: utf-8 -*-
"""Тесты разбиения Stage 6 (ТЗ п.13: T27 границы IS/Val/OOS)."""
from __future__ import annotations

import pandas as pd

from helpers import CFG
from validation import split_days, walk_forward_windows


def test_t27_splits_disjoint_contiguous():
    days = pd.date_range("2025-01-01", periods=100, freq="D").tolist()
    sp = split_days(days, CFG)
    is_days = sp["IS"][2]
    val_days = sp["VAL"][2]
    oos_days = sp["OOS"][2]
    # размеры 60/20/20
    assert len(is_days) == 60 and len(val_days) == 20 and len(oos_days) == 20
    # непересекаются
    s_is, s_val, s_oos = set(is_days), set(val_days), set(oos_days)
    assert not (s_is & s_val) and not (s_is & s_oos) and not (s_val & s_oos)
    # вместе покрывают всё и идут последовательно
    assert s_is | s_val | s_oos == set(days)
    assert max(s_is) < min(s_val) and max(s_val) < min(s_oos)
    # границы по датам
    d1, d2, _ = sp["IS"]
    assert d1 == pd.Timestamp(days[0]) and d2 == max(s_is)
    # walk-forward окна: не пересекаются и покрывают все дни
    wf = walk_forward_windows(days, 6)
    seen = set()
    prev_end = None
    for w in wf:
        assert not (set(w["days"]) & seen)
        assert not seen or min(w["days"]) > prev_end
        seen |= set(w["days"])
        prev_end = max(w["days"])
    assert seen == set(days)
    assert len(wf) == 6
