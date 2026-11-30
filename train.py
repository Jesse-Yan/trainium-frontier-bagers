# Copyright 2026 Chengpo Yan and Runxiong Wu.
# Licensed under the Apache License, Version 2.0. See LICENSE and NOTICE.
# Based on the AWS Trainium Frontier Competition starter kit (Apache License 2.0). This file is a
# modified version of the starter kit's training script; README.md describes the changes.
# Parts of the attention kernels are derived from the AWS NKI Library (nkilib), Apache License 2.0.
# The vendored nkilib attention backward block (identifiers starting with `_a18_`) keeps its
# original notice where it begins. Parts of the model follow nanochat and modded-nanogpt (MIT
# License). License texts: THIRD_PARTY_NOTICES/.
# This is the scored submission with comments and docstrings removed and these notices added; its
# syntax tree is otherwise identical to the scored file's.


from __future__ import annotations
import argparse
import bisect
import collections
import gc
import itertools
import json
import math
import os
os.environ.setdefault("COLLECTIVE_BUCKETSIZE_IN_MB", "4096")
import queue
import random
import re
import threading
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
_PROCESS_STARTED = time.monotonic()
import numpy as _np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import prepare as _prepare
from prepare import (
    EVAL_TIMEOUT_SECONDS,
    TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS,
    TRAIN_STARTUP_STEPS_EXCLUDED,
    TRAIN_TIME_BUDGET_SECONDS,
    causality_check,
    ensure_tokenizer,
    evaluate_bpb,
    get_dist_info,
    get_token_bytes,
    print0,
    record_step_boundary,
)
try:
    if __name__ == "__mp_main__":
        raise ImportError("span-lm child process")
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from torch_neuronx.nki_hop import wrap_nki
    HAS_NKI = True
except Exception:
    HAS_NKI = False
    nisa = nl = None
    class nki:
        @staticmethod
        def jit(fn):
            return fn
    def wrap_nki(fn):
        return None
SEQ_LEN = 2048
N_LAYER = 24
VE_LAYERS = "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23"
BIGRAM_BUCKETS = 268_435_456
SHARD_TABLE = True
HOST_TABLE = False
SHARED_TABLE = False
TABLE_LOWMEM = True
TABLE_BF16 = True
TABLE_LR = -1.0
TABLE_BETA2 = 0.95
ENGRAM = True
BIGRAM_DIM = 128
BIGRAM_LAYERS = "2,12"
CACHE3_FRESH_FROM = 20
BIGRAM_LAST = False
ENGRAM_MUON_REPLICATED = True
ENGRAM_LOWMEM = True
ENGRAM_CTX_GATE = "ctx"
ENGRAM_CTX_GATE_LR = 0.00009
TABLE_XALIAS = True
NGRAM_HEAD = False
NGRAM_HEAD_ONLY = False
NGRAM_CANON = False
NGRAM_ORDERS = "2,3,4,6"
NGRAM_BUCKETS = "2:134217728,3:671088640,4:671088640,6:134217728"
ANNEAL_TO_STOP = True
DOC_MASK = True
P1_LONGFIX = True
TRAIN_SHARD_LIMIT = 6500
TRAIN_SHARDS = 0
SEQ_LEN_SCHEDULE = ""
FAST_ACCUM = False
BLOCK_ACCUM = False
COALESCE_OPT = False
ATTN_PRO = True
ATTN_WINDOW = 512
ATTN_FULL_EVERY = 4
FP8_ATTN = True
FP8_ATTN_FWD = True
FP8_ATTN_OUT = True
_AP_EPS = 2.0 ** -7
_AP_HEADS = (6, 2)
_AP_KEY_OFFSET = 32
MLP_PK = True
FP8_MLP = True
FP8_DW = True
TABLE_Q8_STORE = True
NORM_FUSE_ATTN = True
NORM_FUSE_MLP = True
QK_SHARP = 1.44
_NF_EPS = torch.finfo(torch.float32).eps
_BLOCK_ACC = None
KACC = True
_KACC_PARAMS = None
STAGE_SC = False
_SC_CACHE: dict = {}
PIPE = True
_PIPE_ON = [False]
_PIPE_KEEP: list = []
E1_FEED_ARENA = True
E1_SCALAR_ARENA = True
E1_SMALL_AR = False
E1_TABLE_USED = True
MICRO_FREE = True
F8_OWN = True
_F8_OWN_ON = [False]
TABLE_XCHUNK = 8
_M1_REF = [None]
EMB_ACC = True
_EMB_ACC = [None]
E1_COUNT = os.environ.get("E1_COUNT") == "1"
_E1_CNT = [0]
_E1_UNPACK: dict = {}
_LB_EVTS: list = []
_EV_WATCH = [None]
_KACC_ZEROS: dict = {}
_KACC_CAT = [0]
_KACC_LEAVES: list = []
LB = True
LB_EVERY = 10
LB_MEASURE = 2
LB_START = 20
LB_EMA = 0.3
LB_HYST = 0.5
LB_GUARD = True
LB_HYST_EMPTY = 0.04
LB_DWELL = 100
LB_CYC_CAP = 200
LB_STAT_FROM = 200
LB_F3 = False
LB_HALF_COST = 0.57
LB_CHIP = 1 if os.environ.get("LB_P_TEST_CHIP1") == "1" else 4
_LB_NSKIP = [0]
_LB_HALF = [False]
_LB_SCALE = [1.0]
_LB_FRAC = [1.0]
_LB_MEASURING = [False]
_LB_TIMES: list = []
LB_THERM_DEFAULT = True
LB_THERM = os.environ.get("LB_THERM", "1" if LB_THERM_DEFAULT else "0") == "1"
LBT_ON = float(os.environ.get("LBT_ON", "0.04"))
LBT_ARM_WIN = int(os.environ.get("LBT_ARM_WIN", "10"))
LBT_TOL = float(os.environ.get("LBT_TOL", "0.015"))
LBT_KI = float(os.environ.get("LBT_KI", "0.1"))
LBT_UNW = float(os.environ.get("LBT_UNW", "0.5"))
LBT_TUNE_DEFAULT = True
LBT_TUNE = os.environ.get("LBT_TUNE", "1" if LBT_TUNE_DEFAULT else "0") == "1"
LBT_FMAX = float(os.environ.get("LBT_FMAX", "0.25" if LBT_TUNE else "0.15"))
LBT_CAP = float(os.environ.get("LBT_CAP", "0.03" if LBT_TUNE else "0.015"))
LBT_REF = int(os.environ.get("LBT_REF", "100"))
LBT_VERIFY = int(os.environ.get("LBT_VERIFY", "400"))
LBT_VWIN = int(os.environ.get("LBT_VWIN", "200"))
LBT_VMARGIN = float(os.environ.get("LBT_VMARGIN", "0.01"))
LBT_VFAILS = int(os.environ.get("LBT_VFAILS", "2"))
LBT_VTOL = float(os.environ.get("LBT_VTOL", "0.03"))
LBT_OVH = float(os.environ.get("LBT_OVH", "0.05"))
LBT_TRIM = float(os.environ.get("LBT_TRIM", "0.05"))
LBT_TRIM_X = float(os.environ.get("LBT_TRIM_X", "1.5"))
LBT_EFF_WIN = int(os.environ.get("LBT_EFF_WIN", "30"))
LBT_EXC_MIN = float(os.environ.get("LBT_EXC_MIN", "0.01"))
LBT_COOL_MIN = float(os.environ.get("LBT_COOL_MIN", "0.015"))
LBT_COOL_ABS = float(os.environ.get("LBT_COOL_ABS", "0.03"))
LBT_COOL_FR = float(os.environ.get("LBT_COOL_FR", "0.25"))
LBT_D_MIN = float(os.environ.get("LBT_D_MIN", "0.01"))
LBT_TEST_FORCE = os.environ.get("LBT_TEST_FORCE", "")
_LBT = dict(armed=False, dead=False, why="", told=False, streak=0, f=None, acc=None, k_arm=-1, ref=None, tref=None,
            checked=False, reverts=0, hist=[], skipped=0, total=0, windows=0, excl=None, pos=None, pk=None, rs=None, cooled=None,
            next_check=-1, n_checks=0, n_kept=0, soft=0, last_check="", skM={}, totM={}, test=None, first={})
_LBT_LAST = [None]
def _lbt_chips(lb_ema, G):
    n = len(lb_ema) // G
    return [sum(lb_ema[c * G:(c + 1) * G]) / G for c in range(n)]
def _lbt_med(t):
    return sorted(t)[len(t) // 2]
def _lbt_init(n):
    st = _LBT
    if st["f"] is None:
        st["f"], st["acc"] = [0.0] * n, [0.0] * n
        st["excl"], st["pos"], st["pk"], st["rs"], st["cooled"] = [False] * n, [0] * n, [None] * n, [None] * n, [False] * n
def _lbt_apply(chip, n_chips, G, M, n_first, n_revert=0):
    st = _LBT
    _lbt_init(n_chips)
    if n_revert != st["reverts"]:
        st["reverts"] = n_revert
        if st["armed"] and not st["dead"]:
            _lbt_kill(f"lb-guard self-check revert (seen at a step dispatch)")
    W = G * n_chips
    st["total"] += W * M
    st["totM"][M] = st["totM"].get(M, 0) + W * M
    if not st["armed"]:
        _LBT_LAST[0] = (M, None)
        return None
    nmax = max(0, min(M // 4, n_first - 1))
    nv = []
    for c in range(n_chips):
        if st["dead"]:
            st["acc"][c] = 0.0
            nv.append(0)
            continue
        st["acc"][c] += st["f"][c] * M
        n_ = min(int(st["acc"][c]), nmax)
        st["acc"][c] = min(st["acc"][c] - n_, 1.0)
        nv.append(n_)
    tot = G * sum(nv)
    _LB_NSKIP[0], _LB_HALF[0] = nv[chip], False
    _LB_SCALE[0] = (W * M) / (W * M - tot) if tot else 1.0
    _LB_FRAC[0] = (W * M - tot) / (W * M) if tot else 1.0
    st["skipped"] += tot
    st["skM"][M] = st["skM"].get(M, 0) + tot
    _LBT_LAST[0] = (M, tuple(nv))
    return nv
_LBW = dict(todo={}, saved=None, set=None)
def _lbw_restore():
    st = _LBW
    if st["saved"] is not None and (_LB_NSKIP[0], _LB_HALF[0], _LB_SCALE[0], _LB_FRAC[0]) == st["set"]:
        _LB_NSKIP[0], _LB_HALF[0], _LB_SCALE[0], _LB_FRAC[0] = st["saved"]
    st["saved"] = st["set"] = None
def _lbw_apply(step, M, n_first):
    st = _LBW
    if step < 4:
        return None
    if M not in st["todo"]:
        st["todo"][M] = list(range(1, max(0, min(M // 4, n_first - 1)) + 1))
    if not st["todo"][M]:
        return None
    n = st["todo"][M].pop(0)
    st["saved"] = (_LB_NSKIP[0], _LB_HALF[0], _LB_SCALE[0], _LB_FRAC[0])
    _LB_NSKIP[0], _LB_HALF[0], _LB_SCALE[0], _LB_FRAC[0] = n, False, M / (M - n), (M - n) / M
    st["set"] = (_LB_NSKIP[0], _LB_HALF[0], _LB_SCALE[0], _LB_FRAC[0])
    return n
def _lbt_hist(k, cyc, frac, last):
    if last is None:
        return
    h = _LBT["hist"]
    h.append((k, cyc, frac, last[0], last[1]))
    del h[:-max(4 * LBT_REF, 2 * LBT_VWIN, 400)]
    fs = _LBT["first"]
    if last[1] and max(last[1]) and (last[0], max(last[1])) not in fs:
        prev = sorted(r[1] for r in h[-52:-2] if r[3] == last[0]) or [cyc]
        fs[(last[0], max(last[1]))] = [k, prev[len(prev) // 2], max(cyc, h[-2][1] if len(h) > 1 else cyc), 1]
    for v in fs.values():
        if v[3] < 3 and v[0] < k:
            v[2], v[3] = max(v[2], cyc), v[3] + 1
def _lbt_rows(h, k0, k1, M=None):
    rows = [r for r in h if k0 < r[0] <= k1]
    if not rows:
        return None
    M = rows[-1][3] if M is None else M
    rows = [r for r in rows if r[3] == M]
    return rows if len(rows) * 2 >= k1 - k0 else None
def _lbt_rate(h, k0, k1, M=None):
    rows = _lbt_rows(h, k0, k1, M)
    if rows is None:
        return None
    med = sorted(r[1] for r in rows)[len(rows) // 2]
    nd = min(sum(1 for r in rows if r[1] > LBT_TRIM_X * med), int(LBT_TRIM * len(rows)))
    gone = set(sorted(range(len(rows)), key=lambda i: -rows[i][1])[:nd])
    keep = [r for i, r in enumerate(rows) if i not in gone]
    sc = sum(r[1] for r in keep)
    tr = sum(r[2] * r[3] for r in keep)
    al = sum(r[3] for r in keep)
    sk = sorted(r[1] for r in rows if r[4] and sum(r[4]))
    ns = sorted(r[1] for r in rows if not (r[4] and sum(r[4])))
    ovh = (sk[len(sk) // 2] / ns[len(ns) // 2] - 1) if len(sk) >= 10 and len(ns) >= 10 else None
    return dict(rate=tr / sc, gross=al / sc, skip=1 - tr / al, cyc=sc / len(keep), n=len(rows), drop=len(rows) - len(keep),
                ovh=ovh, nsk=len(sk), M=rows[-1][3])
def _lbt_direct(h, k0, k1, c):
    rows = _lbt_rows(h, k0, k1)
    if rows is None:
        return None
    lv = {}
    for r in rows:
        lv.setdefault(r[4][c] if r[4] else 0, []).append(r[1])
    lv = {n_: sorted(v) for n_, v in lv.items() if len(v) >= 10}
    if len(lv) < 2 or 0 not in lv:
        return None
    lo, hi = lv[min(lv)], lv[max(lv)]
    return 1 - hi[len(hi) // 2] / lo[len(lo) // 2]
def _lbt_kill(why):
    st = _LBT
    st["dead"], st["why"] = True, why
    st["f"] = [0.0] * len(st["f"]) if st["f"] else st["f"]
def _lbt_force():
    k_, _, spec = LBT_TEST_FORCE.partition(":")
    return int(k_), {int(a): float(b) for a, _, b in (x.partition("=") for x in spec.split(",") if x)}
def _lbt_check(k, t):
    st = _LBT
    st["n_checks"] += 1
    j = st["n_checks"]
    now = _lbt_rate(st["hist"], k - LBT_VWIN, k)
    if now is None:
        st["n_checks"] -= 1
        st["next_check"] = k + 100
        return " | check skipped (stage change: < half a window of one stage); retry in 100 steps"
    st["next_check"] = k + LBT_VERIFY
    ref = st["ref"]
    ovh = now["ovh"]
    slow_sk = ovh is not None and ovh > LBT_OVH
    o_txt = (f"skip steps' cycle {ovh:+.1%} vs the others" if ovh is not None else f"skip-step cycle n/a ({now['nsk']} skip steps)")
    hot = [c for c in range(len(t)) if st["cooled"][c] and not st["excl"][c]]
    if ref is None:
        st["soft"] = 0
        st["n_kept"] += 1
        st["checked"] = True
        return f" | check {j}: no pre-arm reference (mixed stages), {o_txt} -> kept (no rate test)"
    r = now["rate"] / ref["rate"]
    need = 1 + now["skip"] - LBT_VMARGIN
    txt = (f" | check {j}: rate x{r:.4f} of the pre-arm reference (pays if >= x{need:.4f} = 1 + skipped {now['skip']:.2%} - "
           f"margin {LBT_VMARGIN:.1%}; floor x{1 - LBT_VTOL:.2f} with skip steps > +{LBT_OVH:.0%}), {o_txt}, thermal response "
           f"{'chips ' + str(hot) if hot else 'none'}, {now['n']} steps M {now['M']}"
           + (f" ({now['drop']} stalls dropped)" if now["drop"] else "") + " -> ")
    if r < 1 - LBT_VTOL and slow_sk:
        _lbt_kill(f"check {j} at step {k}: rate x{r:.4f} < x{1 - LBT_VTOL:.2f} and skip steps {ovh:+.1%} slower")
        st["told"] = True
        return txt + "OFF for good"
    if r < need:
        st["soft"] += 1
        if st["soft"] >= LBT_VFAILS and not hot:
            _lbt_kill(f"check {j} at step {k}: rate x{r:.4f} < x{need:.4f} in {st['soft']} checks in a row, no chip cools "
                      f"under its skips (skips do not pay)")
            st["told"] = True
            return txt + f"OFF for good ({st['soft']} in a row)"
        return txt + f"WARN {st['soft']}" + (" (kept: thermal response)" if hot else f"/{LBT_VFAILS}")
    st["soft"] = 0
    st["n_kept"] += 1
    st["checked"] = True
    return txt + "kept"
def _lbt_window(lb_ema, G, k, n_revert):
    st = _LBT
    t = _lbt_chips(lb_ema, G)
    n = len(t)
    _lbt_init(n)
    st["windows"] += 1
    if n_revert != st["reverts"]:
        st["reverts"] = n_revert
        if st["armed"] and not st["dead"]:
            _lbt_kill(f"lb-guard self-check revert at step {k}")
    if st["dead"]:
        if st["told"]:
            return ""
        st["told"] = True
        return f"lb-therm: step {k}: OFF for good ({st['why']}); no skips from here"
    med = _lbt_med(t)
    worst = max(t)
    slow = sorted(range(n), key=lambda c: -t[c])[:3]
    Mnow = st["hist"][-1][3] if st["hist"] else None
    if LBT_TEST_FORCE:
        try:
            kf, ff = _lbt_force()
        except ValueError:
            _lbt_kill(f"bad LBT_TEST_FORCE {LBT_TEST_FORCE!r} (want K:c=f[,c=f])")
            st["told"] = True
            return f"lb-therm: step {k}: OFF for good ({st['why']}); no skips"
        if not st["armed"]:
            if k < kf:
                return ""
            st["armed"], st["k_arm"], st["test"] = True, k, ff
            st["f"] = [ff.get(c, 0.0) for c in range(n)]
            return f"lb-therm: step {k}: ARMED (TEST LBT_TEST_FORCE {LBT_TEST_FORCE}: fixed skip fractions {ff}; no checks)"
        if st["windows"] % 10:
            return ""
        return (f"lb-therm: step {k}: TEST M {Mnow} skip fractions {dict((c, v) for c, v in enumerate(st['f']) if v > 0)}; "
                f"skipped so far {st['skipped'] / max(1, st['total']):.4%} of micro-steps")
    if not st["armed"]:
        st["streak"] = st["streak"] + 1 if worst >= med * (1 + LBT_ON) else 0
        if st["streak"] < LBT_ARM_WIN:
            return ""
        st["armed"], st["k_arm"], st["tref"] = True, k, list(t)
        st["ref"] = _lbt_rate(st["hist"], k - LBT_REF, k)
        st["next_check"] = k + LBT_VERIFY
        ref = st["ref"]
        return (f"lb-therm: step {k}: ARMED (slowest chip {slow[0]} {1e3 * worst:.1f} ms = x{worst / med:.3f} of the median "
                f"{1e3 * med:.1f} ms for {LBT_ARM_WIN} windows; slowest {slow}); reference "
                + ("none" if ref is None else f"rate {ref['rate']:.4f} micro-steps/s, cycle {ref['cyc']:.4f} s over {ref['n']} "
                   f"steps M {ref['M']}" + (f" ({ref['drop']} stalls dropped)" if ref["drop"] else "")))
    tgt = med * (1 + LBT_TOL)
    msg = ""
    for c in range(n):
        if st["excl"][c]:
            st["f"][c] = 0.0
            continue
        e = (t[c] - tgt) / tgt
        st["f"][c] = min(LBT_FMAX, max(0.0, st["f"][c] + LBT_KI * e * (1.0 if e >= 0 else LBT_UNW)))
    s = sum(st["f"]) / n
    if s > LBT_CAP:
        st["f"] = [v * LBT_CAP / s for v in st["f"]]
    for c in range(n):
        rs = st["rs"][c] = t[c] / med if st["rs"][c] is None else 0.7 * st["rs"][c] + 0.3 * t[c] / med
        if st["excl"][c] or st["f"][c] <= 0:
            st["pos"][c], st["pk"][c] = 0, None
            continue
        pk = st["pk"][c] = rs if st["pk"][c] is None else max(st["pk"][c], rs)
        near = (1 + LBT_TOL) * (1 + LBT_EXC_MIN)
        if ((pk >= near + LBT_COOL_MIN and rs <= near)
                or pk - rs >= max(LBT_COOL_ABS, LBT_COOL_FR * (pk - 1 - LBT_TOL))):
            st["cooled"][c] = True
        st["pos"][c] = st["pos"][c] + 1 if rs > (1 + LBT_TOL) * (1 + LBT_EXC_MIN) else 0
        if st["pos"][c] >= LBT_EFF_WIN and st["f"][c] >= 0.5 * LBT_FMAX:
            st["pos"][c] = 0
            d = _lbt_direct(st["hist"], k - LBT_VWIN, k, c)
            if not st["cooled"][c] and d is not None and d < LBT_D_MIN:
                st["excl"][c], st["f"][c], st["acc"][c] = True, 0.0, 0.0
                msg += (f" | chip {c} EXCLUDED (f >= {0.5 * LBT_FMAX:.3f} and > {LBT_EXC_MIN:.0%} over the target for {LBT_EFF_WIN} "
                        f"windows, x{rs:.3f} of the median, peak x{pk:.3f} since its skips began: never cooled; its skip steps' "
                        f"cycle {-d:+.2%} vs the steps without: not thermal, its skips do not pay)")
    if k >= st["next_check"] >= 0:
        msg += _lbt_check(k, t)
    if not msg and st["windows"] % 10:
        return ""
    on = {c: round(v, 4) for c, v in enumerate(st["f"]) if v > 0}
    return (f"lb-therm: step {k}: M {Mnow} target {1e3 * tgt:.1f} ms (median {1e3 * med:.1f}), slowest {1e3 * worst:.1f} "
            f"(chips {slow}); skip fractions {on}; skipped so far {st['skipped'] / max(1, st['total']):.4%} of micro-steps" + msg)
def _lbt_summary():
    st = _LBT
    byM = {M: round(st["skM"].get(M, 0) / max(1, v), 5) for M, v in sorted(st["totM"].items())}
    return (f"lb-therm: summary: armed {st['armed']} (step {st['k_arm']}), off {st['dead']} {st['why']}, checks "
            f"{st['n_checks']} kept {st['n_kept']}{' TEST ' + LBT_TEST_FORCE if st['test'] else ''}; skipped "
            f"{st['skipped']:,} of {st['total']:,} micro-steps ({st['skipped'] / max(1, st['total']):.4%}); skipped share by "
            f"micro-steps per step {byM}; first skip patterns (M, skips): max of 3 cycles / median "
            f"{dict((key, (v[0], round(v[2], 3), round(v[2] / max(1e-9, v[1]), 2))) for key, v in sorted(st['first'].items()))}; "
            f"excluded chips {[c for c, x in enumerate(st['excl'] or []) if x]}; final skip "
            f"fractions {dict((c, round(v, 4)) for c, v in enumerate(st['f'] or []) if v > 0)}")
def _lbt_sig():
    st = _LBT
    if not LB_THERM:
        return ()
    return (bool(st["armed"]), bool(st["dead"]), tuple(round(v, 9) for v in (st["f"] or ())),
            tuple(round(v, 9) for v in (st["acc"] or ())), tuple(c for c, x in enumerate(st["excl"] or ()) if x))
SEED_SCALE = True
SHSUM = True
_SHSUM_DEVICES = ("neuron",)
ATTN_GATE = True
ATTN_GATE_RESID = False
ATTN_GATE_FUSED = True
ATTN_CORE2 = True
ATTN_CORE2_FV = 12
ATTN_CORE2_BV = 94
ATTN_BWD_A18 = True
ATTN_GATE_LR = 0.001
VALUE_RESIDUAL = False
VALUE_RESIDUAL_LR = 0.04
N_EMBD = 1536
N_HEAD = 6
N_KV_HEAD = 2
FFN_HIDDEN = 8192
DEVICE_BATCH_SIZE = 2
TOTAL_BATCH_SIZE = 1_048_576
BATCH_DOUBLE_AFTER = 0.0
BATCH_DOUBLE_LB_HOLD = 20
BATCH_GROW = '0.35:2,0.65:4'
BATCH_GROW_MAX = 8
PACK_HORIZON = 8192
LOGIT_SOFTCAP = 15.0
EMBEDDING_LR = 0.30
UNEMBEDDING_LR = 0.0056
MATRIX_LR = 0.025
WEIGHT_DECAY = 0.025
WARMUP_STEPS = 80
COOLDOWN_FRACTION = 0.90
MIN_LR_MULTIPLIER = 0.05
MOMENTUM_START, MOMENTUM_FINAL, MOMENTUM_RAMP = 0.85, 0.95, 300
S2 = dict(backout=True, muoneq=True, rmsgain=True, fittemp=False)
BACKOUT_INIT = 0.2
BACKOUT_LR = 0.2
FIT_TEMP_SEQ = 1024
FIT_TEMP_ROWS = 32
FIT_TEMP_BUDGET = 15.0
FIT_TEMP_SOLVE = 6.0
FIT_TEMP_RESERVE = 30.0
FIT_TEMP_RANGE = (0.8, 1.25)
FIT_TEMP_MIN_T = 2.0
FIT_TEMP_MIN_ROWS = 4
_SHARD_READ = [-1]
EMA_DECAY = 0.0
EMA_START = 0.8
EMA_EVERY = 1
CHECKPOINT_RESERVE_SECONDS = 240.0
SAVE_RATE_FAST = 2047186483
SAVE_PREFAULT_AT = float(os.environ.get("R2_SAVE_PREFAULT_AT", "0.9"))
SAVE_PREFAULT_LEAD = 300.0
FAST_SAVE = True
ZERO1_MASTERS = True
_M1_ON = False
M1_COALESCE_ADAMW = True
M1_COALESCE_PAD = 1 << 20
M1_COALESCE_BUCKET_BYTES = 64 << 20
M1_RS_BF16 = True
STARTUP_LAUNCH_MARGIN_SECONDS = 330.0
VE_GATE_CHANNELS = 12
SIGN_POOL = 8192
SHARD_CHUNK_FACTOR = 1.25
TABLE_A2A = True
TABLE_A2A_FACTOR = 2.0
SHARD_MAX_CHUNKS = 4
TABLE_EPS = 1e-10
TABLE_SCRATCH_ROWS = 128
TABLE_V_WIDTH = 1
TABLE_V0K = 15.0
TABLE_UPD_FRACS = (0.6, 0.7, 0.8)
def _upd_buckets(chunk: int, cap: int) -> list:
    out = {min(cap, -(-int(f * chunk) // 1024) * 1024) for f in TABLE_UPD_FRACS if f * chunk >= 1024}
    out |= {min(cap, k * chunk) for k in range(1, -(-cap // chunk) + 1)}
    return sorted(out)
HOST_TABLE_BYTES = 4 << 30
ATTN256_SEQS = (1024,)
HEAD_HX = True
HEAD_FP8 = False
LMCE = True
LMCE_PARTS = "dw,kacc"
LMCE_FWD8 = False
LMCE_DW = False
LMCE_KACC = False
COMPUTE_DTYPE: torch.dtype = torch.bfloat16
@dataclass
class Kernels:
    attn: bool = True
    head: bool = True
    mlp: bool = True
    embed: bool = True
    table: bool = True
KERNELS = Kernels()
def detect_device_type(requested: str = "") -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    try:
        torch.device("neuron")
        return "neuron"
    except Exception:
        return "cpu"
def init_runtime(device_type: str, seed: int):
    torch.manual_seed(seed)
    ddp, rank, local_rank, world_size = get_dist_info()
    if ddp and device_type == "cuda":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    elif ddp and device_type == "neuron":
        dist.init_process_group("neuron")
        device = torch.device("neuron")
    elif ddp:
        dist.init_process_group("gloo")
        device = torch.device("cpu")
    else:
        device = torch.device(device_type)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return ddp, rank, world_size, device
def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
def cleanup_runtime() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "neuron" and hasattr(torch, "neuron"):
        torch.neuron.synchronize()
def compute_dtype_for(device: torch.device) -> torch.dtype:
    if device.type == "neuron" or (device.type == "cuda" and torch.cuda.is_bf16_supported()):
        return torch.bfloat16
    return torch.float32
def neuron_compile(fn):
    compiled = None
    def call(*args):
        nonlocal compiled
        first = args[0][0] if isinstance(args[0], (list, tuple)) else args[0]
        if first.device.type != "neuron":
            return fn(*args)
        if compiled is None:
            compiled = torch.compile(fn, backend="neuron", dynamic=False)
        return compiled(*args)
    return call
def install_min_cut_partition() -> None:
    import torch_neuronx.neuron_dynamo_backend.backend as nbackend
    from torch._functorch.partitioners import min_cut_rematerialization_partition
    original = nbackend.aot_autograd
    def aot_autograd_min_cut(**kwargs):
        kwargs.setdefault("partition_fn", min_cut_rematerialization_partition)
        return original(**kwargs)
    nbackend.aot_autograd = aot_autograd_min_cut
def install_graph_cc_flags(base: str, fwd_extra: str, big_opt: str) -> None:
    from torch_neuronx.neuron_dynamo_backend.compile import CompileGraph
    original = CompileGraph.compile
    fwd = f"{base} {fwd_extra}".strip()
    def compile_with_graph_flags(self):
        name = str(self.graph_name)
        os.environ["NEURON_CC_FLAGS"] = fwd if "_forward_" in name else base
        if big_opt:
            os.environ["NEURON_COMPILER_OPT_LEVEL"] = big_opt if ("_forward_" in name or "_backward_" in name) else "-O2"
        print0(f"compile graph {name[:90]} | flags {os.environ['NEURON_CC_FLAGS']} | "
               f"opt {os.environ.get('NEURON_COMPILER_OPT_LEVEL', 'default')}")
        return original(self)
    CompileGraph.compile = compile_with_graph_flags
def _row_group_order(n: int, shard_idx: int) -> list[int]:
    if n <= 1:
        return list(range(n))
    start = (17 + 29 * shard_idx) % n
    stride = 17 + 2 * shard_idx
    while math.gcd(stride, n) != 1:
        stride += 2
    return [(start + j * stride) % n for j in range(n)]
class SeqLenSchedule:
    def __init__(self, spec: str, seq_len: int, batch: int, horizon: int, multiple: int = 1):
        self.seq_len, self.batch = seq_len, batch
        self.phases: list[tuple[float, int, int]] = []
        for part in [q.strip() for q in spec.split(",") if q.strip()]:
            t_s, p_s = part.split(":")
            t, until = int(t_s), float(p_s)
            if not 0 < t <= seq_len or seq_len % t or t % multiple or horizon % t:
                raise ValueError(f"--seq-len-schedule: T {t} must divide --seq-len {seq_len} and the pack horizon {horizon} "
                                 f"and be a multiple of {multiple}")
            if not 0.0 < until < 1.0 or (self.phases and until <= self.phases[-1][0]):
                raise ValueError(f"--seq-len-schedule: phase ends must increase within (0, 1), got {until}")
            self.phases.append((until, t, batch * seq_len // t))
        if not self.phases:
            raise ValueError("empty --seq-len-schedule")
        self.phases.append((math.inf, seq_len, batch))
        self.announced = 0
        self.orders: list[tuple[int, int, int]] = [(0, self.phases[0][1], self.phases[0][2])]
    def shapes(self, accum: int) -> list[tuple[int, int, int]]:
        return [(accum, b, t) for _, t, b in self.phases]
    def phase_at(self, progress: float) -> int:
        return next(i for i, (until, _, _) in enumerate(self.phases) if progress < until)
    def order(self, progress: float, first_update: int):
        i = self.phase_at(progress)
        if i == self.announced:
            return None
        self.announced = i
        self.orders.append((first_update, self.phases[i][1], self.phases[i][2]))
        return self.orders[-1]
    def shape_for(self, index: int, accum: int) -> tuple[int, int, int]:
        for first, t, b in reversed(self.orders):
            if first <= index:
                return accum, b, t
        raise AssertionError(index)
    def describe(self) -> str:
        return ", ".join(f"T {t} x batch {b} until progress {until:.2f}" for until, t, b in self.phases[:-1]) + \
            f", then T {self.seq_len} x batch {self.batch}"
def _shard_index(path) -> int:
    return int(Path(path).stem.split("_")[-1])
S4_TILT = dict(scorer="pqa", band="med", fit_end=0.50, tilt_from=0.75)
S4_LOG2_TRI = 27
S4_LOG2_PAIR = 25
S4_DISCOUNT = 0.75
S4_CALIB_MIN = 1024
S4_BANDS = {"med": (0.25, 0.75), "high": (0.50, 1.00)}
S4_PROBE_CAP = 256
S4_MAX_LOAD = 0.75
_S4_MULT = (0x79B97F4A7C15, 0x27D4EB4F)
class _S4Table:
    def __init__(self, log2: int, bits: int, mult: int, ncols: int):
        self.size, self.mask = 1 << log2, (1 << log2) - 1
        self.cap = min(S4_PROBE_CAP, (1 << max(0, log2 + 31 - bits)) - 1)
        if self.cap < 8:
            raise ValueError(f"an S4 table of 2^{log2} slots is too small for {bits}-bit keys")
        self.kmask, self.mult, self.shift = _np.uint64((1 << bits) - 1), _np.uint64(mult), _np.uint64(bits - log2)
        self.fp = _np.zeros(self.size, _np.uint32)
        self.cols = [_np.zeros(self.size, _np.uint32) for _ in range(ncols)]
        self.used = self.dropped = 0
    def nbytes(self) -> int:
        return self.fp.nbytes + sum(c.nbytes for c in self.cols)
    def _hash(self, keys):
        x = (keys * self.mult) & self.kmask
        return (x >> self.shift).astype(_np.int64), ((x & _np.uint64(0x7FFFFFFF)) | _np.uint64(0x80000000)).astype(_np.uint32)
    def _probe(self, home, fp):
        n = home.shape[0]
        slot = _np.full(n, -1, _np.int64)
        empty = _np.full(n, -1, _np.int64)
        idx, p, f = _np.arange(n), home, fp
        for _ in range(self.cap):
            if not idx.shape[0]:
                break
            v = self.fp[p]
            hit, emp = v == f, v == 0
            slot[idx[hit]] = p[hit]
            empty[idx[emp]] = p[emp]
            go = ~(hit | emp)
            idx, p, f = idx[go], (p[go] + 1) & self.mask, f[go]
        return slot, empty
    def find(self, keys):
        return self._probe(*self._hash(keys))[0]
    def add(self, keys, counts, col: int):
        home, fp = self._hash(keys)
        slot, empty = self._probe(home, fp)
        absent = _np.flatnonzero(slot < 0)
        if absent.shape[0]:
            room = max(0, int(S4_MAX_LOAD * self.size) - self.used)
            self.dropped += max(0, absent.shape[0] - room)
            absent = absent[:room]
            ok = empty[absent] >= 0
            self.dropped += int(absent.shape[0] - ok.sum())
            idx = absent[ok]
            p, h, f = empty[idx], home[idx], fp[idx]
            while idx.shape[0]:
                free = _np.flatnonzero(self.fp[p] == 0)
                win = free[_np.unique(p[free], return_index=True)[1]]
                self.fp[p[win]] = f[win]
                slot[idx[win]] = p[win]
                self.used += int(win.shape[0])
                go = _np.ones(idx.shape[0], dtype=bool)
                go[win] = False
                idx, p, h, f = idx[go], (p[go] + 1) & self.mask, h[go], f[go]
                near = ((p - h) & self.mask) < self.cap
                self.dropped += int(idx.shape[0] - near.sum())
                idx, p, h, f = idx[near], p[near], h[near], f[near]
        ok = slot >= 0
        old = _np.zeros(keys.shape[0], _np.int64)
        old[ok] = self.cols[col][slot[ok]]
        self.cols[col][slot[ok]] = old[ok] + counts[ok]
        return slot, old
class NgramKN3:
    def __init__(self, vocab: int, log2_tri: int = S4_LOG2_TRI, log2_pair: int = S4_LOG2_PAIR):
        if vocab + 1 > 1 << 16:
            raise ValueError("NgramKN3 packs token ids into 16 bits")
        self.vocab, self.pad = vocab, vocab
        self.tri = _S4Table(log2_tri, 48, _S4_MULT[0], 1)
        self.pair = _S4Table(log2_pair, 32, _S4_MULT[1], 3)
        self.m1 = _np.zeros(vocab + 1, _np.int64)
        self.k1 = _np.zeros(vocab + 1, _np.int64)
        self.u1 = _np.zeros(vocab + 1, _np.int64)
        self.nu = 0
        self.tokens = 0
    def nbytes(self) -> int:
        return self.tri.nbytes() + self.pair.nbytes() + self.m1.nbytes + self.k1.nbytes + self.u1.nbytes
    def trigrams(self, docs):
        lens = _np.fromiter(map(len, docs), _np.int64, len(docs))
        flat = _np.fromiter(itertools.chain.from_iterable(docs), _np.int64, int(lens.sum()))
        starts = _np.cumsum(lens) - lens
        pred = _np.ones(flat.shape[0], dtype=bool)
        pred[starts] = False
        b = _np.full_like(flat, self.pad)
        b[1:] = flat[:-1]
        a = _np.full_like(flat, self.pad)
        a[2:] = flat[:-2]
        a[starts[lens >= 2] + 1] = self.pad
        idx = _np.flatnonzero(pred)
        n_pred = _np.maximum(lens - 1, 0)
        u64 = _np.uint64
        return (a[idx].astype(u64), b[idx].astype(u64), flat[idx].astype(u64), _np.repeat(_np.arange(len(docs)), n_pred),
                n_pred)
    def count(self, docs) -> None:
        a, b, c, _, _ = self.trigrams(docs)
        if not c.shape[0]:
            return
        s16, s32, lo16 = _np.uint64(16), _np.uint64(32), _np.uint64(0xFFFF)
        u3, cnt3 = _np.unique((a << s32) | (b << s16) | c, return_counts=True)
        slot3, old3 = self.tri.add(u3, cnt3, 0)
        uc, cc = _np.unique((a << s16) | b, return_counts=True)
        slotc, _ = self.pair.add(uc, cc, 0)
        new = (slot3 >= 0) & (old3 == 0)
        if new.any():
            nk = u3[new]
            inc = _np.bincount(_np.searchsorted(uc, nk >> s16), minlength=uc.shape[0])
            sel = (slotc >= 0) & (inc > 0)
            self.pair.cols[1][slotc[sel]] += inc[sel].astype(_np.uint32)
            nb, nc = (nk >> s16) & lo16, nk & lo16
            self.m1 += _np.bincount(nb.astype(_np.int64), minlength=self.m1.shape[0])
            ub, cb = _np.unique((nb << s16) | nc, return_counts=True)
            slotb, oldb = self.pair.add(ub, cb, 2)
            nbg = ub[(slotb >= 0) & (oldb == 0)]
            self.k1 += _np.bincount((nbg >> s16).astype(_np.int64), minlength=self.k1.shape[0])
            self.u1 += _np.bincount((nbg & lo16).astype(_np.int64), minlength=self.u1.shape[0])
            self.nu += int(nbg.shape[0])
        self.tokens += int(c.shape[0])
    def token_logprobs(self, a, b, c):
        s16, s32 = _np.uint64(16), _np.uint64(32)
        ci, bi = c.astype(_np.int64), b.astype(_np.int64)
        d = S4_DISCOUNT
        if self.nu:
            nt1 = int(_np.count_nonzero(self.u1))
            p1 = (_np.maximum(self.u1[ci] - d, 0.0) + d * nt1 / self.vocab) / self.nu
        else:
            p1 = _np.full(c.shape[0], 1.0 / self.vocab)
        sbc = self.pair.find((b << s16) | c)
        b2 = _np.where(sbc >= 0, self.pair.cols[2][_np.maximum(sbc, 0)], 0)
        m = self.m1[bi]
        p2 = _np.where(m > 0, (_np.maximum(b2 - d, 0.0) + d * self.k1[bi] * p1) / _np.maximum(m, 1), p1)
        sab = self.pair.find((a << s16) | b)
        ok = sab >= 0
        sab = _np.maximum(sab, 0)
        cc = _np.where(ok, self.pair.cols[0][sab], 0)
        n2 = _np.where(ok, self.pair.cols[1][sab], 0)
        s3 = self.tri.find((a << s32) | (b << s16) | c)
        t3 = _np.where(s3 >= 0, self.tri.cols[0][_np.maximum(s3, 0)], 0)
        p3 = _np.where(cc > 0, (_np.maximum(t3 - d, 0.0) + d * n2 * p2) / _np.maximum(cc, 1), p2)
        return _np.log(_np.clip(p3, 1e-30, 1.0))
    def score(self, docs):
        a, b, c, doc, n_pred = self.trigrams(docs)
        lp = self.token_logprobs(a, b, c) if c.shape[0] else _np.zeros(0)
        tot = _np.bincount(doc, weights=lp, minlength=len(docs))
        return _np.where(n_pred > 0, tot / _np.maximum(n_pred, 1), 0.0), n_pred
class S4Tilt:
    NAMES = ("fit", "calib", "tilt")
    TEXT_LEVEL = False
    def __init__(self, band: str, fit_end: float, tilt_from: float, vocab: int, rank: int = 0,
                 calib_min: int = S4_CALIB_MIN, log2_tri: int = S4_LOG2_TRI, log2_pair: int = S4_LOG2_PAIR):
        self.lm = NgramKN3(vocab, log2_tri, log2_pair)
        self.band, (self.q_lo, self.q_hi) = band, S4_BANDS[band]
        self.fit_end, self.tilt_from, self.rank, self.calib_min = fit_end, tilt_from, rank, calib_min
        self.orders = [(0, 0)]
        self.ordered = 0
        self.phase = 0
        self.events = []
        self.calib = []
        self.lo = self.hi = None
        self.stats = dict(fit_docs=0, fit_tokens=0, calib_docs=0, scan_docs=0, scan_tokens=0, keep_docs=0, keep_tokens=0,
                          seconds=0.0, table_mib=round(self.lm.nbytes() / 2**20, 1))
    def order(self, progress: float, first_update: int):
        target = 2 if progress >= self.tilt_from else 1 if progress >= self.fit_end else 0
        if target <= self.ordered:
            return None
        self.ordered = target
        self.orders.append((first_update, target))
        return first_update, target
    def at_update(self, index: int) -> None:
        phase = max(p for first, p in list(self.orders) if first <= index)
        if phase != self.phase:
            self.phase = phase
            self.events.append((index, phase))
    def _thresholds(self) -> bool:
        sc = _np.concatenate(self.calib) if self.calib else _np.zeros(0)
        if sc.shape[0] < self.calib_min:
            return False
        self.lo = -math.inf if self.q_hi >= 1.0 else float(_np.quantile(sc, 1.0 - self.q_hi))
        self.hi = math.inf if self.q_lo <= 0.0 else float(_np.quantile(sc, 1.0 - self.q_lo))
        if self.rank == 0:
            print(f"s4: rank 0 band {self.band} from {sc.shape[0]:,} calibration documents: keep mean log-prob in "
                  f"[{self.lo:.4f}, {self.hi:.4f}] (median {float(_np.median(sc)):.4f})", flush=True)
        return True
    def process(self, docs):
        t0 = time.perf_counter()
        st = self.stats
        if self.phase == 0:
            self.lm.count(docs)
            st["fit_docs"] += len(docs)
            st["fit_tokens"] += sum(map(len, docs))
        else:
            sc, n_pred = self.lm.score(docs)
            if self.phase == 1 or (self.lo is None and not self._thresholds()):
                self.calib.append(sc)
                st["calib_docs"] += len(docs)
            else:
                keep = (sc >= self.lo) & (sc <= self.hi)
                kept = [d for d, k in zip(docs, keep.tolist()) if k]
                st["scan_docs"] += len(docs)
                st["scan_tokens"] += sum(map(len, docs))
                st["keep_docs"] += len(kept)
                st["keep_tokens"] += sum(map(len, kept))
                docs = kept
        st["seconds"] += time.perf_counter() - t0
        return docs
    def describe(self) -> str:
        st = self.stats
        return (f"fit {st['fit_docs']:,} docs / {st['fit_tokens']:,} tokens, calib {st['calib_docs']:,} docs, tilt scanned "
                f"{st['scan_docs']:,} docs / {st['scan_tokens']:,} tokens, kept {st['keep_docs'] / max(st['scan_docs'], 1):.3f} "
                f"of docs / {st['keep_tokens'] / max(st['scan_tokens'], 1):.3f} of tokens, s4 feeder time {st['seconds']:.1f} s")
    def close_line(self) -> str:
        st = self.stats
        return (f"{self.describe()} | phase events {self.events} | LM {st['lm_tokens']:,} tokens, trigram slots "
                f"{st['tri_used']:,} (dropped {st['tri_dropped']:,}), pair slots {st['pair_used']:,} (dropped "
                f"{st['pair_dropped']:,})")
    def release(self) -> None:
        if self.lm is not None:
            lm = self.lm
            self.stats.update(tri_used=lm.tri.used, tri_dropped=lm.tri.dropped, pair_used=lm.pair.used,
                              pair_dropped=lm.pair.dropped, lm_tokens=lm.tokens)
            self.lm = None
            self.calib = []
    def summary(self) -> dict:
        fin = lambda v: v if v is None or math.isfinite(v) else str(v)
        return dict(band=self.band, fit_end=self.fit_end, tilt_from=self.tilt_from, events=self.events, lo=fin(self.lo),
                    hi=fin(self.hi), **self.stats)
S4C_MIX = 0.5
S4C_MIN_PAIRS = 3
S4C_ANS_MIN_CHARS = 100
S4C_ANS_MIN_WORDS = 15
S4C_Q_MIN_CHARS = 10
S4C_Q_MAX_CHARS = 300
S4C_COVER_MIN = 0.5
S4C_DUMP_MIN_Q = 6
S4C_DUMP_MAX_ANSWERED = 0.5
_S4C_QSTART = re.compile(r"^[ \t]*(?:Q|Question)[ \t]*\d*[ \t]*[:.)]", re.M | re.I)
_S4C_QMARK = re.compile(r"^(?:Q|Question)\s*\d*\s*[:.)\-]\s*(\S.*)$", re.I)
_S4C_AMARK = re.compile(r"^(?:A|Ans|Answer)\s*\d*\s*[:.)\-]\s*", re.I)
_S4C_FAQ = re.compile(r"^(?:#+\s*)?(?:FAQs?|F\.A\.Q\.?s?|Frequently\s+Asked\s+Questions)\b.{0,60}$", re.I)
_S4C_EXAM = ("which of the following", "choose the correct answer", "choose the best answer", "choose the right answer",
             "choose the correct option", "choose the best option", "choose the most appropriate", "select the correct answer",
             "select the best answer", "select the correct option", "select the best option", "correct option",
             "multiple choice", "multiple-choice", "true or false", "answer key", "answer the following question",
             "read the passage", "read the following passage", "fill in the blank", "test your knowledge", "quiz questions",
             "trivia questions", "exam questions", "practice questions", "sample questions", "question bank",
             "practice test", "practice exam")
_S4C_MCQ = re.compile(r"\bmcqs?\b", re.I)
_S4C_OPTION = re.compile(r"^(?:\(([A-Ea-e])\)|([A-Ea-e])[).:])\s*\S")
_S4C_INLINE = re.compile(r"(?:^|\s)\(?[Aa][).]\s*\S.{0,80}?\s\(?[Bb][).]\s*\S.{0,80}?\s\(?[Cc][).]\s*\S")
_S4C_KEY = re.compile(r"\b(?:answer|ans|correct answer|key)\s*[:\-]\s*\(?[A-Ea-e]\)?(?=\s*(?:$|[.,;)]))", re.I | re.M)
_S4C_CLUE = re.compile(r"^\$\s?\d{3,4}\b|\bfor \$\d{3,4}\b", re.I | re.M)
_S4C_TRAIL = "\"')]*”’ \t"
_S4C_OPT_FIRST = frozenset("(AaBbCcDdEe")
def s4c_classify(text: str):
    if text.count("?") < S4C_MIN_PAIRS and not _S4C_QSTART.search(text):
        return "none", (0, 0, 0.0, False, False)
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln]
    run, prev, optrun = 0, None, False
    qidx, faq, marked = [], False, False
    for i, ln in enumerate(lines):
        m = _S4C_OPTION.match(ln) if ln[0] in _S4C_OPT_FIRST else None
        if m:
            c = (m.group(1) or m.group(2)).lower()
            run = run + 1 if prev is not None and ord(c) == ord(prev) + 1 else (1 if c == "a" else 0)
            prev = c
            optrun = optrun or run >= 3
        else:
            run, prev = 0, None
        if len(ln) <= 80 and ln[0] in "Ff#" and _S4C_FAQ.match(ln):
            faq = True
        mq = _S4C_QMARK.match(ln) if ln[0] in "Qq" else None
        if mq and S4C_Q_MIN_CHARS <= len(mq.group(1)) <= S4C_Q_MAX_CHARS:
            qidx.append(i)
            marked = True
        elif S4C_Q_MIN_CHARS <= len(ln) <= S4C_Q_MAX_CHARS and ln.rstrip(_S4C_TRAIL).endswith("?"):
            qidx.append(i)
    pairs, covered = 0, 0
    for k, i in enumerate(qidx):
        end = qidx[k + 1] if k + 1 < len(qidx) else len(lines)
        ans = " ".join(lines[i + 1:end])
        ans = _S4C_AMARK.sub("", ans, count=1)
        if len(ans) >= S4C_ANS_MIN_CHARS and len(ans.split()) >= S4C_ANS_MIN_WORDS:
            pairs += 1
            covered += len(lines[i]) + len(ans)
    share = covered / max(len(text), 1)
    info = (len(qidx), pairs, round(share, 3), faq, marked)
    if len(qidx) >= S4C_DUMP_MIN_Q and pairs < S4C_DUMP_MAX_ANSWERED * len(qidx):
        return "dump", info
    if pairs < S4C_MIN_PAIRS or share < S4C_COVER_MIN:
        return ("near" if pairs >= 1 else "none"), info
    low = text.lower()
    if (optrun or any(p in low for p in _S4C_EXAM) or _S4C_MCQ.search(text) or _S4C_INLINE.search(text)
            or len(_S4C_KEY.findall(text)) >= 2):
        return "mc", info
    if len(_S4C_CLUE.findall(text)) >= 2:
        return "clue", info
    return "qa", info
class S4TextMix:
    NAMES = ("normal", "unused", "mix")
    TEXT_LEVEL = True
    SCORER = ""
    SELECTED = frozenset()
    COUNTED = ()
    def __init__(self, tilt_from: float, mix: float, rank: int = 0):
        self.tilt_from, self.mix, self.rank = tilt_from, mix, rank
        self.until = 1.0
        self.ratio = (1.0 - mix) / mix
        self.orders = [(0, 0)]
        self.ordered = 0
        self.phase = 0
        self.events = []
        self.kinds = []
        self.sel_chars = self.nat_chars = 0
        self.stats = dict(scan_docs=0, scan_chars=0, sel_docs=0, nat_docs=0, sel_tokens=0, nat_tokens=0, seconds=0.0)
        self.stats.update((k, 0) for k in self.COUNTED)
    def label(self, text: str) -> str:
        raise NotImplementedError
    def order(self, progress: float, first_update: int):
        if self.ordered == 2 and self.until < 1.0 and progress >= self.until:
            self.ordered = 3
            self.orders.append((first_update, 0))
            return first_update, 0
        if self.ordered or progress < self.tilt_from:
            return None
        self.ordered = 2
        self.orders.append((first_update, 2))
        return first_update, 2
    def at_update(self, index: int) -> None:
        phase = [p for first, p in list(self.orders) if first <= index][-1]
        if phase != self.phase:
            if phase == 0 and self.rank == 0:
                print(f"until: s4p tilt off from update {index} (S4P_UNTIL {self.until}): natural documents only", flush=True)
            self.phase = phase
            self.events.append((index, phase))
    def select_texts(self, texts):
        t0 = time.perf_counter()
        st = self.stats
        out, kinds = [], []
        for t in texts:
            lab = self.label(t)
            st["scan_docs"] += 1
            st["scan_chars"] += len(t)
            if lab in self.COUNTED:
                st[lab] += 1
            if lab in self.SELECTED:
                out.append(t)
                kinds.append(1)
                self.sel_chars += len(t)
            elif self.nat_chars + len(t) <= self.ratio * self.sel_chars:
                out.append(t)
                kinds.append(0)
                self.nat_chars += len(t)
        self.kinds = kinds
        st["seconds"] += time.perf_counter() - t0
        return out
    def process(self, docs):
        if self.phase == 2 and len(self.kinds) == len(docs):
            st = self.stats
            for d, k in zip(docs, self.kinds):
                if k:
                    st["sel_docs"] += 1
                    st["sel_tokens"] += len(d)
                else:
                    st["nat_docs"] += 1
                    st["nat_tokens"] += len(d)
        return docs
    def describe(self) -> str:
        st = self.stats
        kept_chars = self.sel_chars + self.nat_chars
        return (f"{self.SCORER} mix {self.mix}: scanned {st['scan_docs']:,} docs / {st['scan_chars']:,} chars, passed selected "
                f"{st['sel_docs']:,} docs / {st['sel_tokens']:,} tokens and natural {st['nat_docs']:,} docs / {st['nat_tokens']:,} "
                f"tokens (selected token share {st['sel_tokens'] / max(st['sel_tokens'] + st['nat_tokens'], 1):.3f}), selected "
                f"{st['sel_docs'] / max(st['scan_docs'], 1):.4f} of scanned docs, scanned / passed chars "
                f"{st['scan_chars'] / max(kept_chars, 1):.1f}, labels " + " ".join(f"{k} {st[k]:,}" for k in self.COUNTED)
                + f", s4 feeder time {st['seconds']:.1f} s")
    def close_line(self) -> str:
        return f"{self.describe()} | phase events {self.events}"
    def release(self) -> None:
        self.kinds = []
    def summary(self) -> dict:
        return dict(scorer=self.SCORER, mix=self.mix, tilt_from=self.tilt_from, events=self.events, sel_chars=self.sel_chars,
                    nat_chars=self.nat_chars, **self.stats)
class S4QAMix(S4TextMix):
    SCORER = "qa"
    SELECTED = frozenset(("qa",))
    COUNTED = ("mc", "clue", "dump", "near")
    def __init__(self, tilt_from: float, mix: float = S4C_MIX, rank: int = 0):
        super().__init__(tilt_from, mix, rank)
    def label(self, text: str) -> str:
        return s4c_classify(text)[0]
S4E_MIX = 0.30
S4E_FROM = 0.80
S4E_MIN_CHARS = 800
S4E_SCAN_CHARS = 4000
S4E_HEAD_MAX_CHARS = 70
S4E_HEAD_MAX_SPACES = 9
S4E_PARA_MIN_CHARS = 200
S4E_MIN_SECTIONS = 2
S4E_STEP_RUN = 3
S4E_STEP_MIN_CHARS = 25
S4E_STEP_MIN_SPACES = 3
S4E_MIN_IMPER = 2
S4E_MAX_FIRST_STEPS = 10.0
S4E_MIN_MARKS = 4.5
S4E_MAX_FIRST = 5.0
S4E_MIN_AVG_LINE = 120
S4E_NEAR_MARKS = 3.5
S4E_MAX_QLINES = 4
S4E_MAX_QSHARE = 0.2
S4E_PROMO_REJECT = 2
S4E_PROMO_CTA = 2.5
S4E_PROMO_SUPER = 5.0
S4E_PROMO_URLS = 3
S4E_PROMO_BRAND = 2
S4E_PROMO_TITLE = 2
_S4E_MARKS = (" because", "for example", "for instance", "such as", " however", "therefore", "known as", "refers to",
              "defined as", " is called", " are called", "in other words", "this means", "e.g.", "i.e.", "typically",
              "in order to")
_S4E_FIRST = (" i ", " i'", " my ", " me ", " me,", " me.")
_S4E_NUM = re.compile(r"(?:[Ss]tep[ \t]*)?(\d{1,2})[ \t]*[.):\-][ \t]+(\S.*)")
_S4E_OPENER = re.compile(r"(?!(?:It|This|That|There|These|Those|They|He|She|We|You|I|However|But|And|So|Here|What|Who)\b)"
                         r"[A-Z][^\n.!?]{0,80}? (?:is|are|was|were) (?:a|an|the|one of the) ")
_S4E_IMPER = frozenset("""Add Adjust Allow Apply Arrange Attach Avoid Bake Be Beat Begin Blend Boil Bring Brush Check Chop Clean
Click Combine Connect Cook Cover Cut Dig Dip Divide Do Don't Download Drain Drill Ensure Fill Fold Follow Gather Glue Go Grab Grease
Heat Hold Insert Install Keep Knit Lay Leave Let Lift Line Look Loosen Make Mark Measure Melt Mix Move Open Paint Peel Place Plant Plug
Pour Preheat Prepare Press Prune Pull Push Put Remember Remove Repeat Replace Rinse Roll Sand Save Screw Scroll Season Serve Set Sew
Shake Simmer Slice Soak Spread Sprinkle Squeeze Start Stir Stitch Store Take Tap Tie Tighten Transfer Trim Try Turn Unplug Unscrew Use
Wait Wash Water Whisk Wipe Wrap""".split())
_S4E_TRAIL = "\"')]*”’ \t"
_S4E_BULLET = "-*•●▪"
_S4E_CTA = re.compile(r"\b(?:buy|buying|shop|shopping|deals?|prices?|pricing|discounts?|coupons?|free shipping|add to cart|order now|"
                      r"order online|place an order|contact us|call now|call us|call today|sign up|subscribe|get a quote|free quote|"
                      r"request a quote|book now|book an appointment|schedule an appointment|schedule a consultation|free consultation|"
                      r"near you|near me|best price|lowest price|affordable|for sale|on sale|in stock|money back|limited time|shop now|"
                      r"visit our|click here)\b")
_S4E_SUPER = re.compile(r"\b(?:best|top|leading|premier|amazing|perfect|ultimate|outstanding|unbeatable|world-class|high-quality|"
                        r"top-quality|trusted|exclusive|incredible|awesome|excellent|superior|finest|number one)\b")
_S4E_CONTACT = re.compile(r"(?:\+\d{1,3}[ .-]?)?\(?\b\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b|\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b")
_S4E_URL = re.compile(r"https?://|\bwww\.|\b[\w-]+\.(?:com|net|co\.uk|shop|store)\b")
_S4E_NAV = re.compile(r"(?:contact us|about us|home|menu|shop|products|services|cart|log ?in|sign in)\W*$")
_S4E_BRAND = re.compile(r"\b(?:our (?:store|shop|products?|services?|company|team|clients?|customers?|practice|office|clinic|experts?|"
                        r"staff|website|site)|we (?:offer|provide|specialize|sell|deliver|carry|ship|are proud|have been serving))\b")
_S4E_WELCOME = re.compile(r"\bwelcome to (?:[\w-]+\.(?:com|net|org|co|shop|store)\b|our (?:store|shop|website|site|blog|online))")
_S4X_PHRASES = _S4C_EXAM + ("correct answer", "answer the following", "quiz", "trivia", "worksheet", "crossword",
                            "question paper", "mock test", "mock exam", "test bank", "objective type", "short answer type",
                            "game show", "quiz show", "contestant")
_S4X_ANCHORS = ("following", "correct", "best", "choose", "multiple", "true or false", "answer", "passage", "blank", "knowledge",
                "quiz", "trivia", "question", "practice", "worksheet", "crossword", "mock", "test bank", "objective type",
                "game show", "contestant")
_S4X_GROUPS = tuple((a, tuple(p for p in _S4X_PHRASES if next(b for b in _S4X_ANCHORS if b in p) == a)) for a in _S4X_ANCHORS)
_S4X_QA = re.compile(r"^[ \t]*(?:Q|Question|A|Ans|Answer)[ \t]*\d*[ \t]*[:.)]|\b(?:Question|Answer)[ \t]*\d*[ \t]*:",
                     re.M | re.I)
_S4X_OPTRUN = re.compile(r"^[ \t]*\(?[Aa][).:][ \t]*\S[^\n]*\n(?:[ \t]*\n)*[ \t]*\(?[Bb][).:][ \t]*\S[^\n]*\n(?:[ \t]*\n)*"
                         r"[ \t]*\(?[Cc][).:][ \t]*\S", re.M)
_S4X_NUMOPT = re.compile(r"\?[ \t\"')”’]*\n(?:[ \t]*\n)*[ \t]*\(?1[).:][ \t]*\S[^\n]{0,100}\n(?:[ \t]*\n)*[ \t]*\(?2[).:]"
                         r"[ \t]*\S[^\n]{0,100}\n(?:[ \t]*\n)*[ \t]*\(?3[).:]")
_S4X_MARKS = re.compile(r"[(\[][ \t]*\d{1,2}[ \t]*marks?[ \t]*[)\]]", re.I)
_S4X_KEY = re.compile(r"(?:answer|ans|key|solution)[ \t]*[:\-][ \t]*\(?[a-e1-5]\)?(?=[ \t]*(?:$|[.,;)]))", re.M)
_S4X_KEYLINE = re.compile(r"^[ \t]*\d{1,3}[ \t]*[.):\-][ \t]*\(?[A-Ea-e]\)?[ \t]*$", re.M)
_S4X_NUMQ = re.compile(r"^[ \t]*\(?\d{1,3}[).:][^\n]{5,300}\?[ \t\"')”’]*$", re.M)
_S4X_QLINE = re.compile(r"^[^\n]{10,300}\?[ \t\"')”’]*$", re.M)
_S4X_DOLLAR = re.compile(r"^\$[ \t]?\d{3,4}\b|\bfor \$\d{3,4}\b", re.M)
_S4X_ENUM = re.compile(r"\(\d{1,2}(?:[, \-]\d{1,2})*\)[ \t]*$", re.M)
_S4X_INLINE_HINTS = (" B)", "(B)", " b)", "(b)", " B.", " b.")
def s4x_excluded(text: str):
    if "\r" in text:
        text = text.replace("\r", "")
    if _S4X_QA.search(text):
        return "exercise"
    low = text.lower()
    if any(a in low and any(p in low for p in g) for a, g in _S4X_GROUPS):
        return "mc"
    if (("mcq" in low and _S4C_MCQ.search(text)) or _S4X_OPTRUN.search(text) or _S4X_NUMOPT.search(text)
            or _S4X_MARKS.search(text) or (any(h in text for h in _S4X_INLINE_HINTS) and _S4C_INLINE.search(text))):
        return "mc"
    if _S4X_KEY.search(low) or len(_S4X_KEYLINE.findall(text)) >= 3:
        return "key"
    if len(_S4X_NUMQ.findall(text)) >= 2 or text.count("___") >= 2:
        return "exercise"
    if text.count("?") > S4E_MAX_QLINES:
        nq = len(_S4X_QLINE.findall(text))
        if nq > S4E_MAX_QLINES or nq > S4E_MAX_QSHARE * (text.count("\n") + 1):
            return "dump"
    clue = low.count("clue") + len(_S4X_ENUM.findall(text))
    if "$" in text:
        clue += len(_S4X_DOLLAR.findall(text))
    if clue >= 2:
        return "clue"
    return None
def s4e_promo(text: str) -> int:
    low = text.lower()
    words = text.count(" ") + text.count("\n") + 1
    cta = 1000.0 * len(_S4E_CTA.findall(low)) / words
    points = 2 if cta >= 2 * S4E_PROMO_CTA else 1 if cta >= S4E_PROMO_CTA else 0
    points += 1000.0 * len(_S4E_SUPER.findall(low)) / words >= S4E_PROMO_SUPER
    first = next((ln.strip() for ln in text.split("\n") if ln.strip()), "")
    points += bool(_S4E_CONTACT.search(low) or len(_S4E_URL.findall(low)) >= S4E_PROMO_URLS
                   or (len(first) <= 30 and _S4E_NAV.match(first.lower())))
    points += 2 if _S4E_WELCOME.search(low) else len(_S4E_BRAND.findall(low)) >= S4E_PROMO_BRAND
    points += 10 <= len(first) <= 100 and low.count(first.lower()) - 1 >= S4E_PROMO_TITLE
    return points
def s4e_classify(text: str):
    if len(text) < S4E_MIN_CHARS:
        return "none", None
    s = text[:S4E_SCAN_CHARS]
    lines = sections = run = steps = imper = 0
    prev, head = None, False
    for ln in s.split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        lines += 1
        size = len(ln)
        if head and size >= S4E_PARA_MIN_CHARS:
            sections += 1
        c = ln[0]
        head = (size <= S4E_HEAD_MAX_CHARS and (c.isupper() or c == "#") and ln[-1] not in ".!?,;"
                and ln.count(" ") <= S4E_HEAD_MAX_SPACES)
        if c in _S4E_BULLET:
            ln = ln.lstrip(_S4E_BULLET + " \t")
            if not ln:
                continue
            c = ln[0]
        m = _S4E_NUM.match(ln) if (c.isdigit() or c in "Ss") else None
        if m:
            k, body = int(m.group(1)), m.group(2)
            ok = (len(body) >= S4E_STEP_MIN_CHARS and body.count(" ") >= S4E_STEP_MIN_SPACES
                  and not body.rstrip(_S4E_TRAIL).endswith("?"))
            run = run + 1 if ok and prev is not None and k == prev + 1 else (1 if ok and k == 1 else 0)
            prev = k if ok else None
            steps = max(steps, run)
            first = body.split(None, 1)[0]
        else:
            first = ln.split(None, 1)[0]
        if first in _S4E_IMPER:
            imper += 1
    howto = steps >= S4E_STEP_RUN
    expo = sections >= S4E_MIN_SECTIONS or bool(_S4E_OPENER.match(s.lstrip("# \t\r\n")))
    if not (howto or expo):
        return "none", None
    low = " " + s.lower()
    words = s.count(" ") + s.count("\n") + 1
    first_p = 1000.0 * sum(map(low.count, _S4E_FIRST)) / words
    avg_line = len(s) / max(lines, 1)
    info = [sections, steps, imper, round(first_p, 1), round(avg_line), None]
    if howto and imper >= S4E_MIN_IMPER and first_p <= S4E_MAX_FIRST_STEPS:
        label = "howto"
    elif expo and first_p <= S4E_MAX_FIRST and avg_line >= S4E_MIN_AVG_LINE:
        marks = 1000.0 * sum(map(low.count, _S4E_MARKS)) / words
        info[5] = round(marks, 1)
        if marks < S4E_MIN_MARKS:
            return ("near" if marks >= S4E_NEAR_MARKS else "none"), info
        label = "expo"
    else:
        near = howto and imper == S4E_MIN_IMPER - 1 and first_p <= S4E_MAX_FIRST_STEPS
        return ("near" if near else "none"), info
    excluded = s4x_excluded(text)
    if excluded is not None:
        return excluded, info
    return ("promo" if s4e_promo(text) >= S4E_PROMO_REJECT else label), info
class S4EduMix(S4TextMix):
    SCORER = "edu"
    SELECTED = frozenset(("howto", "expo"))
    COUNTED = ("howto", "expo", "exercise", "mc", "key", "dump", "clue", "promo", "near")
    def __init__(self, tilt_from: float, mix: float = S4E_MIX, rank: int = 0):
        super().__init__(tilt_from, mix, rank)
    def label(self, text: str) -> str:
        return s4e_classify(text)[0]
S4P_MIX = 0.60
S4P_FROM = 0.30
S4P_UNTIL = 0.85
S4P_MIN_PAIRS = 2
S4P_MIN_PASSAGE = 800
S4P_TAIL_OTHER = 200
S4P_PROBE = 2000
_S4P_PAIR = re.compile(r"Question:[ \t]*(.+?)[ \t]+Answer:[ \t]*(.+?)[ \t]*$")
_S4P_OPT = re.compile(r"(?<![\w.])(?:\(([A-Ea-e])\)|([A-Ea-e])[).])[ \t]+\S")
_S4P_LETTER = re.compile(r"\(?[A-Ea-e]\)?[.):]?$|(?:\([A-Ea-e]\)|[A-E][).]|[a-e]\))[ \t]+\S|(?i:option|choice)[ \t]*:?[ \t]*"
                         r"\(?[A-Ea-e]\)?(?![\w'])")
_S4P_LETTER_IS = re.compile(r"\b(?i:answer|option|choice)(?:[ \t]+(?i:is))?[ \t]*[:\-]?[ \t]*\(?[A-E]\)?(?=[ \t]*$|[.,;:)])")
_S4P_QUIZ = ("quiz", "trivia", "crossword", "game show", "contestant", "test your knowledge")
_S4P_OPTRUN_BC = re.compile(r"[Bb][).:][^\n]*\n(?:[ \t]*\n)*[ \t]*\(?[Cc][).:]")
_S4P_CTA_HEADS = ("buy", "shop", "deal", "pric", "discount", "coupon", "free ", "add to cart", "order ", "place an order", "contact us",
                  "call ", "sign up", "subscribe", "get a quote", "request a quote", "book ", "schedule a", "near ", "best price",
                  "lowest price", "affordable", "for sale", "on sale", "in stock", "money back", "limited time", "visit our", "click here")
_S4P_SUPER_HEADS = ("best", "top", "leading", "premier", "amazing", "perfect", "ultimate", "outstanding", "unbeatable", "world-class",
                    "high-quality", "trusted", "exclusive", "incredible", "awesome", "excellent", "superior", "finest", "number one")
_S4P_URL_HINTS = ("://", "www.", ".com", ".net", ".co.uk", ".shop", ".store")
_S4P_PHONE = re.compile(r"\d\d\d\)?[ .-]\d\d\d[ .-]\d\d\d\d")
def s4p_promo(text: str, low: str) -> bool:
    words = text.count(" ") + text.count("\n") + 1
    s = text.lstrip()
    i = s.find("\n")
    first = (s if i < 0 else s[:i]).strip()
    need = S4E_PROMO_REJECT - (10 <= len(first) <= 100 and low.count(first.lower()) - 1 >= S4E_PROMO_TITLE)
    welcome = "welcome to " in low and _S4E_WELCOME.search(low) is not None
    need -= 2 if welcome else 0
    if need <= 0:
        return True
    need -= bool((len(first) <= 30 and _S4E_NAV.match(first.lower()))
                 or (any(h in low for h in _S4P_URL_HINTS) and len(_S4E_URL.findall(low)) >= S4E_PROMO_URLS)
                 or (("@" in low or _S4P_PHONE.search(low)) and _S4E_CONTACT.search(low)))
    brand = 0 if welcome else 1
    if need <= 0 or need > 2 + 1 + brand:
        return need <= 0
    n = len(_S4E_CTA.findall(low)) if 1000.0 * sum(map(low.count, _S4P_CTA_HEADS)) / words >= S4E_PROMO_CTA else 0
    cta = 1000.0 * n / words
    need -= 2 if cta >= 2 * S4E_PROMO_CTA else 1 if cta >= S4E_PROMO_CTA else 0
    if need <= 0 or need > 1 + brand:
        return need <= 0
    if brand:
        need -= (low.count("our ") + low.count("we ") >= S4E_PROMO_BRAND and len(_S4E_BRAND.findall(low)) >= S4E_PROMO_BRAND)
        if need <= 0 or need > 1:
            return need <= 0
    return (1000.0 * sum(map(low.count, _S4P_SUPER_HEADS)) / words >= S4E_PROMO_SUPER
            and 1000.0 * len(_S4E_SUPER.findall(low)) / words >= S4E_PROMO_SUPER)
def s4p_excluded(text: str):
    if "\r" in text:
        text = text.replace("\r", "")
    low = text.lower()
    if any(p in low for p in _S4P_QUIZ):
        return "quiz"
    if low.count("clue") + len(_S4X_ENUM.findall(text)) + (len(_S4X_DOLLAR.findall(text)) if "$" in text else 0) >= 2:
        return "clue"
    if s4p_promo(text, low):
        return "promo"
    return None
def s4p_lettered(question: str, answer: str) -> bool:
    a = answer.strip()
    if _S4P_LETTER.match(a) or _S4P_LETTER_IS.search(a):
        return True
    if ")" not in question and "." not in question:
        return False
    got = {(x or y).lower() for x, y in _S4P_OPT.findall(question)}
    return "a" in got and "b" in got
def s4p_classify(text: str):
    n = len(text)
    if text.find("Answer:", n - S4P_PROBE if n > S4P_PROBE else 0) < 0:
        return "none", []
    q = text.find("\nQuestion:")
    if q < 0:
        return "none", []
    passage = text[:q]
    if q < S4P_MIN_PASSAGE or len(passage.strip()) < S4P_MIN_PASSAGE:
        return "short", []
    tail = text[q + 1:]
    if "\r" in tail:
        tail = tail.replace("\r", "")
    pairs, other = [], 0
    for ln in tail.split("\n"):
        m = _S4P_PAIR.match(ln)
        if m:
            pairs.append(m.groups())
        else:
            other += len(ln.strip())
            if other > S4P_TAIL_OTHER:
                return "nontail", pairs
    if len(pairs) < S4P_MIN_PAIRS:
        return "few", pairs
    if any(s4p_lettered(qq, a) for qq, a in pairs):
        return "mc", pairs
    if "\r" in passage:
        passage = passage.replace("\r", "")
    if _S4P_OPTRUN_BC.search(passage) and _S4X_OPTRUN.search(passage):
        return "mcp", pairs
    x = s4p_excluded(text)
    return (x if x is not None else "pqa"), pairs
class S4PQAMix(S4TextMix):
    SCORER = "pqa"
    SELECTED = frozenset(("pqa",))
    COUNTED = ("pqa", "none", "short", "nontail", "few", "mc", "mcp", "quiz", "clue", "promo")
    DIAG = ("pairs", "yes", "no", "w1", "w2_3", "w4_10", "w11")
    def __init__(self, tilt_from: float, mix: float = S4P_MIX, rank: int = 0):
        super().__init__(tilt_from, mix, rank)
        self.until = S4P_UNTIL
        self.diag = dict.fromkeys(self.DIAG, 0)
    def label(self, text: str) -> str:
        lab, pairs = s4p_classify(text)
        if lab == "pqa":
            d = self.diag
            d["pairs"] += len(pairs)
            for _, a in pairs:
                w = a.split()
                k = len(w)
                d["w1" if k <= 1 else "w2_3" if k <= 3 else "w4_10" if k <= 10 else "w11"] += 1
                f = w[0].strip(".,;:!\"'").lower() if w else ""
                if f == "yes" or f == "no":
                    d[f] += 1
        return lab
    def describe(self) -> str:
        d = self.diag
        return (super().describe() + f" | selected pairs {d['pairs']:,}: yes / no answers {d['yes']:,} / {d['no']:,} (yes share "
                f"{d['yes'] / max(d['yes'] + d['no'], 1):.3f}), answer words 1: {d['w1']:,} 2-3: {d['w2_3']:,} 4-10: {d['w4_10']:,} "
                f">10: {d['w11']:,} (log only)")
    def summary(self) -> dict:
        return dict(super().summary(), pair_diag=dict(self.diag))
    def select_texts(self, texts):
        t0 = time.perf_counter()
        st = self.stats
        out, kinds = [], []
        for t in texts:
            lab = self.label(t)
            st["scan_docs"] += 1
            st["scan_chars"] += len(t)
            if lab in self.COUNTED:
                st[lab] += 1
            if lab in self.SELECTED:
                out.append(t)
                kinds.append(1)
                self.sel_chars += len(t)
            elif self.nat_chars < self.ratio * self.sel_chars:
                out.append(t)
                kinds.append(0)
                self.nat_chars += len(t)
        self.kinds = kinds
        st["seconds"] += time.perf_counter() - t0
        return out
M2_MIX = 0.1
M2_FROM = 0.3
M2_UNTIL = 1.0
M2_KINDS = "0.094,0,0.158,0.202,0.265,0.074,0.084,0.0636,0.033,0.02,0.01,0.12"
M2_IP_KEEPEX = True
M2_EX_A = (8, 60)
M2_CQ_TURNS = 8
M2_CQ_YN = True
M2_CQ_MAXW = 5
M2_SQ_A = (5, 48)
M2_DY = (6, 110, 1)
M2_DY_DEEP = 0.5
M2_DY_DEEP_MIN = (6, 30)
M2_YN_NEED_P = True
M2_QA_K = True
M2_YN_K = True
M2_YN_YES_P = 0.566
M2_YN_STRICT = True
M2_SIDE_PROC = False
M2_SIDE_QMAX = 64
M2_LT_SIDE = 12
M2_LT_SPLIT = 0.5
M2_LT_UPPER = True
M2_DY_SIDE = True
M2_DY_BND = 0.17
M2_DY_BND_MAX = 4
M2_DY_BND_IN = 40
M2_MASK = False
M2_ANS_W = 1.0
M2_ANS_RENORM = True
M2_ANS_TOKSPLIT = True
M2_ENDFIX = True
M2_ENDMASK = True
M2_ENDFIX_V = 1 << 20
LMW_W = 1.65
LMW_MAXC = 20000
M2_HARD = 0.8
M2_HARD_FROM = 0.0
M2_INPLACE = 0.2
M2_IPKEEP = True
M2_IPKEEP_IP = 0.43
M2_K10 = 0.0
M2_KMAX = 10
M2_ROW_CHARS = 6000
M2_POOL = 8192
M2_FRESH = 4096
M2_Q_CHARS = (12, 300)
M2_A_CHARS = (1, 120)
M2_A_BUCKETS = (1, 2, 3, 4, 6, 9, 13, 21)
M2_PASSAGE = (200, 500, 900)
M2_LEX_WORDS = 65536
M2_LEX_PER_WORD = 6
M2_LEX_MIN = 0.6
M2_YN_SLACK = 8
M2_YNX_IP = 0.8
M2_YNX_HOLD = False
M2_YNX_LOWOV = 0.0
M2_SEED = 0x6D3C
M2_MC_SHORT = 0.6
M2_MC_SHORT_W = 3
M2_MC_SHORT_TYPED = True
M2_MC_SHORT_SCALE = 0.726
_M2_PAIR1 = re.compile(r"^Question:[ \t]*(\S.*?)[ \t]+Answer:[ \t]*(\S.*?)[ \t]*$", re.M)
_M2_PAIR2 = re.compile(r"^Question:[ \t]*(\S.*?)[ \t]*\r?\n[ \t]*Answer:[ \t]*(\S.*?)[ \t]*$", re.M)
_M2_WORD = re.compile(r"[A-Za-z][A-Za-z'-]{3,}")
_M2_STOP = frozenset(("what", "which", "when", "where", "does", "that", "this", "with", "from", "have", "were", "they", "their",
                      "there", "about", "into", "than", "then", "them", "would", "could", "should", "will", "been", "being", "some",
                      "most", "more", "many", "much", "also", "only", "other", "such", "your", "after", "before", "according",
                      "mentioned", "text", "passage", "article", "author", "following", "used", "make", "made", "what's", "whom",
                      "whose", "while", "these", "those", "each", "very", "they're", "it's", "main", "primary", "purpose", "role",
                      "type", "kind", "kinds", "types", "name", "called", "known", "help", "helps", "provide", "provides", "include",
                      "includes", "including", "example", "important", "people", "time", "year", "years", "number", "first"))
_M2_NUMW = frozenset(("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "twenty",
                      "thirty", "forty", "fifty", "hundred", "thousand", "million", "billion", "half", "once", "twice", "dozen"))
_M2_MC_T = (
    ("{q}", ("A.", "B.", "C.", "D."), "Answer: {a}"),
    ("Question: {q}\nChoices:", ("A.", "B.", "C.", "D."), "Answer: {a}"),
    ("Question: {q}", ("A)", "B)", "C)", "D)"), "Answer: {a}"),
    ("{q}", ("(A)", "(B)", "(C)", "(D)"), "The answer is ({a})."),
    ("Question: {q}", ("A.", "B.", "C.", "D."), "Answer: {a}. {g}"),
)
_M2_MCP_T = (
    ("Passage: {p}\nQuestion: {q}", ("A.", "B.", "C.", "D."), "Answer: {a}"),
    ("{p}\n{q}", ("A.", "B.", "C.", "D."), "Answer: {a}"),
    ("{p}\nQuestion: {q}\nChoices:", ("A)", "B)", "C)", "D)"), "Answer: {a}"),
    ("Text: {p}\nQuestion: {q}", ("(A)", "(B)", "(C)", "(D)"), "The answer is ({a})."),
)
_M2_IP_T = (
    ("", ("A.", "B.", "C.", "D."), "Answer: {a}"),
    ("\nChoices:", ("A.", "B.", "C.", "D."), "Answer: {a}"),
    ("", ("A)", "B)", "C)", "D)"), "Answer: {a}"),
    ("", ("(A)", "(B)", "(C)", "(D)"), "The answer is ({a})."),
)
_M2_QA_T = ("Question: {q}\nAnswer: {a}", "Q: {q}\nA: {a}", "{q}\nAnswer: {a}", "Question: {q}\n\nAnswer: {a}")
_M2_YN_T = ("Passage: {p}\nQuestion: {q}\nAnswer: {w}", "{p}\nQuestion: {q}\nAnswer: {w}")
_M2_YN_NOP = ("Question: {q}\nAnswer: {w}", "Q: {q}\nA: {w}")
_M2_YN_WORD = re.compile(r"(Yes|No|yes|no)(?![A-Za-z0-9'-])")
_M2_YN_AFTER = re.compile(r" +(?!but\b)[A-Za-z]")
_M2_EX_T = ("Context: {p}\nQuestion: {q}\nAnswer: {a}", "{p}\nQuestion: {q}\nAnswer: {a}", "Passage: {p}\nQuestion: {q}\nAnswer: {a}",
            "{p}\nQ: {q}\nA: {a}")
_M2_CQ_T = (("\n\n", "Q: ", "A: ", "\n\n"), ("\n", "Q: ", "A: ", "\n"), ("\n\n", "Question: ", "Answer: ", "\n\n"),
            ("\n", "Question: ", "Answer: ", "\n"))
_M2_SQ_T = ("Question: {q}\nAnswer: {a}", "Q: {q}\nA: {a}", "{q}\nAnswer: {a}")
_M2_EN_T = ("{p} {a}",)
_M2_DY_T = (("Input", "Output"), ("Input", "Output"), ("Input", "Output"))
_M2_BR_OPEN, _M2_BR_CLOSE = "([{<", {")": "(", "]": "[", "}": "{", ">": "<"}
_M2_BR_RE = re.compile(r"[()\[\]{}<>]")
_M2_LT_T = ("{q}\n{o}\nAnswer: {k}", "Question: {q}\n{o}\nAnswer: {k}", "Q: {q}\n{o}\nAnswer: {k}")
_M2_LTP_T = ("{p}\n{q}\n{o}\nAnswer: {k}", "Passage: {p}\n{q}\n{o}\nAnswer: {k}", "Text: {p}\n\n{q}\n{o}\nAnswer: {k}")
_M2_LT_OWN = ("Question", "QUESTION", "Q:", "Q.", "Q ", "Ques")
_M2_LT_L = "A-E" if M2_LT_UPPER else "A-Ea-e"
_M2_LT_OPT = re.compile(r"^[ \t]*(?:\(([" + _M2_LT_L + r"])\)|([" + _M2_LT_L + r"])[.)])[ \t]+(\S.*?)[ \t]*$")
_M2_LT_INL = re.compile(r"^(?:(.*?\S)[ \t]+)?(\(A\)|A[.)])[ \t]+(\S.*?)[ \t]+(\(B\)|B[.)])[ \t]+(\S.*?)[ \t]+(\(C\)|C[.)])[ \t]+"
                        r"(\S.*?)(?:[ \t]+(\(D\)|D[.)])[ \t]+(\S.*?))?(?:[ \t]+(\(E\)|E[.)])[ \t]+(\S.*?))?[ \t]*$")
_M2_LT_NUM = re.compile(r"^(?:(?:Q|Question|QUESTION|No)[ \t]*\.?[ \t]*)?\d{1,3}[ \t]*[.):\-][ \t]*")
_M2_LT_KEY = re.compile(r"^[ \t]*[*_]*[ \t]*(?:(?:The[ \t]+)?(?:[Cc]orrect|[Rr]ight)[ \t]+(?:[Aa]nswer|[Oo]ption|[Cc]hoice)|"
                        r"[Aa]nswer(?:[ \t]+[Kk]ey)?|ANSWER|Ans|ANS|[Kk]ey|[Ss]olution)[ \t]*(?:is)?[ \t]*[*_]*[ \t]*[:.\-=]?[ \t]*[*_]*"
                        r"[ \t]*(?:[Oo]ption[ \t]+)?[\(\[]?([" + _M2_LT_L + r"])(?:[\)\]]|(?=$|[.,:;*_]|[ \t]*$|[ \t]+[-(–]))")
def m2_dyck(text: str, rng):
    seq = _M2_BR_RE.findall(text)
    pairs, stack, top = {}, [], []
    for i, c in enumerate(seq):
        if c in _M2_BR_OPEN:
            stack.append(i)
        elif stack and seq[stack[-1]] == _M2_BR_CLOSE[c]:
            j = stack.pop()
            pairs[j] = i
            if not stack:
                top.append(j)
        else:
            stack = []
    out, todo = [], list(top)
    while todo:
        i = todo.pop()
        j = pairs[i]
        n = j - i + 1
        if n <= M2_DY[1]:
            if n >= M2_DY[0]:
                seg = seq[i:j + 1]
                lo = max(k for k, x in enumerate(seg) if x in _M2_BR_OPEN)
                if n - 1 - lo >= M2_DY[2]:
                    cut = rng.randint(lo + 1, n - M2_DY[2])
                    out.append((" ".join(seg[:cut]), " ".join(seg[cut:])))
            continue
        k = i + 1
        while k < j:
            if k in pairs:
                todo.append(k)
                k = pairs[k] + 1
            else:
                k += 1
    return out
def m2_dyck_bnd(text: str, rng):
    seq = _M2_BR_RE.findall(text)
    segs, stack, start = [], [], 0
    for i, c in enumerate(seq):
        if c in _M2_BR_OPEN:
            if not stack:
                start = i
            stack.append(i)
        elif stack and seq[stack[-1]] == _M2_BR_CLOSE[c]:
            stack.pop()
            if not stack:
                segs.append((start, i))
        else:
            stack = []
    runs, cur = [], []
    for g in segs:
        if cur and g[0] == cur[-1][1] + 1:
            cur.append(g)
        else:
            if len(cur) >= 2:
                runs.append(cur)
            cur = [g]
    if len(cur) >= 2:
        runs.append(cur)
    cand = []
    for run in runs:
        st = [x[0] for x in run]
        for j in range(len(run) - 1):
            a = bisect.bisect_left(st, run[j][1] + 1 - M2_DY[1], 0, j + 1)
            b = bisect.bisect_right(st, run[j][1] + 1 - M2_DY[0], 0, j + 1)
            if b > a:
                cand.append((run, rng.randrange(a, b), j))
    rng.shuffle(cand)
    out = []
    for run, i, j in cand:
        if len(out) >= M2_DY_BND_MAX:
            break
        inp = seq[run[i][0]:run[j][1] + 1]
        ns, ne = run[j + 1]
        nxt = seq[ns:ne + 1]
        lo = max(k for k, x in enumerate(nxt) if x in _M2_BR_OPEN)
        if lo + 2 <= len(nxt) - 1 and len(inp) + lo + 2 <= M2_DY_BND_IN:
            cut = rng.randint(lo + 2, len(nxt) - 1)
            out.append((" ".join(inp + nxt[:cut]), " ".join(nxt[cut:])))
    return out
def m2_dy_deep(it) -> bool:
    seq = (it[0] + " " + it[1]).split()
    if len(seq) >= M2_DY_DEEP_MIN[1]:
        return True
    st = top = 0
    for c in seq:
        if c in _M2_BR_OPEN:
            st += 1
            top = max(top, st)
        else:
            st -= 1
    return top >= M2_DY_DEEP_MIN[0]
M2_RP = (12, 80, 3, 2)
M2_RP_SIDE = 0
M2_RP_PH = (2, 8, 8, 0.25)
_M2_RP_T = (("Input", "Output"), ("Q", "A"), ("Series", "Remainder"))
_M2_RP_RE = re.compile(r"(?<![\w'*-])([A-Za-z][\w'*]{1,19})([,;]?[ \t]{1,2})\1\2\1(?![\w'*])")
def m2_repeats(text: str, rng):
    w = text[:20000].split()
    out, seen = [], set()
    for i in itertools.compress(range(len(w) - 1), map(str.__eq__, w, w[1:])):
        u = w[i]
        if u in seen or not u[0].isalpha():
            continue
        seen.add(u)
        p = text.find(u + " " + u)
        m = _M2_RP_RE.search(text, max(p - 1, 0), p + 16 * len(u) + 48) if p >= 0 else None
        if m is None:
            continue
        unit, sep = m.group(1), m.group(2)
        step, a, e, k = len(unit) + len(sep), m.start(), m.end(), M2_RP[2]
        while k < M2_RP[0] and text.startswith(sep + unit, e):
            n = e + step
            if n < len(text) and (text[n].isalnum() or text[n] in "_'*"):
                break
            e, k = n, k + 1
        cut = a + rng.randint(1, k - 2) * step
        ls = text.rfind("\n", 0, a) + 1
        lo = max(ls, a - M2_RP[1])
        if lo > ls:
            j = text.find(" ", lo, a)
            lo = j + 1 if j >= 0 else a
        out.append((text[lo:cut].strip(), text[cut:e]))
        if len(out) >= M2_RP[3]:
            break
    return out
def m2_phrases(text: str, rng):
    w = text[:20000].split()
    out, used = [], -1
    for n in range(M2_RP_PH[1], M2_RP_PH[0] - 1, -1):
        eq = list(map(str.__eq__, w, w[n:]))
        idx = list(itertools.compress(range(len(eq)), eq))
        if len(idx) < n:
            continue
        p = 0
        while p < len(idx):
            q = p
            while q + 1 < len(idx) and idx[q + 1] == idx[q] + 1:
                q += 1
            i, run = idx[p], idx[q] - idx[p] + 1
            p = q + 1
            if run < n or i <= used:
                continue
            unit = w[i:i + n]
            if len(set(unit)) < 2 or not unit[0][0].isalpha() or sum(x[0].isalpha() for x in unit) < n - (n > 3):
                continue
            k = min(1 + run // n, M2_RP[0])
            if k < 3 and rng.random() >= M2_RP_PH[3]:
                continue
            a = rng.randint(1, k - 1)
            lo = max(0, i - rng.choice((1, 2, 3, 4)))
            used = i + k * n
            tail = w[used:used + rng.choice((0, 0, 1, 2))]
            out.append((" ".join(w[lo:i + a * n] + tail), " ".join(w[i + a * n:used])))
            if len(out) >= M2_RP[3]:
                return out
    return out
M2_FORM_ART = 0.5
M2_FORM_ARTLOW = 0.5
M2_FORM_LEAD = 0.5
M2_CQ_LOW = 0.5
M2_LEAD_THAT = False
M2_CQ_SPANONLY = True
M2_CQ_WINFB = True
M2_FORM_QUOTE = 0.5
M2_EN_CLEAN = True
M2_ARTLOW_KINDS = ('qa', 'sq', 'cq')
M2_YN_QLOW = 0.5
M2_BURST_C = 30.0
M2_BURST_ALPHA = 10.0
M2_EN = (1, 4, 24, 240, 2)
_M2_EN_RE = re.compile(r"(?<=[a-z,;:] )((?:[A-Z][A-Za-z'\u2019-]+ (?:(?:of|de|the|and|for|von|van|del|la|le|di|da) )?){0,3}[A-Z][A-Za-z'\u2019-]+)(?=[ .,;:!?)\n]|$)")
_M2_EN_STOP = frozenset(("The", "A", "An", "In", "On", "At", "By", "For", "Of", "To", "And", "Or", "But", "It", "He", "She", "They", "We",
                         "You", "I", "This", "That", "These", "Those", "His", "Her", "Its", "Their", "Our", "My", "Your", "If", "When",
                         "While", "As", "So", "Then", "Not", "No", "Yes", "With", "From", "Is", "Are", "Was", "Were", "Be", "Has", "Have",
                         "Had", "Do", "Does", "Did", "Can", "Could", "Will", "Would", "Should", "May", "Might", "Also", "However",
                         "Although", "Because", "Since", "After", "Before", "Until", "Who", "What", "Where", "Why", "How", "Which", "There",
                         "Here", "Now", "Thus", "Yet", "Still", "Just", "Only", "Even", "Both", "Each", "Every", "Some", "Any", "All", "Most",
                         "Many", "Much", "More", "Less", "Few", "Such", "Other", "Another", "New", "Old", "First", "Last", "Next", "Mr",
                         "Mrs", "Ms", "Dr", "St", "January", "February", "March", "April", "June", "July", "August", "September", "October",
                         "November", "December", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"))
_M2_EN_ONE = re.compile(r"[A-Z][a-z]{2,}")
_M2_EN_NEXT = re.compile(r" ?[0-9]| [A-Z]")
def m2_titleish(pre: str) -> bool:
    w = [x for x in pre.split() if x[:1].isalpha()]
    return len(w) >= 2 and sum(1 for x in w if x[0].isupper()) >= 0.75 * len(w)
_M2_EN_ART = re.compile(r" (?:the|a|an)$")
def m2_entities(text: str, rng):
    out = []
    t = text[:20000]
    for m in _M2_EN_RE.finditer(t):
        ent = m.group(1)
        words = ent.split()
        if not (M2_EN[0] <= len(words) <= M2_EN[1]) or len(ent) > 48 or words[0] in _M2_EN_STOP or words[-1] in _M2_EN_STOP:
            continue
        if len(words) == 1 and (_M2_EN_ONE.fullmatch(ent) is None or ent in ("Answer", "Question")):
            continue
        if M2_EN_CLEAN and len(words) == 1 and _M2_EN_NEXT.match(t, m.end()) is not None:
            continue
        s = max(t.rfind("\n", 0, m.start()), t.rfind(". ", 0, m.start()), t.rfind("! ", 0, m.start()), t.rfind("? ", 0, m.start()))
        s = 0 if s < 0 else s + (1 if t[s] == "\n" else 2)
        pre = t[s:m.start()].strip()
        if not (M2_EN[2] <= len(pre) <= M2_EN[3]) or "Answer:" in pre or "Question:" in pre or not pre[-1].isalpha():
            continue
        if not (pre[0].isupper() or pre[0] in "\"'(\u201c"):
            continue
        if M2_EN_CLEAN and len(words) == 1 and m2_titleish(pre):
            continue
        out.append((pre, ent))
    one = [x for x in out if " " not in x[1]]
    multi = [x for x in out if " " in x[1]]
    return rng.sample(one, min(len(one), M2_EN[4])) + rng.sample(multi, min(len(multi), M2_EN[4]))
_M2_FORM_ART = re.compile(r"(?:The|the|An|an|A|a) (?=\S)")
def m2_form(lpass: str, passage: str, a: str, rng) -> str:
    la = a.lower()
    if len(lpass) == len(passage) and len(a) > 2 and len(la) == len(a):
        i = lpass.find(la)
        while i >= 0:
            j = i + len(a)
            if (i == 0 or not passage[i - 1].isalnum()) and (j >= len(passage) or not passage[j].isalnum()):
                a = passage[i:j]
                break
            i = lpass.find(la, i + 1)
    return a
_M2_FORM_LEAD = re.compile(r"(?:[Bb]y|[Ii]n|[Oo]n|[Aa]t|[Tt]o|[Ff]or|[Ff]rom|[Ww]ith|[Oo]f|[Aa]s|[Ii]nto" + (r"|[Tt]hat" if M2_LEAD_THAT else "") + r") (?!(?:least|most|order|addition|course|well)\b)(?=\S)")
_M2_CLAUSE = re.compile(r"(?:It|it|They|they|He|he|She|she|You|you|We|we|I|There|there|This|this|These|these|Those|those)(?:'s|'re)? ")
_M2_QPAIR = {'"': '"', "\u201c": "\u201d", "(": ")"}
def m2_quote_cut(a: str) -> str:
    c = _M2_QPAIR.get(a[:1])
    if c is not None and len(a) >= 3 and a[-1] == c and a[0] not in a[1:-1] and c not in a[1:-1] and a[1:-1].strip() == a[1:-1]:
        return a[1:-1]
    return a
def m2_lead_cut(a: str) -> str:
    m = _M2_FORM_LEAD.match(a)
    return a[m.end():] if m is not None else a
def m2_low1(a: str) -> str:
    return a[0].lower() + a[1:] if a[:1].isupper() and a[1:2].islower() else a
def m2_art_low(a: str) -> str:
    return a[0].lower() + a[1:] if a[:4] == "The " or a[:2] == "A " or a[:3] == "An " else a
def m2_cq_low(a: str, at: int) -> str:
    if at < 0 and m2_yes_no(a) is not None:
        return a if a in ("Yes.", "No.") else m2_low1(a)
    return m2_art_low(a)
def m2_art_cut(a: str) -> str:
    m = _M2_FORM_ART.match(a)
    return a[m.end():] if m is not None and len(a) - m.end() >= 3 else a
def m2_sq(answer: str) -> bool:
    return len(answer) <= M2_SQ_A[1] and len(answer.split()) <= M2_SQ_A[0] and m2_yes_no(answer) is None
def m2_short(answer: str) -> bool:
    return len(answer) <= M2_EX_A[1] and len(answer.split()) <= M2_EX_A[0] and m2_yes_no(answer) is None
def m2_span_at(passage: str, answer: str) -> int:
    i = passage.find(answer)
    while i >= 0:
        j = i + len(answer)
        if (i == 0 or not passage[i - 1].isalnum()) and (j >= len(passage) or not passage[j].isalnum()):
            return i
        i = passage.find(answer, i + 1)
    return -1
def m2_window_at(passage: str, start: int, end: int) -> str:
    spans = [(m.start(), m.end()) for m in _M2_LINE.finditer(passage)]
    li = next((k for k, (s, e) in enumerate(spans) if s <= start < e), None)
    if li is None:
        return ""
    lo = hi = li
    while spans[hi][1] - spans[lo][0] < M2_PASSAGE[1] and (hi + 1 < len(spans) or lo > 0):
        if hi + 1 < len(spans):
            hi += 1
        else:
            lo -= 1
    a, b = spans[lo][0], spans[hi][1]
    if b - a > M2_PASSAGE[2]:
        if end - a > M2_PASSAGE[2]:
            k = passage.find(" ", max(a, start - M2_PASSAGE[1] // 2), start)
            a = k + 1 if k >= 0 else start
        lim = a + M2_PASSAGE[2]
        k = passage.rfind(" ", end, lim) if lim > end else -1
        b = k if k >= end else max(end, min(b, lim))
    win = passage[a:b]
    s = len(win) - len(win.lstrip())
    win = win.strip()
    if not (0 <= start - a - s and end - a - s <= len(win)):
        return ""
    return win
def m2_pairs(text: str):
    if "Answer:" not in text:
        return "", []
    found = _M2_PAIR1.findall(text)
    if "\nAnswer:" in text:
        found += _M2_PAIR2.findall(text)
    if not found:
        return "", []
    pairs = []
    for q, a in found:
        if not M2_Q_CHARS[0] <= len(q) <= M2_Q_CHARS[1] or "Answer:" in q or "Question:" in a or "Answer:" in a:
            continue
        if s4p_lettered(q, a):
            continue
        pairs.append((q, a))
    if not pairs:
        return "", []
    i = text.find("\nQuestion:")
    passage = text[:i].strip() if i > 0 else ""
    return passage, pairs
def m2_yes_no(answer: str):
    m = _M2_YN_WORD.match(answer)
    if m is not None and M2_YN_STRICT and _M2_YN_AFTER.match(answer, m.end()) is not None:
        return None
    return None if m is None else (m.group(1).lower(), m.group(1))
def m2_cq_yn(answer: str, yn) -> str:
    return yn[1] + "." if answer.strip() == yn[1] + "." else yn[1]
def m2_words(text: str):
    return {w for w in _M2_WORD.findall(text.lower()) if w not in _M2_STOP}
def m2_qw_overlap(question: str, window: str) -> float:
    qw = m2_words(question)
    return len(qw & m2_words(window)) / max(len(qw), 1)
def m2_atype(answer: str) -> int:
    w = answer.split()
    if not w:
        return 3
    f = w[0].strip("(\"'$~").lower()
    if (f[:1].isdigit() or f in _M2_NUMW):
        return 0
    if len(w) <= 4 and all(x[:1].isupper() for x in w if x[:1].isalpha()):
        return 1
    return 2 if len(w) <= 4 else 3
_M2_LINE = re.compile(r"[^\n]*\S[^\n]*")
def m2_window(passage: str, question: str) -> str:
    spans = [(m.start(), m.end()) for m in _M2_LINE.finditer(passage)]
    if not spans:
        return ""
    qw = m2_words(question)
    best, best_n = 0, -1
    if qw:
        for i, (s, e) in enumerate(spans):
            pl = passage[s:e].lower()
            n = sum(1 for w in qw if w in pl)
            if n > best_n:
                best, best_n = i, n
    lo = hi = best
    while spans[hi][1] - spans[lo][0] < M2_PASSAGE[1] and (hi + 1 < len(spans) or lo > 0):
        if hi + 1 < len(spans):
            hi += 1
        else:
            lo -= 1
    win = passage[spans[lo][0]:spans[hi][1]].strip()
    if len(win) > M2_PASSAGE[2]:
        cut = win.rfind(" ", 0, M2_PASSAGE[2])
        win = win[:cut if cut > M2_PASSAGE[2] // 2 else M2_PASSAGE[2]].rstrip()
    return win
_M2_ANS = re.compile(r"^(?:Answer|A|Output|Closers|Remainder):(?= )|^The answer is \(", re.M)
def m2_answer_spans(item: str, start: int, every: bool):
    ms = [m for m in _M2_ANS.finditer(item) if m.start() >= start]
    if not ms:
        return []
    out = []
    for m in (ms if every else ms[-1:]):
        e = item.find("\n", m.end())
        out.append((m.end(), len(item) if e < 0 else e))
    return out
def _m2_lt_style(mark: str) -> str:
    return "()" if mark.lstrip().startswith("(") else mark.strip()[1:2]
def m2_lettered(text: str):
    lines = text.split("\n")
    starts, p = [], 0
    for ln in lines:
        starts.append(p)
        p += len(ln) + 1
    out, n, i = [], len(lines), 0
    def question(k):
        k -= 1
        while k >= 0 and not lines[k].strip():
            k -= 1
        if k < 0 or _M2_LT_OPT.match(lines[k]) or (("B)" in lines[k] or "B." in lines[k]) and _M2_LT_INL.match(lines[k])):
            return None
        return lines[k].strip(), k
    def keyline(k):
        while k < n and not lines[k].strip():
            k += 1
        m = _M2_LT_KEY.match(lines[k]) if k < n else None
        return m.group(1) if m else None
    while i < n:
        ln = lines[i]
        item, block = None, False
        m = _M2_LT_OPT.match(ln)
        if m is not None and (m.group(1) or m.group(2)) in "Aa":
            sty = _m2_lt_style(ln[:m.start(3)])
            opts, lets, j = [ln.strip()], [m.group(1) or m.group(2)], i + 1
            while j < n and len(opts) < 5:
                if not lines[j].strip():
                    j += 1
                    continue
                m2 = _M2_LT_OPT.match(lines[j])
                want = chr(ord(lets[-1]) + 1)
                if m2 and (m2.group(1) or m2.group(2)) == want and _m2_lt_style(lines[j][:m2.start(3)]) == sty:
                    opts.append(lines[j].strip())
                    lets.append(want)
                    j += 1
                    continue
                break
            if len(opts) >= 3:
                block = True
                qk = question(i)
                if qk is not None:
                    item = (qk[1], qk[0], opts, lets, j)
        if not block and ("B)" in ln or "B." in ln):
            mi = _M2_LT_INL.match(ln)
            if mi is not None:
                gs = [k for k in (2, 4, 6, 8, 10) if mi.group(k)]
                if (len({_m2_lt_style(mi.group(k)) for k in gs}) == 1 and not (mi.group(10) and not mi.group(8))):
                    opts = [ln[mi.start(k):mi.end(k + 1)] for k in gs]
                    lets = list("ABCDE"[:len(gs)])
                    if mi.group(1) and len(mi.group(1).strip()) >= M2_Q_CHARS[0]:
                        item = (i, mi.group(1).strip(), opts, lets, i + 1)
                    elif not mi.group(1):
                        qk = question(i)
                        if qk is not None:
                            item = (qk[1], qk[0], opts, lets, i + 1)
        if item is None:
            i += 1
            continue
        qi, q, opts, lets, j = item
        i = j
        mn = _M2_LT_NUM.match(q)
        if mn:
            q = q[mn.end():]
        key = keyline(j)
        if (key is None or key not in lets or not M2_Q_CHARS[0] <= len(q) <= M2_Q_CHARS[1] or "Answer:" in q
                or any(len(o) > 300 for o in opts)):
            continue
        out.append((starts[qi], q, tuple(opts), key, len(opts)))
    return out
class _M2Ring:
    __slots__ = ("cap", "items", "pos")
    def __init__(self, cap: int):
        self.cap, self.items, self.pos = cap, [], 0
    def add(self, x) -> None:
        if len(self.items) < self.cap:
            self.items.append(x)
        else:
            self.items[self.pos] = x
            self.pos = (self.pos + 1) % self.cap
    def draw(self, rng):
        return self.items[rng.randrange(len(self.items))]
    def __len__(self) -> int:
        return len(self.items)
def _m2_lt_prefilter(t: str) -> bool:
    return ("B)" in t or "B." in t) and ("ns" in t or "NS" in t or "ey" in t or "olution" in t)
def _m2_side_worker(paths, out_q, stop_ev, ppid, seed, lt_on, dy_on, rp_side=0):
    rng = random.Random(seed)
    rp_n = 0
    try:
        for path in paths:
            pf = pq.ParquetFile(path)
            n_rg = pf.num_row_groups
            for rg in range(n_rg):
                if stop_ev.is_set() or os.getppid() != ppid:
                    return
                texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
                lt_out, dy_out, rp_out = [], [], []
                for t in texts:
                    if lt_on and _m2_lt_prefilter(t):
                        found = m2_lettered(t)
                        if found:
                            lt_out.append((t[:found[0][0]].strip(), [(q, opts, key, n) for _qpos, q, opts, key, n in found]))
                    if dy_on and t.count("(") + t.count("[") + t.count("{") + t.count("<") >= 3:
                        dy_out.extend(m2_dyck(t, rng))
                    if rp_side > 0:
                        rp_n += 1
                        if rp_n % rp_side == 0:
                            rp_out.extend(m2_repeats(t, rng))
                while True:
                    if stop_ev.is_set() or os.getppid() != ppid:
                        return
                    try:
                        out_q.put((len(texts), rg + 1 == n_rg, lt_out, dy_out, rp_out), timeout=1.0)
                        break
                    except queue.Full:
                        continue
        out_q.put(None)
    except Exception as exc:
        try:
            out_q.put(("error", f"{type(exc).__name__}: {exc}"), timeout=5.0)
        except Exception:
            pass
class M2Mix:
    row_art = row_qlow = False
    row_quote = False
    row_lead = row_cqlow = row_artlow = False
    en_alen = 0
    row_pyes = M2_YN_YES_P
    row_lw = None
    def _row_letter(self, rng) -> int:
        w = self.row_lw
        if w is None:
            return rng.randrange(4)
        u = rng.random() * (w[0] + w[1] + w[2] + w[3])
        for g in range(3):
            u -= w[g]
            if u < 0.0:
                return g
        return 3
    NAMES = ("off", "on")
    KINDS = ("mc", "mcp", "qa", "yn", "ex", "cq", "sq", "dy", "lt", "ltp", "rp", "en")
    def __init__(self, mix: float, m2_from: float, kinds, rank: int = 0, seed: int = M2_SEED, hard: float = M2_HARD,
                 hard_from: float = M2_HARD_FROM, inplace: float = M2_INPLACE, k10: float = M2_K10, ip_keepex: bool = M2_IP_KEEPEX,
                 mask: bool = M2_MASK):
        self.mix, self.m2_from, self.rank = mix, m2_from, rank
        self.mask = bool(mask)
        self.ans_w, self.tok_len = float(M2_ANS_W), None
        self.ans_st = dict(rows=0, rows_no_answer=0, mismatch=0, tokens=0, ans_tokens=0, seconds=0.0)
        if not 0.0 < self.ans_w < float("inf") or (self.ans_w != 1.0 and self.mask):
            raise ValueError(f"M2_ANS_W {self.ans_w}: needs a finite weight > 0 and excludes the answer mask (M2_MASK / --m2-mask)")
        self.last_spans, self.ans_from = [], 0
        self.toksplit = bool(M2_ANS_TOKSPLIT) and not self.mask
        self.endfix = bool(M2_ENDFIX) and self.toksplit
        if self.endfix and self.ans_w != 1.0:
            raise ValueError("M2_ENDFIX and M2_ANS_W != 1 are not combined (both flag row entries)")
        self.end_st = collections.Counter()
        self.stop_tok = None
        self.ts_st = dict(rows=0, ends=0, split_rows=0, changed_rows=0, tok_before=0, tok_after=0, mismatch=0, seconds=0.0)
        self.ratio = mix / (1.0 - mix)
        self.hard, self.hard_from, self.inplace, self.k10 = hard, hard_from, inplace, k10
        self.ip_keepex = bool(ip_keepex)
        if rank == 0:
            print(f"ynx: in-place yes/no p {M2_YNX_IP} (others {inplace}), hold {M2_YNX_HOLD}, low-overlap tournament {M2_YNX_LOWOV}",
                  flush=True)
        w = [max(0.0, float(x)) for x in kinds]
        if len(w) not in (10, 11, 12) or sum(w) <= 0.0:
            raise ValueError(f"--m2-kinds needs {len(self.KINDS) - 1} or {len(self.KINDS)} non-negative shares {','.join(self.KINDS)}")
        if M2_MC_SHORT > 0.0 and M2_MC_SHORT_SCALE != 1.0 and 0.0 < w[0] < sum(w):
            sw = sum(w)
            w[0] = M2_MC_SHORT_SCALE * w[0] * (sw - w[0]) / (sw - M2_MC_SHORT_SCALE * w[0])
        self.names = self.KINDS[:len(w)]
        self.weights = [x / sum(w) for x in w]
        self.rp_on = len(w) >= 11 and self.weights[10] > 0.0
        self.en_on = len(w) >= 12 and self.weights[11] > 0.0
        self.rp_fresh, self.rp, self.rp_n = collections.deque(), _M2Ring(M2_POOL // 4), 0
        self.rp_st = dict(runs=0, side=0, fresh=0, repeat=0)
        self.cq_on = self.weights[4] > 0.0 or self.weights[5] > 0.0
        self.sq_on = self.weights[6] > 0.0
        self.dy_on = self.weights[7] > 0.0
        self.lt_on = self.weights[8] > 0.0 or self.weights[9] > 0.0
        self.lt_fresh, self.lt, self.ltp_fresh, self.ltp = {}, {}, {}, {}
        self.lt_n = {3: 0, 4: 0, 5: 0}
        self.lt_letters, self.ltp_letters = [0] * 5, [0] * 5
        self.side_it, self.side_buf, self.side_pos, self.side_done = None, [], 0, False
        self.side_proc = self.side_q = self.side_stop = None
        self.rng = random.Random(seed + 7919 * rank)
        self.phase = 1 if m2_from <= 0.0 else 0
        self.hard_now = hard if (hard > 0.0 and hard_from <= 0.0) else 0.0
        self.pending = [(p, n) for p, n in ((m2_from, "on"), (hard_from, "hard")) if p > 0.0 and (n == "on" or hard > 0.0)]
        if M2_UNTIL < 1.0:
            self.pending.append((M2_UNTIL, "off"))
        self.orders, self.applied = [], 0
        self.events = ([(0, "on")] if self.phase else []) + ([(0, "hard")] if self.hard_now else [])
        self.fresh = collections.deque()
        self.pool = _M2Ring(M2_POOL)
        self.sfresh = collections.deque()
        self.ans = [_M2Ring(M2_POOL // 2) for _ in M2_A_BUCKETS]
        self.typ = [[_M2Ring(256) for _ in M2_A_BUCKETS] for _ in range(4)]
        self.lex, self.lex_old = {}, {}
        self.psg = _M2Ring(M2_POOL // 4)
        self.yn = {"yes": _M2Ring(M2_POOL // 2), "no": _M2Ring(M2_POOL // 2)}
        self.ex_fresh = collections.deque()
        self.ex = _M2Ring(M2_POOL // 2)
        self.cq_fresh = collections.deque()
        self.cq = _M2Ring(M2_POOL // 4)
        self.sq_fresh = collections.deque()
        self.sq = _M2Ring(M2_POOL)
        self.dy_fresh = collections.deque()
        self.dy = _M2Ring(M2_POOL)
        self.dyd = _M2Ring(M2_POOL)
        self.dyb = _M2Ring(M2_POOL)
        self.en_fresh = collections.deque()
        self.en = _M2Ring(M2_POOL)
        self.m2_chars = self.other_chars = 0
        self.stats = dict(scan_docs=0, pair_docs=0, pairs=0, yn_pairs=0, yn_yes=0, yn_no=0, yn_with_passage=0, long_answers=0,
                          rows=0, items=0, row_chars=0, row_tokens=0, golds_fresh=0, golds_repeat=0, fresh_dropped=0,
                          short_pool=0, mc_skipped=0, hard_items=0, d_same=0, d_lex=0, d_type=0, d_easy=0,
                          ip_docs=0, ip_pairs=0, ip_mc=0, ip_yes=0, ip_no=0, ip_yn_held=0, ip_chars_added=0, ip_kept_ex=0,
                          ex_pairs=0, cq_docs=0, ex_fresh=0, ex_repeat=0, cq_fresh=0, cq_repeat=0, cq_turns=0, ex_skipped=0,
                          sq_pairs=0, sq_fresh=0, sq_repeat=0, en_items=0, en_fresh=0, en_repeat=0, dy_segs=0, dy_fresh=0, dy_repeat=0, dy_side=0, dy_deep=0, dy_deep_new=0,
                          lt_docs=0, lt_items=0, lt_side_items=0, lt_with_passage=0, lt_side_docs=0, lt_side_shards=0,
                          lt_fresh=0, lt_repeat=0, ltp_fresh=0, ltp_repeat=0, ltp_skipped=0,
                          mask_ans_tokens=0, mask_ctx_tokens=0, mask_rows_no_answer=0, seconds=0.0)
        self.kind_rows = dict.fromkeys(self.names, 0)
        self.kind_items = dict.fromkeys(self.names, 0)
        self.kind_chars = dict.fromkeys(self.names, 0)
        self.letters = [0, 0, 0, 0]
        self.ip_letters = [0, 0, 0, 0]
        self.yn_labels = {"yes": 0, "no": 0}
        self.tpl = (_M2_MC_T, _M2_MCP_T, _M2_QA_T, _M2_YN_T, _M2_EX_T, _M2_CQ_T, _M2_SQ_T, _M2_DY_T, _M2_LT_T, _M2_LTP_T,
                    _M2_RP_T, _M2_EN_T)[:len(self.names)]
        self.templates = [[0] * len(t) for t in self.tpl]
    @staticmethod
    def bucket(answer: str) -> int:
        n = answer.count(" ") + 1
        b = 0
        for i, lo in enumerate(M2_A_BUCKETS):
            if n >= lo:
                b = i
        return b
    def order(self, progress: float, first_update: int):
        due = [x for x in self.pending if progress >= x[0]]
        if not due:
            return None
        for x in due:
            self.pending.remove(x)
            self.orders.append((first_update, x[1]))
        return first_update, [x[1] for x in due]
    def at_update(self, index: int) -> None:
        while self.applied < len(self.orders) and self.orders[self.applied][0] <= index:
            name = self.orders[self.applied][1]
            if name == "on":
                self.phase = 1
            elif name == "off":
                self.phase = 0
                if self.rank == 0:
                    print(f"until: m2 rows off from update {index} (M2_UNTIL {M2_UNTIL}): natural documents only", flush=True)
            else:
                self.hard_now = self.hard
            self.events.append((index, name))
            self.applied += 1
    def harvest(self, texts) -> None:
        t0 = time.perf_counter()
        st = self.stats
        for t in texts:
            st["scan_docs"] += 1
            if self.lt_on:
                self._lt_scan(t, False)
            if self.dy_on and t.count("(") + t.count("[") + t.count("{") + t.count("<") >= 3:
                for it in m2_dyck(t, self.rng):
                    st["dy_segs"] += 1
                    self.dy_fresh.append(it)
                    self._dy_add(it)
                for it in m2_dyck_bnd(t, self.rng):
                    st["dyb_items"] = st.get("dyb_items", 0) + 1
                    self.dyb.add(it)
            if self.rp_on and (self.phase or len(self.rp) < 64):
                self._rp_scan(t, False)
            if self.en_on and (self.phase or len(self.en) < 256):
                for it in m2_entities(t, self.rng):
                    st["en_items"] += 1
                    self.en_fresh.append(it)
                    self.en.add(it)
            passage, pairs = m2_pairs(t)
            if not pairs:
                continue
            st["pair_docs"] += 1
            has_p = len(passage) >= M2_PASSAGE[0]
            keep, turns = [], []
            lpass = passage.lower()
            for q, a in pairs:
                st["pairs"] += 1
                yn = m2_yes_no(a)
                a0 = a
                if yn is None:
                    a = m2_form(lpass, passage, a, self.rng)
                if yn is not None:
                    st["yn_pairs"] += 1
                    st["yn_" + yn[0]] += 1
                    win = m2_window(passage, q) if has_p else ""
                    st["yn_with_passage"] += bool(win)
                    self.yn[yn[0]].add((win, q, yn[1]))
                    if has_p and self.cq_on and M2_CQ_YN:
                        turns.append((q, m2_cq_yn(a, yn), -1))
                elif M2_A_CHARS[0] <= len(a) <= M2_A_CHARS[1]:
                    if _M2_CLAUSE.match(a) is None:
                        keep.append((q, a))
                    if self.sq_on and m2_sq(a):
                        st["sq_pairs"] += 1
                        self.sq_fresh.append((q, a))
                        self.sq.add((q, a))
                    if has_p and self.cq_on and m2_short(a):
                        at = m2_span_at(passage, a)
                        if len(a0.split()) <= M2_CQ_MAXW and (at >= 0 or not M2_CQ_SPANONLY):
                            turns.append((q, a0, at))
                        if at >= 0:
                            st["ex_pairs"] += 1
                            self.ex_fresh.append((passage, q, a, at))
                            self.ex.add((passage, q, a, at))
                else:
                    st["long_answers"] += 1
            if len(turns) >= 2:
                st["cq_docs"] += 1
                self.cq_fresh.append((passage, tuple(turns)))
                self.cq.add((passage, tuple(turns)))
            if not keep:
                continue
            answers = tuple(a for _, a in keep)
            for q, a in keep:
                same = tuple(x for x in answers if x != a)
                self.fresh.append((q, a, same))
                self.pool.add((q, a, same))
                b = self.bucket(a)
                self.ans[b].add(a)
                self.typ[m2_atype(a)][b].add(a)
                if has_p:
                    self.psg.add((passage, q, a, same))
                if self.hard > 0.0:
                    self._index(q, a)
        while len(self.fresh) > M2_FRESH:
            x = self.fresh.popleft()
            st["fresh_dropped"] += 1
            if M2_MC_SHORT > 0.0 and len(x[1].split()) <= M2_MC_SHORT_W:
                self.sfresh.append(x)
        while len(self.sfresh) > M2_FRESH // 2:
            self.sfresh.popleft()
        while len(self.ex_fresh) > M2_FRESH // 2:
            self.ex_fresh.popleft()
        while len(self.cq_fresh) > M2_FRESH // 4:
            self.cq_fresh.popleft()
        while len(self.sq_fresh) > M2_FRESH:
            self.sq_fresh.popleft()
        while len(self.dy_fresh) > M2_FRESH:
            self.dy_fresh.popleft()
        while len(self.rp_fresh) > M2_FRESH // 4:
            self.rp_fresh.popleft()
        while len(self.en_fresh) > M2_FRESH:
            self.en_fresh.popleft()
        if ((self.lt_on or (self.dy_on and M2_DY_SIDE) or (self.rp_on and M2_RP_SIDE > 0)) and self.phase and M2_LT_SIDE > 0
                and not self.side_done):
            if M2_SIDE_PROC:
                self._side_proc_take(M2_LT_SIDE * len(texts))
            else:
                side = self._side_docs(M2_LT_SIDE * len(texts))
                st["lt_side_docs"] += len(side)
                for t in side:
                    if self.lt_on:
                        self._lt_scan(t, True)
                    if self.dy_on and M2_DY_SIDE and t.count("(") + t.count("[") + t.count("{") + t.count("<") >= 3:
                        for it in m2_dyck(t, self.rng):
                            st["dy_segs"] += 1
                            st["dy_side"] += 1
                            self.dy_fresh.append(it)
                            self._dy_add(it)
                        for it in m2_dyck_bnd(t, self.rng):
                            st["dyb_items"] = st.get("dyb_items", 0) + 1
                            self.dyb.add(it)
                    if self.rp_on and M2_RP_SIDE > 0:
                        self.rp_n += 1
                        if self.rp_n % M2_RP_SIDE == 0:
                            self._rp_scan(t, True)
        for d in (self.lt_fresh, self.ltp_fresh):
            for q in d.values():
                while len(q) > M2_FRESH // 8:
                    q.popleft()
        st["seconds"] += time.perf_counter() - t0
    def _lt_scan(self, t: str, side: bool) -> None:
        if not _m2_lt_prefilter(t):
            return
        found = m2_lettered(t)
        if not found:
            return
        self._lt_add(t[:found[0][0]].strip(), [(q, opts, key, n) for _qpos, q, opts, key, n in found], side)
    def _lt_add(self, passage: str, items, side: bool) -> None:
        st = self.stats
        st["lt_docs"] += 1
        has_p = len(passage) >= M2_PASSAGE[0]
        for q, opts, key, n in items:
            k = (n, key.upper())
            if k not in self.lt:
                self.lt[k], self.lt_fresh[k] = _M2Ring(M2_POOL // 16), collections.deque()
                self.ltp[k], self.ltp_fresh[k] = _M2Ring(M2_POOL // 16), collections.deque()
            it = (passage if has_p else "", q, opts, key)
            self.lt[k].add(it)
            self.lt_fresh[k].append(it)
            if has_p:
                self.ltp[k].add(it)
                self.ltp_fresh[k].append(it)
                st["lt_with_passage"] += 1
            self.lt_n[n] += 1
            st["lt_items"] += 1
            st["lt_side_items"] += side
    def _side_paths(self):
        _ddp, _rank, _local_rank, world = get_dist_info()
        paths = _prepare.list_shard_paths([i for i in _prepare.PUBLIC_TRAIN_SHARDS if i < TRAIN_SHARD_LIMIT], require_all=False)
        paths = [p for p in paths if _shard_index(p) < TRAIN_SHARD_LIMIT]
        if SPAN_LM:
            paths = [p for p in paths if _shard_index(p) != _SL_RESERVED[0]]
        return [str(p) for p in paths[int(len(paths) * M2_LT_SPLIT):][::-1][self.rank::max(int(world), 1)]]
    def _side_proc_take(self, want: int) -> None:
        st = self.stats
        if self.side_proc is None:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            self.side_q, self.side_stop = ctx.Queue(maxsize=M2_SIDE_QMAX), ctx.Event()
            self.side_proc = ctx.Process(target=_m2_side_worker, args=(self._side_paths(), self.side_q, self.side_stop, os.getpid(),
                                                                      self.rng.randrange(1 << 30), self.lt_on,
                                                                      self.dy_on and M2_DY_SIDE, M2_RP_SIDE if self.rp_on else 0),
                                         daemon=True, name="m2-side")
            self.side_proc.start(); _tail_nice_child(self.side_proc.pid)
            st["side_proc_started"] = st.get("side_proc_started", 0) + 1
        got = 0
        while got < want:
            try:
                item = self.side_q.get_nowait()
            except queue.Empty:
                st["side_proc_empty"] = st.get("side_proc_empty", 0) + 1
                return
            if item is None or item[0] == "error":
                if item is not None:
                    print(f"m2-side-proc: worker error {item[1]}; side reading stops", flush=True)
                self.side_done = True
                return
            n_docs, shard_done, lt_out, dy_out, rp_out = item
            got += n_docs
            st["lt_side_docs"] += n_docs
            st["lt_side_shards"] += shard_done
            for passage, items in lt_out:
                self._lt_add(passage, items, True)
            for it in dy_out:
                st["dy_segs"] += 1
                st["dy_side"] += 1
                self.dy_fresh.append(it)
                self._dy_add(it)
            for it in rp_out:
                self.rp_st["runs"] += 1
                self.rp_st["side"] += 1
                self.rp_fresh.append(it)
                self.rp.add(it)
    def _side_docs(self, want: int):
        out = []
        while len(out) < want and not self.side_done:
            if self.side_pos >= len(self.side_buf):
                if self.side_it is None:
                    self.side_it = self._side_groups()
                try:
                    self.side_buf, self.side_pos = next(self.side_it), 0
                except StopIteration:
                    self.side_done, self.side_buf, self.side_pos = True, [], 0
                continue
            take = self.side_buf[self.side_pos:self.side_pos + want - len(out)]
            self.side_pos += len(take)
            out.extend(take)
        return out
    def _side_groups(self):
        _ddp, _rank, _local_rank, world = get_dist_info()
        paths = _prepare.list_shard_paths([i for i in _prepare.PUBLIC_TRAIN_SHARDS if i < TRAIN_SHARD_LIMIT], require_all=False)
        paths = [p for p in paths if _shard_index(p) < TRAIN_SHARD_LIMIT]
        if SPAN_LM:
            paths = [p for p in paths if _shard_index(p) != _SL_RESERVED[0]]
        side = paths[int(len(paths) * M2_LT_SPLIT):][::-1][self.rank::max(int(world), 1)]
        for path in side:
            self.stats["lt_side_shards"] += 1
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                yield pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
    def _index(self, q: str, a: str) -> None:
        lex = self.lex
        for w in m2_words(q + " " + a):
            e = lex.get(w)
            if e is None:
                lex[w] = [1, a]
            else:
                e[0] += 1
                e.append(a)
                if len(e) > M2_LEX_PER_WORD + 1:
                    del e[1]
        if len(lex) > M2_LEX_WORDS:
            self.lex_old, self.lex = lex, {}
    def _lexical(self, q: str, a: str):
        cand = {}
        for w in m2_words(q + " " + a):
            e1, e2 = self.lex.get(w), self.lex_old.get(w)
            n = (e1[0] if e1 else 0) + (e2[0] if e2 else 0)
            if not n:
                continue
            wt = 1.0 / (1.0 + n / 32.0)
            for e in (e1, e2):
                if e:
                    for d in e[1:]:
                        cand[d] = cand.get(d, 0.0) + wt
        if not cand:
            return []
        ta, rng = m2_atype(a), self.rng
        top = sorted(cand.items(), key=lambda kv: -kv[1])[:24]
        scored = sorted(((s + (0.5 if m2_atype(d) == ta else 0.0), rng.random(), d) for d, s in top), reverse=True)
        return [d for s, _r, d in scored if s >= M2_LEX_MIN]
    def _ans_form(self, a: str, lead: bool = False, kind: str = "qa") -> str:
        a = m2_quote_cut(a) if self.row_quote else a
        if lead and self.row_lead:
            b = m2_lead_cut(a)
            if b != a:
                return b
        if self.row_art:
            return m2_art_cut(a)
        return m2_art_low(a) if self.row_artlow and kind in M2_ARTLOW_KINDS else a
    def _gold(self):
        if self.fresh:
            self.stats["golds_fresh"] += 1
            return self.fresh.popleft()
        self.stats["golds_repeat"] += 1
        return self.pool.draw(self.rng)
    def _distractors(self, q: str, a: str, same=()):
        rng, st = self.rng, self.stats
        key, b = a.strip().lower(), self.bucket(a)
        got, keys = [], [key]
        def take(d) -> bool:
            k = d.strip().lower()
            if abs(self.bucket(d) - b) > 1 or any(k == x or k in x or x in k for x in keys):
                return False
            got.append(d)
            keys.append(k)
            return True
        if self.hard_now > 0.0 and rng.random() < self.hard_now:
            st["hard_items"] += 1
            for d in rng.sample(same, len(same)) if len(same) > 1 else same:
                if take(d):
                    st["d_same"] += 1
                    if len(got) == 3:
                        return got
            for d in self._lexical(q, a):
                if take(d):
                    st["d_lex"] += 1
                    if len(got) == 3:
                        return got
            ring = self.typ[m2_atype(a)][b]
            if len(ring) >= 8:
                for _ in range(8):
                    if take(ring.draw(rng)):
                        st["d_type"] += 1
                        if len(got) == 3:
                            return got
        for bb in (b, b - 1, b + 1):
            if not 0 <= bb < len(self.ans) or len(self.ans[bb]) < 8:
                continue
            for _ in range(12):
                if take(self.ans[bb].draw(rng)):
                    st["d_easy"] += 1
                    if len(got) == 3:
                        return got
        return None
    def _mc_lines(self, head: str, labs, ans: str, q: str, a: str, same=(), letters=None, ds=None):
        ds = self._distractors(q, a, same) if ds is None else ds
        if ds is None:
            self.stats["mc_skipped"] += 1
            return None
        g = self._row_letter(self.rng)
        opts = ds[:g] + [a] + ds[g:]
        (self.letters if letters is None else letters)[g] += 1
        lines = [head] + [f"{lab} {o}" for lab, o in zip(labs, opts)]
        lines.append(ans.format(a="ABCD"[g], g=a))
        return "\n".join(lines)
    def _short_distractors(self, q: str, a: str, same):
        rng, ta, b = self.rng, m2_atype(a), self.bucket(a)
        got, keys = [], [a.strip().lower()]
        def take(d) -> bool:
            k = d.strip().lower()
            if m2_atype(d) != ta or abs(self.bucket(d) - b) > 1 or any(k == x or k in x or x in k for x in keys):
                return False
            got.append(d)
            keys.append(k)
            return True
        for d in (rng.sample(same, len(same)) if len(same) > 1 else same):
            if take(d) and len(got) == 3:
                return got
        for d in (self._lexical(q, a) if self.hard > 0.0 else ()):
            if take(d) and len(got) == 3:
                return got
        ring = self.typ[ta][b]
        if len(ring) >= 8:
            for _ in range(24):
                if take(ring.draw(rng)) and len(got) == 3:
                    return got
        return None
    def _mc_item(self, t: int):
        ds = None
        if M2_MC_SHORT > 0.0 and self.sfresh and self.rng.random() < M2_MC_SHORT:
            st = self.stats
            st["mc_short"] = st.get("mc_short", 0) + 1
            q, a, same = self.sfresh.popleft()
            if M2_MC_SHORT_TYPED:
                ds = self._short_distractors(q, a, same)
                st["mc_short_typed"] = st.get("mc_short_typed", 0) + (ds is not None)
        else:
            q, a, same = self._gold()
        head, labs, ans = _M2_MC_T[t]
        return self._mc_lines(head.format(q=q), labs, ans, q, a, same, ds=ds)
    def _mcp_item(self, t: int):
        passage, q, a, same = self.psg.draw(self.rng)
        win = m2_window(passage, q)
        if not win:
            return None
        head, labs, ans = _M2_MCP_T[t]
        return self._mc_lines(head.format(q=q, p=win), labs, ans, q, a, same)
    def _qa_item(self, t: int):
        q, a, _same = self._gold()
        return _M2_QA_T[t].format(q=q, a=self._ans_form(a, True))
    def _yn_item(self, t: int):
        lab = "yes" if self.rng.random() < self.row_pyes else "no"
        for _ in range(8):
            win, q, word = self.yn[lab].draw(self.rng)
            if win or not M2_YN_NEED_P:
                break
        else:
            return None
        if M2_YNX_LOWOV > 0.0 and win and self.rng.random() < M2_YNX_LOWOV:
            w2, q2, d2 = self.yn[lab].draw(self.rng)
            if w2 and m2_qw_overlap(q2, w2) < m2_qw_overlap(q, win):
                win, q, word = w2, q2, d2
                self.stats["yn_lowov_swaps"] = self.stats.get("yn_lowov_swaps", 0) + 1
        self.yn_labels[lab] += 1
        tpl = _M2_YN_T[t] if win else _M2_YN_NOP[t]
        if q[1:2].islower() and self.row_qlow:
            q = q[0].lower() + q[1:]
        return tpl.format(p=win, q=q, w=word.lower())
    def _rp_scan(self, t: str, side: bool) -> None:
        for it in m2_repeats(t, self.rng) + m2_phrases(t, self.rng):
            self.rp_st["runs"] += 1
            self.rp_st["side"] += side
            self.rp_fresh.append(it)
            self.rp.add(it)
    def _rp_item(self, t: int):
        if self.rp_fresh:
            inp, out = self.rp_fresh.popleft()
            self.rp_st["fresh"] += 1
        else:
            inp, out = self.rp.draw(self.rng)
            self.rp_st["repeat"] += 1
        a, b = _M2_RP_T[t]
        return a + ": " + inp + "\n" + b + ": " + out
    def _dy_add(self, it) -> None:
        self.dy.add(it)
        if m2_dy_deep(it):
            self.dyd.add(it)
            self.stats["dy_deep_new"] += 1
    def _dy_item(self, t: int):
        if M2_DY_BND > 0.0 and len(self.dyb) >= 64 and self.rng.random() < M2_DY_BND:
            inp, out = self.dyb.draw(self.rng)
            self.stats["dyb_used"] = self.stats.get("dyb_used", 0) + 1
            a, b = _M2_DY_T[t]
            return a + ": " + inp + "\n" + b + ": " + out
        if len(self.dyd) and self.rng.random() < M2_DY_DEEP:
            x = self.dyd.draw(self.rng)
            seg = (x[0] + " " + x[1]).split()
            lo = max(k for k, c in enumerate(seg) if c in _M2_BR_OPEN)
            cut = self.rng.randint(max(lo + 1, len(seg) - 3), max(lo + 1, len(seg) - 1))
            self.stats["dy_deep"] += 1
            a, b = _M2_DY_T[t]
            return a + ": " + " ".join(seg[:cut]) + "\n" + b + ": " + " ".join(seg[cut:])
        if self.dy_fresh:
            inp, out = self.dy_fresh.popleft()
            self.stats["dy_fresh"] += 1
        else:
            inp, out = self.dy.draw(self.rng)
            self.stats["dy_repeat"] += 1
        a, b = _M2_DY_T[t]
        return a + ": " + inp + "\n" + b + ": " + out
    def _ex_item(self, t: int):
        if self.ex_fresh:
            passage, q, a, at = self.ex_fresh.popleft()
            self.stats["ex_fresh"] += 1
        else:
            passage, q, a, at = self.ex.draw(self.rng)
            self.stats["ex_repeat"] += 1
        win = m2_window_at(passage, at, at + len(a))
        if not win:
            self.stats["ex_skipped"] += 1
            return None
        return _M2_EX_T[t].format(p=win, q=q, a=self._ans_form(a, kind="ex"))
    def _cq_item(self, t: int):
        rng = self.rng
        if self.cq_fresh:
            passage, turns = self.cq_fresh.popleft()
            self.stats["cq_fresh"] += 1
        else:
            passage, turns = self.cq.draw(rng)
            self.stats["cq_repeat"] += 1
        n = rng.randint(2, min(M2_CQ_TURNS, len(turns)))
        i0 = rng.randrange(len(turns) - n + 1)
        run = turns[i0:i0 + n]
        sp = sorted((x, x + len(a)) for _q, a, x in run if x >= 0)
        if sp:
            lo, hi = sp[0]
            for _s, e in sp[1:]:
                if e - lo <= M2_PASSAGE[1]:
                    hi = e
            win = m2_window_at(passage, lo, hi)
            if not win and M2_CQ_WINFB and hi != sp[0][1]:
                win = m2_window_at(passage, lo, sp[0][1])
                self.stats["cq_win_fb"] = self.stats.get("cq_win_fb", 0) + 1
        else:
            win = m2_window(passage, run[0][0])
        if not win:
            self.stats["ex_skipped"] += 1
            return None
        lw = win.lower()
        run = [r for r in run if (r[1].lower() in lw if r[2] >= 0 else m2_yes_no(r[1]) is not None)]
        if not run:
            self.stats["ex_skipped"] += 1
            return None
        hs, ql, al, ts = _M2_CQ_T[t]
        self.stats["cq_turns"] += n
        self.stats["cq_shown"] = self.stats.get("cq_shown", 0) + len(run)
        self.ans_from = len(win) + len(hs)
        return win + hs + ts.join(ql + q + "\n" + al + (m2_cq_low(a, x) if self.row_cqlow else a) for q, a, x in run)
    def _sq_item(self, t: int):
        if self.sq_fresh:
            q, a = self.sq_fresh.popleft()
            self.stats["sq_fresh"] += 1
        else:
            q, a = self.sq.draw(self.rng)
            self.stats["sq_repeat"] += 1
        return _M2_SQ_T[t].format(q=q, a=self._ans_form(a, kind="sq"))
    def _en_item(self, t: int):
        if self.en_fresh:
            p, a = self.en_fresh.popleft()
            self.stats["en_fresh"] += 1
        else:
            p, a = self.en.draw(self.rng)
            self.stats["en_repeat"] += 1
        if self.row_art:
            p = _M2_EN_ART.sub("", p)
        self.en_alen = len(a)
        return _M2_EN_T[t].format(p=p, a=a)
    @staticmethod
    def _lt_ok(ring) -> bool:
        return all(any(len(ring[(n, c)]) for n in (3, 4, 5) if (n, c) in ring) for c in "ABCD")
    def _lt_draw(self, fresh, ring, letters, fk: str, rk: str):
        rng = self.rng
        g = rng.randrange(4)
        c = "ABCD"[g]
        ns = [n for n in (3, 4, 5) if (n, c) in ring and len(ring[(n, c)])]
        if not ns:
            return None
        n = ns[0] if len(ns) == 1 else rng.choices(ns, weights=[self.lt_n[x] for x in ns])[0]
        k = (n, c)
        if fresh[k]:
            it = fresh[k].popleft()
            self.stats[fk] += 1
        else:
            it = ring[k].draw(rng)
            self.stats[rk] += 1
        letters[g] += 1
        return it
    def _lt_item(self, t: int):
        it = self._lt_draw(self.lt_fresh, self.lt, self.lt_letters, "lt_fresh", "lt_repeat")
        if it is None:
            return None
        _p, q, opts, key = it
        return (_M2_LT_T[0] if q.startswith(_M2_LT_OWN) else _M2_LT_T[t]).format(q=q, o="\n".join(opts), k=key)
    def _ltp_item(self, t: int):
        it = self._lt_draw(self.ltp_fresh, self.ltp, self.ltp_letters, "ltp_fresh", "ltp_repeat")
        if it is None:
            return None
        passage, q, opts, key = it
        win = m2_window(passage, q)
        if not win:
            self.stats["ltp_skipped"] += 1
            return None
        return _M2_LTP_T[t].format(p=win, q=q, o="\n".join(opts), k=key)
    def _mc_ready(self) -> bool:
        return len(self.pool) >= 64 and all(len(r) >= 8 for r in self.ans[:4])
    def _row(self):
        rng = self.rng
        mc_ok = self._mc_ready()
        ready = (mc_ok, mc_ok and len(self.psg) >= 32, len(self.pool) >= 64,
                 len(self.yn["yes"]) >= 16 and len(self.yn["no"]) >= 16, len(self.ex) >= 32, len(self.cq) >= 16,
                 len(self.sq) >= 64, len(self.dy) >= 64, self.lt_on and self._lt_ok(self.lt), self.lt_on and self._lt_ok(self.ltp),
                 len(self.rp) >= 32, len(self.en) >= 64)
        tot = sum(self.kind_chars.values()) + 1
        gaps = [(w * tot - self.kind_chars[n] + rng.random(), i)
                for i, (w, n, ok) in enumerate(zip(self.weights, self.KINDS, ready)) if ok and w > 0.0]
        if not gaps:
            self.stats["short_pool"] += 1
            return None
        kind = max(gaps)[1]
        t = rng.randrange(len(self.tpl[kind]))
        self.row_art, self.row_qlow = rng.random() < M2_FORM_ART, rng.random() < M2_YN_QLOW
        self.row_lead, self.row_cqlow = rng.random() < M2_FORM_LEAD, rng.random() < M2_CQ_LOW
        self.row_quote = M2_FORM_QUOTE > 0.0 and rng.random() < M2_FORM_QUOTE
        self.row_artlow = rng.random() < M2_FORM_ARTLOW
        self.row_pyes = rng.betavariate(M2_BURST_C * M2_YN_YES_P, M2_BURST_C * (1.0 - M2_YN_YES_P))
        self.row_lw = [rng.gammavariate(M2_BURST_ALPHA, 1.0) for _ in range(4)]
        make = (self._mc_item, self._mcp_item, self._qa_item, self._yn_item, self._ex_item, self._cq_item, self._sq_item,
                self._dy_item, self._lt_item, self._ltp_item, self._rp_item, self._en_item)[kind]
        k = (M2_KMAX if (kind in (6, 7, 10, 11) or (kind == 2 and M2_QA_K) or (kind == 3 and M2_YN_K) or (self.k10 > 0.0 and rng.random() < self.k10))
             else rng.randint(1, M2_KMAX))
        items, size, spans = [], 0, []
        for _ in range(k):
            self.ans_from = 0
            it = make(t)
            if it is None:
                continue
            if self.mask or self.ans_w != 1.0 or self.toksplit:
                spans.extend((size + s, size + e) for s, e in m2_answer_spans(it, self.ans_from, kind == 5))
                if kind == 11:
                    spans.append((size + len(it) - self.en_alen, size + len(it)))
            items.append(it)
            size += len(it) + 2
            if size >= M2_ROW_CHARS:
                break
        if not items:
            return None
        row = "\n\n".join(items)
        self.row_spans = spans
        name = self.KINDS[kind]
        self.kind_rows[name] += 1
        self.kind_items[name] += len(items)
        self.kind_chars[name] += len(row)
        self.templates[kind][t] += 1
        self.stats["items"] += len(items)
        return row
    def rows(self, passed):
        if not self.phase or self.ratio <= 0.0:
            return []
        t0 = time.perf_counter()
        self.other_chars += sum(map(len, passed))
        out, spans = [], []
        while self.m2_chars < self.ratio * self.other_chars and len(out) < 512:
            r = self._row()
            if r is None:
                self.other_chars = min(self.other_chars, self.m2_chars / self.ratio)
                break
            out.append(r)
            if self.mask or self.ans_w != 1.0 or self.toksplit:
                spans.append(self.row_spans)
            self.m2_chars += len(r)
        self.last_spans = spans
        st = self.stats
        st["rows"] += len(out)
        st["row_chars"] += sum(map(len, out))
        st["seconds"] += time.perf_counter() - t0
        return out
    def masked_ids(self, tokenizer, bos: int, rows):
        t0 = time.perf_counter()
        segs, flags, owner = [], [], []
        for k, (r, sp) in enumerate(zip(rows, self.last_spans)):
            p = 0
            if not sp:
                self.stats["mask_rows_no_answer"] += 1
            for s, e in sp:
                if s > p:
                    segs.append(r[p:s])
                    flags.append(False)
                    owner.append(k)
                if e > s:
                    segs.append(r[s:e])
                    flags.append(True)
                    owner.append(k)
                p = max(p, e)
            if p < len(r):
                segs.append(r[p:])
                flags.append(False)
                owner.append(k)
        ids = tokenizer.encode(segs, num_threads=4) if segs else []
        out = [[bos] for _ in rows]
        st = self.stats
        for k, f, t in zip(owner, flags, ids):
            if f:
                out[k].extend(t)
                st["mask_ans_tokens"] += len(t)
            else:
                out[k].extend(-i - 1 for i in t)
                st["mask_ctx_tokens"] += len(t)
        st["seconds"] += time.perf_counter() - t0
        return out
    def ans_ids(self, tokenizer, rows, ids):
        t0 = time.perf_counter()
        st = self.ans_st
        if self.tok_len is None:
            enc, tl = tokenizer.enc, []
            for i in range(enc.n_vocab):
                try:
                    tl.append(len(enc.decode_single_token_bytes(i)))
                except KeyError:
                    tl.append(0)
            self.tok_len = _np.array(tl, dtype=_np.int64)
        if len(rows) != len(self.last_spans) or len(rows) != len(ids):
            st["mismatch"] += len(rows)
            st["seconds"] += time.perf_counter() - t0
            return ids
        out = []
        for r, sp, d in zip(rows, self.last_spans, ids):
            st["rows"] += 1
            st["tokens"] += len(d) - 1
            if not sp:
                st["rows_no_answer"] += 1
                out.append(d)
                continue
            a = _np.array(d, dtype=_np.int64)
            ln = self.tok_len[a[1:]]
            s0 = _np.cumsum(ln) - ln
            if r.isascii():
                bs, nb = sp, len(r)
            else:
                bs, nb = [(len(r[:p].encode("utf-8")), len(r[:q].encode("utf-8"))) for p, q in sp], len(r.encode("utf-8"))
            if int(ln.sum()) != nb:
                st["mismatch"] += 1
                out.append(d)
                continue
            f = _np.zeros(len(ln), dtype=bool)
            for p, q in bs:
                f[_np.searchsorted(s0, p):_np.searchsorted(s0, q)] = True
            b = a[1:]
            b[f] = -b[f] - 1
            st["ans_tokens"] += int(f.sum())
            out.append(a.tolist())
        st["seconds"] += time.perf_counter() - t0
        return out
    def _answ_note(self) -> str:
        if self.ans_w == 1.0:
            return ""
        st = self.ans_st
        return (f"; answ: w {self.ans_w} renorm {M2_ANS_RENORM}: answer tokens {st['ans_tokens']:,} of {st['tokens']:,} M2-row tokens "
                f"({st['ans_tokens'] / max(st['tokens'], 1):.3f}) in {st['rows']:,} rows (no answer span {st['rows_no_answer']:,}, offset "
                f"mismatch {st['mismatch']:,}), {st['seconds']:.1f} s")
    def end_ids(self, tokenizer, bos, rows, ids):
        t0 = time.perf_counter()
        st = self.end_st
        if self.tok_len is None or self.stop_tok is None:
            enc, tl, sp = tokenizer.enc, [], []
            for i in range(enc.n_vocab):
                try:
                    b = enc.decode_single_token_bytes(i)
                except KeyError:
                    b = b""
                tl.append(len(b))
                sp.append(bool(b) and not b.strip(b"\n"))
            self.tok_len, self.stop_tok = _np.array(tl, dtype=_np.int64), sp
        if len(rows) != len(self.last_spans) or len(rows) != len(ids):
            st["mismatch"] += len(rows)
            st["seconds"] += time.perf_counter() - t0
            return ids
        segs, owner = [], []
        for k, (r, sp) in enumerate(zip(rows, self.last_spans)):
            st["rows"] += 1
            p = 0
            for e in sorted({e for _s, e in sp if 0 < e < len(r)}):
                segs.append(r[p:e])
                owner.append(k)
                p = e
            if p:
                segs.append(r[p:])
                owner.append(k)
        if not segs:
            st["seconds"] += time.perf_counter() - t0
            return ids
        split, bounds = {}, {}
        for k, t in zip(owner, tokenizer.encode(segs, num_threads=4)):
            cur = split.setdefault(k, [])
            cur.extend(t)
            bounds.setdefault(k, []).append(len(cur))
        out, tl, stop, V = list(ids), self.tok_len, self.stop_tok, M2_ENDFIX_V
        for k, z in split.items():
            a, res, cuts = out[k][1:], out[k][:], set(bounds[k][:-1])
            i, j, na, nz, ok = 0, 0, len(a), len(z), True
            alt = same = masked = over = 0
            while i < na and j < nz:
                if a[i] == z[j]:
                    if j in cuts:
                        if M2_ENDMASK and stop[a[i]]:
                            res[i + 1] = -1 - a[i]
                            masked += 1
                        else:
                            same += 1
                    i += 1
                    j += 1
                    continue
                ii, jj, ca, cz = i + 1, j + 1, int(tl[a[i]]), int(tl[z[j]])
                while ca != cz:
                    if ca < cz:
                        if ii >= na:
                            break
                        ca += int(tl[a[ii]])
                        ii += 1
                    else:
                        if jj >= nz:
                            break
                        cz += int(tl[z[jj]])
                        jj += 1
                if ca != cz:
                    ok = False
                    break
                if any(m in cuts for m in range(j + 1, jj)):
                    res[i + 1] = -1 - (a[i] + V * (z[j] + 1))
                    alt += 1
                    for p in range(i + 1, ii):
                        res[p + 1] = -1 - a[p]
                        over += 1
                i, j = ii, jj
            if not ok or i != na or j != nz:
                st["bad_rows"] += 1
                continue
            out[k] = res
            st["alt"] += alt
            st["masked"] += masked
            st["same"] += same
            st["over"] += over
        st["seconds"] += time.perf_counter() - t0
        return out
    def _end_note(self) -> str:
        st = self.end_st
        return (f"; endfix: {st['rows']:,} rows, bare-token targets {st['alt']:,}, newline targets masked {st['masked']:,}, overlap targets masked {st['over']:,}, other ends {st['same']:,}, "
                f"bad rows {st['bad_rows']:,}, mismatch {st['mismatch']:,}, {st['seconds']:.1f} s"
                + (f"; lmw: w {LMW_W}, flagged {st['lmw_flag']:,} of {st['lmw_tok']:,} natural tokens in {st['lmw_docs']:,} docs, skipped {st['lmw_skip']:,}" if LMW_W != 1.0 else ""))
    def split_ids(self, tokenizer, bos, rows, ids):
        t0 = time.perf_counter()
        st = self.ts_st
        if len(rows) != len(self.last_spans) or len(rows) != len(ids):
            st["mismatch"] += len(rows)
            st["seconds"] += time.perf_counter() - t0
            return ids
        segs, owner = [], []
        for k, (r, sp) in enumerate(zip(rows, self.last_spans)):
            st["rows"] += 1
            st["ends"] += len(sp)
            p = 0
            for e in sorted({e for _s, e in sp if 0 < e < len(r)}):
                segs.append(r[p:e])
                owner.append(k)
                p = e
            if p:
                segs.append(r[p:])
                owner.append(k)
        if not segs:
            st["seconds"] += time.perf_counter() - t0
            return ids
        out, new = list(ids), {}
        for k, t in zip(owner, tokenizer.encode(segs, num_threads=4)):
            new.setdefault(k, [bos]).extend(t)
        for k, t in new.items():
            st["split_rows"] += 1
            st["tok_before"] += len(out[k]) - 1
            st["tok_after"] += len(t) - 1
            st["changed_rows"] += t != out[k]
            out[k] = t
        st["seconds"] += time.perf_counter() - t0
        return out
    def _tsplit_note(self) -> str:
        if self.endfix:
            return self._end_note()
        if not self.toksplit:
            return ""
        st = self.ts_st
        return (f"; atok: {st['ends']:,} answer ends in {st['rows']:,} rows, {st['split_rows']:,} rows re-encoded at them "
                f"({st['changed_rows']:,} changed; tokens {st['tok_before']:,} -> {st['tok_after']:,}; mismatch {st['mismatch']}), "
                f"{st['seconds']:.1f} s")
    def reformat(self, texts, kinds):
        if not self.phase or self.inplace <= 0.0 or not self._mc_ready():
            return texts
        t0 = time.perf_counter()
        out = [self._inplace(t) if k == 1 else t for t, k in zip(texts, kinds)]
        self.stats["seconds"] += time.perf_counter() - t0
        return out
    def _inplace(self, text: str) -> str:
        rng, st = self.rng, self.stats
        i = text.find("\nQuestion:")
        if i < 0:
            return text
        lines = text[i + 1:].split("\n")
        found = []
        for j, ln in enumerate(lines):
            m = _S4P_PAIR.match(ln)
            if m:
                found.append((j, ln[:m.end(1)], m.group(1), m.group(2)))
        if not found:
            return text
        answers = [a for _j, _h, _q, a in found if m2_yes_no(a) is None and M2_A_CHARS[0] <= len(a) <= M2_A_CHARS[1]]
        passage = text[:i] if self.ip_keepex else ""
        done = 0
        for j, head, q, a in found:
            p_ip = M2_YNX_IP if (M2_YNX_IP is not None and m2_yes_no(a) is not None) else self.inplace
            if rng.random() >= p_ip:
                continue
            if self.ip_keepex and m2_short(a) and m2_span_at(passage, a) >= 0:
                st["ip_kept_ex"] += 1
                continue
            yn = m2_yes_no(a)
            if yn is not None:
                other = "no" if yn[0] == "yes" else "yes"
                if (M2_YNX_HOLD or M2_YNX_IP is None) and st["ip_" + yn[0]] - st["ip_" + other] >= M2_YN_SLACK:
                    st["ip_yn_held"] += 1
                    continue
                st["ip_" + yn[0]] += 1
                new = head + "\nAnswer: " + yn[0]
            elif M2_A_CHARS[0] <= len(a) <= M2_A_CHARS[1] and not s4p_lettered(q, a):
                same = tuple(x for x in answers if x != a)
                suffix, labs, ans = _M2_IP_T[rng.randrange(len(_M2_IP_T))]
                new = self._mc_lines(head + suffix, labs, ans, q, a, same, letters=self.ip_letters)
                if new is None:
                    continue
                st["ip_mc"] += 1
            else:
                continue
            st["ip_chars_added"] += len(new) - len(lines[j])
            lines[j] = new
            done += 1
        if not done:
            return text
        st["ip_docs"] += 1
        st["ip_pairs"] += done
        return text[:i + 1] + "\n".join(lines)
    def count_tokens(self, docs) -> None:
        self.stats["row_tokens"] += sum(map(len, docs))
    def describe(self) -> str:
        st = self.stats
        sh = self.m2_chars / max(self.m2_chars + self.other_chars, 1)
        gold = st["golds_fresh"] + st["golds_repeat"]
        kc = sum(self.kind_chars.values()) or 1
        dd = st["d_same"] + st["d_lex"] + st["d_type"] + st["d_easy"] or 1
        return (f"m2 mix {self.mix} from {self.m2_from} hard {self.hard} (now {self.hard_now}) inplace {self.inplace} k10 {self.k10}: "
                f"phase {self.NAMES[self.phase]}, rows {st['rows']:,} / items {st['items']:,} ("
                + " ".join(f"{n} {self.kind_items[n]:,}" for n in self.names) + "; char shares "
                + " ".join(f"{n} {self.kind_chars[n] / kc:.3f}" for n in self.names)
                + (f"; rp runs {self.rp_st['runs']:,} ({self.rp_st['side']:,} from side docs), items fresh {self.rp_st['fresh']:,} / "
                   f"repeat {self.rp_st['repeat']:,}" if self.rp_on else "")
                + f"), M2 row char share {sh:.4f}, row tokens {st['row_tokens']:,}; in place: {st['ip_pairs']:,} pairs in "
                f"{st['ip_docs']:,} docs (mc {st['ip_mc']:,}, yes / no {st['ip_yes']:,} / {st['ip_no']:,}, held {st['ip_yn_held']:,}; "
                f"kept extractive {st['ip_kept_ex']:,}; +{st['ip_chars_added']:,} chars; letters {self.ip_letters}); extractive pairs "
                f"{st['ex_pairs']:,} (ex items fresh {st['ex_fresh']:,} / repeat {st['ex_repeat']:,}), cq documents {st['cq_docs']:,} "
                f"(items fresh {st['cq_fresh']:,} / repeat {st['cq_repeat']:,}, turns {st['cq_turns']:,}), bracket items "
                f"{st['dy_segs']:,} ({st['dy_side']:,} from side docs; dy items fresh {st['dy_fresh']:,} / repeat {st['dy_repeat']:,}), "
                f"short-answer pairs "
                f"{st['sq_pairs']:,} (sq items fresh {st['sq_fresh']:,} / repeat {st['sq_repeat']:,}), entity items {st['en_items']:,} "
                f"(en fresh {st['en_fresh']:,} / repeat {st['en_repeat']:,}), windows skipped "
                f"{st['ex_skipped']:,}; harvested {st['pairs']:,} pairs from "
                f"{st['pair_docs']:,} of {st['scan_docs']:,} docs (yes / no {st['yn_yes']:,} / {st['yn_no']:,}, with passage "
                f"{st['yn_with_passage']:,}; long answers {st['long_answers']:,}); golds fresh {st['golds_fresh']:,} repeat "
                f"{st['golds_repeat']:,} ({st['golds_repeat'] / max(gold, 1):.3f}); letters A-D {self.letters}, yn labels "
                f"{self.yn_labels}; hard items {st['hard_items']:,}, distractors same-doc {st['d_same'] / dd:.3f} lexical "
                f"{st['d_lex'] / dd:.3f} type {st['d_type'] / dd:.3f} easy {st['d_easy'] / dd:.3f}; mc skipped {st['mc_skipped']:,}, "
                f"short pool {st['short_pool']:,}; own-text lettered questions {st['lt_items']:,} in {st['lt_docs']:,} docs "
                f"(side {st['lt_side_items']:,} from {st['lt_side_docs']:,} side docs in {st['lt_side_shards']} shards; with "
                f"passage {st['lt_with_passage']:,}; options {self.lt_n}; lt fresh {st['lt_fresh']:,} repeat {st['lt_repeat']:,}, "
                f"ltp fresh {st['ltp_fresh']:,} repeat {st['ltp_repeat']:,} skipped {st['ltp_skipped']:,}; letters lt "
                f"{self.lt_letters} ltp {self.ltp_letters}); loss only on answer spans {self.mask} (answer tokens "
                f"{st['mask_ans_tokens']:,}, inputs without loss {st['mask_ctx_tokens']:,}, rows without an answer "
                f"{st['mask_rows_no_answer']:,}); m2 feeder time {st['seconds']:.1f} s" + self._answ_note() + self._tsplit_note())
    def close_line(self) -> str:
        return f"{self.describe()} | events {self.events} | templates {self.templates}"
    def release(self) -> None:
        if self.side_proc is not None:
            self.side_stop.set()
            self.side_proc.join(timeout=5.0)
            if self.side_proc.is_alive():
                self.side_proc.terminate()
            self.side_proc = None
        self.fresh, self.pool, self.psg = collections.deque(), _M2Ring(1), _M2Ring(1)
        self.sfresh = collections.deque()
        self.ans, self.typ, self.lex, self.lex_old = [], [], {}, {}
        self.yn = {"yes": _M2Ring(1), "no": _M2Ring(1)}
        self.ex_fresh, self.ex, self.cq_fresh, self.cq = collections.deque(), _M2Ring(1), collections.deque(), _M2Ring(1)
        self.sq_fresh, self.sq = collections.deque(), _M2Ring(1)
        self.dy_fresh, self.dy = collections.deque(), _M2Ring(1)
        self.dyb = _M2Ring(1)
        self.rp_fresh, self.rp = collections.deque(), _M2Ring(1)
        self.en_fresh, self.en = collections.deque(), _M2Ring(1)
        self.lt_fresh, self.lt, self.ltp_fresh, self.ltp = {}, {}, {}, {}
        self.side_it, self.side_buf, self.side_pos, self.side_done = None, [], 0, True
    def summary(self) -> dict:
        return dict(mix=self.mix, m2_from=self.m2_from, hard=self.hard, hard_from=self.hard_from, inplace=self.inplace, k10=self.k10,
                    ip_keepex=self.ip_keepex, mask=self.mask,
                    weights=self.weights, events=self.events, m2_chars=self.m2_chars, other_chars=self.other_chars,
                    letters=list(self.letters), ip_letters=list(self.ip_letters), yn_labels=dict(self.yn_labels),
                    lt_letters=list(self.lt_letters), ltp_letters=list(self.ltp_letters), lt_n=dict(self.lt_n),
                    kind_rows=dict(self.kind_rows), kind_items=dict(self.kind_items), kind_chars=dict(self.kind_chars),
                    templates=[list(t) for t in self.templates], **self.stats, **({"rp": dict(self.rp_st)} if self.rp_on else {}))
def _document_batches(rank: int, world: int, batch: int = 128):
    paths = _prepare.list_shard_paths([i for i in _prepare.PUBLIC_TRAIN_SHARDS if i < TRAIN_SHARD_LIMIT], require_all=False)
    if SPAN_LM:
        paths = [p for p in paths if _shard_index(p) != _SL_RESERVED[0]]
    if TRAIN_SHARDS > 0:
        paths = paths[:TRAIN_SHARDS]
    if not paths:
        raise RuntimeError("no training shards found; run `python prepare.py setup`")
    epoch = 0
    while True:
        epoch += 1
        group_index = 0
        for shard_idx, path in enumerate(paths):
            pf = pq.ParquetFile(path)
            for rg in _row_group_order(pf.num_row_groups, shard_idx):
                if group_index % world == rank:
                    rows = pf.read_row_group(rg).column("text").to_pylist()
                    if S2["fittemp"] or SPAN_LM:
                        _SHARD_READ[0] = max(_SHARD_READ[0], _shard_index(path))
                    for i in range(0, len(rows), batch):
                        yield rows[i:i + batch], epoch
                group_index += 1
_LMW_MID = re.compile(r"(?<=[a-z,;:] )[A-Z][a-z]+(?![A-Za-z0-9'\u2019-])")
_LMW_ANY = re.compile(r"(?<= )[A-Z][a-z]+(?![A-Za-z0-9'\u2019-])")
_LMW_STOP = _M2_EN_STOP | frozenset(("Answer", "Question", "Input", "Output", "Figure", "Fig", "Table", "Step", "Chapter", "Section"))
_LMW_TL = []
def _lmw_flag(tokenizer, texts, docs, st):
    if not _LMW_TL:
        enc, tl = tokenizer.enc, []
        for i in range(enc.n_vocab):
            try:
                tl.append(len(enc.decode_single_token_bytes(i)))
            except KeyError:
                tl.append(0)
        _LMW_TL.append(_np.array(tl, dtype=_np.int64))
    tl, V = _LMW_TL[0], M2_ENDFIX_V
    W = V * (V + 1)
    out = []
    for t, d in zip(texts, docs):
        st["lmw_docs"] += 1
        st["lmw_tok"] += len(d) - 1
        tt = t[:LMW_MAXC]
        first = {}
        for m in _LMW_MID.finditer(tt):
            g = m.group()
            if g not in first and g not in _LMW_STOP:
                first[g] = m.end()
        pos = [m.start() - 1 for m in _LMW_ANY.finditer(tt) if first.get(m.group(), LMW_MAXC + 1) <= m.start()] if first else []
        if not pos or len(d) < 3:
            out.append(d)
            continue
        a = _np.asarray(d[1:], dtype=_np.int64)
        if int(a.min()) < 0 or int(a.max()) >= len(tl):
            st["lmw_skip"] += 1
            out.append(d)
            continue
        ln = tl[a]
        try:
            if t.isascii():
                nb, bp = len(t), _np.asarray(pos, dtype=_np.int64)
            else:
                bt = t.encode("utf-8")
                cs = _np.flatnonzero((_np.frombuffer(bt, dtype=_np.uint8) & 0xC0) != 0x80)
                if len(cs) != len(t):
                    raise ValueError("char map")
                nb, bp = len(bt), cs[_np.asarray(pos, dtype=_np.int64)]
        except (UnicodeEncodeError, ValueError):
            st["lmw_skip"] += 1
            out.append(d)
            continue
        if int(ln.sum()) != nb:
            st["lmw_skip"] += 1
            out.append(d)
            continue
        s0 = _np.cumsum(ln) - ln
        k = _np.searchsorted(s0, bp)
        k = k[(k < len(s0)) & (s0[_np.minimum(k, len(s0) - 1)] == bp)]
        if not k.size:
            out.append(d)
            continue
        d2 = list(d)
        for i in k.tolist():
            e = d2[i + 1]
            d2[i + 1] = -1 - (e + V * (e + 1) + W)
        st["lmw_flag"] += int(k.size)
        out.append(d2)
    return out
def _lmw_y(yr):
    V = M2_ENDFIX_V
    W = V * (V + 1)
    mm = -yr - 1
    tt = (mm % W) // V - 1
    return torch.where(yr < 0, torch.where(mm >= W, -tt - 2, tt), yr)
def _p1_chunks(tokenizer, seq_len: int, horizon: int, rank: int, world: int, cut: list | None = None,
               tilt: S4Tilt | None = None, m2: M2Mix | None = None):
    if horizon % seq_len:
        raise ValueError(f"pack horizon {horizon} must be a multiple of seq_len {seq_len}")
    batches = _document_batches(rank, world)
    bos = tokenizer.get_bos_token_id()
    row = torch.empty(horizon + 1, dtype=torch.long)
    docs: list[list[int]] = []
    epoch = 0
    longfix = P1_LONGFIX
    n_long = 0
    pending = None
    while True:
        pos = 0
        while pos < horizon + 1:
            while len(docs) - n_long < 512:
                texts, epoch = next(batches)
                if m2 is not None:
                    m2.harvest(texts)
                if tilt is not None and tilt.TEXT_LEVEL and tilt.phase == 2:
                    texts = tilt.select_texts(texts)
                    if not texts:
                        continue
                    if m2 is not None and m2.inplace > 0.0:
                        texts = m2.reformat(texts, tilt.kinds)
                elif (M2_IPKEEP and tilt is not None and tilt.TEXT_LEVEL and tilt.ordered == 3 and tilt.phase == 0
                      and m2 is not None and m2.inplace > 0.0):
                    ip0 = m2.inplace
                    m2.inplace = ip0 if M2_IPKEEP_IP is None else M2_IPKEEP_IP
                    texts = m2.reformat(texts, [1 if tilt.label(t) in tilt.SELECTED else 0 for t in texts])
                    m2.inplace = ip0
                n_m2 = 0
                if m2 is not None and m2.phase and m2.ratio > 0.0:
                    rows = m2.rows(texts)
                    if rows:
                        texts, n_m2 = texts + rows, len(rows)
                new = tokenizer.encode(texts, prepend=bos, num_threads=4)
                if n_m2:
                    if m2.mask:
                        new[-n_m2:] = m2.masked_ids(tokenizer, bos, texts[-n_m2:])
                    elif m2.endfix:
                        new[-n_m2:] = m2.end_ids(tokenizer, bos, texts[-n_m2:], new[-n_m2:])
                    elif m2.toksplit:
                        new[-n_m2:] = m2.split_ids(tokenizer, bos, texts[-n_m2:], new[-n_m2:])
                    if m2.ans_w != 1.0:
                        new[-n_m2:] = m2.ans_ids(tokenizer, texts[-n_m2:], new[-n_m2:])
                    m2.count_tokens(new[-n_m2:])
                if tilt is not None:
                    new = tilt.process(new) if not n_m2 else tilt.process(new[:-n_m2]) + new[-n_m2:]
                if LMW_W != 1.0 and m2 is not None and m2.endfix:
                    nat = len(new) - n_m2
                    new[:nat] = _lmw_flag(tokenizer, texts[:nat], new[:nat], m2.end_st)
                if longfix:
                    n_long += sum(1 for d in new if len(d) > horizon + 1)
                docs.extend(new)
            if pending is not None and pos == 0:
                row[:len(pending)] = torch.tensor(pending, dtype=torch.long)
                pos = len(pending)
                pending = None
                continue
            if n_long and pos == 0:
                i = next(j for j, d in enumerate(docs) if len(d) > horizon + 1)
                doc = docs[i]
                row[:] = torch.tensor(doc[:horizon + 1], dtype=torch.long)
                docs[i] = doc[horizon + 1:]
                if len(docs[i]) <= horizon + 1:
                    n_long -= 1
                    pending = docs.pop(i)
                break
            remaining = horizon + 1 - pos
            best, best_len = -1, 0
            for i, doc in enumerate(docs):
                if best_len < len(doc) <= remaining:
                    best, best_len = i, len(doc)
            if best >= 0:
                doc = docs.pop(best)
                row[pos:pos + len(doc)] = torch.tensor(doc, dtype=torch.long)
                pos += len(doc)
            else:
                shortest = min(range(len(docs)), key=lambda i: len(docs[i]))
                doc = docs[shortest]
                row[pos:] = torch.tensor(doc[:remaining], dtype=torch.long)
                if len(doc) > remaining:
                    docs[shortest] = doc[remaining:]
                else:
                    docs.pop(shortest)
                pos = horizon + 1
        t = seq_len if cut is None else cut[0]
        if m2 is not None and m2.endfix:
            xr, yr = row[:-1], row[1:]
            yield (torch.where(xr < 0, (-xr - 1) % M2_ENDFIX_V, xr).view(-1, t).to(torch.int32),
                   _lmw_y(yr).view(-1, t).clone(), epoch)
            continue
        if m2 is not None and m2.ans_w != 1.0:
            xr, yr = row[:-1], row[1:]
            yield (torch.where(xr < 0, -xr - 1, xr).view(-1, t).to(torch.int32),
                   torch.where(yr < 0, yr - 1, yr).view(-1, t).clone(), epoch)
            continue
        if m2 is not None and m2.mask:
            xr, yr = row[:-1], row[1:]
            yield (torch.where(xr < 0, -xr - 1, xr).view(-1, t).to(torch.int32),
                   torch.where(yr < 0, torch.full_like(yr, -1), yr).view(-1, t).clone(), epoch)
            continue
        yield row[:-1].view(-1, t).to(torch.int32), row[1:].view(-1, t).clone(), epoch
def _bestfit_chunks(tokenizer, seq_len: int):
    for x, y, state in _prepare.make_dataloader(tokenizer, 1, seq_len, "train", "cpu"):
        yield x.clone(), y.clone(), state["epoch"]
def doc_starts(idx: torch.Tensor, bos: int) -> torch.Tensor:
    t = idx.shape[-1]
    pos = torch.arange(t, device=idx.device, dtype=torch.float32)
    marks = torch.where(idx == bos, pos, torch.zeros_like(pos))
    causal = pos[None, :] <= pos[:, None]
    return torch.where(causal, marks[:, None, :], torch.zeros((), device=idx.device)).amax(-1)
def doc_mask(starts: torch.Tensor, t: int, window: int = 0) -> torch.Tensor:
    pos = torch.arange(t, device=starts.device)
    causal = pos[None, :] <= pos[:, None]
    if window:
        causal = causal & (pos[None, :] > pos[:, None] - window)
    same_doc = pos[None, None, :] >= starts[:, :, None]
    return (causal[None] & same_doc)[:, None]
def window_causal_mask(t: int, window: int, device) -> torch.Tensor:
    pos = torch.arange(t, device=device)
    return (pos[None, :] <= pos[:, None]) & (pos[None, :] > pos[:, None] - window)
def attn_window_of(config, layer_idx: int) -> int:
    w, n = int(getattr(config, "attn_window", 0)), int(getattr(config, "attn_full_every", 0))
    return 0 if w <= 0 or (n > 0 and layer_idx % n == n - 1) else w
def _swa_cfg(cfg: dict) -> dict:
    cfg = dict(cfg)
    if not cfg.get("attn_window"):
        cfg.pop("attn_window", None)
        cfg.pop("attn_full_every", None)
    return cfg
def ngram_canon_ids(tokenizer) -> torch.Tensor:
    import unicodedata
    enc = tokenizer.enc
    out = torch.arange(tokenizer.get_vocab_size(), dtype=torch.int32)
    first: dict = {}
    for i in range(len(out)):
        try:
            text = enc.decode_single_token_bytes(i).decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            continue
        out[i] = first.setdefault(unicodedata.normalize("NFKC", text).lower(), i)
    return out
NGRAM_LEGACY_MULT = {2: ((36313, 27191), (48271, 30011)), 3: ((17351, 60961, 45259), (58699, 39779, 26801))}
NGRAM_MAX_ORDER = 8
NGRAM_HASH_SEED = {4: 0x2A2AB012120133DF, 5: 0x5DB66BC5EFAB1D00, 6: 0xE7B8D920FCC9E098, 7: 0xE100D28B5AD072F1,
                   8: 0xC4072030968BC829}
NGRAM_SIGN_SALT = 0xB2EE0CD7270D2D79
_U64 = _np.uint64
def _mix64(z):
    z = z ^ (z >> _U64(30))
    z = z * _U64(0xBF58476D1CE4E5B9)
    z = z ^ (z >> _U64(27))
    z = z * _U64(0x94D049BB133111EB)
    return z ^ (z >> _U64(31))
def _ngram_hash64(x, n: int, buckets: int):
    b, t = x.shape
    rows = _np.full((b, t), buckets - 1, dtype=_np.int64)
    signs = _np.zeros((b, t), dtype=_np.int64)
    if t >= n:
        xu = x.astype(_np.uint64)
        w = t - n + 1
        with _np.errstate(over="ignore"):
            h = _np.full((b, w), NGRAM_HASH_SEED[n], dtype=_np.uint64)
            for j in range(n):
                h = _mix64(h ^ xu[:, j:j + w])
            rows[:, n - 1:] = (h % _U64(buckets - 1)).astype(_np.int64)
            signs[:, n - 1:] = ((_mix64(h ^ _U64(NGRAM_SIGN_SALT)) >> _U64(32)) % _U64(SIGN_POOL)).astype(_np.int64)
    return rows, signs
def check_ngram_table(orders, buckets) -> tuple:
    orders = tuple(int(n) for n in orders)
    if not orders:
        raise ValueError("the n-gram table needs at least one hash order")
    if any(not 2 <= n <= NGRAM_MAX_ORDER for n in orders):
        raise ValueError(f"n-gram orders {orders}: each must be in 2..{NGRAM_MAX_ORDER}")
    if any(b <= a for a, b in zip(orders, orders[1:])):
        raise ValueError(f"n-gram orders must be distinct and increasing, got {orders}")
    per = tuple(int(b) for b in buckets) if isinstance(buckets, (tuple, list)) else (int(buckets),) * len(orders)
    if len(per) != len(orders):
        raise ValueError(f"{len(per)} n-gram bucket counts {per} for the {len(orders)} channels of orders {orders}")
    if min(per) < 2:
        raise ValueError(f"n-gram bucket counts {per}: every channel needs at least 2 buckets")
    if sum(per) >= 2 ** 31:
        raise ValueError(f"n-gram table of {' + '.join(f'{b:,}' for b in per)} = {sum(per):,} rows (orders {orders}): the "
                         f"row ids are int32, so the rows must stay below 2**31")
    return orders, per
def parse_ngram_orders(spec: str) -> tuple:
    try:
        orders = tuple(int(q) for q in spec.split(",") if q.strip())
    except ValueError:
        raise ValueError(f"--ngram-orders takes a comma list of hash orders such as '2,3,4,6', got {spec!r}") from None
    return check_ngram_table(orders, 2)[0]
def _ngram_count(value: str) -> int:
    v = value.strip().upper()
    if "^" in v:
        base, exp = v.split("^")
        return int(base) ** int(exp)
    scale = {"M": 1 << 20, "G": 1 << 30}.get(v[-1:], 1)
    return int(v[:-1] if scale > 1 else v) * scale
def parse_ngram_buckets(spec: str, orders: tuple, default: int) -> tuple:
    counts = {}
    for part in [q.strip() for q in spec.split(",") if q.strip()]:
        key, sep, value = part.partition(":")
        try:
            if not sep:
                raise ValueError
            order, count = int(key), _ngram_count(value)
        except ValueError:
            raise ValueError(f"--ngram-buckets takes 'order:count' pairs such as '2:2^27,3:256M', got {part!r}") from None
        if order in counts:
            raise ValueError(f"--ngram-buckets lists order {order} twice")
        if order not in orders:
            raise ValueError(f"--ngram-buckets: order {order} is not a channel of the n-gram table (orders {orders})")
        counts[order] = count
    return check_ngram_table(orders, tuple(counts.get(n, default) for n in orders))[1]
def ngram_orders(config) -> tuple:
    return tuple(config.ngram_orders) or ((2, 3) if config.trigram else (2,))
def ngram_buckets(config) -> tuple:
    return tuple(config.ngram_buckets) or (config.bigram_buckets,) * len(ngram_orders(config))
def ngram_rows(config) -> int:
    return sum(ngram_buckets(config))
def ngram_table_args(args) -> tuple:
    orders = parse_ngram_orders(getattr(args, "ngram_orders", NGRAM_ORDERS) or "2,3")
    if args.no_trigram:
        orders = tuple(n for n in orders if n != 3)
    if not args.bigram_buckets:
        return not args.no_trigram, (), ()
    trigram = 3 in orders
    spec = getattr(args, "ngram_buckets", NGRAM_BUCKETS)
    buckets = parse_ngram_buckets(spec, orders, args.bigram_buckets) if spec else (args.bigram_buckets,) * len(orders)
    check_ngram_table(orders, buckets)
    if orders in ((2, 3), (2,)) and all(b == args.bigram_buckets for b in buckets):
        return trigram, (), ()
    return trigram, orders, buckets
def ngram_ids_for(idx: torch.Tensor, config, canon: torch.Tensor | None = None):
    if not (config.ngram_orders or config.ngram_buckets):
        return ngram_ids(idx, config.bigram_buckets, config.trigram, canon)
    return ngram_ids(idx, ngram_buckets(config), ngram_orders(config), canon)
def ngram_ids(idx: torch.Tensor, buckets, trigram, canon: torch.Tensor | None = None):
    if isinstance(trigram, bool):
        return _ngram_ids_legacy(idx, buckets, trigram, canon)
    orders, per = check_ngram_table(trigram, buckets)
    if orders in ((2, 3), (2,)) and len(set(per)) == 1:
        return _ngram_ids_legacy(idx, per[0], orders == (2, 3), canon)
    x = idx.to(torch.int32) if canon is None else canon.to(idx.device)[idx.long()]
    t = x.shape[1]
    xh = None
    rows, signs, off = [], [], 0
    for n, b in zip(orders, per):
        if n in NGRAM_LEGACY_MULT:
            mr, ms = NGRAM_LEGACY_MULT[n]
            h = torch.full_like(x, b - 1)
            sg = torch.zeros_like(x)
            if t >= n:
                hr, hs = mr[0] * x[:, n - 1:], ms[0] * x[:, n - 1:]
                for j in range(1, n):
                    xj = x[:, n - 1 - j:t - j]
                    hr, hs = torch.bitwise_xor(hr, mr[j] * xj), torch.bitwise_xor(hs, ms[j] * xj)
                h[:, n - 1:] = hr % (b - 1)
                sg[:, n - 1:] = torch.bitwise_and(hs, SIGN_POOL - 1)
        else:
            if xh is None:
                xh = x.detach().to(device="cpu", dtype=torch.int64).numpy()
            hr, hs = _ngram_hash64(xh, n, b)
            h = torch.from_numpy(hr).to(device=x.device, dtype=torch.int32)
            sg = torch.from_numpy(hs).to(device=x.device, dtype=torch.int32)
        rows.append(h + off if off else h)
        signs.append(sg)
        off += b
    return torch.stack(rows).to(torch.int32), torch.stack(signs).to(torch.int32)
def _ngram_ids_legacy(idx: torch.Tensor, buckets: int, trigram: bool, canon: torch.Tensor | None = None):
    x = idx.to(torch.int32) if canon is None else canon.to(idx.device)[idx.long()]
    rows = [torch.cat([torch.full_like(x[:, :1], buckets - 1),
                       torch.bitwise_xor(36313 * x[:, 1:], 27191 * x[:, :-1]) % (buckets - 1)], dim=1)]
    s2 = torch.zeros_like(x)
    s2[:, 1:] = torch.bitwise_and(torch.bitwise_xor(48271 * x[:, 1:], 30011 * x[:, :-1]), SIGN_POOL - 1)
    signs = [s2]
    if trigram:
        h = torch.full_like(x, buckets - 1)
        h[:, 2:] = torch.bitwise_xor(torch.bitwise_xor(17351 * x[:, 2:], 60961 * x[:, 1:-1]), 45259 * x[:, :-2]) % (buckets - 1)
        rows.append(h + buckets)
        s3 = torch.zeros_like(x)
        s3[:, 2:] = torch.bitwise_and(torch.bitwise_xor(torch.bitwise_xor(58699 * x[:, 2:], 39779 * x[:, 1:-1]), 26801 * x[:, :-2]),
                                      SIGN_POOL - 1)
        signs.append(s3)
    return torch.stack(rows).to(torch.int32), torch.stack(signs).to(torch.int32)
def shard_route(all_ids, rank: int, rows_local: int, chunk: int, a2a_cap: int = 0, a2a_max: int = 0):
    if a2a_max > a2a_cap > 0:
        pos, local, gmax = _tf_owned(all_ids, rank)
        return _tf_route_core(_np.asarray(all_ids)[rank], rank, rows_local, chunk, all_ids.shape[0], pos, local, gmax, a2a_cap,
                              a2a_max)
    w, n = all_ids.shape
    flat = _np.asarray(all_ids).reshape(-1)
    a2a = False
    if a2a_cap > 0:
        val = _np.flatnonzero(flat >= 0)
        a2a = int(_np.bincount((val // n) * w + flat[val] % w, minlength=w * w).max(initial=0)) <= a2a_cap
    pos = _np.flatnonzero((flat >= 0) & (flat % w == rank))
    local = (flat[pos] // w).astype(_np.int32)
    order = _np.argsort(local, kind="stable")
    cap = SHARD_MAX_CHUNKS * chunk
    dropped = max(0, len(order) - cap)
    a2a = a2a and dropped == 0
    if a2a:
        req = pos // n
        pos = req * a2a_cap + _np.arange(len(pos)) - _np.searchsorted(req, req)
    order = order[:cap]
    pos, local = pos[order].astype(_np.int32), local[order]
    k = len(pos)
    n_chunks = max(1, -(-k // chunk))
    newrun = _np.ones(k, dtype=bool)
    newrun[1:] = local[1:] != local[:-1]
    run = _np.full(cap, cap, _np.int32)
    run[:k] = _np.cumsum(newrun) - 1
    out = {
        "fwd_row": _np.zeros(cap, _np.int32),
        "fwd_pos": ((w * a2a_cap if a2a else w * n) + _np.arange(cap) % 128).astype(_np.int32),
        "rows": _np.full(cap, rows_local, _np.int32),
        "uniq": (rows_local + _np.arange(cap) % 128).astype(_np.int32),
        "perm": _np.zeros(cap, _np.int32),
        "slot": _np.zeros(cap, _np.float32),
        "tgt": _np.zeros(cap, _np.int32),
        "tmeta": _np.zeros((SHARD_MAX_CHUNKS, 2, chunk // 128), _np.float32),
    }
    mine = flat[rank * n:(rank + 1) * n]
    out["mine"] = _np.where(mine >= 0, (mine % w) * rows_local + mine // w, 0).astype(_np.int64)
    if a2a_cap > 0:
        out["a2a"] = _np.array([a2a])
        gat = (w * a2a_cap + _np.arange(n) % 128).astype(_np.int32)
        if a2a:
            vi = _np.flatnonzero(mine >= 0)
            own = mine[vi] % w
            oo = _np.argsort(own, kind="stable")
            own = own[oo]
            gat[vi[oo]] = own * a2a_cap + _np.arange(len(oo)) - _np.searchsorted(own, own)
        out["a2a_gat"] = gat
    out["fwd_row"][:k] = local
    out["fwd_pos"][:k] = pos
    out["rows"][:k] = local
    uniq = local[newrun]
    out["uniq"][:len(uniq)] = uniq
    src = _np.zeros(cap, _np.int32)
    src[:k] = pos
    for c in range(n_chunks):
        sl = slice(c * chunk, (c + 1) * chunk)
        perm, slot, tgt, tmeta = _k_embed_meta(run[sl], cap)
        out["perm"][sl] = src[sl][perm]
        out["rows"][sl] = out["rows"][sl][perm]
        out["slot"][sl], out["tgt"][sl], out["tmeta"][c] = slot, tgt, tmeta
    return out, n_chunks, dropped
TABLE_A2A_MAX = 4.0
ROUTE_A2A = False
TF_LOG_EVERY = 200
def _tf_levels(cap: int, cap_max: int) -> list:
    if cap <= 0:
        return []
    lv, step = [cap], max(128, -(-(cap // 4) // 128) * 128)
    while lv[-1] < cap_max:
        lv.append(min(cap_max, lv[-1] + step))
    return lv
def _tf_cap_max(factor: float, n_tok: int, world: int, chunk: int) -> int:
    if factor <= 0 or world <= 1:
        return 0
    return min(-(-int(factor * n_tok / world) // 128) * 128, SHARD_MAX_CHUNKS * chunk // world // 128 * 128)
def _tf_owned(all_ids, rank: int):
    w, n = all_ids.shape
    flat = _np.asarray(all_ids).reshape(-1)
    val = _np.flatnonzero(flat >= 0)
    gmax = int(_np.bincount((val // n) * w + flat[val] % w, minlength=w * w).max(initial=0))
    pos = _np.flatnonzero((flat >= 0) & (flat % w == rank))
    local = (flat[pos] // w).astype(_np.int32)
    return pos, local, gmax
def _tf_route_core(mine, rank: int, rows_local: int, chunk: int, w: int, pos, local, gmax: int, a2a_cap: int, a2a_max: int,
                   grouped=None):
    n = mine.shape[0]
    top = max(a2a_cap, a2a_max)
    slots = next((c for c in _tf_levels(a2a_cap, top) if gmax <= c), 0)
    a2a = slots > 0
    order = _np.argsort(local, kind="stable")
    cap = SHARD_MAX_CHUNKS * chunk
    dropped = max(0, len(order) - cap)
    a2a = a2a and dropped == 0
    if a2a:
        req = pos // n
        cnt = _np.bincount(req, minlength=w)
        pos = req * slots + _np.arange(len(pos)) - (_np.cumsum(cnt) - cnt)[req]
    order = order[:cap]
    pos, local = pos[order].astype(_np.int32), local[order]
    k = len(pos)
    n_chunks = max(1, -(-k // chunk))
    newrun = _np.ones(k, dtype=bool)
    newrun[1:] = local[1:] != local[:-1]
    run = _np.full(cap, cap, _np.int32)
    run[:k] = _np.cumsum(newrun) - 1
    out = {
        "fwd_row": _np.zeros(cap, _np.int32),
        "fwd_pos": ((w * top if a2a else w * n) + _np.arange(cap) % 128).astype(_np.int32),
        "rows": _np.full(cap, rows_local, _np.int32),
        "uniq": (rows_local + _np.arange(cap) % 128).astype(_np.int32),
        "perm": _np.zeros(cap, _np.int32),
        "slot": _np.zeros(cap, _np.float32),
        "tgt": _np.zeros(cap, _np.int32),
        "tmeta": _np.zeros((SHARD_MAX_CHUNKS, 2, chunk // 128), _np.float32),
    }
    out["mine"] = _np.where(mine >= 0, (mine % w) * rows_local + mine // w, 0).astype(_np.int64)
    if a2a_cap > 0:
        out["a2a"] = _np.array([a2a])
        out["a2a_n"] = _np.array([slots if a2a else 0], _np.int64)
        out["a2a_gmax"] = _np.array([gmax], _np.int64)
        gat = (w * top + _np.arange(n) % 128).astype(_np.int32)
        if a2a:
            if grouped is None:
                vi = _np.flatnonzero(mine >= 0)
                own = mine[vi] % w
                oo = _np.argsort(own, kind="stable")
            else:
                vi, own, oo = grouped
            own = own[oo]
            cnt = _np.bincount(own, minlength=w)
            gat[vi[oo]] = own * slots + _np.arange(len(oo)) - (_np.cumsum(cnt) - cnt)[own]
        out["a2a_gat"] = gat
    out["fwd_row"][:k] = local
    out["fwd_pos"][:k] = pos
    out["rows"][:k] = local
    uniq = local[newrun]
    out["uniq"][:len(uniq)] = uniq
    src = _np.zeros(cap, _np.int32)
    src[:k] = pos
    for c in range(n_chunks):
        sl = slice(c * chunk, (c + 1) * chunk)
        perm, slot, tgt, tmeta = _k_embed_meta(run[sl], cap)
        out["perm"][sl] = src[sl][perm]
        out["rows"][sl] = out["rows"][sl][perm]
        out["slot"][sl], out["tgt"][sl], out["tmeta"][c] = slot, tgt, tmeta
    return out, n_chunks, dropped
def _tf_route_a2a(mine, ts):
    w, rank, grp, n = ts["world"], ts["rank"], ts["group"], mine.shape[0]
    a2a_cap, a2a_max = ts.get("a2a_cap", 0), ts.get("a2a_max", 0)
    vi = _np.flatnonzero(mine >= 0)
    own = mine[vi] % w
    oo = _np.argsort(own, kind="stable")
    cnt = _np.bincount(own, minlength=w).astype(_np.int64)
    srcs = vi[oo]
    send = (srcs.astype(_np.int64) << 32) | mine[srcs].astype(_np.int64)
    cin = torch.empty(w, dtype=torch.int64)
    dist.all_to_all_single(cin, torch.from_numpy(cnt), group=grp)
    sizes = cin.tolist()
    recv = torch.empty(sum(sizes), dtype=torch.int64)
    dist.all_to_all_single(recv, torch.from_numpy(send), output_split_sizes=sizes, input_split_sizes=cnt.tolist(), group=grp)
    gmax = 0
    if a2a_cap > 0:
        gm = torch.tensor([max(sizes)], dtype=torch.int64)
        dist.all_reduce(gm, op=dist.ReduceOp.MAX, group=grp)
        gmax = int(gm[0])
    r = recv.numpy()
    pos = _np.repeat(_np.arange(w, dtype=_np.int64), sizes) * n + (r >> 32)
    local = ((r & 0xFFFFFFFF) // w).astype(_np.int32)
    return _tf_route_core(mine, rank, ts["rows_local"], ts["chunk"], w, pos, local, gmax, a2a_cap, a2a_max, (vi, own, oo))
def _tf_slots(tab, rc, warm: bool = False) -> int:
    if "a2a_n" not in rc:
        return tab.a2a_cap
    if warm and not getattr(tab, "tf_warm", False):
        tab.tf_warm = True
        for c in _tf_levels(tab.a2a_cap, tab.a2a_max)[1:]:
            dist.all_to_all_single(tab.xr[:tab.world * c], tab.xs[:tab.world * c])
    return int(rc["a2a_n"][0])
def _tf_a2a_log(tab, rc, on: bool) -> None:
    st = tab.__dict__.setdefault("tf_log", dict(lv={}, fb=0, gm=[], u=[]))
    st["u"].append(int((rc["uniq"] < tab.n_rows).sum()))
    if on:
        c = int(rc["a2a_n"][0])
        st["lv"][c] = st["lv"].get(c, 0) + 1
    else:
        st["fb"] += 1
    st["gm"].append(int(rc["a2a_gmax"][0]))
    n = tab.n_a2a + tab.n_rs + (0 if on else 1)
    if n % TF_LOG_EVERY == 0:
        g, u = sorted(st["gm"]), sorted(st["u"])
        q = [g[min(len(g) - 1, int(f * len(g)))] for f in (0.5, 0.95, 0.99)]
        if tab.rank == 0:
            print(f"table-a2a-max: {n} updates: all_to_all slots per pair used {dict(sorted(st['lv'].items()))}, fallbacks "
                  f"{st['fb']}; the fullest pair over the last {len(g)}: p50 {q[0]} p95 {q[1]} p99 {q[2]} max {g[-1]} (N / W "
                  f"{tab.n_tok // tab.world}, levels {_tf_levels(tab.a2a_cap, tab.a2a_max)}); rank 0's rows touched per update "
                  f"p50 {u[len(u) // 2]} max {u[-1]} (row-update chunk {tab.chunk})", flush=True)
        st["gm"], st["u"] = [], []
class UpdateFeeder:
    def __init__(self, tokenizer, config, accum: int, batch: int, seq_len: int, device, data_mode: str,
                 horizon: int, sorted_meta: bool, depth: int = 64, table_shard: dict | None = None,
                 schedule: SeqLenSchedule | None = None, tilt: S4Tilt | None = None, m2: M2Mix | None = None):
        _ddp, rank, _local_rank, world = get_dist_info()
        self.shape = (accum, batch, seq_len)
        self.schedule = schedule
        self.cut = [seq_len]
        self.bos = config.bos_id
        self.config = config
        self.sorted_meta = sorted_meta
        self.table_shard = table_shard
        self.canon = ngram_canon_ids(tokenizer) if config.ngram_canon else None
        self.consumed = 0
        self.tilt = tilt
        self.m2 = m2
        self.final = None
        self.tap = _SL_TAP[0] if SPAN_LM else None
        if data_mode == "p1":
            rows_per_update = accum * batch
            if (rows_per_update * seq_len) % horizon:
                raise ValueError(f"per-rank update tokens {rows_per_update * seq_len} must be a multiple of the pack horizon {horizon}")
            self.chunks = _p1_chunks(tokenizer, seq_len, horizon, rank, world, self.cut if schedule is not None else None,
                                     tilt=tilt, m2=m2)
        elif data_mode == "bestfit":
            raise ValueError("--data-mode bestfit reads shards past 06499 (evaluation only); use --data-mode p1")
        else:
            raise ValueError(f"unknown data mode {data_mode!r}")
        n_ch = len(ngram_orders(config))
        self.dev = self._token_buffers(self.shape, device)
        if sorted_meta:
            self.dev["emb"] = self._meta_buffers(batch * seq_len, device)
            n_half = batch * seq_len // 2
            self.dev["emb_half"] = (torch.empty((1, n_half), dtype=torch.int32, device=device),
                                    torch.empty((1, n_half), dtype=torch.float32, device=device),
                                    torch.empty((1, n_half), dtype=torch.int32, device=device),
                                    torch.empty((1, 2, n_half // 128), dtype=torch.float32, device=device))
            if config.bigram_buckets and table_shard is None:
                self.dev["bemb"] = self._meta_buffers(batch * seq_len * n_ch, device)
        if table_shard is not None:
            cap = SHARD_MAX_CHUNKS * table_shard["chunk"]
            self.dev["route"] = {key: torch.empty(cap, dtype=torch.float32 if key == "slot" else torch.int32, device=device)
                                 for key in ("fwd_row", "fwd_pos", "rows", "uniq", "perm", "slot", "tgt")}
            self.dev["route"]["tmeta"] = torch.empty((SHARD_MAX_CHUNKS, 2, table_shard["chunk"] // 128), dtype=torch.float32,
                                                     device=device)
            if table_shard.get("a2a_cap", 0) > 0:
                self.dev["route"]["a2a_gat"] = torch.empty(table_shard["n_tok"], dtype=torch.int32, device=device)
        self.devs = {} if schedule is None else {s: self._token_buffers(s, device) for s in schedule.shapes(accum) if s != self.shape}
        self.e1_arena = _e1_feed_arena(self.dev) if (E1_FEED_ARENA and self.dev["x"].device.type == "neuron") else None
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.go = threading.Event()
        self.thread = threading.Thread(target=self._work, name="update-feeder", daemon=True)
        self.thread.start()
    def _token_buffers(self, shape, device) -> dict:
        n_ch = len(ngram_orders(self.config))
        dev = {
            "x": torch.empty(shape, dtype=torch.int32, device=device),
            "y": torch.empty(shape, dtype=torch.long, device=device),
            "doc_start": torch.empty(shape, dtype=torch.float32, device=device),
        }
        if self.config.bigram_buckets:
            dev["bigram"] = torch.empty((shape[0], n_ch) + shape[1:], dtype=torch.int32, device=device)
            dev["bigram_sign"] = torch.empty_like(dev["bigram"])
        return dev
    def _meta_buffers(self, n_tok: int, device):
        accum = self.shape[0]
        return (torch.empty((accum, n_tok), dtype=torch.int32, device=device),
                torch.empty((accum, n_tok), dtype=torch.float32, device=device),
                torch.empty((accum, n_tok), dtype=torch.int32, device=device),
                torch.empty((accum, 2, n_tok // 128), dtype=torch.float32, device=device))
    def _build(self, index: int = 0) -> dict:
        if self.tilt is not None:
            self.tilt.at_update(index)
        if self.m2 is not None:
            self.m2.at_update(index)
        shape = self.shape if self.schedule is None else self.schedule.shape_for(index, self.shape[0])
        self.cut[0] = shape[-1]
        xs, ys, n, epoch = [], [], 0, 0
        need = shape[0] * shape[1]
        while n < need:
            x, y, epoch = next(self.chunks)
            xs.append(x)
            ys.append(y)
            n += x.shape[0]
        x = torch.cat(xs)[:need].view(shape)
        if self.tap is not None:
            self.tap.write(x)
        out = {"x": x, "y": torch.cat(ys)[:need].view(shape), "epoch": epoch}
        flat = x.view(-1, shape[-1])
        out["doc_start"] = (doc_starts(flat, self.bos) if self.config.doc_mask
                            else torch.zeros(flat.shape, dtype=torch.float32)).view(shape)
        cfg = self.config
        if cfg.bigram_buckets:
            rows, signs = ngram_ids_for(flat, cfg, self.canon)
            out["bigram"] = rows.view(-1, *shape).transpose(0, 1).contiguous()
            out["bigram_sign"] = signs.view(-1, *shape).transpose(0, 1).contiguous()
        if self.sorted_meta:
            vocab = padded_vocab(cfg.vocab_size)
            out["emb"] = self._meta([x[i].reshape(-1).numpy() for i in range(self.shape[0])], vocab)
            out["emb_half"] = self._meta([x[-1][:, :shape[-1] // 2].reshape(-1).numpy()], vocab)
            if cfg.bigram_buckets and self.table_shard is None:
                n_rows = ngram_rows(cfg)
                out["bemb"] = self._meta([out["bigram"][i].reshape(-1).numpy() for i in range(self.shape[0])], n_rows)
        if self.table_shard is not None:
            ts = self.table_shard
            mine = out["bigram"].reshape(-1)
            if ROUTE_A2A and ts["world"] > 1:
                route, n_chunks, dropped = _tf_route_a2a(mine.numpy(), ts)
            elif ts["world"] > 1:
                parts = [torch.empty_like(mine) for _ in range(ts["world"])]
                dist.all_gather(parts, mine, group=ts["group"])
                every = torch.stack(parts).numpy()
            else:
                every = mine.numpy()[None]
            if not (ROUTE_A2A and ts["world"] > 1):
                route, n_chunks, dropped = shard_route(every, ts["rank"], ts["rows_local"], ts["chunk"], ts.get("a2a_cap", 0),
                                                       a2a_max=ts.get("a2a_max", 0))
            out["route"] = {key: torch.from_numpy(a) for key, a in route.items()}
            out["route_chunks"], out["route_dropped"] = n_chunks, dropped
        return out
    @staticmethod
    def _meta(ids_per_micro, vocab):
        parts = [_k_embed_meta(ids, vocab) for ids in ids_per_micro]
        return [torch.from_numpy(_np.stack([p[k] for p in parts])) for k in range(4)]
    def _put(self, item) -> None:
        while not self.stop.is_set():
            try:
                self.q.put(item, timeout=0.1)
                return
            except queue.Full:
                pass
    def _done(self, built: int) -> bool:
        if self.final is not None:
            return built >= self.final
        return self.stop.is_set()
    def _work(self):
        try:
            built = 0
            while not self._done(built):
                while built >= TRAIN_STARTUP_STEPS_EXCLUDED and not self.go.wait(0.1):
                    if self._done(built):
                        return
                self._put(("ok", self._build(built)))
                built += 1
        except BaseException as exc:
            self._put(("error", f"{type(exc).__name__}: {exc}"))
    def release(self) -> None:
        self.go.set()
    def close(self) -> None:
        if self.table_shard is not None:
            self.final = self.consumed + self.q.maxsize + 1
            self.go.set()
        self.stop.set()
        self.thread.join()
        if self.tilt is not None:
            self.tilt.release()
        if self.m2 is not None:
            self.m2.release()
        if self.tap is not None:
            self.tap.close()
    def next_update(self):
        kind, cpu = self.q.get()
        if kind != "ok":
            raise RuntimeError(f"update feeder failed: {cpu}")
        self.consumed += 1
        accum = self.shape[0]
        shape = tuple(cpu["x"].shape)
        tok = self.dev if shape == self.shape else self.devs[shape]
        state = {"epoch": cpu["epoch"], "doc_start": None, "bigram": None, "emb": None, "bemb": None, "route": None}
        pend = [] if (self.e1_arena is not None and tok is self.dev) else None
        def up(buf, src):
            if pend is None:
                _h2d(buf, src)
            else:
                pend.append((buf, src))
        for key in ("x", "y", "doc_start"):
            up(tok[key], cpu[key])
        state["doc_start"] = [tok["doc_start"][i] for i in range(accum)]
        if "bigram" in tok:
            up(tok["bigram"], cpu["bigram"])
            up(tok["bigram_sign"], cpu["bigram_sign"])
            state["bigram"] = [(tok["bigram"][i], tok["bigram_sign"][i]) for i in range(accum)]
        for key in ("emb", "bemb"):
            if key in self.dev:
                for buf, src in zip(self.dev[key], cpu[key]):
                    up(buf, src)
                state[key] = [tuple(buf[i] for buf in self.dev[key]) for i in range(accum)]
        if "emb_half" in self.dev:
            for buf, src in zip(self.dev["emb_half"], cpu["emb_half"]):
                up(buf, src)
            state["emb_half"] = tuple(buf[0] for buf in self.dev["emb_half"])
        if "route" in self.dev:
            for key, buf in self.dev["route"].items():
                up(buf, cpu["route"][key])
            state["route"] = (cpu["route_chunks"], self.dev["route"], cpu["route"])
            state["route_dropped"] = cpu["route_dropped"]
        if pend is not None and not _e1_feed_upload(self.e1_arena, pend):
            if not getattr(self, "e1_warned", False):
                self.e1_warned = True
                print(f"feed-arena: the update's buffers are not the arena's ({len(pend)} pairs): per-buffer copies", flush=True)
            for buf, src in pend:
                _h2d(buf, src)
        _tt("feed")
        return [tok["x"][i] for i in range(accum)], [tok["y"][i] for i in range(accum)], state
@nki.jit
def _k_attn256_fwd(q, k, v, ds):
    B, T, H, D = q.shape
    HKV = k.shape[2]
    G = H // HKV
    NT = T // 128
    QH = 512
    NQT = QH // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    out = nl.ndarray((B, T, H, D), dtype=q.dtype, buffer=nl.shared_hbm)
    lse = nl.ndarray((B, H, T), dtype=nl.float32, buffer=nl.shared_hbm)
    kpos = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=kpos, pattern=[[128, NT]], offset=0, channel_multiplier=1)
    ones_col = nl.ndarray((128, 1), dtype=q.dtype, buffer=nl.sbuf)
    nisa.memset(dst=ones_col, value=1.0)
    ones_row = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    for b in nl.affine_range(B):
        dsb = nl.ndarray((128, T), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=dsb, src=ds.ap(pattern=[[0, 128], [1, T]], offset=b * T))
        assert HKV % nc == 0, (HKV, nc)
        for gi in nl.affine_range(HKV // nc):
            g = gi * nc + pid
            kn = nl.ndarray((128, NT, D), dtype=k.dtype, buffer=nl.sbuf)
            vn = nl.ndarray((128, NT, D), dtype=v.dtype, buffer=nl.sbuf)
            for j in range(NT):
                nisa.dma_copy(dst=kn[:, j, :], src=k[b, j * 128:(j + 1) * 128, g, :])
                nisa.dma_copy(dst=vn[:, j, :], src=v[b, j * 128:(j + 1) * 128, g, :])
            kt0 = nl.ndarray((128, T), dtype=k.dtype, buffer=nl.sbuf)
            kt1 = nl.ndarray((128, T), dtype=k.dtype, buffer=nl.sbuf)
            for j in range(NT):
                t0 = nl.ndarray((128, 128), dtype=k.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=t0, data=kn[:, j, 0:128])
                nisa.tensor_copy(dst=kt0[:, j * 128:(j + 1) * 128], src=t0)
                t1 = nl.ndarray((128, 128), dtype=k.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=t1, data=kn[:, j, 128:256])
                nisa.tensor_copy(dst=kt1[:, j * 128:(j + 1) * 128], src=t1)
            for hh in range(G):
                h = g * G + hh
                qn = nl.ndarray((128, NT, D), dtype=q.dtype, buffer=nl.sbuf)
                for i in range(NT):
                    nisa.dma_copy(dst=qn[:, i, :], src=q[b, i * 128:(i + 1) * 128, h, :])
                qt0 = nl.ndarray((128, T), dtype=q.dtype, buffer=nl.sbuf)
                qt1 = nl.ndarray((128, T), dtype=q.dtype, buffer=nl.sbuf)
                for i in range(NT):
                    u0 = nl.ndarray((128, 128), dtype=q.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=u0, data=qn[:, i, 0:128])
                    nisa.tensor_copy(dst=qt0[:, i * 128:(i + 1) * 128], src=u0)
                    u1 = nl.ndarray((128, 128), dtype=q.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=u1, data=qn[:, i, 128:256])
                    nisa.tensor_copy(dst=qt1[:, i * 128:(i + 1) * 128], src=u1)
                for qh in range(T // QH):
                    q0 = qh * QH
                    ot0 = nl.ndarray((128, QH), dtype=nl.float32, buffer=nl.psum)
                    ot1 = nl.ndarray((128, QH), dtype=nl.float32, buffer=nl.psum)
                    rs = nl.ndarray((1, QH), dtype=nl.float32, buffer=nl.psum)
                    jmax = (q0 + QH) // 128
                    for j in range(jmax):
                        c0 = max(q0, j * 128)
                        w = q0 + QH - c0
                        first = j == 0
                        s_ps = nl.ndarray((128, w), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps, stationary=kt0[:, j * 128:(j + 1) * 128], moving=qt0[:, c0:q0 + QH], accumulate=False)
                        nisa.nc_matmul(dst=s_ps, stationary=kt1[:, j * 128:(j + 1) * 128], moving=qt1[:, c0:q0 + QH], accumulate=True)
                        pt = nl.ndarray((128, w), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=pt, op=nl.exp, data=s_ps)
                        nisa.scalar_tensor_tensor(dst=pt, data=dsb[:, c0:q0 + QH], op0=nl.less_equal, operand0=kpos[:, j:j + 1],
                                                  op1=nl.multiply, operand1=pt)
                        if c0 == j * 128:
                            nisa.affine_select(dst=pt[:, 0:128], pattern=[[1, 128]], channel_multiplier=-1, offset=0,
                                               cmp_op=nl.greater_equal, on_true_tile=pt[:, 0:128], on_false_value=0.0)
                        lo = c0 - q0
                        nisa.nc_matmul(dst=ot0[:, lo:QH], stationary=vn[:, j, 0:128], moving=pt, accumulate=not first)
                        nisa.nc_matmul(dst=ot1[:, lo:QH], stationary=vn[:, j, 128:256], moving=pt, accumulate=not first)
                        nisa.nc_matmul(dst=rs[:, lo:QH], stationary=ones_col, moving=pt, accumulate=not first)
                    rs_sb = nl.ndarray((1, QH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=rs_sb, src=rs)
                    lg = nl.ndarray((1, QH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=lg, op=nl.log, data=rs_sb)
                    nisa.dma_copy(dst=lse.ap(pattern=[[T, 1], [1, QH]], offset=(b * H + h) * T + q0), src=lg)
                    rc = nl.ndarray((1, QH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=rc, data=rs_sb)
                    bc = nl.ndarray((128, QH), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=bc, stationary=ones_row, moving=rc)
                    bc_sb = nl.ndarray((128, QH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=bc_sb, src=bc)
                    on0 = nl.ndarray((128, QH), dtype=q.dtype, buffer=nl.sbuf)
                    on1 = nl.ndarray((128, QH), dtype=q.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=on0, data1=ot0, data2=bc_sb, op=nl.multiply)
                    nisa.tensor_tensor(dst=on1, data1=ot1, data2=bc_sb, op=nl.multiply)
                    for i in range(NQT):
                        o_sb = nl.ndarray((128, D), dtype=q.dtype, buffer=nl.sbuf)
                        v0 = nl.ndarray((128, 128), dtype=q.dtype, buffer=nl.psum)
                        nisa.nc_transpose(dst=v0, data=on0[:, i * 128:(i + 1) * 128])
                        nisa.tensor_copy(dst=o_sb[:, 0:128], src=v0)
                        v1 = nl.ndarray((128, 128), dtype=q.dtype, buffer=nl.psum)
                        nisa.nc_transpose(dst=v1, data=on1[:, i * 128:(i + 1) * 128])
                        nisa.tensor_copy(dst=o_sb[:, 128:256], src=v1)
                        nisa.dma_copy(dst=out[b, q0 + i * 128:q0 + (i + 1) * 128, h, :], src=o_sb)
    return out, lse
def _k_nch(lo, hi):
    return (hi - 1) // 512 - lo // 512 + 1
def _k_ch(lo, hi, ci):
    c0 = lo if ci == 0 else (lo // 512 + ci) * 512
    c1 = min(hi, (lo // 512 + ci + 1) * 512)
    return c0, c1
@nki.jit
def _k_attn256_bwd(q, k, v, o, do, lse, ds):
    B, T, H, D = q.shape
    HKV = k.shape[2]
    G = H // HKV
    NT = T // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    dq = nl.ndarray((B, T, H, D), dtype=q.dtype, buffer=nl.shared_hbm)
    dk = nl.ndarray((B, T, HKV, D), dtype=k.dtype, buffer=nl.shared_hbm)
    dv = nl.ndarray((B, T, HKV, D), dtype=v.dtype, buffer=nl.shared_hbm)
    kposr = nl.ndarray((128, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=kposr, pattern=[[1, T]], offset=0, channel_multiplier=0)
    for b in nl.affine_range(B):
        dsc = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=dsc, src=ds.ap(pattern=[[1, 128], [128, NT]], offset=b * T))
        assert HKV % nc == 0, (HKV, nc)
        for gi in nl.affine_range(HKV // nc):
            g = gi * nc + pid
            kn = nl.ndarray((128, NT, D), dtype=k.dtype, buffer=nl.sbuf)
            vn = nl.ndarray((128, NT, D), dtype=v.dtype, buffer=nl.sbuf)
            for j in range(NT):
                nisa.dma_copy(dst=kn[:, j, :], src=k[b, j * 128:(j + 1) * 128, g, :])
                nisa.dma_copy(dst=vn[:, j, :], src=v[b, j * 128:(j + 1) * 128, g, :])
            kt0 = nl.ndarray((128, T), dtype=k.dtype, buffer=nl.sbuf)
            kt1 = nl.ndarray((128, T), dtype=k.dtype, buffer=nl.sbuf)
            vt0 = nl.ndarray((128, T), dtype=v.dtype, buffer=nl.sbuf)
            vt1 = nl.ndarray((128, T), dtype=v.dtype, buffer=nl.sbuf)
            for j in range(NT):
                a0 = nl.ndarray((128, 128), dtype=k.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=a0, data=kn[:, j, 0:128])
                nisa.tensor_copy(dst=kt0[:, j * 128:(j + 1) * 128], src=a0)
                a1 = nl.ndarray((128, 128), dtype=k.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=a1, data=kn[:, j, 128:256])
                nisa.tensor_copy(dst=kt1[:, j * 128:(j + 1) * 128], src=a1)
                a2 = nl.ndarray((128, 128), dtype=v.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=a2, data=vn[:, j, 0:128])
                nisa.tensor_copy(dst=vt0[:, j * 128:(j + 1) * 128], src=a2)
                a3 = nl.ndarray((128, 128), dtype=v.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=a3, data=vn[:, j, 128:256])
                nisa.tensor_copy(dst=vt1[:, j * 128:(j + 1) * 128], src=a3)
            dk_acc = nl.ndarray((128, NT, D), dtype=nl.float32, buffer=nl.sbuf)
            dv_acc = nl.ndarray((128, NT, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=dk_acc, value=0.0)
            nisa.memset(dst=dv_acc, value=0.0)
            for hh in range(G):
                h = g * G + hh
                qn = nl.ndarray((128, NT, D), dtype=q.dtype, buffer=nl.sbuf)
                don = nl.ndarray((128, NT, D), dtype=do.dtype, buffer=nl.sbuf)
                on = nl.ndarray((128, NT, D), dtype=o.dtype, buffer=nl.sbuf)
                for i in range(NT):
                    nisa.dma_copy(dst=qn[:, i, :], src=q[b, i * 128:(i + 1) * 128, h, :])
                    nisa.dma_copy(dst=don[:, i, :], src=do[b, i * 128:(i + 1) * 128, h, :])
                    nisa.dma_copy(dst=on[:, i, :], src=o[b, i * 128:(i + 1) * 128, h, :])
                qt0 = nl.ndarray((128, T), dtype=q.dtype, buffer=nl.sbuf)
                qt1 = nl.ndarray((128, T), dtype=q.dtype, buffer=nl.sbuf)
                dt0 = nl.ndarray((128, T), dtype=do.dtype, buffer=nl.sbuf)
                dt1 = nl.ndarray((128, T), dtype=do.dtype, buffer=nl.sbuf)
                for i in range(NT):
                    b0 = nl.ndarray((128, 128), dtype=q.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=b0, data=qn[:, i, 0:128])
                    nisa.tensor_copy(dst=qt0[:, i * 128:(i + 1) * 128], src=b0)
                    b1 = nl.ndarray((128, 128), dtype=q.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=b1, data=qn[:, i, 128:256])
                    nisa.tensor_copy(dst=qt1[:, i * 128:(i + 1) * 128], src=b1)
                    b2 = nl.ndarray((128, 128), dtype=do.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=b2, data=don[:, i, 0:128])
                    nisa.tensor_copy(dst=dt0[:, i * 128:(i + 1) * 128], src=b2)
                    b3 = nl.ndarray((128, 128), dtype=do.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=b3, data=don[:, i, 128:256])
                    nisa.tensor_copy(dst=dt1[:, i * 128:(i + 1) * 128], src=b3)
                nlse = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=nlse, src=lse.ap(pattern=[[1, 128], [128, NT]], offset=(b * H + h) * T))
                nisa.tensor_scalar(dst=nlse, data=nlse, op0=nl.multiply, operand0=-1.0)
                prod = nl.ndarray((128, NT, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod, data1=don, data2=on, op=nl.multiply)
                dsum = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=dsum, op=nl.add, data=prod, axis=2)
                s_nxt = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=s_nxt, stationary=qt0[:, 0:128], moving=kt0[:, 0:128], accumulate=False)
                nisa.nc_matmul(dst=s_nxt, stationary=qt1[:, 0:128], moving=kt1[:, 0:128], accumulate=True)
                dp_nxt = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=dp_nxt, stationary=dt0[:, 0:128], moving=vt0[:, 0:128], accumulate=False)
                nisa.nc_matmul(dst=dp_nxt, stationary=dt1[:, 0:128], moving=vt1[:, 0:128], accumulate=True)
                for i in range(NT):
                    kc = (i + 1) * 128
                    dq_ps = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.psum)
                    nch = _k_nch(0, kc)
                    for ci in range(nch):
                        c0, c1 = _k_ch(0, kc, ci)
                        w = c1 - c0
                        s_ps = s_nxt
                        dp_cur = dp_nxt
                        ni = i if ci + 1 < nch else i + 1
                        nci = ci + 1 if ci + 1 < nch else 0
                        if ni < NT:
                            n0, n1 = _k_ch(0, (ni + 1) * 128, nci)
                            s_nxt = nl.ndarray((128, n1 - n0), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(dst=s_nxt, stationary=qt0[:, ni * 128:(ni + 1) * 128], moving=kt0[:, n0:n1], accumulate=False)
                            nisa.nc_matmul(dst=s_nxt, stationary=qt1[:, ni * 128:(ni + 1) * 128], moving=kt1[:, n0:n1], accumulate=True)
                            dp_nxt = nl.ndarray((128, n1 - n0), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(dst=dp_nxt, stationary=dt0[:, ni * 128:(ni + 1) * 128], moving=vt0[:, n0:n1], accumulate=False)
                            nisa.nc_matmul(dst=dp_nxt, stationary=dt1[:, ni * 128:(ni + 1) * 128], moving=vt1[:, n0:n1], accumulate=True)
                        p_sb = nl.ndarray((128, w), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb, op=nl.exp, data=s_ps, bias=nlse[:, i:i + 1])
                        nisa.scalar_tensor_tensor(dst=p_sb, data=kposr[:, c0:c1], op0=nl.greater_equal, operand0=dsc[:, i:i + 1],
                                                  op1=nl.multiply, operand1=p_sb)
                        if c1 == kc:
                            nisa.affine_select(dst=p_sb[:, w - 128:w], pattern=[[-1, 128]], channel_multiplier=1, offset=0,
                                               cmp_op=nl.greater_equal, on_true_tile=p_sb[:, w - 128:w], on_false_value=0.0)
                        dp_ps = dp_cur
                        ds_sb = nl.ndarray((128, w), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb, data=dp_ps, op0=nl.subtract, operand0=dsum[:, i:i + 1],
                                                  op1=nl.multiply, operand1=p_sb)
                        for c in range(c0, c1, 128):
                            j = c // 128
                            jb = c - c0
                            tv = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(dst=tv, stationary=p_sb[:, jb:jb + 128], moving=don[:, i, :])
                            nisa.tensor_tensor(dst=dv_acc[:, j, :], data1=dv_acc[:, j, :], data2=tv, op=nl.add)
                            tk = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(dst=tk, stationary=ds_sb[:, jb:jb + 128], moving=qn[:, i, :])
                            nisa.tensor_tensor(dst=dk_acc[:, j, :], data1=dk_acc[:, j, :], data2=tk, op=nl.add)
                            tt = nl.ndarray((128, 128), dtype=q.dtype, buffer=nl.psum)
                            nisa.nc_transpose(dst=tt, data=ds_sb[:, jb:jb + 128])
                            dst_sb = nl.ndarray((128, 128), dtype=q.dtype, buffer=nl.sbuf)
                            nisa.tensor_copy(dst=dst_sb, src=tt)
                            nisa.nc_matmul(dst=dq_ps, stationary=dst_sb, moving=kn[:, j, :], accumulate=(j > 0))
                    dq_sb = nl.ndarray((128, D), dtype=q.dtype, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=dq_sb, src=dq_ps)
                    nisa.dma_copy(dst=dq[b, i * 128:(i + 1) * 128, h, :], src=dq_sb)
            for j in range(NT):
                dk_sb = nl.ndarray((128, D), dtype=k.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=dk_sb, src=dk_acc[:, j, :])
                nisa.dma_copy(dst=dk[b, j * 128:(j + 1) * 128, g, :], src=dk_sb)
                dv_sb = nl.ndarray((128, D), dtype=v.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=dv_sb, src=dv_acc[:, j, :])
                nisa.dma_copy(dst=dv[b, j * 128:(j + 1) * 128, g, :], src=dv_sb)
    return dq, dk, dv
@nki.jit
def _k_mm_tn(dy, x):
    N, O = dy.shape
    K = x.shape[1]
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    OC = O // nc
    ob = pid * OC
    NT = N // 128
    assert OC % 128 == 0 and K % 128 == 0, (O, K)
    dw = nl.ndarray((O, K), dtype=nl.float32, buffer=nl.shared_hbm)
    for og in range((OC + 511) // 512):
        ow = min(512, OC - og * 512)
        NO = ow // 128
        o0 = ob + og * 512
        for kg in range((K + 1023) // 1024):
            kw = min(1024, K - kg * 1024)
            NK = (kw + 511) // 512
            k0 = kg * 1024
            acc = nl.ndarray((128, NO * NK, 512), dtype=nl.float32, buffer=nl.psum)
            for t in range(NT):
                dyt = nl.ndarray((128, ow), dtype=dy.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=dyt, src=dy[t * 128:(t + 1) * 128, o0:o0 + ow])
                xt = nl.ndarray((128, kw), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=xt, src=x[t * 128:(t + 1) * 128, k0:k0 + kw])
                for oi in range(NO):
                    for ki in range(NK):
                        sw = min(512, kw - ki * 512)
                        nisa.nc_matmul(dst=acc[:, oi * NK + ki, :sw], stationary=dyt[:, oi * 128:(oi + 1) * 128],
                                       moving=xt[:, ki * 512:ki * 512 + sw], accumulate=t > 0)
            for oi in range(NO):
                res = nl.ndarray((128, kw), dtype=nl.float32, buffer=nl.sbuf)
                for ki in range(NK):
                    sw = min(512, kw - ki * 512)
                    nisa.tensor_copy(dst=res[:, ki * 512:ki * 512 + sw], src=acc[:, oi * NK + ki, :sw])
                r0 = o0 + oi * 128
                nisa.dma_copy(dst=dw[r0:r0 + 128, k0:k0 + kw], src=res)
    return dw
@nki.jit
def _k_mm_tn_acc(dy, x, prev):
    N, O = dy.shape
    K = x.shape[1]
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    OC = O // nc
    ob = pid * OC
    NT = N // 128
    assert OC % 128 == 0 and K % 128 == 0, (O, K)
    dw = nl.ndarray((O, K), dtype=nl.float32, buffer=nl.shared_hbm)
    for og in range((OC + 511) // 512):
        ow = min(512, OC - og * 512)
        NO = ow // 128
        o0 = ob + og * 512
        for kg in range((K + 1023) // 1024):
            kw = min(1024, K - kg * 1024)
            NK = (kw + 511) // 512
            k0 = kg * 1024
            acc = nl.ndarray((128, NO * NK, 512), dtype=nl.float32, buffer=nl.psum)
            pv = nl.ndarray((128, NO, kw), dtype=nl.float32, buffer=nl.sbuf)
            for oi in range(NO):
                nisa.dma_copy(dst=pv[:, oi, :], src=prev[o0 + oi * 128:o0 + (oi + 1) * 128, k0:k0 + kw])
            for t in range(NT):
                dyt = nl.ndarray((128, ow), dtype=dy.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=dyt, src=dy[t * 128:(t + 1) * 128, o0:o0 + ow])
                xt = nl.ndarray((128, kw), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=xt, src=x[t * 128:(t + 1) * 128, k0:k0 + kw])
                for oi in range(NO):
                    for ki in range(NK):
                        sw = min(512, kw - ki * 512)
                        nisa.nc_matmul(dst=acc[:, oi * NK + ki, :sw], stationary=dyt[:, oi * 128:(oi + 1) * 128],
                                       moving=xt[:, ki * 512:ki * 512 + sw], accumulate=t > 0)
            for oi in range(NO):
                r0 = o0 + oi * 128
                res = nl.ndarray((128, kw), dtype=nl.float32, buffer=nl.sbuf)
                for ki in range(NK):
                    sw = min(512, kw - ki * 512)
                    nisa.tensor_tensor(dst=res[:, ki * 512:ki * 512 + sw], data1=pv[:, oi, ki * 512:ki * 512 + sw],
                                       data2=acc[:, oi * NK + ki, :sw], op=nl.add)
                nisa.dma_copy(dst=dw[r0:r0 + 128, k0:k0 + kw], src=res)
    return dw
@nki.jit
def _k_mm_nt(x, w):
    N, K = x.shape
    O = w.shape[0]
    KC = K // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    y = nl.ndarray((N, O), dtype=x.dtype, buffer=nl.shared_hbm)
    wt = nl.ndarray((128, KC, O), dtype=w.dtype, buffer=nl.sbuf)
    for oc in range(O // 128):
        wrow = nl.ndarray((128, K), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wrow, src=w[oc * 128:(oc + 1) * 128, :])
        for kc in range(KC):
            tp = nl.ndarray((128, 128), dtype=w.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=wrow[:, kc * 128:(kc + 1) * 128])
            nisa.tensor_copy(dst=wt[:, kc, oc * 128:(oc + 1) * 128], src=tp)
    for ti in range(NTC):
        t = pid * NTC + ti
        xr = nl.ndarray((128, K), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xr, src=x[t * 128:(t + 1) * 128, :])
        xt = nl.ndarray((128, KC, 128), dtype=x.dtype, buffer=nl.sbuf)
        for kc in range(KC):
            tp = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xr[:, kc * 128:(kc + 1) * 128])
            nisa.tensor_copy(dst=xt[:, kc, :], src=tp)
        yr = nl.ndarray((128, O), dtype=x.dtype, buffer=nl.sbuf)
        for og in range(O // 512):
            ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
            for kc in range(KC):
                nisa.nc_matmul(dst=ps, stationary=xt[:, kc, :], moving=wt[:, kc, og * 512:(og + 1) * 512],
                               accumulate=kc > 0)
            nisa.tensor_copy(dst=yr[:, og * 512:(og + 1) * 512], src=ps)
        nisa.dma_copy(dst=y[t * 128:(t + 1) * 128, :], src=yr)
    return y
@nki.jit
def _k_mm_nn(dy, w):
    N, O = dy.shape
    K = w.shape[1]
    OC = O // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    dx = nl.ndarray((N, K), dtype=dy.dtype, buffer=nl.shared_hbm)
    wn = nl.ndarray((128, OC, K), dtype=w.dtype, buffer=nl.sbuf)
    for oc in range(OC):
        nisa.dma_copy(dst=wn[:, oc, :], src=w[oc * 128:(oc + 1) * 128, :])
    for ti in range(NTC):
        t = pid * NTC + ti
        dr = nl.ndarray((128, O), dtype=dy.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=dr, src=dy[t * 128:(t + 1) * 128, :])
        dt = nl.ndarray((128, OC, 128), dtype=dy.dtype, buffer=nl.sbuf)
        for oc in range(OC):
            tp = nl.ndarray((128, 128), dtype=dy.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=dr[:, oc * 128:(oc + 1) * 128])
            nisa.tensor_copy(dst=dt[:, oc, :], src=tp)
        xr = nl.ndarray((128, K), dtype=dy.dtype, buffer=nl.sbuf)
        for kg in range(K // 512):
            ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
            for oc in range(OC):
                nisa.nc_matmul(dst=ps, stationary=dt[:, oc, :], moving=wn[:, oc, kg * 512:(kg + 1) * 512],
                               accumulate=oc > 0)
            nisa.tensor_copy(dst=xr[:, kg * 512:(kg + 1) * 512], src=ps)
        nisa.dma_copy(dst=dx[t * 128:(t + 1) * 128, :], src=xr)
    return dx
@nki.jit
def _k_mm_nn_stream(dy, w):
    N, O = dy.shape
    K = w.shape[1]
    OW = 1024
    OCW = OW // 128
    KG = (K + 511) // 512
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    assert O % OW == 0 and K % 128 == 0, (O, K)
    dx = nl.ndarray((N, K), dtype=dy.dtype, buffer=nl.shared_hbm)
    acc = nl.ndarray((128, NTC, K), dtype=nl.float32, buffer=nl.sbuf)
    for oq in range(O // OW):
        o0 = oq * OW
        wn = nl.ndarray((128, OCW, K), dtype=w.dtype, buffer=nl.sbuf)
        for oc in range(OCW):
            nisa.dma_copy(dst=wn[:, oc, :], src=w[o0 + oc * 128:o0 + (oc + 1) * 128, :])
        for ti in range(NTC):
            t = pid * NTC + ti
            dr = nl.ndarray((128, OW), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=dr, src=dy[t * 128:(t + 1) * 128, o0:o0 + OW])
            dt = nl.ndarray((128, OCW, 128), dtype=dy.dtype, buffer=nl.sbuf)
            for oc in range(OCW):
                tp = nl.ndarray((128, 128), dtype=dy.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp, data=dr[:, oc * 128:(oc + 1) * 128])
                nisa.tensor_copy(dst=dt[:, oc, :], src=tp)
            for kg in range(KG):
                kw = min(512, K - kg * 512)
                ps = nl.ndarray((128, kw), dtype=nl.float32, buffer=nl.psum)
                for oc in range(OCW):
                    nisa.nc_matmul(dst=ps, stationary=dt[:, oc, :], moving=wn[:, oc, kg * 512:kg * 512 + kw],
                                   accumulate=oc > 0)
                a = acc[:, ti, kg * 512:kg * 512 + kw]
                if oq == 0:
                    nisa.tensor_copy(dst=a, src=ps)
                else:
                    nisa.tensor_tensor(dst=a, data1=a, data2=ps, op=nl.add)
    for ti in range(NTC):
        t = pid * NTC + ti
        xr = nl.ndarray((128, K), dtype=dy.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xr, src=acc[:, ti, :])
        nisa.dma_copy(dst=dx[t * 128:(t + 1) * 128, :], src=xr)
    return dx
@nki.jit
def _k_mlp_fwd(x, w1, w2):
    N, C = x.shape
    H = w1.shape[0]
    CC = C // 128
    HW = min(H, 1024)
    HWC = HW // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    TG = min(NTC, 8)
    assert H % HW == 0 and NTC % TG == 0 and C % 512 == 0, (N, C, H)
    y = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    a_out = nl.ndarray((N, H), dtype=x.dtype, buffer=nl.shared_hbm)
    for tg in range(NTC // TG):
        xt = nl.ndarray((128, TG, CC, 128), dtype=x.dtype, buffer=nl.sbuf)
        for tj in range(TG):
            r0 = (pid * NTC + tg * TG + tj) * 128
            xr = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=xr, src=x[r0:r0 + 128, :])
            for i_ in range(CC):
                tp_ = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp_, data=xr[:, i_ * 128:(i_ + 1) * 128])
                nisa.tensor_copy(dst=xt[:, tj, i_, :], src=tp_)
        yacc = nl.ndarray((128, TG, C), dtype=nl.float32, buffer=nl.sbuf)
        for hq in range(H // HW):
            h0 = hq * HW
            w1t = nl.ndarray((128, CC, HW), dtype=w1.dtype, buffer=nl.sbuf)
            for hc in range(HWC):
                wr = nl.ndarray((128, C), dtype=w1.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=wr, src=w1[h0 + hc * 128:h0 + (hc + 1) * 128, :])
                for cc in range(CC):
                    tp = nl.ndarray((128, 128), dtype=w1.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=wr[:, cc * 128:(cc + 1) * 128])
                    nisa.tensor_copy(dst=w1t[:, cc, hc * 128:(hc + 1) * 128], src=tp)
            w2t = nl.ndarray((128, HWC, C), dtype=w2.dtype, buffer=nl.sbuf)
            for oc in range(CC):
                wr2 = nl.ndarray((128, HW), dtype=w2.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=wr2, src=w2[oc * 128:(oc + 1) * 128, h0:h0 + HW])
                for hc in range(HWC):
                    tp = nl.ndarray((128, 128), dtype=w2.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=wr2[:, hc * 128:(hc + 1) * 128])
                    nisa.tensor_copy(dst=w2t[:, hc, oc * 128:(oc + 1) * 128], src=tp)
            for tj in range(TG):
                r0 = (pid * NTC + tg * TG + tj) * 128
                a = nl.ndarray((128, HW), dtype=x.dtype, buffer=nl.sbuf)
                HG = HW // 512
                ps = nl.ndarray((128, HG, 512), dtype=nl.float32, buffer=nl.psum)
                for cc in range(CC):
                    for hg in range(HG):
                        nisa.nc_matmul(dst=ps[:, hg, :], stationary=xt[:, tj, cc, :],
                                       moving=w1t[:, cc, hg * 512:(hg + 1) * 512], accumulate=cc > 0)
                for hg in range(HG):
                    r = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=r, op=nl.relu, data=ps[:, hg, :])
                    nisa.activation(dst=a[:, hg * 512:(hg + 1) * 512], op=nl.square, data=r)
                nisa.dma_copy(dst=a_out[r0:r0 + 128, h0:h0 + HW], src=a)
                at = nl.ndarray((128, HWC, 128), dtype=x.dtype, buffer=nl.sbuf)
                for i_ in range(HWC):
                    tp_ = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp_, data=a[:, i_ * 128:(i_ + 1) * 128])
                    nisa.tensor_copy(dst=at[:, i_, :], src=tp_)
                OG = C // 512
                ps2 = nl.ndarray((128, OG, 512), dtype=nl.float32, buffer=nl.psum)
                for hc in range(HWC):
                    for og in range(OG):
                        nisa.nc_matmul(dst=ps2[:, og, :], stationary=at[:, hc, :],
                                       moving=w2t[:, hc, og * 512:(og + 1) * 512], accumulate=hc > 0)
                for og in range(OG):
                    acc = yacc[:, tj, og * 512:(og + 1) * 512]
                    if hq == 0:
                        nisa.tensor_copy(dst=acc, src=ps2[:, og, :])
                    else:
                        nisa.tensor_tensor(dst=acc, data1=acc, data2=ps2[:, og, :], op=nl.add)
        for tj in range(TG):
            r0 = (pid * NTC + tg * TG + tj) * 128
            yr = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=yr, src=yacc[:, tj, :])
            nisa.dma_copy(dst=y[r0:r0 + 128, :], src=yr)
    return y, a_out
@nki.jit
def _k_mlp_fwd_pk(x, w1p, w2p):
    N, C = x.shape
    H = w1p.shape[1]
    CC = C // 128
    HW = min(H, 1024)
    HWC = HW // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    TG = min(NTC, 8)
    TW = TG * 128
    MB = 512 if TW % 512 == 0 else (256 if TW % 256 == 0 else 128)
    NB = TW // MB
    assert H % HW == 0 and NTC % TG == 0 and C % 512 == 0, (N, C, H)
    y = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    a_out = nl.ndarray((N, H), dtype=x.dtype, buffer=nl.shared_hbm)
    for tg in range(NTC // TG):
        t0 = (pid * NTC + tg * TG) * 128
        xt = nl.ndarray((128, CC, TW), dtype=x.dtype, buffer=nl.sbuf)
        for tj in range(TG):
            xr = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=xr, src=x[t0 + tj * 128:t0 + (tj + 1) * 128, :])
            for i_ in range(CC):
                tp_ = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp_, data=xr[:, i_ * 128:(i_ + 1) * 128])
                nisa.tensor_copy(dst=xt[:, i_, tj * 128:(tj + 1) * 128], src=tp_)
        yacc = nl.ndarray((128, TG, C), dtype=nl.float32, buffer=nl.sbuf)
        for hq in range(H // HW):
            h0 = hq * HW
            w1t = nl.ndarray((128, CC, HW), dtype=w1p.dtype, buffer=nl.sbuf)
            for cc in range(CC):
                nisa.dma_copy(dst=w1t[:, cc, :], src=w1p[cc * 128:(cc + 1) * 128, h0:h0 + HW])
            w2t = nl.ndarray((128, HWC, C), dtype=w2p.dtype, buffer=nl.sbuf)
            for hc in range(HWC):
                nisa.dma_copy(dst=w2t[:, hc, :], src=w2p[h0 + hc * 128:h0 + (hc + 1) * 128, :])
            at = nl.ndarray((128, HWC, TW), dtype=x.dtype, buffer=nl.sbuf)
            for hc in range(HWC):
                ps = nl.ndarray((128, NB, MB), dtype=nl.float32, buffer=nl.psum)
                for cc in range(CC):
                    for b in range(NB):
                        nisa.nc_matmul(dst=ps[:, b, :], stationary=w1t[:, cc, hc * 128:(hc + 1) * 128],
                                       moving=xt[:, cc, b * MB:(b + 1) * MB], accumulate=cc > 0)
                for b in range(NB):
                    r = nl.ndarray((128, MB), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=r, op=nl.relu, data=ps[:, b, :])
                    nisa.activation(dst=at[:, hc, b * MB:(b + 1) * MB], op=nl.square, data=r)
            for tj in range(TG):
                asb = nl.ndarray((128, HW), dtype=x.dtype, buffer=nl.sbuf)
                for hc in range(HWC):
                    tp_ = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp_, data=at[:, hc, tj * 128:(tj + 1) * 128])
                    nisa.tensor_copy(dst=asb[:, hc * 128:(hc + 1) * 128], src=tp_)
                nisa.dma_copy(dst=a_out[t0 + tj * 128:t0 + (tj + 1) * 128, h0:h0 + HW], src=asb)
            OG = C // 512
            for tj in range(TG):
                ps2 = nl.ndarray((128, OG, 512), dtype=nl.float32, buffer=nl.psum)
                for hc in range(HWC):
                    for og in range(OG):
                        nisa.nc_matmul(dst=ps2[:, og, :], stationary=at[:, hc, tj * 128:(tj + 1) * 128],
                                       moving=w2t[:, hc, og * 512:(og + 1) * 512], accumulate=hc > 0)
                for og in range(OG):
                    acc = yacc[:, tj, og * 512:(og + 1) * 512]
                    if hq == 0:
                        nisa.tensor_copy(dst=acc, src=ps2[:, og, :])
                    else:
                        nisa.tensor_tensor(dst=acc, data1=acc, data2=ps2[:, og, :], op=nl.add)
        for tj in range(TG):
            yr = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=yr, src=yacc[:, tj, :])
            nisa.dma_copy(dst=y[t0 + tj * 128:t0 + (tj + 1) * 128, :], src=yr)
    return y, a_out
@nki.jit
def _k_mlp_bwd_in(dy, a, w1, w2, idx):
    N, C = dy.shape
    H = w1.shape[0]
    CC = C // 128
    HW = min(H, 1024)
    HWC = HW // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    TG = min(NTC, 8)
    TW = TG * 128
    MB = 512 if TW % 512 == 0 else (256 if TW % 256 == 0 else 128)
    NB = TW // MB
    assert H % HW == 0 and NTC % TG == 0 and C % 512 == 0, (N, C, H)
    dx = nl.ndarray((N, C), dtype=dy.dtype, buffer=nl.shared_hbm)
    dh_out = nl.ndarray((N, H), dtype=dy.dtype, buffer=nl.shared_hbm)
    for tg in range(NTC // TG):
        t0 = (pid * NTC + tg * TG) * 128
        dt = nl.ndarray((128, CC, TW), dtype=dy.dtype, buffer=nl.sbuf)
        for tj in range(TG):
            dr = nl.ndarray((128, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=dr, src=dy[t0 + tj * 128:t0 + (tj + 1) * 128, :])
            for i_ in range(CC):
                tp_ = nl.ndarray((128, 128), dtype=dy.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp_, data=dr[:, i_ * 128:(i_ + 1) * 128])
                nisa.tensor_copy(dst=dt[:, i_, tj * 128:(tj + 1) * 128], src=tp_)
        dxacc = nl.ndarray((128, TG, C), dtype=nl.float32, buffer=nl.sbuf)
        for hq in range(H // HW):
            h0 = hq * HW
            w2n = nl.ndarray((128, CC, HW), dtype=w2.dtype, buffer=nl.sbuf)
            for cc in range(CC):
                nisa.dma_copy(dst=w2n[:, cc, :], src=w2[cc * 128:(cc + 1) * 128, h0:h0 + HW])
            w1n = nl.ndarray((128, HWC, C), dtype=w1.dtype, buffer=nl.sbuf)
            for hc in range(HWC):
                nisa.dma_copy(dst=w1n[:, hc, :], src=w1[h0 + hc * 128:h0 + (hc + 1) * 128, :])
            atl = nl.ndarray((128, 1, HWC, TW), dtype=a.dtype, buffer=nl.sbuf)
            for tj in range(TG):
                ids = nl.ndarray((128, 1), dtype=nl.uint32, buffer=nl.sbuf)
                nisa.dma_copy(dst=ids, src=idx[t0 + tj * 128:t0 + (tj + 1) * 128, :])
                nisa.dma_transpose(dst=atl[:, :, :, tj * 128:(tj + 1) * 128],
                                   src=a.ap(pattern=[[H, 128], [1, 1], [128, HWC], [1, 128]], offset=h0,
                                            vector_offset=ids, indirect_dim=0),
                                   axes=(3, 1, 2, 0), dge_mode=nisa.dge_mode.swdge)
            dht = nl.ndarray((128, HWC, TW), dtype=dy.dtype, buffer=nl.sbuf)
            for hc in range(HWC):
                ps = nl.ndarray((128, NB, MB), dtype=nl.float32, buffer=nl.psum)
                for cc in range(CC):
                    for b in range(NB):
                        nisa.nc_matmul(dst=ps[:, b, :], stationary=w2n[:, cc, hc * 128:(hc + 1) * 128],
                                       moving=dt[:, cc, b * MB:(b + 1) * MB], accumulate=cc > 0)
                for b in range(NB):
                    sq = nl.ndarray((128, MB), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.sqrt, data=atl[:, 0, hc, b * MB:(b + 1) * MB], scale=4.0)
                    nisa.tensor_tensor(dst=dht[:, hc, b * MB:(b + 1) * MB], data1=ps[:, b, :], data2=sq, op=nl.multiply)
            for tj in range(TG):
                dsb = nl.ndarray((128, HW), dtype=dy.dtype, buffer=nl.sbuf)
                for hc in range(HWC):
                    tp_ = nl.ndarray((128, 128), dtype=dy.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp_, data=dht[:, hc, tj * 128:(tj + 1) * 128])
                    nisa.tensor_copy(dst=dsb[:, hc * 128:(hc + 1) * 128], src=tp_)
                nisa.dma_copy(dst=dh_out[t0 + tj * 128:t0 + (tj + 1) * 128, h0:h0 + HW], src=dsb)
            OG = C // 512
            for tj in range(TG):
                ps2 = nl.ndarray((128, OG, 512), dtype=nl.float32, buffer=nl.psum)
                for hc in range(HWC):
                    for og in range(OG):
                        nisa.nc_matmul(dst=ps2[:, og, :], stationary=dht[:, hc, tj * 128:(tj + 1) * 128],
                                       moving=w1n[:, hc, og * 512:(og + 1) * 512], accumulate=hc > 0)
                for og in range(OG):
                    acc = dxacc[:, tj, og * 512:(og + 1) * 512]
                    if hq == 0:
                        nisa.tensor_copy(dst=acc, src=ps2[:, og, :])
                    else:
                        nisa.tensor_tensor(dst=acc, data1=acc, data2=ps2[:, og, :], op=nl.add)
        for tj in range(TG):
            xr = nl.ndarray((128, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=xr, src=dxacc[:, tj, :])
            nisa.dma_copy(dst=dx[t0 + tj * 128:t0 + (tj + 1) * 128, :], src=xr)
    return dx, dh_out
_F8_Q = 224.0
_F8_TINY = 1.0e-30
def _k_f8_scale(pp, ones_row, pre=None):
    tp = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=tp, data=pp)
    m1 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=m1, op=nl.max, data=tp, axis=(1,))
    bc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=bc, stationary=ones_row, moving=m1)
    am = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    if pre is not None:
        t = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t, data1=bc, data2=pre, op=nl.multiply)
        t2 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t2, data1=t, data2=t, op=nl.multiply)
        nisa.tensor_scalar(dst=am, data=t2, op0=nl.maximum, operand0=_F8_TINY)
    else:
        nisa.tensor_scalar(dst=am, data=bc, op0=nl.maximum, operand0=_F8_TINY)
    rc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rc, data=am)
    s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=s, data=rc, op0=nl.multiply, operand0=_F8_Q)
    d = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=d, data=am, op0=nl.multiply, operand0=1.0 / _F8_Q)
    return s, d
@nki.jit
def _k_f8_quant(w, s):
    R, K = w.shape
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    RT = R // 128 // nc
    assert R % (128 * nc) == 0, (R, K)
    q = nl.ndarray((R, K), dtype=nl.uint8, buffer=nl.shared_hbm)
    qv = q.view(nl.float8_e4m3)
    ssb = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ssb, src=s[0:128, 0:1])
    for i in range(RT):
        r0 = (pid * RT + i) * 128
        wr = nl.ndarray((128, K), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wr, src=w[r0:r0 + 128, :])
        qr = nl.ndarray((128, K), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        nisa.activation(dst=qr, op=nl.copy, data=wr, scale=ssb)
        nisa.dma_copy(dst=qv[r0:r0 + 128, :], src=qr)
    return q
def _k_f8_fwd_first(hq, x, w1v, w2v, xq, d1, CC, HW, HWC, TW, NB, MB, C, amt=None):
    h0 = hq * HW
    w1t = nl.ndarray((128, CC, HW), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    for cc in range(CC):
        nisa.dma_copy(dst=w1t[:, cc, :], src=w1v[cc * 128:(cc + 1) * 128, h0:h0 + HW])
    w2t = nl.ndarray((128, HWC, C), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    for hc in range(HWC):
        nisa.dma_copy(dst=w2t[:, hc, :], src=w2v[h0 + hc * 128:h0 + (hc + 1) * 128, :])
    at = nl.ndarray((128, HWC, TW), dtype=x.dtype, buffer=nl.sbuf)
    rmx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    if amt is not None:
        HH = HWC // 2
        prt = nl.ndarray((128, 2, HH * NB), dtype=nl.float32, buffer=nl.sbuf)
    for hc in range(HWC):
        ps = nl.ndarray((128, NB, MB), dtype=nl.float32, buffer=nl.psum)
        for kp in range(CC // 2):
            for b in range(NB):
                nisa.nc_matmul(dst=ps[:, b, :], stationary=w1t[:, 2 * kp:2 * kp + 2, hc * 128:(hc + 1) * 128],
                               moving=xq[:, 2 * kp:2 * kp + 2, b * MB:(b + 1) * MB],
                               perf_mode=nisa.matmul_perf_mode.double_row, accumulate=kp > 0)
        for b in range(NB):
            r = nl.ndarray((128, MB), dtype=nl.float32, buffer=nl.sbuf)
            if amt is not None:
                k_ = (hc % HH) * NB + b
                nisa.tensor_scalar_reduce(dst=r, data=ps[:, b, :], op0=nl.maximum, operand0=0.0, reduce_op=nl.maximum,
                                          reduce_res=prt[:, hc // HH, k_:k_ + 1])
                nisa.activation(dst=at[:, hc, b * MB:(b + 1) * MB], op=nl.square, data=r, scale=d1)
            else:
                pr = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar_reduce(dst=r, data=ps[:, b, :], op0=nl.maximum, operand0=0.0, reduce_op=nl.maximum,
                                          reduce_res=pr)
                nisa.activation(dst=at[:, hc, b * MB:(b + 1) * MB], op=nl.square, data=r, scale=d1)
                if hc == 0 and b == 0:
                    nisa.tensor_copy(dst=rmx, src=pr)
                else:
                    nisa.tensor_tensor(dst=rmx, data1=rmx, data2=pr, op=nl.maximum)
    if amt is not None:
        nisa.tensor_reduce(dst=amt[:, 2 * hq:2 * hq + 2], op=nl.max, data=prt, axis=(2,))
        nisa.tensor_reduce(dst=rmx, op=nl.max, data=amt[:, 2 * hq:2 * hq + 2], axis=(1,))
    return at, rmx, w2t
def _k_f8_fwd_second(hq, at, rmx, w2t, x, a_out, yacc, ones_row, d1, w2d, t0, HW, HWC, TG, TW, OG):
    h0 = hq * HW
    sa, das = _k_f8_scale(rmx, ones_row, pre=d1)
    aq = nl.ndarray((128, HWC, TW), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.activation(dst=aq, op=nl.copy, data=at, scale=sa)
    d2 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=d2, data1=das, data2=w2d, op=nl.multiply)
    for tj in range(TG):
        asb = nl.ndarray((128, HW), dtype=x.dtype, buffer=nl.sbuf)
        for hc in range(HWC):
            tp_ = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp_, data=at[:, hc, tj * 128:(tj + 1) * 128])
            nisa.tensor_copy(dst=asb[:, hc * 128:(hc + 1) * 128], src=tp_)
        nisa.dma_copy(dst=a_out[t0 + tj * 128:t0 + (tj + 1) * 128, h0:h0 + HW], src=asb)
    for tj in range(TG):
        ps2 = nl.ndarray((128, OG, 512), dtype=nl.float32, buffer=nl.psum)
        for hp in range(HWC // 2):
            for og in range(OG):
                nisa.nc_matmul(dst=ps2[:, og, :], stationary=aq[:, 2 * hp:2 * hp + 2, tj * 128:(tj + 1) * 128],
                               moving=w2t[:, 2 * hp:2 * hp + 2, og * 512:(og + 1) * 512],
                               perf_mode=nisa.matmul_perf_mode.double_row, accumulate=hp > 0)
        for og in range(OG):
            acc = yacc[:, tj, og * 512:(og + 1) * 512]
            if hq == 0:
                nisa.tensor_scalar(dst=acc, data=ps2[:, og, :], op0=nl.multiply, operand0=d2)
            else:
                nisa.scalar_tensor_tensor(dst=acc, data=ps2[:, og, :], op0=nl.multiply, operand0=d2, op1=nl.add,
                                          operand1=acc)
@nki.jit
def _k_mlp_fwd_f8(x, w1q, w2q, wsc):
    N, C = x.shape
    H = w1q.shape[1]
    CC = C // 128
    HW = min(H, 1024)
    HWC = HW // 128
    NHQ = H // HW
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    TG = min(NTC, 8)
    TW = TG * 128
    MB = 512 if TW % 512 == 0 else (256 if TW % 256 == 0 else 128)
    NB = TW // MB
    OG = C // 512
    assert H % HW == 0 and NTC % TG == 0 and C % 512 == 0 and CC % 2 == 0 and HWC % 2 == 0, (N, C, H)
    w1v = w1q.view(nl.float8_e4m3)
    w2v = w2q.view(nl.float8_e4m3)
    y = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    a_out = nl.ndarray((N, H), dtype=x.dtype, buffer=nl.shared_hbm)
    ones_row = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    wsb = nl.ndarray((128, 4), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wsb, src=wsc[0:128, 0:4])
    for tg in range(NTC // TG):
        t0 = (pid * NTC + tg * TG) * 128
        xt = nl.ndarray((128, CC, TW), dtype=x.dtype, buffer=nl.sbuf)
        xmx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        for tj in range(TG):
            xr = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=xr, src=x[t0 + tj * 128:t0 + (tj + 1) * 128, :])
            xj = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
            pp = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=xj, data=xr, op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=pp)
            if tj == 0:
                nisa.tensor_copy(dst=xmx, src=pp)
            else:
                nisa.tensor_tensor(dst=xmx, data1=xmx, data2=pp, op=nl.maximum)
            for i_ in range(CC):
                tp_ = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp_, data=xr[:, i_ * 128:(i_ + 1) * 128])
                nisa.tensor_copy(dst=xt[:, i_, tj * 128:(tj + 1) * 128], src=tp_)
        sx, dxs = _k_f8_scale(xmx, ones_row)
        xq = nl.ndarray((128, CC, TW), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        nisa.activation(dst=xq, op=nl.copy, data=xt, scale=sx)
        d1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=d1, data1=dxs, data2=wsb[:, 1:2], op=nl.multiply)
        yacc = nl.ndarray((128, TG, C), dtype=nl.float32, buffer=nl.sbuf)
        at, rmx, w2t = _k_f8_fwd_first(0, x, w1v, w2v, xq, d1, CC, HW, HWC, TW, NB, MB, C)
        for hq in range(NHQ):
            c_at, c_rmx, c_w2t = at, rmx, w2t
            if hq + 1 < NHQ:
                at, rmx, w2t = _k_f8_fwd_first(hq + 1, x, w1v, w2v, xq, d1, CC, HW, HWC, TW, NB, MB, C)
            _k_f8_fwd_second(hq, c_at, c_rmx, c_w2t, x, a_out, yacc, ones_row, d1, wsb[:, 3:4], t0, HW, HWC, TG, TW, OG)
        for tj in range(TG):
            yr = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=yr, src=yacc[:, tj, :])
            nisa.dma_copy(dst=y[t0 + tj * 128:t0 + (tj + 1) * 128, :], src=yr)
    return y, a_out
@nki.jit
def _k_mlp_bwd_in_f8(dy, a, w1q, w2q, wsc, idx):
    N, C = dy.shape
    H = w1q.shape[0]
    CC = C // 128
    HW = min(H, 1024)
    HWC = HW // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    TG = min(NTC, 8)
    TW = TG * 128
    MB = 512 if TW % 512 == 0 else (256 if TW % 256 == 0 else 128)
    NB = TW // MB
    assert H % HW == 0 and NTC % TG == 0 and C % 512 == 0 and CC % 2 == 0 and HWC % 2 == 0, (N, C, H)
    w1v = w1q.view(nl.float8_e4m3)
    w2v = w2q.view(nl.float8_e4m3)
    dx = nl.ndarray((N, C), dtype=dy.dtype, buffer=nl.shared_hbm)
    dh_out = nl.ndarray((N, H), dtype=dy.dtype, buffer=nl.shared_hbm)
    ones_row = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    wsb = nl.ndarray((128, 4), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wsb, src=wsc[0:128, 0:4])
    for tg in range(NTC // TG):
        t0 = (pid * NTC + tg * TG) * 128
        dt = nl.ndarray((128, CC, TW), dtype=dy.dtype, buffer=nl.sbuf)
        gmx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        for tj in range(TG):
            dr = nl.ndarray((128, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=dr, src=dy[t0 + tj * 128:t0 + (tj + 1) * 128, :])
            dj = nl.ndarray((128, C), dtype=dy.dtype, buffer=nl.sbuf)
            pp = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=dj, data=dr, op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=pp)
            if tj == 0:
                nisa.tensor_copy(dst=gmx, src=pp)
            else:
                nisa.tensor_tensor(dst=gmx, data1=gmx, data2=pp, op=nl.maximum)
            for i_ in range(CC):
                tp_ = nl.ndarray((128, 128), dtype=dy.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp_, data=dr[:, i_ * 128:(i_ + 1) * 128])
                nisa.tensor_copy(dst=dt[:, i_, tj * 128:(tj + 1) * 128], src=tp_)
        sg, dgs = _k_f8_scale(gmx, ones_row)
        dq = nl.ndarray((128, CC, TW), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        nisa.activation(dst=dq, op=nl.copy, data=dt, scale=sg)
        e1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=e1, data1=dgs, data2=wsb[:, 3:4], op=nl.multiply)
        dxacc = nl.ndarray((128, TG, C), dtype=nl.float32, buffer=nl.sbuf)
        for hq in range(H // HW):
            h0 = hq * HW
            w2n = nl.ndarray((128, CC, HW), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            for cc in range(CC):
                nisa.dma_copy(dst=w2n[:, cc, :], src=w2v[cc * 128:(cc + 1) * 128, h0:h0 + HW])
            w1n = nl.ndarray((128, HWC, C), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            for hc in range(HWC):
                nisa.dma_copy(dst=w1n[:, hc, :], src=w1v[h0 + hc * 128:h0 + (hc + 1) * 128, :])
            atl = nl.ndarray((128, 1, HWC, TW), dtype=a.dtype, buffer=nl.sbuf)
            for tj in range(TG):
                ids = nl.ndarray((128, 1), dtype=nl.uint32, buffer=nl.sbuf)
                nisa.dma_copy(dst=ids, src=idx[t0 + tj * 128:t0 + (tj + 1) * 128, :])
                nisa.dma_transpose(dst=atl[:, :, :, tj * 128:(tj + 1) * 128],
                                   src=a.ap(pattern=[[H, 128], [1, 1], [128, HWC], [1, 128]], offset=h0,
                                            vector_offset=ids, indirect_dim=0),
                                   axes=(3, 1, 2, 0), dge_mode=nisa.dge_mode.swdge)
            dht = nl.ndarray((128, HWC, TW), dtype=dy.dtype, buffer=nl.sbuf)
            hmx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            for hc in range(HWC):
                ps = nl.ndarray((128, NB, MB), dtype=nl.float32, buffer=nl.psum)
                for kp in range(CC // 2):
                    for b in range(NB):
                        nisa.nc_matmul(dst=ps[:, b, :], stationary=w2n[:, 2 * kp:2 * kp + 2, hc * 128:(hc + 1) * 128],
                                       moving=dq[:, 2 * kp:2 * kp + 2, b * MB:(b + 1) * MB],
                                       perf_mode=nisa.matmul_perf_mode.double_row, accumulate=kp > 0)
                for b in range(NB):
                    sq = nl.ndarray((128, MB), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.sqrt, data=atl[:, 0, hc, b * MB:(b + 1) * MB], scale=4.0)
                    nisa.scalar_tensor_tensor(dst=dht[:, hc, b * MB:(b + 1) * MB], data=ps[:, b, :], op0=nl.multiply,
                                              operand0=e1, op1=nl.multiply, operand1=sq)
                hj = nl.ndarray((128, TW), dtype=dy.dtype, buffer=nl.sbuf)
                pp = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar_reduce(dst=hj, data=dht[:, hc, :], op0=nl.abs, operand0=0.0, reduce_op=nl.maximum,
                                          reduce_res=pp)
                if hc == 0:
                    nisa.tensor_copy(dst=hmx, src=pp)
                else:
                    nisa.tensor_tensor(dst=hmx, data1=hmx, data2=pp, op=nl.maximum)
            sh, dhs = _k_f8_scale(hmx, ones_row)
            hq8 = nl.ndarray((128, HWC, TW), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            nisa.activation(dst=hq8, op=nl.copy, data=dht, scale=sh)
            e2 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=e2, data1=dhs, data2=wsb[:, 1:2], op=nl.multiply)
            for tj in range(TG):
                dsb = nl.ndarray((128, HW), dtype=dy.dtype, buffer=nl.sbuf)
                for hc in range(HWC):
                    tp_ = nl.ndarray((128, 128), dtype=dy.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp_, data=dht[:, hc, tj * 128:(tj + 1) * 128])
                    nisa.tensor_copy(dst=dsb[:, hc * 128:(hc + 1) * 128], src=tp_)
                nisa.dma_copy(dst=dh_out[t0 + tj * 128:t0 + (tj + 1) * 128, h0:h0 + HW], src=dsb)
            OG = C // 512
            for tj in range(TG):
                ps2 = nl.ndarray((128, OG, 512), dtype=nl.float32, buffer=nl.psum)
                for hp in range(HWC // 2):
                    for og in range(OG):
                        nisa.nc_matmul(dst=ps2[:, og, :], stationary=hq8[:, 2 * hp:2 * hp + 2, tj * 128:(tj + 1) * 128],
                                       moving=w1n[:, 2 * hp:2 * hp + 2, og * 512:(og + 1) * 512],
                                       perf_mode=nisa.matmul_perf_mode.double_row, accumulate=hp > 0)
                for og in range(OG):
                    acc = dxacc[:, tj, og * 512:(og + 1) * 512]
                    if hq == 0:
                        nisa.tensor_scalar(dst=acc, data=ps2[:, og, :], op0=nl.multiply, operand0=e2)
                    else:
                        nisa.scalar_tensor_tensor(dst=acc, data=ps2[:, og, :], op0=nl.multiply, operand0=e2, op1=nl.add,
                                                  operand1=acc)
        for tj in range(TG):
            xr = nl.ndarray((128, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=xr, src=dxacc[:, tj, :])
            nisa.dma_copy(dst=dx[t0 + tj * 128:t0 + (tj + 1) * 128, :], src=xr)
    return dx, dh_out
_F8DW_SW = 512
_F8DW_AMX = 4
_F8DW_NT = 32
DW8_UPMAX_DEBUG = int(os.environ.get("R2_DW8_UPMAX_DEBUG", "0") or "0")
DW8_UPMAX = os.environ.get("R2_DW8_UPMAX", "1") == "1" or DW8_UPMAX_DEBUG > 0
DW8_UPMAX_DEBUG_EVERY = max(1, int(os.environ.get("R2_DW8_UPMAX_DEBUG_EVERY", "10") or "10"))
assert DW8_UPMAX_DEBUG in (0, 1, 2), DW8_UPMAX_DEBUG
_DW8UP_SINK: list = []
def _k_dw8_load(src, c0, w, NT):
    W = src.shape[1]
    stg = nl.ndarray((128, NT, w), dtype=src.dtype, buffer=nl.sbuf)
    NA = _F8DW_AMX if NT % _F8DW_AMX == 0 else 1
    TA = NT // NA
    for k in range(NA):
        nisa.dma_copy(dst=stg[:, k * TA:(k + 1) * TA, :], src=src.ap(pattern=[[W, 128], [128 * W, TA], [1, w]],
                                                                       offset=k * TA * 128 * W + c0))
    return stg
def _k_dw8_amax(stg, NT, w, junk):
    NA = _F8DW_AMX if NT % _F8DW_AMX == 0 else 1
    TA = NT // NA
    mx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    for k in range(NA):
        pp = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(dst=junk[:, 0:TA, 0:w], data=stg[:, k * TA:(k + 1) * TA, :], op0=nl.abs, operand0=0.0,
                                  reduce_op=nl.maximum, reduce_res=pp)
        if k == 0:
            nisa.tensor_copy(dst=mx, src=pp)
        else:
            nisa.tensor_tensor(dst=mx, data1=mx, data2=pp, op=nl.maximum)
    return mx
def _k_dw8_scale_t(mx):
    tp = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=tp, data=mx)
    m1 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=m1, op=nl.max, data=tp, axis=(1,))
    return m1
def _k_dw8_scale_b(m1, ones_row):
    bc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=bc, stationary=ones_row, moving=m1)
    am = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=am, data=bc, op0=nl.maximum, operand0=_F8_TINY)
    rc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rc, data=am)
    s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=s, data=rc, op0=nl.multiply, operand0=_F8_Q)
    d = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=d, data=am, op0=nl.multiply, operand0=1.0 / _F8_Q)
    return s, d
def _k_dw8_quant(stg, s, NT, w):
    q = nl.ndarray((128, NT, w), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    NA = _F8DW_AMX if NT % _F8DW_AMX == 0 else 1
    TA = NT // NA
    for k in range(NA):
        nisa.activation(dst=q[:, k * TA:(k + 1) * TA, :], op=nl.copy, data=stg[:, k * TA:(k + 1) * TA, :], scale=s)
    return q
def _k_dw8_evict(dw, acc, pv, NI, SW, rows, cols, facs, gr0, gc0, rs_, cs_):
    K = dw.shape[1]
    out = pv
    if pv is None:
        out = nl.ndarray((128, NI, SW), dtype=nl.float32, buffer=nl.sbuf)
    for i in range(NI):
        if pv is not None:
            nisa.scalar_tensor_tensor(dst=pv[:, i, :], data=acc[:, i, :], op0=nl.multiply, operand0=facs[i], op1=nl.add,
                                      operand1=pv[:, i, :])
        else:
            nisa.activation(dst=out[:, i, :], op=nl.copy, data=acc[:, i, :], scale=facs[i])
    nisa.dma_copy(dst=dw.ap(pattern=[[K, 128], [rs_ * K + cs_, NI], [1, SW]], offset=gr0 * K + gc0), src=out)
def _k_dw8_item(i, case_a, R, S, RW, SW, sb, NR, NT):
    if case_a:
        if i == 0:
            return _k_dw8_load(R, 0, RW, NT)
        if i == 1:
            return _k_dw8_load(S, sb, SW, NT)
        if i <= NR:
            return _k_dw8_load(R, (i - 1) * RW, RW, NT)
        return _k_dw8_load(S, sb + SW, SW, NT)
    if i < NR:
        return _k_dw8_load(R, i * RW, RW, NT)
    if i == NR:
        return _k_dw8_load(S, sb, SW, NT)
    return _k_dw8_load(S, sb + SW, SW, NT)
def _k_dw8_width(i, case_a, RW, SW, NR):
    if case_a:
        return SW if (i == 1 or i > NR) else RW
    return RW if i < NR else SW
def _k_dw8_mxld(mh, nblk, n, b0):
    G = mh.shape[1]
    NTG = G // nblk
    assert mh.shape[0] == 128 and G == nblk * NTG, (mh.shape, nblk)
    t = nl.ndarray((128, n, NTG), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=mh.ap(pattern=[[G, 128], [NTG, n], [1, NTG]], offset=b0 * NTG))
    m = nl.ndarray((128, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=m, op=nl.max, data=t, axis=(2,))
    return m
def _k_dw8_mxi(i, case_a, NR, mr, ms):
    if case_a:
        if i == 0:
            return mr[:, 0:1]
        if i == 1:
            return ms[:, 0:1]
        if i <= NR:
            return mr[:, i - 1:i]
        return ms[:, 1:2]
    if i < NR:
        return mr[:, i:i + 1]
    if i == NR:
        return ms[:, 0:1]
    return ms[:, 1:2]
def _k_dw8_m1u(mxn, mxo, cnt, dbg):
    m1n = _k_dw8_scale_t(mxn)
    if not dbg:
        return m1n
    m1o = _k_dw8_scale_t(mxo)
    ne = nl.ndarray((1, 4), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ne[:, 0:1], data1=m1n, data2=m1o, op=nl.not_equal)
    nisa.tensor_tensor(dst=ne[:, 1:2], data1=m1n, data2=m1o, op=nl.less)
    nisa.memset(dst=ne[:, 2:3], value=1.0)
    c8 = nl.ndarray((1, 1), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c8, src=m1n, engine=nisa.engine.vector)
    m8 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=m8, src=c8, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=ne[:, 3:4], data1=m8, data2=m1o, op=nl.not_equal)
    nisa.tensor_tensor(dst=cnt, data1=cnt, data2=ne, op=nl.add)
    if dbg == 1:
        return m1o
    return m1n
def _k_dw8_body(dy, x, prev, mdy=None, mx=None, dbg=0):
    N, O = dy.shape
    K = x.shape[1]
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NT = N // 128
    NP = NT // 2
    SW = _F8DW_SW
    assert N % 256 == 0 and NT <= _F8DW_NT and O % 128 == 0 and K % 128 == 0, (N, O, K)
    dw = nl.ndarray((O, K), dtype=nl.float32, buffer=nl.shared_hbm)
    ones_row = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    UP = mdy is not None
    assert (mx is not None) == UP and (UP or not dbg), (UP, dbg)
    if not UP or dbg:
        junk = nl.ndarray((128, NT // (_F8DW_AMX if NT % _F8DW_AMX == 0 else 1), SW), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    else:
        junk = None
    case_a = O < K
    if case_a:
        OT = O // 128
        GT = 3 if OT % 3 == 0 else (2 if OT % 2 == 0 else 1)
        NG = OT // GT
        NI = GT
        KC = K // nc
        sb = pid * KC
        NB = KC // SW
        assert K % nc == 0 and KC % SW == 0, (O, K)
        R = dy
        S = x
        RW = GT * 128
        NR = NG
    else:
        GT = SW // 128
        NG = GT
        NI = K // SW
        OC = O // nc
        sb = pid * OC
        NB = OC // SW
        assert O % nc == 0 and OC % SW == 0 and K % SW == 0 and NI <= 3, (O, K)
        R = x
        S = dy
        RW = SW
        NR = NI
    NIT = NR + 1
    NLD = NIT + (1 if NB > 1 else 0)
    mr = None
    ms = None
    cnt = None
    if UP:
        mr = _k_dw8_mxld(mdy if case_a else mx, NR, NR, 0)
        ms = _k_dw8_mxld(mx if case_a else mdy, (K if case_a else O) // SW, NB, pid * NB)
        if dbg:
            cnt = nl.ndarray((1, 4), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=cnt, value=0.0)
    st = []
    qs = []
    ds = []
    for i in range(min(3, NLD)):
        st.append(_k_dw8_item(i, case_a, R, S, RW, SW, sb, NR, NT))
    for i in range(NIT):
        w_ = _k_dw8_width(i, case_a, RW, SW, NR)
        if UP:
            mo_ = None
            if dbg:
                mo_ = _k_dw8_amax(st[i], NT, w_, junk)
            sg, dg = _k_dw8_scale_b(_k_dw8_m1u(_k_dw8_mxi(i, case_a, NR, mr, ms), mo_, cnt, dbg), ones_row)
        else:
            sg, dg = _k_f8_scale(_k_dw8_amax(st[i], NT, w_, junk), ones_row)
        qs.append(_k_dw8_quant(st[i], sg, NT, w_))
        ds.append(dg)
        if i + 3 < NLD:
            st.append(_k_dw8_item(i + 3, case_a, R, S, RW, SW, sb, NR, NT))
    rq = []
    rd = []
    if case_a:
        rq.append(qs[0])
        rd.append(ds[0])
        for i in range(2, NIT):
            rq.append(qs[i])
            rd.append(ds[i])
        q_cur = qs[1]
        d_cur = ds[1]
    else:
        for i in range(NR):
            rq.append(qs[i])
            rd.append(ds[i])
        q_cur = qs[NR]
        d_cur = ds[NR]
    st_nxt = None
    mx_nxt = None
    if NB > 1:
        st_nxt = st[NIT]
        if not UP or dbg:
            mx_nxt = _k_dw8_amax(st_nxt, NT, SW, junk)
    pend_acc = None
    pend_pv = None
    pend_rows = None
    pend_cols = None
    pend_facs = None
    pend_g = None
    for b in range(NB):
        c0 = sb + b * SW
        st_n2 = None
        mx_n2 = None
        if b + 2 < NB:
            st_n2 = _k_dw8_load(S, sb + (b + 2) * SW, SW, NT)
        m1_nxt = None
        q_nxt = None
        d_nxt = None
        dd = []
        if not case_a:
            for i in range(NI):
                f_ = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=f_, data1=d_cur, data2=rd[i], op=nl.multiply)
                dd.append(f_)
        for g in range(NG):
            if case_a:
                gr0 = g * GT * 128
                gc0 = c0
                rs_ = 128
                cs_ = 0
            else:
                gr0 = c0 + g * 128
                gc0 = 0
                rs_ = 0
                cs_ = SW
            pv = None
            if prev is not None:
                pv = nl.ndarray((128, NI, SW), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=pv, src=prev.ap(pattern=[[K, 128], [rs_ * K + cs_, NI], [1, SW]], offset=gr0 * K + gc0))
            acc = nl.ndarray((128, NI, SW), dtype=nl.float32, buffer=nl.psum)
            for p in range(NP):
                for i in range(NI):
                    if case_a:
                        nisa.nc_matmul(dst=acc[:, i, :], stationary=rq[g][:, 2 * p:2 * p + 2, i * 128:(i + 1) * 128],
                                       moving=q_cur[:, 2 * p:2 * p + 2, :], perf_mode=nisa.matmul_perf_mode.double_row,
                                       accumulate=p > 0)
                    else:
                        nisa.nc_matmul(dst=acc[:, i, :], stationary=q_cur[:, 2 * p:2 * p + 2, g * 128:(g + 1) * 128],
                                       moving=rq[i][:, 2 * p:2 * p + 2, :], perf_mode=nisa.matmul_perf_mode.double_row,
                                       accumulate=p > 0)
            if b + 1 < NB and g == 0:
                if UP:
                    m1_nxt = _k_dw8_m1u(ms[:, b + 1:b + 2], mx_nxt, cnt, dbg)
                else:
                    m1_nxt = _k_dw8_scale_t(mx_nxt)
            if b + 1 < NB and g == min(1, NG - 1):
                sc_nxt, d_nxt = _k_dw8_scale_b(m1_nxt, ones_row)
                q_nxt = _k_dw8_quant(st_nxt, sc_nxt, NT, SW)
            rows = []
            cols = []
            facs = []
            if case_a:
                f_ = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=f_, data1=rd[g], data2=d_cur, op=nl.multiply)
            for i in range(NI):
                if case_a:
                    rows.append((g * GT + i) * 128)
                    cols.append(c0)
                    facs.append(f_)
                else:
                    rows.append(c0 + g * 128)
                    cols.append(i * SW)
                    facs.append(dd[i])
            if pend_acc is not None:
                _k_dw8_evict(dw, pend_acc, pend_pv, NI, SW, pend_rows, pend_cols, pend_facs, pend_g[0], pend_g[1], pend_g[2],
                             pend_g[3])
            pend_acc = acc
            pend_pv = pv
            pend_rows = rows
            pend_cols = cols
            pend_facs = facs
            pend_g = (gr0, gc0, rs_, cs_)
            if g == min(1, NG - 1) and st_n2 is not None and (not UP or dbg):
                mx_n2 = _k_dw8_amax(st_n2, NT, SW, junk)
        q_cur = q_nxt
        d_cur = d_nxt
        st_nxt = st_n2
        mx_nxt = mx_n2
    _k_dw8_evict(dw, pend_acc, pend_pv, NI, SW, pend_rows, pend_cols, pend_facs, pend_g[0], pend_g[1], pend_g[2], pend_g[3])
    if dbg:
        cno = nl.ndarray((nc, 4), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=cno.ap(pattern=[[4, 1], [1, 4]], offset=pid * 4), src=cnt)
        return dw, cno
    return dw
@nki.jit
def _k_mm_tn_f8(dy, x, mdy=None, mx=None, dbg=0):
    return _k_dw8_body(dy, x, None, mdy, mx, dbg)
@nki.jit
def _k_mm_tn_f8a(dy, x, prev, mdy=None, mx=None, dbg=0):
    return _k_dw8_body(dy, x, prev, mdy, mx, dbg)
@nki.jit
def _k_head_ce(x, wt, tgt, nscale, consts):
    N, C = x.shape
    V = wt.shape[1]
    KC = C // 128
    VW = 1024
    SUB = VW // 512
    NCH = V // 512
    PW = 2048
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    assert V % PW == 0 and C % 128 == 0, (V, C)
    grad = nl.ndarray((N, V), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    thh = nl.ndarray((N, V), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    iota = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=iota, pattern=[[1, 512]], offset=0, channel_multiplier=0)
    inv_cap = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=inv_cap, src=consts.ap(pattern=[[0, 128], [1, 1]], offset=0))
    cap = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cap, src=consts.ap(pattern=[[0, 128], [1, 1]], offset=1))
    xt = nl.ndarray((128, NTC, KC, 128), dtype=x.dtype, buffer=nl.sbuf)
    for ti in range(NTC):
        r0 = (pid * NTC + ti) * 128
        xr = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xr, src=x[r0:r0 + 128, :])
        for kc in range(KC):
            tp = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xr[:, kc * 128:(kc + 1) * 128])
            nisa.tensor_copy(dst=xt[:, ti, kc, :], src=tp)
    sums = nl.ndarray((128, NTC * NCH), dtype=nl.float32, buffer=nl.sbuf)
    for vq in range(V // VW):
        v0 = vq * VW
        wch = nl.ndarray((128, KC, VW), dtype=wt.dtype, buffer=nl.sbuf)
        for kc in range(KC):
            nisa.dma_copy(dst=wch[:, kc, :], src=wt[kc * 128:(kc + 1) * 128, v0:v0 + VW])
        th = nl.ndarray((128, NTC, VW), dtype=nl.bfloat16, buffer=nl.sbuf)
        for ti in range(NTC):
            for s in range(SUB):
                ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                for kc in range(KC):
                    nisa.nc_matmul(dst=ps, stationary=xt[:, ti, kc, :], moving=wch[:, kc, s * 512:(s + 1) * 512],
                                   accumulate=kc > 0)
                nisa.activation(dst=th[:, ti, s * 512:(s + 1) * 512], op=nl.tanh, data=ps, scale=inv_cap)
        for ti in range(NTC):
            r0 = (pid * NTC + ti) * 128
            for s in range(SUB):
                ci = ti * NCH + vq * SUB + s
                ex = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=ex, op=nl.exp, data=th[:, ti, s * 512:(s + 1) * 512], scale=cap,
                                reduce_op=nl.add, reduce_res=sums[:, ci:ci + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
            nisa.dma_copy(dst=thh[r0:r0 + 128, v0:v0 + VW], src=th[:, ti, :])
    nisa.core_barrier(data=thh, cores=(0, 1))
    for ti in range(NTC):
        r0 = (pid * NTC + ti) * 128
        tot = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tot, op=nl.add, data=sums[:, ti * NCH:(ti + 1) * NCH], axis=1, keepdims=True)
        ls = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=ls, op=nl.log, data=tot)
        nisa.dma_copy(dst=lse[r0:r0 + 128, :], src=ls)
        nls = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=nls, data=ls, op0=nl.multiply, operand0=-1.0)
        tg = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=tg, src=tgt.ap(pattern=[[1, 128], [1, 1]], offset=r0))
        ns = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ns, src=nscale.ap(pattern=[[1, 128], [1, 1]], offset=r0))
        for pc in range(V // PW):
            thc = nl.ndarray((128, PW), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=thc, src=thh[r0:r0 + 128, pc * PW:(pc + 1) * PW])
            gch = nl.ndarray((128, PW), dtype=nl.bfloat16, buffer=nl.sbuf)
            for s in range(PW // 512):
                vc = pc * (PW // 512) + s
                c = thc[:, s * 512:(s + 1) * 512]
                p = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=p, op=nl.exp, data=c, scale=cap, bias=nls)
                t2 = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=t2, data1=c, data2=c, op=nl.multiply)
                tsh = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=tsh, data=tg, op0=nl.subtract, operand0=float(vc * 512))
                nisa.scalar_tensor_tensor(dst=p, data=iota, op0=nl.equal, operand0=tsh, op1=nl.subtract, operand1=p)
                nisa.tensor_scalar(dst=t2, data=t2, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
                nisa.scalar_tensor_tensor(dst=gch[:, s * 512:(s + 1) * 512], data=p, op0=nl.multiply, operand0=ns,
                                          op1=nl.multiply, operand1=t2)
            nisa.dma_copy(dst=grad[r0:r0 + 128, pc * PW:(pc + 1) * PW], src=gch)
    return grad, lse, thh
def _k_hx_wt(w, wr, wch, kc):
    tp = nl.ndarray((128, 4, 128), dtype=w.dtype, buffer=nl.psum)
    for r in range(4):
        nisa.nc_transpose(dst=tp[:, r, :], data=wr[:, r, kc * 128:(kc + 1) * 128])
    nisa.tensor_copy(dst=wch[:, kc, :], src=tp, engine=nisa.engine.vector)
def _k_hx_amax(wr, wm):
    for r in range(4):
        jk = nl.ndarray((128, wr.shape[2]), dtype=wr.dtype, buffer=nl.sbuf)
        pp = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(dst=jk, data=wr[:, r, :], op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=pp)
        nisa.tensor_tensor(dst=wm, data1=wm, data2=pp, op=nl.maximum)
def _k_hx_wload(w, q, wm):
    C = w.shape[1]
    wr = nl.ndarray((128, 4, C), dtype=w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=wr, src=w.ap(pattern=[[C, 128], [128 * C, 4], [1, C]], offset=q * 512 * C))
    if wm is not None:
        _k_hx_amax(wr, wm)
    return wr
@nki.jit
def _k_hx_fwd(x, w, consts, amax=0):
    N, C = x.shape
    V = w.shape[0]
    KC = C // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    NV = V // 512
    H = NTC // 2
    t0 = pid * NTC * 128
    assert V % 512 == 0 and C % 128 == 0 and NTC % 2 == 0, (N, V, C)
    tho = nl.ndarray((N, V), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    ic = nl.ndarray((128, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ic, src=consts.ap(pattern=[[0, 128], [1, 2]], offset=0))
    xt = nl.ndarray((128, NTC, KC, 128), dtype=x.dtype, buffer=nl.sbuf)
    for ti in range(NTC):
        xr = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xr, src=x[t0 + ti * 128:t0 + (ti + 1) * 128, :])
        for kc in range(KC):
            tp = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xr[:, kc * 128:(kc + 1) * 128])
            nisa.tensor_copy(dst=xt[:, ti, kc, :], src=tp)
    sums = nl.ndarray((128, NTC * NV), dtype=nl.float32, buffer=nl.sbuf)
    if amax:
        wm = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=wm, value=0.0)
    wrs = []
    for q in range(min(2, NV)):
        wrs.append(_k_hx_wload(w, q, wm if amax else None))
    wch = nl.ndarray((128, KC, 512), dtype=w.dtype, buffer=nl.sbuf)
    for kc in range(KC):
        _k_hx_wt(w, wrs[0], wch, kc)
    for vq in range(NV):
        nx = vq + 1 < NV
        if vq + 2 < NV:
            wrs.append(_k_hx_wload(w, vq + 2, wm if amax else None))
        if nx:
            wr2 = wrs[vq + 1]
            wch2 = nl.ndarray((128, KC, 512), dtype=w.dtype, buffer=nl.sbuf)
        th = nl.ndarray((128, NTC, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
        for h in range(2):
            for ti in range(h * H, (h + 1) * H):
                ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                for kc in range(KC):
                    nisa.nc_matmul(dst=ps, stationary=xt[:, ti, kc, :], moving=wch[:, kc, :], accumulate=kc > 0)
                nisa.activation(dst=th[:, ti, :], op=nl.tanh, data=ps, scale=ic[:, 0:1])
                if nx:
                    for kc in range(ti, KC, NTC):
                        _k_hx_wt(w, wr2, wch2, kc)
            for ti in range(h * H, (h + 1) * H):
                ex = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=ex, op=nl.exp, data=th[:, ti, :], scale=ic[:, 1:2], reduce_op=nl.add,
                                reduce_res=sums[:, ti * NV + vq:ti * NV + vq + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
        nisa.dma_copy(dst=tho.ap(pattern=[[V, 128], [128 * V, NTC], [1, 512]], offset=t0 * V + vq * 512), src=th)
        if nx:
            wch = wch2
    for ti in range(NTC):
        tot = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tot, op=nl.add, data=sums[:, ti * NV:(ti + 1) * NV], axis=1, keepdims=True)
        ls = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=ls, op=nl.log, data=tot)
        nisa.dma_copy(dst=lse[t0 + ti * 128:t0 + (ti + 1) * 128, :], src=ls)
    if amax:
        wmo = nl.ndarray((nc, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        tq = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=tq, data=wm)
        m1 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=m1, op=nl.max, data=tq, axis=(1,))
        nisa.dma_copy(dst=wmo[pid:pid + 1, :], src=m1)
        return tho, lse, wmo
    return tho, lse
@nki.jit
def _k_hx_dw(th, lse, tgt, ns, x, consts, gsc):
    N, V = th.shape
    C = x.shape[1]
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NT = N // 128
    VC = V // nc
    OW = 256
    TB = 8 if NT % 8 == 0 else NT
    KG = (C + 511) // 512
    assert VC % OW == 0 and C % 128 == 0, (V, C)
    gr = nl.ndarray((N, V), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    dw = nl.ndarray((V, C), dtype=nl.float32, buffer=nl.shared_hbm)
    cs = nl.ndarray((128, 3), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs[:, 0:1], src=consts.ap(pattern=[[0, 128], [1, 1]], offset=1))
    nisa.dma_copy(dst=cs[:, 1:2], src=consts.ap(pattern=[[0, 128], [1, 1]], offset=2 + pid))
    nisa.dma_copy(dst=cs[:, 2:3], src=gsc.ap(pattern=[[0, 128], [1, 1]], offset=0))
    io = nl.ndarray((128, OW), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=io, pattern=[[1, OW]], offset=0, channel_multiplier=0)
    pt = nl.ndarray((128, 3, NT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pt[:, 0, :], src=lse.ap(pattern=[[1, 128], [128, NT]], offset=0))
    nisa.tensor_scalar(dst=pt[:, 0, :], data=pt[:, 0, :], op0=nl.multiply, operand0=-1.0)
    nisa.dma_copy(dst=pt[:, 1, :], src=tgt.ap(pattern=[[1, 128], [128, NT]], offset=0))
    nisa.tensor_scalar(dst=pt[:, 1, :], data=pt[:, 1, :], op0=nl.subtract, operand0=cs[:, 1:2])
    nisa.dma_copy(dst=pt[:, 2, :], src=ns.ap(pattern=[[1, 128], [128, NT]], offset=0))
    xs = nl.ndarray((128, NT, C), dtype=x.dtype, buffer=nl.sbuf)
    for q in range(NT // TB):
        nisa.dma_copy(dst=xs[:, q * TB:(q + 1) * TB, :], src=x.ap(pattern=[[C, 128], [128 * C, TB], [1, C]], offset=q * TB * 128 * C))
    for og in range(VC // OW):
        v0 = pid * VC + og * OW
        iv = nl.ndarray((128, OW), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=iv, data=io, op0=nl.add, operand0=float(og * OW))
        gsb = nl.ndarray((128, NT, OW), dtype=nl.bfloat16, buffer=nl.sbuf)
        for q in range(NT // TB):
            tsb = nl.ndarray((128, TB, OW), dtype=th.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=tsb, src=th.ap(pattern=[[V, 128], [128 * V, TB], [1, OW]], offset=q * TB * 128 * V + v0))
            for j0 in range(0, TB, 4):
                js = range(j0, min(j0 + 4, TB))
                pq, uq = [None] * TB, [None] * TB
                for j in js:
                    pq[j] = nl.ndarray((128, OW), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=pq[j], op=nl.exp, data=tsb[:, j, :], scale=cs[:, 0:1], bias=pt[:, 0, q * TB + j:q * TB + j + 1])
                for j in js:
                    uq[j] = nl.ndarray((128, OW), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=uq[j], data1=tsb[:, j, :], data2=tsb[:, j, :], op=nl.multiply)
                for j in js:
                    nisa.tensor_scalar(dst=uq[j], data=uq[j], op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                                       engine=nisa.engine.scalar)
                for j in js:
                    nisa.scalar_tensor_tensor(dst=pq[j], data=iv, op0=nl.equal, operand0=pt[:, 1, q * TB + j:q * TB + j + 1],
                                              op1=nl.subtract, operand1=pq[j])
                for j in js:
                    nisa.scalar_tensor_tensor(dst=gsb[:, q * TB + j, :], data=pq[j], op0=nl.multiply,
                                              operand0=pt[:, 2, q * TB + j:q * TB + j + 1], op1=nl.multiply, operand1=uq[j])
            nisa.dma_copy(dst=gr.ap(pattern=[[V, 128], [128 * V, TB], [1, OW]], offset=q * TB * 128 * V + v0),
                          src=gsb[:, q * TB:(q + 1) * TB, :])
        for kg in range(KG):
            k0 = kg * 512
            kw = min(512, C - k0)
            acc = nl.ndarray((128, OW // 128, 512), dtype=nl.float32, buffer=nl.psum)
            for t in range(NT):
                for oi in range(OW // 128):
                    nisa.nc_matmul(dst=acc[:, oi, :kw], stationary=gsb[:, t, oi * 128:(oi + 1) * 128], moving=xs[:, t, k0:k0 + kw],
                                   accumulate=t > 0)
            res = nl.ndarray((128, OW // 128, kw), dtype=nl.float32, buffer=nl.sbuf)
            for oi in range(OW // 128):
                nisa.tensor_scalar(dst=res[:, oi, :], data=acc[:, oi, :kw], op0=nl.multiply, operand0=cs[:, 2:3])
            nisa.dma_copy(dst=dw.ap(pattern=[[C, 128], [128 * C, OW // 128], [1, kw]], offset=v0 * C + k0), src=res)
    return gr, dw
@nki.jit
def _k_hx_dx(g, w, gb):
    N, O = g.shape
    K = w.shape[1]
    KG = (K + 511) // 512
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    assert O % 1024 == 0 and K % 128 == 0, (O, K)
    dx = nl.ndarray((N, K), dtype=g.dtype, buffer=nl.shared_hbm)
    gs = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gs, src=gb.ap(pattern=[[0, 128], [1, 1]], offset=0))
    acc = nl.ndarray((128, NTC, K), dtype=nl.float32, buffer=nl.sbuf)
    for oq in range(O // 1024):
        o0 = oq * 1024
        wn = nl.ndarray((128, 8, K), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wn, src=w.ap(pattern=[[K, 128], [128 * K, 8], [1, K]], offset=o0 * K))
        for ti in range(NTC):
            t = pid * NTC + ti
            dr = nl.ndarray((128, 1024), dtype=g.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=dr, src=g[t * 128:(t + 1) * 128, o0:o0 + 1024])
            tp = nl.ndarray((128, 8, 128), dtype=g.dtype, buffer=nl.psum)
            for oc in range(8):
                nisa.nc_transpose(dst=tp[:, oc, :], data=dr[:, oc * 128:(oc + 1) * 128])
            dt = nl.ndarray((128, 8, 128), dtype=g.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=dt, src=tp, engine=nisa.engine.scalar)
            for kg in range(KG):
                kw = min(512, K - kg * 512)
                ps = nl.ndarray((128, kw), dtype=nl.float32, buffer=nl.psum)
                for oc in range(8):
                    nisa.nc_matmul(dst=ps, stationary=dt[:, oc, :], moving=wn[:, oc, kg * 512:kg * 512 + kw], accumulate=oc > 0)
                a = acc[:, ti, kg * 512:kg * 512 + kw]
                if oq == 0:
                    nisa.tensor_copy(dst=a, src=ps)
                else:
                    nisa.tensor_tensor(dst=a, data1=a, data2=ps, op=nl.add)
    for ti in range(NTC):
        t = pid * NTC + ti
        xr = nl.ndarray((128, K), dtype=g.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xr, src=acc[:, ti, :])
        nisa.tensor_scalar(dst=xr, data=xr, op0=nl.multiply, operand0=gs)
        nisa.dma_copy(dst=dx[t * 128:(t + 1) * 128, :], src=xr)
    return dx
def _k_hx_prep8(g, w, oq, sw, dw_, ones_row):
    N, O = g.shape
    K = w.shape[1]
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    o0 = oq * 1024
    wq = nl.ndarray((128, 8, K), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    for h in range(2):
        wn = nl.ndarray((128, 4, K), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wn, src=w.ap(pattern=[[K, 128], [128 * K, 4], [1, K]], offset=(o0 + h * 512) * K))
        nisa.activation(dst=wq[:, h * 4:(h + 1) * 4, :], op=nl.copy, data=wn, scale=sw)
    dts, dds = [], []
    for ti in range(NTC):
        t = pid * NTC + ti
        dr = nl.ndarray((128, 1024), dtype=g.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=dr, src=g[t * 128:(t + 1) * 128, o0:o0 + 1024])
        jk = nl.ndarray((128, 1024), dtype=g.dtype, buffer=nl.sbuf)
        pp = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(dst=jk, data=dr, op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=pp)
        sg, dg = _k_f8_scale(pp, ones_row)
        dd = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dd, data1=dg, data2=dw_, op=nl.multiply)
        tp = nl.ndarray((128, 8, 128), dtype=g.dtype, buffer=nl.psum)
        for oc in range(8):
            nisa.nc_transpose(dst=tp[:, oc, :], data=dr[:, oc * 128:(oc + 1) * 128])
        dt = nl.ndarray((128, 8, 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        nisa.activation(dst=dt, op=nl.copy, data=tp, scale=sg)
        dts.append(dt)
        dds.append(dd)
    return wq, dts, dds
@nki.jit
def _k_hx_dx8(g, w, gb, wmax):
    N, O = g.shape
    K = w.shape[1]
    KG = (K + 511) // 512
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    assert O % 1024 == 0 and K % 128 == 0, (O, K)
    dx = nl.ndarray((N, K), dtype=g.dtype, buffer=nl.shared_hbm)
    ones_row = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    cs = nl.ndarray((128, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs[:, 0:1], src=gb.ap(pattern=[[0, 128], [1, 1]], offset=0))
    nisa.dma_copy(dst=cs[:, 1:2], src=wmax.ap(pattern=[[0, 128], [1, 1]], offset=0))
    sw, dw_ = _k_f8_scale(cs[:, 1:2], ones_row)
    acc = nl.ndarray((128, NTC, K), dtype=nl.float32, buffer=nl.sbuf)
    NQ = O // 1024
    cur = _k_hx_prep8(g, w, 0, sw, dw_, ones_row)
    for oq in range(NQ):
        nxt = _k_hx_prep8(g, w, oq + 1, sw, dw_, ones_row) if oq + 1 < NQ else None
        wq, dts, dds = cur
        for ti in range(NTC):
            for kg in range(KG):
                kw = min(512, K - kg * 512)
                ps = nl.ndarray((128, kw), dtype=nl.float32, buffer=nl.psum)
                for j in range(4):
                    nisa.nc_matmul(dst=ps, stationary=dts[ti][:, 2 * j:2 * j + 2, :], moving=wq[:, 2 * j:2 * j + 2, kg * 512:kg * 512 + kw],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=j > 0)
                a = acc[:, ti, kg * 512:kg * 512 + kw]
                if oq == 0:
                    nisa.tensor_scalar(dst=a, data=ps, op0=nl.multiply, operand0=dds[ti])
                else:
                    nisa.scalar_tensor_tensor(dst=a, data=ps, op0=nl.multiply, operand0=dds[ti], op1=nl.add, operand1=a)
        cur = nxt
    for ti in range(NTC):
        t = pid * NTC + ti
        xr = nl.ndarray((128, K), dtype=g.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xr, src=acc[:, ti, :])
        nisa.tensor_scalar(dst=xr, data=xr, op0=nl.multiply, operand0=cs[:, 0:1])
        nisa.dma_copy(dst=dx[t * 128:(t + 1) * 128, :], src=xr)
    return dx
def _k_lm_wload(w, q, wm):
    C = w.shape[1]
    wr = nl.ndarray((128, 4, C), dtype=w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=wr, src=w.ap(pattern=[[C, 128], [128 * C, 4], [1, C]], offset=q * 512 * C))
    pm = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    for r in range(4):
        jk = nl.ndarray((128, C), dtype=w.dtype, buffer=nl.sbuf)
        pp = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(dst=jk, data=wr[:, r, :], op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=pp)
        if r == 0:
            nisa.tensor_copy(dst=pm, src=pp)
        else:
            nisa.tensor_tensor(dst=pm, data1=pm, data2=pp, op=nl.maximum)
    if wm is not None:
        nisa.tensor_tensor(dst=wm, data1=wm, data2=pm, op=nl.maximum)
    return wr, pm
def _k_lm_wt8(wr, wch, kc, sw):
    tp = nl.ndarray((128, 512), dtype=wr.dtype, buffer=nl.psum)
    for r in range(4):
        nisa.nc_transpose(dst=tp[:, r * 128:(r + 1) * 128], data=wr[:, r, kc * 128:(kc + 1) * 128])
    nisa.tensor_scalar(dst=wch[:, kc, :], data=tp, op0=nl.multiply, operand0=sw, engine=nisa.engine.vector)
@nki.jit
def _k_lm_fwd8(x, w, consts, amax=0):
    N, C = x.shape
    V = w.shape[0]
    KC = C // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    NV = V // 512
    H = NTC // 2
    t0 = pid * NTC * 128
    assert V % 512 == 0 and C % 256 == 0 and NTC % 2 == 0, (N, V, C)
    tho = nl.ndarray((N, V), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    ic = nl.ndarray((128, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ic, src=consts.ap(pattern=[[0, 128], [1, 2]], offset=0))
    ones_row = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    xt = nl.ndarray((128, NTC, KC, 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    xsc = nl.ndarray((128, NTC), dtype=nl.float32, buffer=nl.sbuf)
    xrs = []
    for ti in range(NTC):
        xr = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xr, src=x[t0 + ti * 128:t0 + (ti + 1) * 128, :])
        xj = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
        xp = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(dst=xj, data=xr, op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=xp)
        xrs.append((xr, xp))
    for ti in range(NTC):
        xr, xp = xrs[ti]
        sx, dxs = _k_f8_scale(xp, ones_row)
        nisa.tensor_tensor(dst=xsc[:, ti:ti + 1], data1=dxs, data2=ic[:, 0:1], op=nl.multiply)
        for kc in range(KC):
            tp = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xr[:, kc * 128:(kc + 1) * 128])
            nisa.tensor_scalar(dst=xt[:, ti, kc, :], data=tp, op0=nl.multiply, operand0=sx, engine=nisa.engine.vector)
    sums = nl.ndarray((128, NTC * NV), dtype=nl.float32, buffer=nl.sbuf)
    wm = None
    if amax:
        wm = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=wm, value=0.0)
    wrs = []
    for q in range(min(2, NV)):
        wrs.append(_k_lm_wload(w, q, wm))
    scs = []
    for q in range(min(2, NV)):
        scs.append(_k_f8_scale(wrs[q][1], ones_row))
    wch = nl.ndarray((128, KC, 512), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    for kc in range(KC):
        _k_lm_wt8(wrs[0][0], wch, kc, scs[0][0])
    scq = nl.ndarray((128, NTC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=scq, data=xsc, op0=nl.multiply, operand0=scs[0][1])
    for vq in range(NV):
        nx = vq + 1 < NV
        if vq + 2 < NV:
            wrs.append(_k_lm_wload(w, vq + 2, wm))
        if nx:
            wr2, sw2 = wrs[vq + 1][0], scs[vq + 1][0]
            wch2 = nl.ndarray((128, KC, 512), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            scq2 = nl.ndarray((128, NTC), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=scq2, data=xsc, op0=nl.multiply, operand0=scs[vq + 1][1])
        th = nl.ndarray((128, NTC, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
        for h in range(2):
            if h == 1 and vq + 2 < NV:
                scs.append(_k_f8_scale(wrs[vq + 2][1], ones_row))
            for ti in range(h * H, (h + 1) * H):
                ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                for kp in range(KC // 2):
                    nisa.nc_matmul(dst=ps, stationary=xt[:, ti, 2 * kp:2 * kp + 2, :], moving=wch[:, 2 * kp:2 * kp + 2, :],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=kp > 0)
                nisa.activation(dst=th[:, ti, :], op=nl.tanh, data=ps, scale=scq[:, ti:ti + 1])
                if nx:
                    for kc in range(ti, KC, NTC):
                        _k_lm_wt8(wr2, wch2, kc, sw2)
            for ti in range(h * H, (h + 1) * H):
                ex = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=ex, op=nl.exp, data=th[:, ti, :], scale=ic[:, 1:2], reduce_op=nl.add,
                                reduce_res=sums[:, ti * NV + vq:ti * NV + vq + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
        nisa.dma_copy(dst=tho.ap(pattern=[[V, 128], [128 * V, NTC], [1, 512]], offset=t0 * V + vq * 512), src=th)
        if nx:
            wch = wch2
            scq = scq2
    for ti in range(NTC):
        tot = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tot, op=nl.add, data=sums[:, ti * NV:(ti + 1) * NV], axis=1, keepdims=True)
        ls = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=ls, op=nl.log, data=tot)
        nisa.dma_copy(dst=lse[t0 + ti * 128:t0 + (ti + 1) * 128, :], src=ls)
    if amax:
        wmo = nl.ndarray((nc, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        tq = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=tq, data=wm)
        m1 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=m1, op=nl.max, data=tq, axis=(1,))
        nisa.dma_copy(dst=wmo[pid:pid + 1, :], src=m1)
        return tho, lse, wmo
    return tho, lse
@nki.jit
def _k_lm_dw(th, lse, tgt, ns, x, consts, gsc):
    N, V = th.shape
    C = x.shape[1]
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NT = N // 128
    VC = V // nc
    OW = 256
    TB = 8 if NT % 8 == 0 else NT
    KG = (C + 511) // 512
    assert VC % OW == 0 and C % 128 == 0, (V, C)
    gr = nl.ndarray((N, V), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    dw = nl.ndarray((V, C), dtype=nl.float32, buffer=nl.shared_hbm)
    cs = nl.ndarray((128, 3), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs[:, 0:1], src=consts.ap(pattern=[[0, 128], [1, 1]], offset=1))
    nisa.dma_copy(dst=cs[:, 1:2], src=consts.ap(pattern=[[0, 128], [1, 1]], offset=2 + pid))
    nisa.dma_copy(dst=cs[:, 2:3], src=gsc.ap(pattern=[[0, 128], [1, 1]], offset=0))
    io = nl.ndarray((128, OW), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=io, pattern=[[1, OW]], offset=0, channel_multiplier=0)
    pt = nl.ndarray((128, 3, NT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pt[:, 0, :], src=lse.ap(pattern=[[1, 128], [128, NT]], offset=0))
    nisa.tensor_scalar(dst=pt[:, 0, :], data=pt[:, 0, :], op0=nl.multiply, operand0=-1.0)
    nisa.dma_copy(dst=pt[:, 1, :], src=tgt.ap(pattern=[[1, 128], [128, NT]], offset=0))
    nisa.tensor_scalar(dst=pt[:, 1, :], data=pt[:, 1, :], op0=nl.subtract, operand0=cs[:, 1:2])
    nisa.dma_copy(dst=pt[:, 2, :], src=ns.ap(pattern=[[1, 128], [128, NT]], offset=0))
    xs = nl.ndarray((128, NT, C), dtype=x.dtype, buffer=nl.sbuf)
    for q in range(NT // TB):
        nisa.dma_copy(dst=xs[:, q * TB:(q + 1) * TB, :], src=x.ap(pattern=[[C, 128], [128 * C, TB], [1, C]], offset=q * TB * 128 * C))
    for og in range(VC // OW):
        v0 = pid * VC + og * OW
        iv = nl.ndarray((128, OW), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=iv, data=io, op0=nl.add, operand0=float(og * OW))
        gsb = nl.ndarray((128, NT, OW), dtype=nl.bfloat16, buffer=nl.sbuf)
        for q in range(NT // TB):
            tsb = nl.ndarray((128, TB, OW), dtype=th.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=tsb, src=th.ap(pattern=[[V, 128], [128 * V, TB], [1, OW]], offset=q * TB * 128 * V + v0))
            for j0 in range(0, TB, 4):
                js = range(j0, min(j0 + 4, TB))
                pq, uq = [None] * TB, [None] * TB
                for j in js:
                    pq[j] = nl.ndarray((128, OW), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=pq[j], op=nl.exp, data=tsb[:, j, :], scale=cs[:, 0:1], bias=pt[:, 0, q * TB + j:q * TB + j + 1])
                for j in js:
                    uq[j] = nl.ndarray((128, OW), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=uq[j], op=nl.square, data=tsb[:, j, :])
                for j in js:
                    nisa.tensor_scalar(dst=uq[j], data=uq[j], op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                                       engine=nisa.engine.scalar)
                for j in js:
                    nisa.scalar_tensor_tensor(dst=pq[j], data=iv, op0=nl.equal, operand0=pt[:, 1, q * TB + j:q * TB + j + 1],
                                              op1=nl.subtract, operand1=pq[j])
                for j in js:
                    nisa.scalar_tensor_tensor(dst=gsb[:, q * TB + j, :], data=pq[j], op0=nl.multiply,
                                              operand0=pt[:, 2, q * TB + j:q * TB + j + 1], op1=nl.multiply, operand1=uq[j])
            nisa.dma_copy(dst=gr.ap(pattern=[[V, 128], [128 * V, TB], [1, OW]], offset=q * TB * 128 * V + v0),
                          src=gsb[:, q * TB:(q + 1) * TB, :])
        for kg in range(KG):
            k0 = kg * 512
            kw = min(512, C - k0)
            acc = nl.ndarray((128, OW // 128, 512), dtype=nl.float32, buffer=nl.psum)
            for t in range(NT):
                for oi in range(OW // 128):
                    nisa.nc_matmul(dst=acc[:, oi, :kw], stationary=gsb[:, t, oi * 128:(oi + 1) * 128], moving=xs[:, t, k0:k0 + kw],
                                   accumulate=t > 0)
            res = nl.ndarray((128, OW // 128, kw), dtype=nl.float32, buffer=nl.sbuf)
            for oi in range(OW // 128):
                nisa.tensor_scalar(dst=res[:, oi, :], data=acc[:, oi, :kw], op0=nl.multiply, operand0=cs[:, 2:3])
            nisa.dma_copy(dst=dw.ap(pattern=[[C, 128], [128 * C, OW // 128], [1, kw]], offset=v0 * C + k0), src=res)
    return gr, dw
@nki.jit
def _k_lm_dwa(th, lse, tgt, ns, x, consts, gsc, prev, sq=1):
    N, V = th.shape
    C = x.shape[1]
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NT = N // 128
    VC = V // nc
    OW = 256
    TB = 8 if NT % 8 == 0 else NT
    KG = (C + 511) // 512
    assert VC % OW == 0 and C % 128 == 0, (V, C)
    gr = nl.ndarray((N, V), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    dw = nl.ndarray((V, C), dtype=nl.float32, buffer=nl.shared_hbm)
    cs = nl.ndarray((128, 3), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs[:, 0:1], src=consts.ap(pattern=[[0, 128], [1, 1]], offset=1))
    nisa.dma_copy(dst=cs[:, 1:2], src=consts.ap(pattern=[[0, 128], [1, 1]], offset=2 + pid))
    nisa.dma_copy(dst=cs[:, 2:3], src=gsc.ap(pattern=[[0, 128], [1, 1]], offset=0))
    io = nl.ndarray((128, OW), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=io, pattern=[[1, OW]], offset=0, channel_multiplier=0)
    pt = nl.ndarray((128, 3, NT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pt[:, 0, :], src=lse.ap(pattern=[[1, 128], [128, NT]], offset=0))
    nisa.tensor_scalar(dst=pt[:, 0, :], data=pt[:, 0, :], op0=nl.multiply, operand0=-1.0)
    nisa.dma_copy(dst=pt[:, 1, :], src=tgt.ap(pattern=[[1, 128], [128, NT]], offset=0))
    nisa.tensor_scalar(dst=pt[:, 1, :], data=pt[:, 1, :], op0=nl.subtract, operand0=cs[:, 1:2])
    nisa.dma_copy(dst=pt[:, 2, :], src=ns.ap(pattern=[[1, 128], [128, NT]], offset=0))
    xs = nl.ndarray((128, NT, C), dtype=x.dtype, buffer=nl.sbuf)
    for q in range(NT // TB):
        nisa.dma_copy(dst=xs[:, q * TB:(q + 1) * TB, :], src=x.ap(pattern=[[C, 128], [128 * C, TB], [1, C]], offset=q * TB * 128 * C))
    for og in range(VC // OW):
        v0 = pid * VC + og * OW
        iv = nl.ndarray((128, OW), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=iv, data=io, op0=nl.add, operand0=float(og * OW))
        gsb = nl.ndarray((128, NT, OW), dtype=nl.bfloat16, buffer=nl.sbuf)
        for q in range(NT // TB):
            tsb = nl.ndarray((128, TB, OW), dtype=th.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=tsb, src=th.ap(pattern=[[V, 128], [128 * V, TB], [1, OW]], offset=q * TB * 128 * V + v0))
            for j0 in range(0, TB, 4):
                js = range(j0, min(j0 + 4, TB))
                pq, uq = [None] * TB, [None] * TB
                for j in js:
                    pq[j] = nl.ndarray((128, OW), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=pq[j], op=nl.exp, data=tsb[:, j, :], scale=cs[:, 0:1], bias=pt[:, 0, q * TB + j:q * TB + j + 1])
                for j in js:
                    uq[j] = nl.ndarray((128, OW), dtype=nl.float32, buffer=nl.sbuf)
                    if sq:
                        nisa.activation(dst=uq[j], op=nl.square, data=tsb[:, j, :])
                    else:
                        nisa.tensor_tensor(dst=uq[j], data1=tsb[:, j, :], data2=tsb[:, j, :], op=nl.multiply)
                for j in js:
                    nisa.tensor_scalar(dst=uq[j], data=uq[j], op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                                       engine=nisa.engine.scalar)
                for j in js:
                    nisa.scalar_tensor_tensor(dst=pq[j], data=iv, op0=nl.equal, operand0=pt[:, 1, q * TB + j:q * TB + j + 1],
                                              op1=nl.subtract, operand1=pq[j])
                for j in js:
                    nisa.scalar_tensor_tensor(dst=gsb[:, q * TB + j, :], data=pq[j], op0=nl.multiply,
                                              operand0=pt[:, 2, q * TB + j:q * TB + j + 1], op1=nl.multiply, operand1=uq[j])
            nisa.dma_copy(dst=gr.ap(pattern=[[V, 128], [128 * V, TB], [1, OW]], offset=q * TB * 128 * V + v0),
                          src=gsb[:, q * TB:(q + 1) * TB, :])
        for kg in range(KG):
            k0 = kg * 512
            kw = min(512, C - k0)
            acc = nl.ndarray((128, OW // 128, 512), dtype=nl.float32, buffer=nl.psum)
            for t in range(NT):
                for oi in range(OW // 128):
                    nisa.nc_matmul(dst=acc[:, oi, :kw], stationary=gsb[:, t, oi * 128:(oi + 1) * 128], moving=xs[:, t, k0:k0 + kw],
                                   accumulate=t > 0)
            res = nl.ndarray((128, OW // 128, kw), dtype=nl.float32, buffer=nl.sbuf)
            pv = nl.ndarray((128, OW // 128, kw), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=pv, src=prev.ap(pattern=[[C, 128], [128 * C, OW // 128], [1, kw]], offset=v0 * C + k0))
            for oi in range(OW // 128):
                nisa.scalar_tensor_tensor(dst=res[:, oi, :], data=acc[:, oi, :kw], op0=nl.multiply, operand0=cs[:, 2:3], op1=nl.add,
                                          operand1=pv[:, oi, :])
            nisa.dma_copy(dst=dw.ap(pattern=[[C, 128], [128 * C, OW // 128], [1, kw]], offset=v0 * C + k0), src=res)
    return gr, dw
@nki.jit
def _k_embed_bwd_sorted(g, perm, slot, tgt, tmeta, zero_rows):
    N, D = g.shape
    V = zero_rows.shape[0]
    NTILE = N // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    DH = D // nc
    c0 = pid * DH
    NCH = (DH + 511) // 512
    out = nl.ndarray((V + 128, D), dtype=nl.float32, buffer=nl.shared_hbm)
    KR = 1
    while KR < 16 and KR * 2 * DH <= 8192 and (V // 128) % (KR * 2) == 0:
        KR = KR * 2
    zt = nl.ndarray((128, KR * DH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zt, value=0.0)
    for r in nl.affine_range(V // (128 * KR)):
        nisa.dma_copy(dst=out.ap(pattern=[[KR * D, 128], [D, KR], [1, DH]], offset=r * 128 * KR * D + c0), src=zt)
    nisa.dma_copy(dst=out.ap(pattern=[[D, 128], [1, DH]], offset=V * D + c0), src=zt[:, 0:DH])
    nisa.core_barrier(data=out, cores=(0, 1))
    iota_row = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=iota_row, pattern=[[1, 128]], offset=0, channel_multiplier=0)
    iota_col = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=iota_col, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    carry = nl.ndarray((1, DH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=carry, value=0.0)
    for j in nl.sequential_range(NTILE):
        pidx = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pidx, src=perm.ap(pattern=[[1, 128], [1, 1]], offset=j * 128))
        gt = nl.ndarray((128, DH), dtype=g.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=gt, src=g.ap(pattern=[[D, 128], [1, DH]], offset=c0, vector_offset=pidx, indirect_dim=0))
        sl = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sl, src=slot.ap(pattern=[[1, 128], [1, 1]], offset=j * 128))
        sel = nl.ndarray((128, 128), dtype=g.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sel, data=iota_row, op0=nl.equal, operand0=sl)
        tgi = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=tgi, src=tgt.ap(pattern=[[1, 128], [1, 1]], offset=j * 128))
        lastb = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lastb, src=tmeta.ap(pattern=[[0, 128], [1, 1]], offset=j))
        cin = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cin, src=tmeta.ap(pattern=[[0, 1], [1, 1]], offset=NTILE + j))
        selc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=selc, data1=iota_col, data2=lastb, op=nl.equal)
        for ci in range(NCH):
            cs = ci * 512
            CW = min(512, DH - cs)
            ps = nl.ndarray((128, CW), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps, stationary=sel, moving=gt[:, cs:cs + CW])
            part = nl.ndarray((128, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=part, src=ps)
            nisa.scalar_tensor_tensor(dst=part[0:1, :], data=carry[0:1, cs:cs + CW], op0=nl.multiply,
                                      operand0=cin, op1=nl.add, operand1=part[0:1, :])
            cps = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=cps, stationary=selc, moving=part)
            nisa.tensor_copy(dst=carry[0:1, cs:cs + CW], src=cps)
            dst_ap = out.ap(pattern=[[D, 128], [1, CW]], offset=c0 + cs, vector_offset=tgi, indirect_dim=0)
            nisa.dma_compute(dst=dst_ap, srcs=[dst_ap, part], reduce_op=nl.add)
    return out
@nki.jit
def _k_embed_acc_sorted(g, perm, slot, tgt, tmeta, acc):
    D = g.shape[1]
    V = acc.shape[0] - 128
    NTILE = perm.shape[0] // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    DH = D // nc
    c0 = pid * DH
    NCH = (DH + 511) // 512
    out = acc
    dummy = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    zd = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zd, value=0.0)
    nisa.dma_copy(dst=dummy, src=zd)
    iota_row = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=iota_row, pattern=[[1, 128]], offset=0, channel_multiplier=0)
    iota_col = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=iota_col, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    carry = nl.ndarray((1, DH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=carry, value=0.0)
    for j in nl.sequential_range(NTILE):
        pidx = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pidx, src=perm.ap(pattern=[[1, 128], [1, 1]], offset=j * 128))
        gt = nl.ndarray((128, DH), dtype=g.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=gt, src=g.ap(pattern=[[D, 128], [1, DH]], offset=c0, vector_offset=pidx, indirect_dim=0))
        sl = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sl, src=slot.ap(pattern=[[1, 128], [1, 1]], offset=j * 128))
        sel = nl.ndarray((128, 128), dtype=g.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sel, data=iota_row, op0=nl.equal, operand0=sl)
        tgi = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=tgi, src=tgt.ap(pattern=[[1, 128], [1, 1]], offset=j * 128))
        lastb = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lastb, src=tmeta.ap(pattern=[[0, 128], [1, 1]], offset=j))
        cin = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cin, src=tmeta.ap(pattern=[[0, 1], [1, 1]], offset=NTILE + j))
        selc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=selc, data1=iota_col, data2=lastb, op=nl.equal)
        for ci in range(NCH):
            cs = ci * 512
            CW = min(512, DH - cs)
            ps = nl.ndarray((128, CW), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps, stationary=sel, moving=gt[:, cs:cs + CW])
            part = nl.ndarray((128, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=part, src=ps)
            nisa.scalar_tensor_tensor(dst=part[0:1, :], data=carry[0:1, cs:cs + CW], op0=nl.multiply,
                                      operand0=cin, op1=nl.add, operand1=part[0:1, :])
            cps = nl.ndarray((1, CW), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=cps, stationary=selc, moving=part)
            nisa.tensor_copy(dst=carry[0:1, cs:cs + CW], src=cps)
            dst_ap = out.ap(pattern=[[D, 128], [1, CW]], offset=c0 + cs, vector_offset=tgi, indirect_dim=0)
            nisa.dma_compute(dst=dst_ap, srcs=[dst_ap, part], reduce_op=nl.add)
    return dummy
@nki.jit
def _k_embed_gather(table, ids):
    N = ids.shape[0]
    D = table.shape[1]
    out = nl.ndarray((N, D), dtype=table.dtype, buffer=nl.shared_hbm)
    for j in nl.affine_range(N // 128):
        idx = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=ids.ap(pattern=[[1, 128], [1, 1]], offset=j * 128))
        rows = nl.ndarray((128, D), dtype=table.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows, src=table.ap(pattern=[[D, 128], [1, D]], offset=0, vector_offset=idx, indirect_dim=0))
        nisa.dma_copy(dst=out[j * 128:(j + 1) * 128, :], src=rows)
    return out
@nki.jit
def _k_rows_scatter(rows, pos, out):
    M = rows.shape[0]
    D = rows.shape[1]
    dummy = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    zd = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zd, value=0.0)
    nisa.dma_copy(dst=dummy, src=zd)
    for j in nl.affine_range(M // 128):
        idx = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=pos.ap(pattern=[[1, 128], [1, 1]], offset=j * 128))
        r = nl.ndarray((128, D), dtype=rows.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=r, src=rows[j * 128:(j + 1) * 128, :])
        nisa.dma_copy(dst=out.ap(pattern=[[D, 128], [1, D]], offset=0, vector_offset=idx, indirect_dim=0), src=r)
    return dummy
def _k_embed_meta(ids, V):
    ids = _np.asarray(ids).reshape(-1)
    N = ids.size
    NT = N // 128
    perm = _np.argsort(ids, kind='stable').astype(_np.int32)
    s = ids[perm].reshape(NT, 128)
    newrun = _np.ones((NT, 128), dtype=bool)
    newrun[:, 1:] = s[:, 1:] != s[:, :-1]
    pos = _np.broadcast_to(_np.arange(128), (NT, 128))
    slot = _np.maximum.accumulate(_np.where(newrun, pos, 0), axis=1)
    tgt = _np.where(newrun, s, V + pos).astype(_np.int32)
    cont = _np.zeros(NT, dtype=bool)
    cont[:-1] = s[:-1, -1] == s[1:, 0]
    last = slot[:, -1]
    rows = _np.nonzero(cont)[0]
    tgt[rows, last[rows]] = V + last[rows]
    cin = _np.zeros(NT, dtype=_np.float32)
    cin[1:] = cont[:-1]
    return perm, slot.astype(_np.float32).reshape(-1), tgt.reshape(-1), _np.stack([last.astype(_np.float32), cin])
_KW_A256_F = wrap_nki(_k_attn256_fwd)
_KW_A256_B = wrap_nki(_k_attn256_bwd)
_KW_NT = wrap_nki(_k_mm_nt)
_KW_NN = wrap_nki(_k_mm_nn)
_KW_NNS = wrap_nki(_k_mm_nn_stream)
_KW_TN = wrap_nki(_k_mm_tn)
_KW_TNA = wrap_nki(_k_mm_tn_acc)
_KW_MF = wrap_nki(_k_mlp_fwd)
_KW_MFP = wrap_nki(_k_mlp_fwd_pk)
_KW_MB = wrap_nki(_k_mlp_bwd_in)
_KW_F8Q = wrap_nki(_k_f8_quant)
_KW_MF8 = wrap_nki(_k_mlp_fwd_f8)
_KW_MB8 = wrap_nki(_k_mlp_bwd_in_f8)
_KW_TN8 = wrap_nki(_k_mm_tn_f8)
_KW_TNA8 = wrap_nki(_k_mm_tn_f8a)
_KW_HCE = wrap_nki(_k_head_ce)
_KW_HXF = wrap_nki(_k_hx_fwd)
_KW_HXDW = wrap_nki(_k_hx_dw)
_KW_HXDX = wrap_nki(_k_hx_dx)
_KW_HXDX8 = wrap_nki(_k_hx_dx8)
_KW_LMF8 = wrap_nki(_k_lm_fwd8)
_KW_LMDW = wrap_nki(_k_lm_dw)
_KW_LMDWA = wrap_nki(_k_lm_dwa)
_KW_EMB = wrap_nki(_k_embed_bwd_sorted)
_KW_ACC = wrap_nki(_k_embed_acc_sorted)
_KW_GAT = wrap_nki(_k_embed_gather)
_KW_SCAT = wrap_nki(_k_rows_scatter)
class _KDocAttn256(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, ds):
        out, lse = _KW_A256_F[(2,)](q, k, v, ds)
        ctx.save_for_backward(q, k, v, out, lse, ds)
        return out
    @staticmethod
    def backward(ctx, do):
        q, k, v, out, lse, ds = ctx.saved_tensors
        dq, dk, dv = _KW_A256_B[(2,)](q, k, v, out, do.contiguous(), lse, ds)
        return dq, dk, dv, None
def _ap_shift_consts(device=None):
    s = torch.zeros(128, 256, dtype=torch.bfloat16)
    i = torch.arange(127)
    s[i, i + 1] = 1
    s[127, 128] = 1
    return s.to(device) if device is not None else s
@nki.jit
def _k_attn_pro_fwd(xa, wqkv_t, cos, sin, keep, ve, shc):
    N, C = xa.shape
    T, HALF = cos.shape
    D = 2 * HALF
    H, HKV = _AP_HEADS
    QW, KW = H * D, HKV * D
    has_ve = ve.shape[0] == N
    WCOL = QW + 2 * KW + (256 if has_ve else 0)
    B = N // T
    CC = C // 128
    NT = T // 128
    P = _AP_KEY_OFFSET
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    BC = B // nc
    bf = xa.dtype
    f32 = nl.float32
    assert wqkv_t.shape[1] == WCOL and B % nc == 0 and QW % 512 == 0 and KW == 512 and C % 128 == 0 and T % 128 == 0
    assert D == 256
    qT_out = nl.ndarray((B * H, D, T), dtype=bf, buffer=nl.shared_hbm)
    kT_out = nl.ndarray((B * HKV, D, T), dtype=bf, buffer=nl.shared_hbm)
    vT_out = nl.ndarray((B * HKV, D, T), dtype=bf, buffer=nl.shared_hbm)
    v_out = nl.ndarray((B * HKV, T, D), dtype=bf, buffer=nl.shared_hbm)
    qr_out = nl.ndarray((N, QW), dtype=bf, buffer=nl.shared_hbm)
    kr_out = nl.ndarray((N, KW), dtype=bf, buffer=nl.shared_hbm)
    g_out = nl.ndarray((N, HKV), dtype=f32, buffer=nl.shared_hbm) if has_ve else None
    w = nl.ndarray((128, CC, WCOL), dtype=bf, buffer=nl.sbuf)
    for cc in range(CC):
        nisa.dma_copy(dst=w[:, cc, :], src=wqkv_t[cc * 128:(cc + 1) * 128, :])
    shs = nl.ndarray((128, 256), dtype=bf, buffer=nl.sbuf)
    nisa.dma_copy(dst=shs, src=shc)
    eps = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=eps, value=_AP_EPS)
    QB = QW // 512
    for bi in range(BC):
        b = pid * BC + bi
        kprev = None
        for tt in range(NT):
            t0 = tt * 128
            r0 = b * T + t0
            xr = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=xr, src=xa[r0:r0 + 128, :])
            kp = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=kp, src=keep[r0:r0 + 128, :])
            cq = nl.ndarray((128, H, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=cq, src=cos.ap(pattern=[[HALF, 128], [0, H], [1, HALF]], offset=t0 * HALF))
            sq = nl.ndarray((128, H, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=sq, src=sin.ap(pattern=[[HALF, 128], [0, H], [1, HALF]], offset=t0 * HALF))
            ck = nl.ndarray((128, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=ck, src=cos[t0:t0 + 128, :])
            sk = nl.ndarray((128, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=sk, src=sin[t0:t0 + 128, :])
            xt = nl.ndarray((128, CC, 128), dtype=bf, buffer=nl.sbuf)
            for g0 in range(0, CC, 8):
                gn = min(8, CC - g0)
                tp = nl.ndarray((128, gn, 128), dtype=bf, buffer=nl.psum)
                for j in range(gn):
                    nisa.nc_transpose(dst=tp[:, j, :], data=xr[:, (g0 + j) * 128:(g0 + j + 1) * 128])
                nisa.tensor_copy(dst=xt[:, g0:g0 + gn, :], src=tp, engine=nisa.engine.vector)
            psq = nl.ndarray((128, QB, 512), dtype=f32, buffer=nl.psum)
            for cc in range(CC):
                for j in range(QB):
                    nisa.nc_matmul(dst=psq[:, j, :], stationary=xt[:, cc, :], moving=w[:, cc, j * 512:(j + 1) * 512],
                                   accumulate=cc > 0)
            qrb = nl.ndarray((128, QB, 512), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_copy(dst=qrb, src=psq, engine=nisa.engine.vector)
            nisa.dma_copy(dst=qr_out.ap(pattern=[[QW, 128], [512, QB], [1, 512]], offset=r0 * QW), src=qrb)
            ssq = nl.ndarray((128, H), dtype=f32, buffer=nl.sbuf)
            junk = nl.ndarray((128, D), dtype=f32, buffer=nl.sbuf)
            for h in range(H):
                nisa.activation(dst=junk, op=nl.square, data=qrb[:, h // 2, (h % 2) * D:(h % 2 + 1) * D],
                                reduce_op=nl.add, reduce_res=ssq[:, h:h + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
            rq = nl.ndarray((128, H), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=rq, op=nl.rsqrt, data=ssq, scale=1.0 / D, bias=eps)
            nisa.tensor_scalar(dst=rq, data=rq, op0=nl.multiply, operand0=QK_SHARP / math.sqrt(D))
            qn = nl.ndarray((128, H, D), dtype=bf, buffer=nl.sbuf)
            for h in range(H):
                nisa.activation(dst=qn[:, h, :], op=nl.copy, data=qrb[:, h // 2, (h % 2) * D:(h % 2 + 1) * D],
                                scale=rq[:, h:h + 1])
            t1 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            t2 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            qo = nl.ndarray((128, H, D), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t1, data1=qn[:, :, 0:HALF], data2=cq, op=nl.multiply)
            nisa.tensor_tensor(dst=t2, data1=qn[:, :, HALF:D], data2=sq, op=nl.multiply)
            nisa.tensor_tensor(dst=qo[:, :, 0:HALF], data1=t1, data2=t2, op=nl.add)
            t3 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            t4 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t3, data1=qn[:, :, HALF:D], data2=cq, op=nl.multiply)
            nisa.tensor_tensor(dst=t4, data1=qn[:, :, 0:HALF], data2=sq, op=nl.multiply)
            nisa.tensor_tensor(dst=qo[:, :, HALF:D], data1=t3, data2=t4, op=nl.subtract)
            qTt = nl.ndarray((128, 2 * H, 128), dtype=bf, buffer=nl.sbuf)
            for g0 in range(0, 2 * H, 8):
                gn = min(8, 2 * H - g0)
                tq = nl.ndarray((128, gn, 128), dtype=bf, buffer=nl.psum)
                for j in range(gn):
                    jj = g0 + j
                    nisa.nc_transpose(dst=tq[:, j, :], data=qo[:, jj // 2, (jj % 2) * 128:(jj % 2 + 1) * 128])
                nisa.tensor_copy(dst=qTt[:, g0:g0 + gn, :], src=tq, engine=nisa.engine.scalar)
            nisa.dma_copy(dst=qT_out.ap(pattern=[[T, 128], [128 * T, 2 * H], [1, 128]], offset=b * H * D * T + t0), src=qTt)
            psk = nl.ndarray((128, KW), dtype=f32, buffer=nl.psum)
            psv = nl.ndarray((128, KW), dtype=f32, buffer=nl.psum)
            for cc in range(CC):
                nisa.nc_matmul(dst=psk, stationary=xt[:, cc, :], moving=w[:, cc, QW:QW + KW], accumulate=cc > 0)
                nisa.nc_matmul(dst=psv, stationary=xt[:, cc, :], moving=w[:, cc, QW + KW:QW + 2 * KW], accumulate=cc > 0)
            krb = nl.ndarray((128, KW), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_copy(dst=krb, src=psk, engine=nisa.engine.vector)
            nisa.dma_copy(dst=kr_out[r0:r0 + 128, :], src=krb)
            ssk = nl.ndarray((128, HKV), dtype=f32, buffer=nl.sbuf)
            for h in range(HKV):
                nisa.activation(dst=junk, op=nl.square, data=krb[:, h * D:(h + 1) * D], reduce_op=nl.add,
                                reduce_res=ssk[:, h:h + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
            rk = nl.ndarray((128, HKV), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=rk, op=nl.rsqrt, data=ssk, scale=1.0 / D, bias=eps)
            kn = nl.ndarray((128, KW), dtype=bf, buffer=nl.sbuf)
            for h in range(HKV):
                nisa.activation(dst=kn[:, h * D:(h + 1) * D], op=nl.copy, data=krb[:, h * D:(h + 1) * D], scale=rk[:, h:h + 1])
            kf = nl.ndarray((128, KW), dtype=bf, buffer=nl.sbuf)
            for h in range(HKV):
                c0 = h * D
                u1 = nl.ndarray((128, HALF), dtype=f32, buffer=nl.sbuf)
                u2 = nl.ndarray((128, HALF), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=u1, data1=kn[:, c0:c0 + HALF], data2=ck, op=nl.multiply)
                nisa.tensor_tensor(dst=u2, data1=kn[:, c0 + HALF:c0 + D], data2=sk, op=nl.multiply)
                nisa.tensor_tensor(dst=kf[:, c0:c0 + HALF], data1=u1, data2=u2, op=nl.add)
                u3 = nl.ndarray((128, HALF), dtype=f32, buffer=nl.sbuf)
                u4 = nl.ndarray((128, HALF), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=u3, data1=kn[:, c0 + HALF:c0 + D], data2=ck, op=nl.multiply)
                nisa.tensor_tensor(dst=u4, data1=kn[:, c0:c0 + HALF], data2=sk, op=nl.multiply)
                nisa.tensor_tensor(dst=kf[:, c0 + HALF:c0 + D], data1=u3, data2=u4, op=nl.subtract)
            psh = nl.ndarray((128, KW), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=psh, stationary=shs[:, 0:128], moving=kf, accumulate=False)
            if kprev is not None:
                nisa.nc_matmul(dst=psh, stationary=shs[:, 128:256], moving=kprev, accumulate=True)
            ko = nl.ndarray((128, KW), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ko, src=kf, engine=nisa.engine.scalar)
            for h in range(HKV):
                c0 = h * D
                nisa.tensor_scalar(dst=ko[:, c0 + HALF - P:c0 + HALF], data=psh[:, c0 + HALF - P:c0 + HALF],
                                   op0=nl.multiply, operand0=kp)
                nisa.tensor_scalar(dst=ko[:, c0 + D - P:c0 + D], data=psh[:, c0 + D - P:c0 + D], op0=nl.multiply, operand0=kp)
            kprev = kf
            tk = nl.ndarray((128, 2 * HKV, 128), dtype=bf, buffer=nl.psum)
            for j in range(2 * HKV):
                nisa.nc_transpose(dst=tk[:, j, :], data=ko[:, j * 128:(j + 1) * 128])
            kTt = nl.ndarray((128, 2 * HKV, 128), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_copy(dst=kTt, src=tk, engine=nisa.engine.scalar)
            nisa.dma_copy(dst=kT_out.ap(pattern=[[T, 128], [128 * T, 2 * HKV], [1, 128]], offset=b * HKV * D * T + t0), src=kTt)
            vo = nl.ndarray((128, KW), dtype=bf, buffer=nl.sbuf)
            if has_ve:
                ver = nl.ndarray((128, KW), dtype=bf, buffer=nl.sbuf)
                nisa.dma_copy(dst=ver, src=ve[r0:r0 + 128, :])
                psg = nl.ndarray((128, HKV), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=psg, stationary=xt[:, 0, :], moving=w[:, 0, QW + 2 * KW:QW + 2 * KW + HKV], accumulate=False)
                gate = nl.ndarray((128, HKV), dtype=f32, buffer=nl.sbuf)
                nisa.activation(dst=gate, op=nl.sigmoid, data=psg)
                nisa.tensor_scalar(dst=gate, data=gate, op0=nl.multiply, operand0=3.0)
                nisa.dma_copy(dst=g_out[r0:r0 + 128, :], src=gate)
                for h in range(HKV):
                    nisa.scalar_tensor_tensor(dst=vo[:, h * D:(h + 1) * D], data=ver[:, h * D:(h + 1) * D], op0=nl.multiply,
                                              operand0=gate[:, h:h + 1], op1=nl.add, operand1=psv[:, h * D:(h + 1) * D])
            else:
                nisa.tensor_copy(dst=vo, src=psv, engine=nisa.engine.vector)
            for h in range(HKV):
                nisa.dma_copy(dst=v_out[b * HKV + h, t0:t0 + 128, :], src=vo[:, h * D:(h + 1) * D])
            tv = nl.ndarray((128, 2 * HKV, 128), dtype=bf, buffer=nl.psum)
            for j in range(2 * HKV):
                nisa.nc_transpose(dst=tv[:, j, :], data=vo[:, j * 128:(j + 1) * 128])
            vTt = nl.ndarray((128, 2 * HKV, 128), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vTt, src=tv, engine=nisa.engine.vector)
            nisa.dma_copy(dst=vT_out.ap(pattern=[[T, 128], [128 * T, 2 * HKV], [1, 128]], offset=b * HKV * D * T + t0), src=vTt)
    if has_ve:
        return qT_out, kT_out, v_out, vT_out, qr_out, kr_out, g_out
    return qT_out, kT_out, v_out, vT_out, qr_out, kr_out
@nki.jit
def _k_attn_pro_bwd(dqt, dkt, dvt, qr, kr, gate, ve, cos, sin, keep, agl=None):
    BH, D, T = dqt.shape
    HALF = D // 2
    N = qr.shape[0]
    B = N // T
    H = BH // B
    HKV = dkt.shape[0] // B
    QW, KW = H * D, HKV * D
    QKW = QW + 2 * KW
    has_ve = ve.shape[0] == N
    NT = T // 128
    P = _AP_KEY_OFFSET
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    BC = B // nc
    bf = dqt.dtype
    f32 = nl.float32
    s_q = QK_SHARP / math.sqrt(D)
    assert HALF == 128 and B % nc == 0 and T % 128 == 0
    QKWX = QKW + (256 if has_ve else 0)
    dqkv = nl.ndarray((N, QKWX), dtype=bf, buffer=nl.shared_hbm)
    dve_out = nl.ndarray((N, KW), dtype=bf, buffer=nl.shared_hbm) if has_ve else None
    eps = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=eps, value=_AP_EPS)
    assert agl is None or (has_ve and HKV + H <= 128), (H, HKV)
    for bi in range(BC):
        b = pid * BC + bi
        if agl is not None:
            alb = nl.ndarray((128, NT, H), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=alb, src=agl.ap(pattern=[[H, 128], [128 * H, NT], [1, H]], offset=b * T * H))
        for tt in range(NT):
            t0 = tt * 128
            r0 = b * T + t0
            last = tt == NT - 1
            gq = nl.ndarray((128, 2 * H, 128), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=gq, src=dqt.ap(pattern=[[T, 128], [128 * T, 2 * H], [1, 128]], offset=b * H * D * T + t0))
            gk = nl.ndarray((128, 2 * HKV, 128), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=gk, src=dkt.ap(pattern=[[T, 128], [128 * T, 2 * HKV], [1, 128]], offset=b * HKV * D * T + t0))
            gv = nl.ndarray((128, 2 * HKV, 128), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=gv, src=dvt.ap(pattern=[[T, 128], [128 * T, 2 * HKV], [1, 128]], offset=b * HKV * D * T + t0))
            gx = nl.ndarray((128, 2 * HKV, 128), dtype=bf, buffer=nl.sbuf)
            kpn = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            if last:
                nisa.memset(dst=gx, value=0.0)
                nisa.memset(dst=kpn, value=0.0)
                nisa.dma_copy(dst=gx[:, :, 0:127],
                              src=dkt.ap(pattern=[[T, 128], [128 * T, 2 * HKV], [1, 127]], offset=b * HKV * D * T + t0 + 1))
                nisa.dma_copy(dst=kpn[0:127, :], src=keep[r0 + 1:r0 + 128, :])
            else:
                nisa.dma_copy(dst=gx, src=dkt.ap(pattern=[[T, 128], [128 * T, 2 * HKV], [1, 128]], offset=b * HKV * D * T + t0 + 1))
                nisa.dma_copy(dst=kpn, src=keep[r0 + 1:r0 + 129, :])
            dq1 = nl.ndarray((128, H, HALF), dtype=bf, buffer=nl.sbuf)
            dq2 = nl.ndarray((128, H, HALF), dtype=bf, buffer=nl.sbuf)
            tq1 = nl.ndarray((128, H, 128), dtype=bf, buffer=nl.psum)
            for h in range(H):
                nisa.nc_transpose(dst=tq1[:, h, :], data=gq[:, 2 * h, :])
            nisa.tensor_copy(dst=dq1, src=tq1, engine=nisa.engine.vector)
            tq2 = nl.ndarray((128, H, 128), dtype=bf, buffer=nl.psum)
            for h in range(H):
                nisa.nc_transpose(dst=tq2[:, h, :], data=gq[:, 2 * h + 1, :])
            nisa.tensor_copy(dst=dq2, src=tq2, engine=nisa.engine.scalar)
            kv8 = nl.ndarray((128, 8, 128), dtype=bf, buffer=nl.psum)
            dk1 = nl.ndarray((128, HKV, HALF), dtype=bf, buffer=nl.sbuf)
            dk2 = nl.ndarray((128, HKV, HALF), dtype=bf, buffer=nl.sbuf)
            dv1 = nl.ndarray((128, HKV, HALF), dtype=bf, buffer=nl.sbuf)
            dv2 = nl.ndarray((128, HKV, HALF), dtype=bf, buffer=nl.sbuf)
            dx1 = nl.ndarray((128, HKV, HALF), dtype=bf, buffer=nl.sbuf)
            dx2 = nl.ndarray((128, HKV, HALF), dtype=bf, buffer=nl.sbuf)
            for h in range(HKV):
                nisa.nc_transpose(dst=kv8[:, h, :], data=gk[:, 2 * h, :])
                nisa.nc_transpose(dst=kv8[:, HKV + h, :], data=gk[:, 2 * h + 1, :])
                nisa.nc_transpose(dst=kv8[:, 2 * HKV + h, :], data=gv[:, 2 * h, :])
                nisa.nc_transpose(dst=kv8[:, 3 * HKV + h, :], data=gv[:, 2 * h + 1, :])
            nisa.tensor_copy(dst=dk1, src=kv8[:, 0:HKV, :], engine=nisa.engine.vector)
            nisa.tensor_copy(dst=dk2, src=kv8[:, HKV:2 * HKV, :], engine=nisa.engine.vector)
            nisa.tensor_copy(dst=dv1, src=kv8[:, 2 * HKV:3 * HKV, :], engine=nisa.engine.scalar)
            nisa.tensor_copy(dst=dv2, src=kv8[:, 3 * HKV:4 * HKV, :], engine=nisa.engine.scalar)
            kx = nl.ndarray((128, 2 * HKV, 128), dtype=bf, buffer=nl.psum)
            for h in range(HKV):
                nisa.nc_transpose(dst=kx[:, h, :], data=gx[:, 2 * h, :])
                nisa.nc_transpose(dst=kx[:, HKV + h, :], data=gx[:, 2 * h + 1, :])
            nisa.tensor_copy(dst=dx1, src=kx[:, 0:HKV, :], engine=nisa.engine.vector)
            nisa.tensor_copy(dst=dx2, src=kx[:, HKV:2 * HKV, :], engine=nisa.engine.vector)
            qrt = nl.ndarray((128, H, D), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=qrt, src=qr.ap(pattern=[[QW, 128], [D, H], [1, D]], offset=r0 * QW))
            krt = nl.ndarray((128, HKV, D), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=krt, src=kr.ap(pattern=[[KW, 128], [D, HKV], [1, D]], offset=r0 * KW))
            cq = nl.ndarray((128, H, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=cq, src=cos.ap(pattern=[[HALF, 128], [0, H], [1, HALF]], offset=t0 * HALF))
            sq = nl.ndarray((128, H, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=sq, src=sin.ap(pattern=[[HALF, 128], [0, H], [1, HALF]], offset=t0 * HALF))
            ck = nl.ndarray((128, HKV, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=ck, src=cos.ap(pattern=[[HALF, 128], [0, HKV], [1, HALF]], offset=t0 * HALF))
            sk = nl.ndarray((128, HKV, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=sk, src=sin.ap(pattern=[[HALF, 128], [0, HKV], [1, HALF]], offset=t0 * HALF))
            junk = nl.ndarray((128, D), dtype=f32, buffer=nl.sbuf)
            ssq = nl.ndarray((128, H), dtype=f32, buffer=nl.sbuf)
            for h in range(H):
                nisa.activation(dst=junk, op=nl.square, data=qrt[:, h, :], reduce_op=nl.add, reduce_res=ssq[:, h:h + 1],
                                reduce_cmd=nisa.reduce_cmd.reset_reduce)
            rq = nl.ndarray((128, H), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=rq, op=nl.rsqrt, data=ssq, scale=1.0 / D, bias=eps)
            qh = nl.ndarray((128, H, D), dtype=f32, buffer=nl.sbuf)
            for h in range(H):
                nisa.activation(dst=qh[:, h, :], op=nl.copy, data=qrt[:, h, :], scale=rq[:, h:h + 1])
            dqn = nl.ndarray((128, H, D), dtype=f32, buffer=nl.sbuf)
            a1 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            a2 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=a1, data1=dq1, data2=cq, op=nl.multiply)
            nisa.tensor_tensor(dst=a2, data1=dq2, data2=sq, op=nl.multiply)
            nisa.tensor_tensor(dst=dqn[:, :, 0:HALF], data1=a1, data2=a2, op=nl.subtract)
            a3 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            a4 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=a3, data1=dq1, data2=sq, op=nl.multiply)
            nisa.tensor_tensor(dst=a4, data1=dq2, data2=cq, op=nl.multiply)
            nisa.tensor_tensor(dst=dqn[:, :, HALF:D], data1=a3, data2=a4, op=nl.add)
            pq = nl.ndarray((128, H, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=pq, data1=dqn, data2=qh, op=nl.multiply)
            mq = nl.ndarray((128, H), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=mq, op=nl.add, data=pq, axis=2)
            nisa.tensor_scalar(dst=mq, data=mq, op0=nl.multiply, operand0=1.0 / D)
            nrs = nl.ndarray((128, H), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=nrs, data=rq, op0=nl.multiply, operand0=-s_q)
            dqo = nl.ndarray((128, H, D), dtype=bf, buffer=nl.sbuf)
            for h in range(H):
                nisa.scalar_tensor_tensor(dst=pq[:, h, :], data=qh[:, h, :], op0=nl.multiply, operand0=mq[:, h:h + 1],
                                          op1=nl.subtract, operand1=dqn[:, h, :])
                nisa.tensor_scalar(dst=dqo[:, h, :], data=pq[:, h, :], op0=nl.multiply, operand0=nrs[:, h:h + 1])
            nisa.dma_copy(dst=dqkv.ap(pattern=[[QKWX, 128], [D, H], [1, D]], offset=r0 * QKWX), src=dqo)
            dkc1 = nl.ndarray((128, HKV, HALF), dtype=f32, buffer=nl.sbuf)
            dkc2 = nl.ndarray((128, HKV, HALF), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=dkc1, src=dk1, engine=nisa.engine.vector)
            nisa.tensor_copy(dst=dkc2, src=dk2, engine=nisa.engine.scalar)
            nisa.tensor_scalar(dst=dkc1[:, :, HALF - P:HALF], data=dx1[:, :, HALF - P:HALF], op0=nl.multiply, operand0=kpn)
            nisa.tensor_scalar(dst=dkc2[:, :, HALF - P:HALF], data=dx2[:, :, HALF - P:HALF], op0=nl.multiply, operand0=kpn)
            ssk = nl.ndarray((128, HKV), dtype=f32, buffer=nl.sbuf)
            for h in range(HKV):
                nisa.activation(dst=junk, op=nl.square, data=krt[:, h, :], reduce_op=nl.add, reduce_res=ssk[:, h:h + 1],
                                reduce_cmd=nisa.reduce_cmd.reset_reduce)
            rk = nl.ndarray((128, HKV), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=rk, op=nl.rsqrt, data=ssk, scale=1.0 / D, bias=eps)
            kh = nl.ndarray((128, HKV, D), dtype=f32, buffer=nl.sbuf)
            for h in range(HKV):
                nisa.activation(dst=kh[:, h, :], op=nl.copy, data=krt[:, h, :], scale=rk[:, h:h + 1])
            dkn = nl.ndarray((128, HKV, D), dtype=f32, buffer=nl.sbuf)
            b1 = nl.ndarray((128, HKV, HALF), dtype=f32, buffer=nl.sbuf)
            b2 = nl.ndarray((128, HKV, HALF), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=b1, data1=dkc1, data2=ck, op=nl.multiply)
            nisa.tensor_tensor(dst=b2, data1=dkc2, data2=sk, op=nl.multiply)
            nisa.tensor_tensor(dst=dkn[:, :, 0:HALF], data1=b1, data2=b2, op=nl.subtract)
            b3 = nl.ndarray((128, HKV, HALF), dtype=f32, buffer=nl.sbuf)
            b4 = nl.ndarray((128, HKV, HALF), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=b3, data1=dkc1, data2=sk, op=nl.multiply)
            nisa.tensor_tensor(dst=b4, data1=dkc2, data2=ck, op=nl.multiply)
            nisa.tensor_tensor(dst=dkn[:, :, HALF:D], data1=b3, data2=b4, op=nl.add)
            pk = nl.ndarray((128, HKV, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=pk, data1=dkn, data2=kh, op=nl.multiply)
            mk = nl.ndarray((128, HKV), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=mk, op=nl.add, data=pk, axis=2)
            nisa.tensor_scalar(dst=mk, data=mk, op0=nl.multiply, operand0=1.0 / D)
            nrk = nl.ndarray((128, HKV), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=nrk, data=rk, op0=nl.multiply, operand0=-1.0)
            dko = nl.ndarray((128, HKV, D), dtype=bf, buffer=nl.sbuf)
            for h in range(HKV):
                nisa.scalar_tensor_tensor(dst=pk[:, h, :], data=kh[:, h, :], op0=nl.multiply, operand0=mk[:, h:h + 1],
                                          op1=nl.subtract, operand1=dkn[:, h, :])
                nisa.tensor_scalar(dst=dko[:, h, :], data=pk[:, h, :], op0=nl.multiply, operand0=nrk[:, h:h + 1])
            nisa.dma_copy(dst=dqkv.ap(pattern=[[QKWX, 128], [D, HKV], [1, D]], offset=r0 * QKWX + QW), src=dko)
            nisa.dma_copy(dst=dqkv.ap(pattern=[[QKWX, 128], [D, HKV], [1, HALF]], offset=r0 * QKWX + QW + KW), src=dv1)
            nisa.dma_copy(dst=dqkv.ap(pattern=[[QKWX, 128], [D, HKV], [1, HALF]], offset=r0 * QKWX + QW + KW + HALF), src=dv2)
            if has_ve:
                gt = nl.ndarray((128, HKV), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(dst=gt, src=gate[r0:r0 + 128, :])
                vet = nl.ndarray((128, HKV, D), dtype=bf, buffer=nl.sbuf)
                nisa.dma_copy(dst=vet, src=ve.ap(pattern=[[KW, 128], [D, HKV], [1, D]], offset=r0 * KW))
                pv1 = nl.ndarray((128, HKV, HALF), dtype=f32, buffer=nl.sbuf)
                pv2 = nl.ndarray((128, HKV, HALF), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=pv1, data1=dv1, data2=vet[:, :, 0:HALF], op=nl.multiply)
                nisa.tensor_tensor(dst=pv2, data1=dv2, data2=vet[:, :, HALF:D], op=nl.multiply)
                nisa.tensor_tensor(dst=pv1, data1=pv1, data2=pv2, op=nl.add)
                dot = nl.ndarray((128, HKV), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=dot, op=nl.add, data=pv1, axis=2)
                gd = nl.ndarray((128, HKV), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=gd, data=gt, op0=nl.multiply, operand0=-1.0 / 3.0, op1=nl.add, operand1=1.0)
                nisa.tensor_tensor(dst=gd, data1=gd, data2=gt, op=nl.multiply)
                dz = nl.ndarray((128, HKV), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dz, data1=dot, data2=gd, op=nl.multiply)
                dzx = nl.ndarray((128, 256), dtype=bf, buffer=nl.sbuf)
                nisa.memset(dst=dzx, value=0.0)
                nisa.tensor_copy(dst=dzx[:, 0:HKV], src=dz, engine=nisa.engine.vector)
                if agl is not None:
                    nisa.tensor_copy(dst=dzx[:, HKV:HKV + H], src=alb[:, tt, :], engine=nisa.engine.vector)
                nisa.dma_copy(dst=dqkv[r0:r0 + 128, QKW:QKWX], src=dzx)
                dvo = nl.ndarray((128, HKV, D), dtype=bf, buffer=nl.sbuf)
                for h in range(HKV):
                    nisa.tensor_scalar(dst=dvo[:, h, 0:HALF], data=dv1[:, h, :], op0=nl.multiply, operand0=gt[:, h:h + 1])
                    nisa.tensor_scalar(dst=dvo[:, h, HALF:D], data=dv2[:, h, :], op0=nl.multiply, operand0=gt[:, h:h + 1])
                nisa.dma_copy(dst=dve_out.ap(pattern=[[KW, 128], [D, HKV], [1, D]], offset=r0 * KW), src=dvo)
    if has_ve:
        return dqkv, dve_out
    return dqkv
@nki.jit
def _k_attn_epi_fwd(o, wpt):
    BH, T, D = o.shape
    K, C = wpt.shape
    H = K // D
    B = BH // H
    N = B * T
    KC = K // 128
    NT = T // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    BC = B // nc
    bf = o.dtype
    assert B % nc == 0 and C % 512 == 0 and K % 128 == 0 and T % 128 == 0 and D % 128 == 0
    y = nl.ndarray((N, C), dtype=bf, buffer=nl.shared_hbm)
    o2 = nl.ndarray((N, K), dtype=bf, buffer=nl.shared_hbm)
    oT = nl.ndarray((B * H, D, T), dtype=bf, buffer=nl.shared_hbm)
    w = nl.ndarray((128, KC, C), dtype=wpt.dtype, buffer=nl.sbuf)
    for kc in range(KC):
        nisa.dma_copy(dst=w[:, kc, :], src=wpt[kc * 128:(kc + 1) * 128, :])
    for bi in range(BC):
        b = pid * BC + bi
        for tt in range(NT):
            t0 = tt * 128
            r0 = b * T + t0
            orow = nl.ndarray((128, H, D), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=orow, src=o.ap(pattern=[[D, 128], [T * D, H], [1, D]], offset=(b * H * T + t0) * D))
            nisa.dma_copy(dst=o2.ap(pattern=[[K, 128], [D, H], [1, D]], offset=r0 * K), src=orow)
            ot = nl.ndarray((128, KC, 128), dtype=bf, buffer=nl.sbuf)
            for g0 in range(0, KC, 8):
                gn = min(8, KC - g0)
                tp = nl.ndarray((128, gn, 128), dtype=bf, buffer=nl.psum)
                for j in range(gn):
                    jj = g0 + j
                    nisa.nc_transpose(dst=tp[:, j, :], data=orow[:, (jj * 128) // D, (jj * 128) % D:(jj * 128) % D + 128])
                nisa.tensor_copy(dst=ot[:, g0:g0 + gn, :], src=tp, engine=nisa.engine.scalar)
            nisa.dma_copy(dst=oT.ap(pattern=[[T, 128], [128 * T, KC], [1, 128]], offset=b * H * D * T + t0), src=ot)
            yr = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
            for cg in range(C // 512):
                ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                for kc in range(KC):
                    nisa.nc_matmul(dst=ps, stationary=ot[:, kc, :], moving=w[:, kc, cg * 512:(cg + 1) * 512], accumulate=kc > 0)
                nisa.tensor_copy(dst=yr[:, cg * 512:(cg + 1) * 512], src=ps, engine=nisa.engine.vector)
            nisa.dma_copy(dst=y[r0:r0 + 128, :], src=yr)
    return y, o2, oT
@nki.jit
def _k_attn_epi_bwd(dy, wp, shp):
    N, C = dy.shape
    K = wp.shape[1]
    B, T = shp.shape
    H = _AP_HEADS[0]
    D = K // H
    CC = C // 128
    KC = K // 128
    TG = T // 512
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    BC = B // nc
    bf = dy.dtype
    assert B * T == N and B % nc == 0 and T % 512 == 0 and C % 128 == 0 and D % 128 == 0
    doT = nl.ndarray((B * H, D, T), dtype=bf, buffer=nl.shared_hbm)
    w = nl.ndarray((128, CC, K), dtype=wp.dtype, buffer=nl.sbuf)
    for cc in range(CC):
        nisa.dma_copy(dst=w[:, cc, :], src=wp[cc * 128:(cc + 1) * 128, :])
    for bi in range(BC):
        b = pid * BC + bi
        for tg in range(TG):
            t0 = tg * 512
            r0 = b * T + t0
            dyT = nl.ndarray((128, CC, 512), dtype=bf, buffer=nl.sbuf)
            for s in range(4):
                dr = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
                nisa.dma_copy(dst=dr, src=dy[r0 + s * 128:r0 + (s + 1) * 128, :])
                for g0 in range(0, CC, 8):
                    gn = min(8, CC - g0)
                    tp = nl.ndarray((128, gn, 128), dtype=bf, buffer=nl.psum)
                    for j in range(gn):
                        nisa.nc_transpose(dst=tp[:, j, :], data=dr[:, (g0 + j) * 128:(g0 + j + 1) * 128])
                    nisa.tensor_copy(dst=dyT[:, g0:g0 + gn, s * 128:(s + 1) * 128], src=tp,
                                     engine=nisa.engine.vector if s % 2 == 0 else nisa.engine.scalar)
            dot = nl.ndarray((128, KC, 512), dtype=bf, buffer=nl.sbuf)
            for j in range(KC):
                ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                for cc in range(CC):
                    nisa.nc_matmul(dst=ps, stationary=w[:, cc, j * 128:(j + 1) * 128], moving=dyT[:, cc, :], accumulate=cc > 0)
                nisa.tensor_copy(dst=dot[:, j, :], src=ps, engine=nisa.engine.vector if j % 2 == 0 else nisa.engine.scalar)
            nisa.dma_copy(dst=doT.ap(pattern=[[T, 128], [128 * T, KC], [1, 512]], offset=b * H * D * T + t0), src=dot)
    return doT
_KW_APF = wrap_nki(_k_attn_pro_fwd)
_KW_APB = wrap_nki(_k_attn_pro_bwd)
_KW_EPF = wrap_nki(_k_attn_epi_fwd)
_KW_EPB = wrap_nki(_k_attn_epi_bwd)
_F8A_Q = 224.0
_F8A_TINY = 1.0e-30
_F8A_NS = 32
def _k_f8a_scale(pp, ones_row):
    tp = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=tp, data=pp)
    m1 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=m1, op=nl.maximum, data=tp, axis=(1,))
    bc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=bc, stationary=ones_row, moving=m1)
    am = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=am, data=bc, op0=nl.maximum, operand0=_F8A_TINY)
    rc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rc, data=am)
    s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=s, data=rc, op0=nl.multiply, operand0=_F8A_Q)
    d = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=d, data=am, op0=nl.multiply, operand0=1.0 / _F8A_Q)
    return s, d
@nki.jit
def _k_f8a_quant(w, s):
    R, K = w.shape
    NB = s.shape[1]
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    RT = R // 128 // nc
    assert R % (128 * nc) == 0 and (NB == 1 or K == 512 * NB), (R, K, NB)
    q = nl.ndarray((R, K), dtype=nl.uint8, buffer=nl.shared_hbm)
    qv = q.view(nl.float8_e4m3)
    ssb = nl.ndarray((128, NB), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ssb, src=s[0:128, 0:NB])
    for i in range(RT):
        r0 = (pid * RT + i) * 128
        wr = nl.ndarray((128, K), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wr, src=w[r0:r0 + 128, :])
        qr = nl.ndarray((128, K), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        if NB == 1:
            nisa.activation(dst=qr, op=nl.copy, data=wr, scale=ssb[:, 0:1])
        else:
            for j in range(NB):
                nisa.activation(dst=qr[:, j * 512:(j + 1) * 512], op=nl.copy, data=wr[:, j * 512:(j + 1) * 512],
                                scale=ssb[:, j:j + 1])
        nisa.dma_copy(dst=qv[r0:r0 + 128, :], src=qr)
    return q
@nki.jit
def _k_attn_pro_fwd_f8(xa, wq8, wgb, wsc, cos, sin, keep, ve, shc):
    N, C = xa.shape
    T, HALF = cos.shape
    D = 2 * HALF
    H, HKV = _AP_HEADS
    QW, KW = H * D, HKV * D
    has_ve = ve.shape[0] == N
    WQKV = QW + 2 * KW
    MC = KW // 512
    HC = 512 // D
    B = N // T
    CC = C // 128
    NT = T // 128
    P = _AP_KEY_OFFSET
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    BC = B // nc
    bf = xa.dtype
    f32 = nl.float32
    f8 = nl.float8_e4m3
    assert wq8.shape[1] >= WQKV and B % nc == 0 and QW % 512 == 0 and KW % 512 == 0 and C % 256 == 0 and T % 128 == 0
    assert D == 256 and MC >= 1 and HKV <= 128
    qT_out = nl.ndarray((B * H, D, T), dtype=bf, buffer=nl.shared_hbm)
    kT_out = nl.ndarray((B * HKV, D, T), dtype=bf, buffer=nl.shared_hbm)
    vT_out = nl.ndarray((B * HKV, D, T), dtype=bf, buffer=nl.shared_hbm)
    v_out = nl.ndarray((B * HKV, T, D), dtype=bf, buffer=nl.shared_hbm)
    qr_out = nl.ndarray((N, QW), dtype=bf, buffer=nl.shared_hbm)
    kr_out = nl.ndarray((N, KW), dtype=bf, buffer=nl.shared_hbm)
    g_out = nl.ndarray((N, HKV), dtype=f32, buffer=nl.shared_hbm) if has_ve else None
    w8 = wq8.view(f8)
    w = nl.ndarray((128, CC, WQKV), dtype=f8, buffer=nl.sbuf)
    for cc in range(CC):
        nisa.dma_copy(dst=w[:, cc, :], src=w8[cc * 128:(cc + 1) * 128, 0:WQKV])
    wg = None
    if has_ve:
        wg = nl.ndarray((128, HKV), dtype=bf, buffer=nl.sbuf)
        nisa.dma_copy(dst=wg, src=wgb[0:128, 0:HKV])
    wsb = nl.ndarray((128, 8), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wsb, src=wsc[0:128, 0:8])
    SX = _F8A_Q / (1.02 * math.sqrt(C))
    eq = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eq, data=wsb[:, 1:2], op0=nl.multiply, operand0=1.0 / SX)
    ek = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ek, data=wsb[:, 3:4], op0=nl.multiply, operand0=1.0 / SX)
    ev = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ev, data=wsb[:, 5:6], op0=nl.multiply, operand0=1.0 / SX)
    shs = nl.ndarray((128, 256), dtype=bf, buffer=nl.sbuf)
    nisa.dma_copy(dst=shs, src=shc)
    eps = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=eps, value=_AP_EPS)
    QB = QW // 512
    for bi in range(BC):
        b = pid * BC + bi
        kprev = []
        for tt in range(NT):
            t0 = tt * 128
            r0 = b * T + t0
            xr = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=xr, src=xa[r0:r0 + 128, :])
            kp = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=kp, src=keep[r0:r0 + 128, :])
            cq = nl.ndarray((128, H, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=cq, src=cos.ap(pattern=[[HALF, 128], [0, H], [1, HALF]], offset=t0 * HALF))
            sq = nl.ndarray((128, H, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=sq, src=sin.ap(pattern=[[HALF, 128], [0, H], [1, HALF]], offset=t0 * HALF))
            ck = nl.ndarray((128, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=ck, src=cos[t0:t0 + 128, :])
            sk = nl.ndarray((128, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=sk, src=sin[t0:t0 + 128, :])
            xq = nl.ndarray((128, CC, 128), dtype=f8, buffer=nl.sbuf)
            xt0 = nl.ndarray((128, 128), dtype=bf, buffer=nl.sbuf) if has_ve else None
            for g0 in range(0, CC, 8):
                gn = min(8, CC - g0)
                tp = nl.ndarray((128, gn, 128), dtype=bf, buffer=nl.psum)
                for j in range(gn):
                    nisa.nc_transpose(dst=tp[:, j, :], data=xr[:, (g0 + j) * 128:(g0 + j + 1) * 128])
                nisa.activation(dst=xq[:, g0:g0 + gn, :], op=nl.copy, data=tp, scale=SX)
                if has_ve and g0 == 0:
                    nisa.tensor_copy(dst=xt0, src=tp[:, 0, :], engine=nisa.engine.vector)
            psq = nl.ndarray((128, QB, 512), dtype=f32, buffer=nl.psum)
            for kq in range(CC // 2):
                for j in range(QB):
                    nisa.nc_matmul(dst=psq[:, j, :], stationary=xq[:, 2 * kq:2 * kq + 2, :],
                                   moving=w[:, 2 * kq:2 * kq + 2, j * 512:(j + 1) * 512],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=kq > 0)
            qrb = nl.ndarray((128, QB, 512), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=qrb, data=psq, op0=nl.multiply, operand0=eq)
            nisa.dma_copy(dst=qr_out.ap(pattern=[[QW, 128], [512, QB], [1, 512]], offset=r0 * QW), src=qrb)
            ssq = nl.ndarray((128, H), dtype=f32, buffer=nl.sbuf)
            junk = nl.ndarray((128, D), dtype=f32, buffer=nl.sbuf)
            for h in range(H):
                nisa.activation(dst=junk, op=nl.square, data=qrb[:, h // 2, (h % 2) * D:(h % 2 + 1) * D],
                                reduce_op=nl.add, reduce_res=ssq[:, h:h + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
            rq = nl.ndarray((128, H), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=rq, op=nl.rsqrt, data=ssq, scale=1.0 / D, bias=eps)
            nisa.tensor_scalar(dst=rq, data=rq, op0=nl.multiply, operand0=QK_SHARP / math.sqrt(D))
            qn = nl.ndarray((128, H, D), dtype=bf, buffer=nl.sbuf)
            for h in range(H):
                nisa.activation(dst=qn[:, h, :], op=nl.copy, data=qrb[:, h // 2, (h % 2) * D:(h % 2 + 1) * D],
                                scale=rq[:, h:h + 1])
            t1 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            t2 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            qo = nl.ndarray((128, H, D), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t1, data1=qn[:, :, 0:HALF], data2=cq, op=nl.multiply)
            nisa.tensor_tensor(dst=t2, data1=qn[:, :, HALF:D], data2=sq, op=nl.multiply)
            nisa.tensor_tensor(dst=qo[:, :, 0:HALF], data1=t1, data2=t2, op=nl.add)
            t3 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            t4 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t3, data1=qn[:, :, HALF:D], data2=cq, op=nl.multiply)
            nisa.tensor_tensor(dst=t4, data1=qn[:, :, 0:HALF], data2=sq, op=nl.multiply)
            nisa.tensor_tensor(dst=qo[:, :, HALF:D], data1=t3, data2=t4, op=nl.subtract)
            qTt = nl.ndarray((128, 2 * H, 128), dtype=bf, buffer=nl.sbuf)
            for g0 in range(0, 2 * H, 8):
                gn = min(8, 2 * H - g0)
                tq = nl.ndarray((128, gn, 128), dtype=bf, buffer=nl.psum)
                for j in range(gn):
                    jj = g0 + j
                    nisa.nc_transpose(dst=tq[:, j, :], data=qo[:, jj // 2, (jj % 2) * 128:(jj % 2 + 1) * 128])
                nisa.tensor_copy(dst=qTt[:, g0:g0 + gn, :], src=tq, engine=nisa.engine.scalar)
            nisa.dma_copy(dst=qT_out.ap(pattern=[[T, 128], [128 * T, 2 * H], [1, 128]], offset=b * H * D * T + t0), src=qTt)
            gate = None
            if has_ve:
                psg = nl.ndarray((128, HKV), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=psg, stationary=xt0, moving=wg, accumulate=False)
                gate = nl.ndarray((128, HKV), dtype=f32, buffer=nl.sbuf)
                nisa.activation(dst=gate, op=nl.sigmoid, data=psg)
                nisa.tensor_scalar(dst=gate, data=gate, op0=nl.multiply, operand0=3.0)
                nisa.dma_copy(dst=g_out[r0:r0 + 128, :], src=gate)
            kcur = []
            for mc in range(MC):
                hb = mc * HC
                k0 = QW + mc * 512
                v0 = QW + KW + mc * 512
                psk = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                psv = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                for kq in range(CC // 2):
                    nisa.nc_matmul(dst=psk, stationary=xq[:, 2 * kq:2 * kq + 2, :], moving=w[:, 2 * kq:2 * kq + 2, k0:k0 + 512],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=kq > 0)
                    nisa.nc_matmul(dst=psv, stationary=xq[:, 2 * kq:2 * kq + 2, :], moving=w[:, 2 * kq:2 * kq + 2, v0:v0 + 512],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=kq > 0)
                krb = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=krb, data=psk, op0=nl.multiply, operand0=ek)
                nisa.dma_copy(dst=kr_out[r0:r0 + 128, mc * 512:(mc + 1) * 512], src=krb)
                ssk = nl.ndarray((128, HC), dtype=f32, buffer=nl.sbuf)
                for h in range(HC):
                    nisa.activation(dst=junk, op=nl.square, data=krb[:, h * D:(h + 1) * D], reduce_op=nl.add,
                                    reduce_res=ssk[:, h:h + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
                rk = nl.ndarray((128, HC), dtype=f32, buffer=nl.sbuf)
                nisa.activation(dst=rk, op=nl.rsqrt, data=ssk, scale=1.0 / D, bias=eps)
                kn = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                for h in range(HC):
                    nisa.activation(dst=kn[:, h * D:(h + 1) * D], op=nl.copy, data=krb[:, h * D:(h + 1) * D], scale=rk[:, h:h + 1])
                kf = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                for h in range(HC):
                    c0 = h * D
                    u1 = nl.ndarray((128, HALF), dtype=f32, buffer=nl.sbuf)
                    u2 = nl.ndarray((128, HALF), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=u1, data1=kn[:, c0:c0 + HALF], data2=ck, op=nl.multiply)
                    nisa.tensor_tensor(dst=u2, data1=kn[:, c0 + HALF:c0 + D], data2=sk, op=nl.multiply)
                    nisa.tensor_tensor(dst=kf[:, c0:c0 + HALF], data1=u1, data2=u2, op=nl.add)
                    u3 = nl.ndarray((128, HALF), dtype=f32, buffer=nl.sbuf)
                    u4 = nl.ndarray((128, HALF), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=u3, data1=kn[:, c0 + HALF:c0 + D], data2=ck, op=nl.multiply)
                    nisa.tensor_tensor(dst=u4, data1=kn[:, c0:c0 + HALF], data2=sk, op=nl.multiply)
                    nisa.tensor_tensor(dst=kf[:, c0 + HALF:c0 + D], data1=u3, data2=u4, op=nl.subtract)
                psh = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=psh, stationary=shs[:, 0:128], moving=kf, accumulate=False)
                if tt > 0:
                    nisa.nc_matmul(dst=psh, stationary=shs[:, 128:256], moving=kprev[mc], accumulate=True)
                ko = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ko, src=kf, engine=nisa.engine.scalar)
                for h in range(HC):
                    c0 = h * D
                    nisa.tensor_scalar(dst=ko[:, c0 + HALF - P:c0 + HALF], data=psh[:, c0 + HALF - P:c0 + HALF],
                                       op0=nl.multiply, operand0=kp)
                    nisa.tensor_scalar(dst=ko[:, c0 + D - P:c0 + D], data=psh[:, c0 + D - P:c0 + D], op0=nl.multiply, operand0=kp)
                kcur.append(kf)
                tk = nl.ndarray((128, 2 * HC, 128), dtype=bf, buffer=nl.psum)
                for j in range(2 * HC):
                    nisa.nc_transpose(dst=tk[:, j, :], data=ko[:, j * 128:(j + 1) * 128])
                kTt = nl.ndarray((128, 2 * HC, 128), dtype=bf, buffer=nl.sbuf)
                nisa.tensor_copy(dst=kTt, src=tk, engine=nisa.engine.scalar)
                nisa.dma_copy(dst=kT_out.ap(pattern=[[T, 128], [128 * T, 2 * HC], [1, 128]], offset=(b * HKV + hb) * D * T + t0),
                              src=kTt)
                vo = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                if has_ve:
                    ver = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                    nisa.dma_copy(dst=ver, src=ve[r0:r0 + 128, mc * 512:(mc + 1) * 512])
                    vg = nl.ndarray((128, 512), dtype=f32, buffer=nl.sbuf)
                    for h in range(HC):
                        nisa.activation(dst=vg[:, h * D:(h + 1) * D], op=nl.copy, data=ver[:, h * D:(h + 1) * D],
                                        scale=gate[:, hb + h:hb + h + 1])
                    nisa.scalar_tensor_tensor(dst=vo, data=psv, op0=nl.multiply, operand0=ev, op1=nl.add, operand1=vg)
                else:
                    nisa.tensor_scalar(dst=vo, data=psv, op0=nl.multiply, operand0=ev)
                for h in range(HC):
                    nisa.dma_copy(dst=v_out[b * HKV + hb + h, t0:t0 + 128, :], src=vo[:, h * D:(h + 1) * D])
                tv = nl.ndarray((128, 2 * HC, 128), dtype=bf, buffer=nl.psum)
                for j in range(2 * HC):
                    nisa.nc_transpose(dst=tv[:, j, :], data=vo[:, j * 128:(j + 1) * 128])
                vTt = nl.ndarray((128, 2 * HC, 128), dtype=bf, buffer=nl.sbuf)
                nisa.tensor_copy(dst=vTt, src=tv, engine=nisa.engine.vector)
                nisa.dma_copy(dst=vT_out.ap(pattern=[[T, 128], [128 * T, 2 * HC], [1, 128]], offset=(b * HKV + hb) * D * T + t0),
                              src=vTt)
            kprev = kcur
    if has_ve:
        return qT_out, kT_out, v_out, vT_out, qr_out, kr_out, g_out
    return qT_out, kT_out, v_out, vT_out, qr_out, kr_out
@nki.jit
def _k_mm_nn_f8a(dy, wn8, wgb, wsc):
    N, O = dy.shape
    C = wn8.shape[1]
    has_g = O % 512 == 256
    QKW = O - 256 if has_g else O
    OC = QKW // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    TG = min(NTC, 8 if OC <= 24 else 4)
    TW = TG * 128
    KG = C // 512
    bf = dy.dtype
    f32 = nl.float32
    f8 = nl.float8_e4m3
    assert OC % 2 == 0 and QKW % 512 == 0 and C % 512 == 0 and NTC % TG == 0, (N, O, C)
    wv = wn8.view(f8)
    dx = nl.ndarray((N, C), dtype=bf, buffer=nl.shared_hbm)
    ones_row = nl.ndarray((1, 128), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    wsb = nl.ndarray((128, 8), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wsb, src=wsc[0:128, 0:8])
    wn = nl.ndarray((128, OC, C), dtype=f8, buffer=nl.sbuf)
    for oc in range(OC):
        nisa.dma_copy(dst=wn[:, oc, :], src=wv[oc * 128:(oc + 1) * 128, :])
    wgn = None
    if has_g:
        wgn = nl.ndarray((128, 128), dtype=bf, buffer=nl.sbuf)
        nisa.dma_copy(dst=wgn, src=wgb[0:128, 128:256])
    for tg in range(NTC // TG):
        t0 = (pid * NTC + tg * TG) * 128
        dt = nl.ndarray((128, OC, TW), dtype=bf, buffer=nl.sbuf)
        dzt = nl.ndarray((128, TW), dtype=bf, buffer=nl.sbuf) if has_g else None
        gmx = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
        for tj in range(TG):
            dr = nl.ndarray((128, O), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=dr, src=dy[t0 + tj * 128:t0 + (tj + 1) * 128, :])
            dj = nl.ndarray((128, QKW), dtype=bf, buffer=nl.sbuf)
            pp = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=dj, data=dr[:, 0:QKW], op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=pp)
            if tj == 0:
                nisa.tensor_copy(dst=gmx, src=pp)
            else:
                nisa.tensor_tensor(dst=gmx, data1=gmx, data2=pp, op=nl.maximum)
            for g0 in range(0, OC, 8):
                gn = min(8, OC - g0)
                tp = nl.ndarray((128, gn, 128), dtype=bf, buffer=nl.psum)
                for j in range(gn):
                    nisa.nc_transpose(dst=tp[:, j, :], data=dr[:, (g0 + j) * 128:(g0 + j + 1) * 128])
                nisa.tensor_copy(dst=dt[:, g0:g0 + gn, tj * 128:(tj + 1) * 128], src=tp,
                                 engine=nisa.engine.vector if (g0 // 8) % 2 == 0 else nisa.engine.scalar)
            if has_g:
                tz = nl.ndarray((128, 128), dtype=bf, buffer=nl.psum)
                nisa.nc_transpose(dst=tz, data=dr[:, QKW:QKW + 128])
                nisa.tensor_copy(dst=dzt[:, tj * 128:(tj + 1) * 128], src=tz, engine=nisa.engine.vector)
        sg, dgs = _k_f8a_scale(gmx, ones_row)
        dq = nl.ndarray((128, OC, TW), dtype=f8, buffer=nl.sbuf)
        nisa.activation(dst=dq, op=nl.copy, data=dt, scale=sg)
        e = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=e, data1=dgs, data2=wsb[:, 7:8], op=nl.multiply)
        for tj in range(TG):
            xr = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
            for kg in range(KG):
                ps = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                for op_ in range(OC // 2):
                    nisa.nc_matmul(dst=ps, stationary=dq[:, 2 * op_:2 * op_ + 2, tj * 128:(tj + 1) * 128],
                                   moving=wn[:, 2 * op_:2 * op_ + 2, kg * 512:(kg + 1) * 512],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=op_ > 0)
                if has_g and kg == 0:
                    pg = nl.ndarray((128, 128), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=pg, stationary=dzt[:, tj * 128:(tj + 1) * 128], moving=wgn, accumulate=False)
                    pgs = nl.ndarray((128, 128), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=pgs, src=pg, engine=nisa.engine.scalar)
                    nisa.scalar_tensor_tensor(dst=xr[:, 0:128], data=ps[:, 0:128], op0=nl.multiply, operand0=e, op1=nl.add,
                                              operand1=pgs)
                    nisa.tensor_scalar(dst=xr[:, 128:512], data=ps[:, 128:512], op0=nl.multiply, operand0=e)
                else:
                    nisa.tensor_scalar(dst=xr[:, kg * 512:(kg + 1) * 512], data=ps, op0=nl.multiply, operand0=e)
            nisa.dma_copy(dst=dx[t0 + tj * 128:t0 + (tj + 1) * 128, :], src=xr)
    return dx
@nki.jit
def _k_attn_epi_fwd_f8a(o, wq, wsc):
    BH, T, D = o.shape
    K, C = wq.shape
    H = K // D
    B = BH // H
    N = B * T
    KC = K // 128
    NT = T // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    BC = B // nc
    TG = min(NT, 8)
    bf = o.dtype
    f32 = nl.float32
    assert B % nc == 0 and C % 512 == 0 and KC % 2 == 0 and NT % TG == 0 and D % 128 == 0, (BH, T, D, K, C)
    wv = wq.view(nl.float8_e4m3)
    y = nl.ndarray((N, C), dtype=bf, buffer=nl.shared_hbm)
    o2 = nl.ndarray((N, K), dtype=bf, buffer=nl.shared_hbm)
    oT = nl.ndarray((B * H, D, T), dtype=bf, buffer=nl.shared_hbm)
    ones_row = nl.ndarray((1, 128), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    wsb = nl.ndarray((128, 2), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wsb, src=wsc[0:128, 24:26])
    w = nl.ndarray((128, KC, C), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    for kc in range(KC):
        nisa.dma_copy(dst=w[:, kc, :], src=wv[kc * 128:(kc + 1) * 128, :])
    for bi in range(BC):
        b = pid * BC + bi
        for tg in range(NT // TG):
            ot = nl.ndarray((128, KC, TG * 128), dtype=bf, buffer=nl.sbuf)
            omx = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            for tj in range(TG):
                t0 = (tg * TG + tj) * 128
                r0 = b * T + t0
                orow = nl.ndarray((128, H, D), dtype=bf, buffer=nl.sbuf)
                nisa.dma_copy(dst=orow, src=o.ap(pattern=[[D, 128], [T * D, H], [1, D]], offset=(b * H * T + t0) * D))
                nisa.dma_copy(dst=o2.ap(pattern=[[K, 128], [D, H], [1, D]], offset=r0 * K), src=orow)
                oj = nl.ndarray((128, H, D), dtype=bf, buffer=nl.sbuf)
                pp = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar_reduce(dst=oj, data=orow, op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=pp)
                if tj == 0:
                    nisa.tensor_copy(dst=omx, src=pp)
                else:
                    nisa.tensor_tensor(dst=omx, data1=omx, data2=pp, op=nl.maximum)
                for g0 in range(0, KC, 8):
                    gn = min(8, KC - g0)
                    tp = nl.ndarray((128, gn, 128), dtype=bf, buffer=nl.psum)
                    for j in range(gn):
                        jj = g0 + j
                        nisa.nc_transpose(dst=tp[:, j, :], data=orow[:, (jj * 128) // D, (jj * 128) % D:(jj * 128) % D + 128])
                    nisa.tensor_copy(dst=ot[:, g0:g0 + gn, tj * 128:(tj + 1) * 128], src=tp, engine=nisa.engine.scalar)
                nisa.dma_copy(dst=oT.ap(pattern=[[T, 128], [128 * T, KC], [1, 128]], offset=b * H * D * T + t0),
                              src=ot[:, :, tj * 128:(tj + 1) * 128])
            so, dos = _k_f8a_scale(omx, ones_row)
            oq = nl.ndarray((128, KC, TG * 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            nisa.activation(dst=oq, op=nl.copy, data=ot, scale=so)
            e = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=e, data1=dos, data2=wsb[:, 1:2], op=nl.multiply)
            for tj in range(TG):
                r0 = b * T + (tg * TG + tj) * 128
                yr = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
                for cg in range(C // 512):
                    ps = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                    for kp in range(KC // 2):
                        nisa.nc_matmul(dst=ps, stationary=oq[:, 2 * kp:2 * kp + 2, tj * 128:(tj + 1) * 128],
                                       moving=w[:, 2 * kp:2 * kp + 2, cg * 512:(cg + 1) * 512],
                                       perf_mode=nisa.matmul_perf_mode.double_row, accumulate=kp > 0)
                    nisa.tensor_scalar(dst=yr[:, cg * 512:(cg + 1) * 512], data=ps, op0=nl.multiply, operand0=e)
                nisa.dma_copy(dst=y[r0:r0 + 128, :], src=yr)
    return y, o2, oT
@nki.jit
def _k_attn_epi_bwd_f8a(dy, wq, wsc, shp):
    N, C = dy.shape
    K = wq.shape[1]
    B, T = shp.shape
    H = _AP_HEADS[0]
    D = K // H
    CC = C // 128
    KC = K // 128
    TG = T // 512
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    BC = B // nc
    bf = dy.dtype
    f32 = nl.float32
    assert B * T == N and B % nc == 0 and T % 512 == 0 and CC % 2 == 0 and D % 128 == 0, (N, C, K, B, T)
    wv = wq.view(nl.float8_e4m3)
    doT = nl.ndarray((B * H, D, T), dtype=bf, buffer=nl.shared_hbm)
    ones_row = nl.ndarray((1, 128), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    wsb = nl.ndarray((128, 2), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wsb, src=wsc[0:128, 24:26])
    w = nl.ndarray((128, CC, K), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    for cc in range(CC):
        nisa.dma_copy(dst=w[:, cc, :], src=wv[cc * 128:(cc + 1) * 128, :])
    for bi in range(BC):
        b = pid * BC + bi
        for tg in range(TG):
            t0 = tg * 512
            r0 = b * T + t0
            dyT = nl.ndarray((128, CC, 512), dtype=bf, buffer=nl.sbuf)
            gmx = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            for s4 in range(4):
                dr = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
                nisa.dma_copy(dst=dr, src=dy[r0 + s4 * 128:r0 + (s4 + 1) * 128, :])
                dj = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
                pp = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar_reduce(dst=dj, data=dr, op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=pp)
                if s4 == 0:
                    nisa.tensor_copy(dst=gmx, src=pp)
                else:
                    nisa.tensor_tensor(dst=gmx, data1=gmx, data2=pp, op=nl.maximum)
                for g0 in range(0, CC, 8):
                    gn = min(8, CC - g0)
                    tp = nl.ndarray((128, gn, 128), dtype=bf, buffer=nl.psum)
                    for j in range(gn):
                        nisa.nc_transpose(dst=tp[:, j, :], data=dr[:, (g0 + j) * 128:(g0 + j + 1) * 128])
                    nisa.tensor_copy(dst=dyT[:, g0:g0 + gn, s4 * 128:(s4 + 1) * 128], src=tp,
                                     engine=nisa.engine.vector if s4 % 2 == 0 else nisa.engine.scalar)
            sg, dgs = _k_f8a_scale(gmx, ones_row)
            dq = nl.ndarray((128, CC, 512), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            nisa.activation(dst=dq, op=nl.copy, data=dyT, scale=sg)
            e = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=e, data1=dgs, data2=wsb[:, 1:2], op=nl.multiply)
            dot = nl.ndarray((128, KC, 512), dtype=bf, buffer=nl.sbuf)
            for j in range(KC):
                ps = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                for cp in range(CC // 2):
                    nisa.nc_matmul(dst=ps, stationary=w[:, 2 * cp:2 * cp + 2, j * 128:(j + 1) * 128], moving=dq[:, 2 * cp:2 * cp + 2, :],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=cp > 0)
                if j % 2 == 0:
                    nisa.tensor_scalar(dst=dot[:, j, :], data=ps, op0=nl.multiply, operand0=e)
                else:
                    nisa.activation(dst=dot[:, j, :], op=nl.copy, data=ps, scale=e)
            nisa.dma_copy(dst=doT.ap(pattern=[[T, 128], [128 * T, KC], [1, 512]], offset=b * H * D * T + t0), src=dot)
    return doT
def _k_nf_rstd(xr, epsn, C):
    ss = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    junk = nl.ndarray((128, C), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=junk, op=nl.square, data=xr, reduce_op=nl.add, reduce_res=ss, reduce_cmd=nisa.reduce_cmd.reset_reduce)
    ra = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=ra, op=nl.rsqrt, data=ss, scale=1.0 / C, bias=epsn)
    xe = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xe, data=ss, op0=nl.multiply, operand0=1.0 / C, op1=nl.add, operand1=_NF_EPS)
    nw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=nw, data1=ra, data2=ra, op=nl.multiply)
    nisa.tensor_tensor(dst=nw, data1=nw, data2=xe, op=nl.multiply)
    nisa.tensor_scalar(dst=nw, data=nw, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.5)
    rt = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=rt, data1=ra, data2=nw, op=nl.multiply)
    return rt
def _k_nf_rs_write(rs_out, rsc, n, r0):
    tpr = nl.ndarray((n, 128), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=tpr, data=rsc)
    rsT = nl.ndarray((n, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rsT, src=tpr, engine=nisa.engine.vector)
    nisa.dma_copy(dst=rs_out.ap(pattern=[[128, n], [1, 128]], offset=r0), src=rsT)
def _k_nf_rs_read(rstd, n, r0):
    rsT = nl.ndarray((n, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rsT, src=rstd.ap(pattern=[[128, n], [1, 128]], offset=r0))
    tpr = nl.ndarray((128, n), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=tpr, data=rsT)
    rsc = nl.ndarray((128, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rsc, src=tpr, engine=nisa.engine.vector)
    return rsc
def _k_nf_rstd_c(xr, junk, epsn, C, D):
    CD = C // D
    ssp = nl.ndarray((128, CD), dtype=nl.float32, buffer=nl.sbuf)
    for j in range(CD):
        nisa.activation(dst=junk, op=nl.square, data=xr[:, j * D:(j + 1) * D], reduce_op=nl.add, reduce_res=ssp[:, j:j + 1],
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
    ss = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=ssp, axis=1, keepdims=True)
    ra = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=ra, op=nl.rsqrt, data=ss, scale=1.0 / C, bias=epsn)
    xe = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xe, data=ss, op0=nl.multiply, operand0=1.0 / C, op1=nl.add, operand1=_NF_EPS)
    nw = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=nw, data1=ra, data2=ra, op=nl.multiply)
    nisa.tensor_tensor(dst=nw, data1=nw, data2=xe, op=nl.multiply)
    nisa.tensor_scalar(dst=nw, data=nw, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.5)
    rt = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=rt, data1=ra, data2=nw, op=nl.multiply)
    return rt
def _k_nf_apf_norm(xa, xn_out, rsr, tt, epsn, r0, C, D, bf, f32, nfdbg):
    xr = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
    nisa.dma_copy(dst=xr, src=xa[r0:r0 + 128, :])
    if nfdbg == 5:
        nisa.dma_copy(dst=xn_out[r0:r0 + 128, :], src=xr)
        nisa.memset(dst=rsr[:, tt:tt + 1], value=1.0)
        return xr
    jk = nl.ndarray((128, D), dtype=f32, buffer=nl.sbuf)
    rt = _k_nf_rstd(xr, epsn, C) if nfdbg in (2, 3) else _k_nf_rstd_c(xr, jk, epsn, C, D)
    xn = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xn, data=xr, op0=nl.multiply, operand0=rt)
    nisa.dma_copy(dst=xn_out[r0:r0 + 128, :], src=xn)
    nisa.tensor_copy(dst=rsr[:, tt:tt + 1], src=rt, engine=nisa.engine.vector)
    return xr if nfdbg in (1, 3) else xn
@nki.jit
def _k_attn_pro_fwd_f8n(xa, wq8, wgb, wsc, cos, sin, keep, ve, shc, ag8=None, nfdbg=0):
    N, C = xa.shape
    T, HALF = cos.shape
    D = 2 * HALF
    H, HKV = _AP_HEADS
    QW, KW = H * D, HKV * D
    has_ve = ve.shape[0] == N
    WQKV = QW + 2 * KW
    MC = KW // 512
    HC = 512 // D
    B = N // T
    CC = C // 128
    NT = T // 128
    P = _AP_KEY_OFFSET
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    BC = B // nc
    bf = xa.dtype
    f32 = nl.float32
    f8 = nl.float8_e4m3
    assert wq8.shape[1] >= WQKV and B % nc == 0 and QW % 512 == 0 and KW % 512 == 0 and C % 256 == 0 and T % 128 == 0
    assert D == 256 and MC >= 1 and HKV <= 128
    qT_out = nl.ndarray((B * H, D, T), dtype=bf, buffer=nl.shared_hbm)
    kT_out = nl.ndarray((B * HKV, D, T), dtype=bf, buffer=nl.shared_hbm)
    vT_out = nl.ndarray((B * HKV, D, T), dtype=bf, buffer=nl.shared_hbm)
    v_out = nl.ndarray((B * HKV, T, D), dtype=bf, buffer=nl.shared_hbm)
    qr_out = nl.ndarray((N, QW), dtype=bf, buffer=nl.shared_hbm)
    kr_out = nl.ndarray((N, KW), dtype=bf, buffer=nl.shared_hbm)
    g_out = nl.ndarray((N, HKV), dtype=f32, buffer=nl.shared_hbm) if has_ve else None
    gated = ag8 is not None
    if gated:
        GP = ag8.shape[1]
        assert ag8.shape[0] == C and H <= GP, (ag8.shape, C, H)
        g4 = nl.ndarray((B, H, 128, NT), dtype=f32, buffer=nl.shared_hbm)
    xn_out = nl.ndarray((N, C), dtype=bf, buffer=nl.shared_hbm)
    rs_out = nl.ndarray((N, 1), dtype=f32, buffer=nl.shared_hbm)
    assert C % D == 0 and nfdbg in (0, 1, 2, 3, 5), (C, D, nfdbg)
    w8 = wq8.view(f8)
    w = nl.ndarray((128, CC, WQKV), dtype=f8, buffer=nl.sbuf)
    for cc in range(CC):
        nisa.dma_copy(dst=w[:, cc, :], src=w8[cc * 128:(cc + 1) * 128, 0:WQKV])
    if gated:
        wz = nl.ndarray((128, CC, GP), dtype=f8, buffer=nl.sbuf)
        agv = ag8.view(f8)
        for cc in range(CC):
            nisa.dma_copy(dst=wz[:, cc, :], src=agv[cc * 128:(cc + 1) * 128, 0:GP])
    wg = None
    if has_ve:
        wg = nl.ndarray((128, HKV), dtype=bf, buffer=nl.sbuf)
        nisa.dma_copy(dst=wg, src=wgb[0:128, 0:HKV])
    wsb = nl.ndarray((128, 8), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wsb, src=wsc[0:128, 0:8])
    SX = _F8A_Q / (1.02 * math.sqrt(C))
    eq = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eq, data=wsb[:, 1:2], op0=nl.multiply, operand0=1.0 / SX)
    ek = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ek, data=wsb[:, 3:4], op0=nl.multiply, operand0=1.0 / SX)
    ev = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ev, data=wsb[:, 5:6], op0=nl.multiply, operand0=1.0 / SX)
    if gated:
        wsg = nl.ndarray((128, 2), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=wsg, src=wsc[0:128, 26:28])
        ez = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ez, data=wsg[:, 1:2], op0=nl.multiply, operand0=1.0 / SX)
    shs = nl.ndarray((128, 256), dtype=bf, buffer=nl.sbuf)
    nisa.dma_copy(dst=shs, src=shc)
    eps = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=eps, value=_AP_EPS)
    epsn = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=epsn, value=_NF_EPS)
    QB = QW // 512
    for bi in range(BC):
        b = pid * BC + bi
        kprev = []
        g4s = nl.ndarray((128, H, NT), dtype=f32, buffer=nl.sbuf) if gated else None
        rsr = nl.ndarray((128, NT), dtype=f32, buffer=nl.sbuf)
        nxt = _k_nf_apf_norm(xa, xn_out, rsr, 0, epsn, b * T, C, D, bf, f32, nfdbg)
        for tt in range(NT):
            t0 = tt * 128
            r0 = b * T + t0
            xs = nxt
            if tt + 1 < NT:
                nxt = _k_nf_apf_norm(xa, xn_out, rsr, tt + 1, epsn, r0 + 128, C, D, bf, f32, nfdbg)
            junk = nl.ndarray((128, D), dtype=f32, buffer=nl.sbuf)
            kp = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=kp, src=keep[r0:r0 + 128, :])
            cq = nl.ndarray((128, H, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=cq, src=cos.ap(pattern=[[HALF, 128], [0, H], [1, HALF]], offset=t0 * HALF))
            sq = nl.ndarray((128, H, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=sq, src=sin.ap(pattern=[[HALF, 128], [0, H], [1, HALF]], offset=t0 * HALF))
            ck = nl.ndarray((128, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=ck, src=cos[t0:t0 + 128, :])
            sk = nl.ndarray((128, HALF), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=sk, src=sin[t0:t0 + 128, :])
            xq = nl.ndarray((128, CC, 128), dtype=f8, buffer=nl.sbuf)
            xt0 = nl.ndarray((128, 128), dtype=bf, buffer=nl.sbuf) if has_ve else None
            for g0 in range(0, CC, 8):
                gn = min(8, CC - g0)
                tp = nl.ndarray((128, gn, 128), dtype=bf, buffer=nl.psum)
                for j in range(gn):
                    nisa.nc_transpose(dst=tp[:, j, :], data=xs[:, (g0 + j) * 128:(g0 + j + 1) * 128])
                nisa.activation(dst=xq[:, g0:g0 + gn, :], op=nl.copy, data=tp, scale=SX)
                if has_ve and g0 == 0:
                    nisa.tensor_copy(dst=xt0, src=tp[:, 0, :], engine=nisa.engine.vector)
            psq = nl.ndarray((128, QB, 512), dtype=f32, buffer=nl.psum)
            psz = nl.ndarray((128, GP), dtype=f32, buffer=nl.psum) if gated else None
            for kq in range(CC // 2):
                for j in range(QB):
                    nisa.nc_matmul(dst=psq[:, j, :], stationary=xq[:, 2 * kq:2 * kq + 2, :],
                                   moving=w[:, 2 * kq:2 * kq + 2, j * 512:(j + 1) * 512],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=kq > 0)
                if gated:
                    nisa.nc_matmul(dst=psz, stationary=xq[:, 2 * kq:2 * kq + 2, :], moving=wz[:, 2 * kq:2 * kq + 2, :],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=kq > 0)
            qrb = nl.ndarray((128, QB, 512), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=qrb, data=psq, op0=nl.multiply, operand0=eq)
            nisa.dma_copy(dst=qr_out.ap(pattern=[[QW, 128], [512, QB], [1, 512]], offset=r0 * QW), src=qrb)
            ssq = nl.ndarray((128, H), dtype=f32, buffer=nl.sbuf)
            for h in range(H):
                nisa.activation(dst=junk, op=nl.square, data=qrb[:, h // 2, (h % 2) * D:(h % 2 + 1) * D],
                                reduce_op=nl.add, reduce_res=ssq[:, h:h + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
            rq = nl.ndarray((128, H), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=rq, op=nl.rsqrt, data=ssq, scale=1.0 / D, bias=eps)
            nisa.tensor_scalar(dst=rq, data=rq, op0=nl.multiply, operand0=QK_SHARP / math.sqrt(D))
            qn = nl.ndarray((128, H, D), dtype=bf, buffer=nl.sbuf)
            for h in range(H):
                nisa.activation(dst=qn[:, h, :], op=nl.copy, data=qrb[:, h // 2, (h % 2) * D:(h % 2 + 1) * D],
                                scale=rq[:, h:h + 1])
            t1 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            t2 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            qo = nl.ndarray((128, H, D), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t1, data1=qn[:, :, 0:HALF], data2=cq, op=nl.multiply)
            nisa.tensor_tensor(dst=t2, data1=qn[:, :, HALF:D], data2=sq, op=nl.multiply)
            nisa.tensor_tensor(dst=qo[:, :, 0:HALF], data1=t1, data2=t2, op=nl.add)
            t3 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            t4 = nl.ndarray((128, H, HALF), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t3, data1=qn[:, :, HALF:D], data2=cq, op=nl.multiply)
            nisa.tensor_tensor(dst=t4, data1=qn[:, :, 0:HALF], data2=sq, op=nl.multiply)
            nisa.tensor_tensor(dst=qo[:, :, HALF:D], data1=t3, data2=t4, op=nl.subtract)
            qTt = nl.ndarray((128, 2 * H, 128), dtype=bf, buffer=nl.sbuf)
            for g0 in range(0, 2 * H, 8):
                gn = min(8, 2 * H - g0)
                tq = nl.ndarray((128, gn, 128), dtype=bf, buffer=nl.psum)
                for j in range(gn):
                    jj = g0 + j
                    nisa.nc_transpose(dst=tq[:, j, :], data=qo[:, jj // 2, (jj % 2) * 128:(jj % 2 + 1) * 128])
                nisa.tensor_copy(dst=qTt[:, g0:g0 + gn, :], src=tq, engine=nisa.engine.scalar)
            nisa.dma_copy(dst=qT_out.ap(pattern=[[T, 128], [128 * T, 2 * H], [1, 128]], offset=b * H * D * T + t0), src=qTt)
            gate = None
            if has_ve:
                psg = nl.ndarray((128, HKV), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=psg, stationary=xt0, moving=wg, accumulate=False)
                gate = nl.ndarray((128, HKV), dtype=f32, buffer=nl.sbuf)
                nisa.activation(dst=gate, op=nl.sigmoid, data=psg)
                nisa.tensor_scalar(dst=gate, data=gate, op0=nl.multiply, operand0=3.0)
                nisa.dma_copy(dst=g_out[r0:r0 + 128, :], src=gate)
            if gated:
                gz = nl.ndarray((128, GP), dtype=f32, buffer=nl.sbuf)
                nisa.activation(dst=gz, op=nl.sigmoid, data=psz, scale=ez)
                nisa.tensor_scalar(dst=gz, data=gz, op0=nl.multiply, operand0=2.0, op1=nl.maximum, operand1=1e-30)
                for h in range(H):
                    nisa.tensor_copy(dst=g4s[:, h, tt:tt + 1], src=gz[:, h:h + 1])
            kcur = []
            for mc in range(MC):
                hb = mc * HC
                k0 = QW + mc * 512
                v0 = QW + KW + mc * 512
                psk = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                psv = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                for kq in range(CC // 2):
                    nisa.nc_matmul(dst=psk, stationary=xq[:, 2 * kq:2 * kq + 2, :], moving=w[:, 2 * kq:2 * kq + 2, k0:k0 + 512],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=kq > 0)
                    nisa.nc_matmul(dst=psv, stationary=xq[:, 2 * kq:2 * kq + 2, :], moving=w[:, 2 * kq:2 * kq + 2, v0:v0 + 512],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=kq > 0)
                krb = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=krb, data=psk, op0=nl.multiply, operand0=ek)
                nisa.dma_copy(dst=kr_out[r0:r0 + 128, mc * 512:(mc + 1) * 512], src=krb)
                ssk = nl.ndarray((128, HC), dtype=f32, buffer=nl.sbuf)
                for h in range(HC):
                    nisa.activation(dst=junk, op=nl.square, data=krb[:, h * D:(h + 1) * D], reduce_op=nl.add,
                                    reduce_res=ssk[:, h:h + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
                rk = nl.ndarray((128, HC), dtype=f32, buffer=nl.sbuf)
                nisa.activation(dst=rk, op=nl.rsqrt, data=ssk, scale=1.0 / D, bias=eps)
                kn = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                for h in range(HC):
                    nisa.activation(dst=kn[:, h * D:(h + 1) * D], op=nl.copy, data=krb[:, h * D:(h + 1) * D], scale=rk[:, h:h + 1])
                kf = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                for h in range(HC):
                    c0 = h * D
                    u1 = nl.ndarray((128, HALF), dtype=f32, buffer=nl.sbuf)
                    u2 = nl.ndarray((128, HALF), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=u1, data1=kn[:, c0:c0 + HALF], data2=ck, op=nl.multiply)
                    nisa.tensor_tensor(dst=u2, data1=kn[:, c0 + HALF:c0 + D], data2=sk, op=nl.multiply)
                    nisa.tensor_tensor(dst=kf[:, c0:c0 + HALF], data1=u1, data2=u2, op=nl.add)
                    u3 = nl.ndarray((128, HALF), dtype=f32, buffer=nl.sbuf)
                    u4 = nl.ndarray((128, HALF), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=u3, data1=kn[:, c0 + HALF:c0 + D], data2=ck, op=nl.multiply)
                    nisa.tensor_tensor(dst=u4, data1=kn[:, c0:c0 + HALF], data2=sk, op=nl.multiply)
                    nisa.tensor_tensor(dst=kf[:, c0 + HALF:c0 + D], data1=u3, data2=u4, op=nl.subtract)
                psh = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=psh, stationary=shs[:, 0:128], moving=kf, accumulate=False)
                if tt > 0:
                    nisa.nc_matmul(dst=psh, stationary=shs[:, 128:256], moving=kprev[mc], accumulate=True)
                ko = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ko, src=kf, engine=nisa.engine.scalar)
                for h in range(HC):
                    c0 = h * D
                    nisa.tensor_scalar(dst=ko[:, c0 + HALF - P:c0 + HALF], data=psh[:, c0 + HALF - P:c0 + HALF],
                                       op0=nl.multiply, operand0=kp)
                    nisa.tensor_scalar(dst=ko[:, c0 + D - P:c0 + D], data=psh[:, c0 + D - P:c0 + D], op0=nl.multiply, operand0=kp)
                kcur.append(kf)
                tk = nl.ndarray((128, 2 * HC, 128), dtype=bf, buffer=nl.psum)
                for j in range(2 * HC):
                    nisa.nc_transpose(dst=tk[:, j, :], data=ko[:, j * 128:(j + 1) * 128])
                kTt = nl.ndarray((128, 2 * HC, 128), dtype=bf, buffer=nl.sbuf)
                nisa.tensor_copy(dst=kTt, src=tk, engine=nisa.engine.scalar)
                nisa.dma_copy(dst=kT_out.ap(pattern=[[T, 128], [128 * T, 2 * HC], [1, 128]], offset=(b * HKV + hb) * D * T + t0),
                              src=kTt)
                vo = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                if has_ve:
                    ver = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                    nisa.dma_copy(dst=ver, src=ve[r0:r0 + 128, mc * 512:(mc + 1) * 512])
                    vg = nl.ndarray((128, 512), dtype=f32, buffer=nl.sbuf)
                    for h in range(HC):
                        nisa.activation(dst=vg[:, h * D:(h + 1) * D], op=nl.copy, data=ver[:, h * D:(h + 1) * D],
                                        scale=gate[:, hb + h:hb + h + 1])
                    nisa.scalar_tensor_tensor(dst=vo, data=psv, op0=nl.multiply, operand0=ev, op1=nl.add, operand1=vg)
                else:
                    nisa.tensor_scalar(dst=vo, data=psv, op0=nl.multiply, operand0=ev)
                for h in range(HC):
                    nisa.dma_copy(dst=v_out[b * HKV + hb + h, t0:t0 + 128, :], src=vo[:, h * D:(h + 1) * D])
                tv = nl.ndarray((128, 2 * HC, 128), dtype=bf, buffer=nl.psum)
                for j in range(2 * HC):
                    nisa.nc_transpose(dst=tv[:, j, :], data=vo[:, j * 128:(j + 1) * 128])
                vTt = nl.ndarray((128, 2 * HC, 128), dtype=bf, buffer=nl.sbuf)
                nisa.tensor_copy(dst=vTt, src=tv, engine=nisa.engine.vector)
                nisa.dma_copy(dst=vT_out.ap(pattern=[[T, 128], [128 * T, 2 * HC], [1, 128]], offset=(b * HKV + hb) * D * T + t0),
                              src=vTt)
            kprev = kcur
        _k_nf_rs_write(rs_out, rsr, NT, b * T)
        if gated:
            nisa.dma_copy(dst=g4.ap(pattern=[[NT, 128], [128 * NT, H], [1, NT]], offset=b * H * 128 * NT), src=g4s)
    if gated and has_ve:
        return qT_out, kT_out, v_out, vT_out, qr_out, kr_out, g_out, g4, xn_out, rs_out
    if gated:
        return qT_out, kT_out, v_out, vT_out, qr_out, kr_out, g4, xn_out, rs_out
    if has_ve:
        return qT_out, kT_out, v_out, vT_out, qr_out, kr_out, g_out, xn_out, rs_out
    return qT_out, kT_out, v_out, vT_out, qr_out, kr_out, xn_out, rs_out
@nki.jit
def _k_mm_nn_f8an(dy, wn8, wgb, wsc, xa, rstd, dzT=None, agn=None, nfdbg=0, agp=None):
    N, O = dy.shape
    C = wn8.shape[1]
    has_g = O % 512 == 256
    QKW = O - 256 if has_g else O
    OC = QKW // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    TG = min(NTC, 8 if OC <= 24 else 4)
    TW = TG * 128
    KG = C // 512
    bf = dy.dtype
    f32 = nl.float32
    f8 = nl.float8_e4m3
    assert OC % 2 == 0 and QKW % 512 == 0 and C % 512 == 0 and NTC % TG == 0, (N, O, C)
    wv = wn8.view(f8)
    dx = nl.ndarray((N, C), dtype=bf, buffer=nl.shared_hbm)
    ones_row = nl.ndarray((1, 128), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    wsb = nl.ndarray((128, 8), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wsb, src=wsc[0:128, 0:8])
    wn = nl.ndarray((128, OC, C), dtype=f8, buffer=nl.sbuf)
    for oc in range(OC):
        nisa.dma_copy(dst=wn[:, oc, :], src=wv[oc * 128:(oc + 1) * 128, :])
    wgn = None
    if has_g:
        wgn = nl.ndarray((128, 128), dtype=bf, buffer=nl.sbuf)
        nisa.dma_copy(dst=wgn, src=wgb[0:128, 128:256])
    assert tuple(xa.shape) == (N, C) and tuple(rstd.shape) == (N, 1) and nfdbg in (0, 1, 2), (xa.shape, rstd.shape, N, C, nfdbg)
    gated = dzT is not None
    if agp is not None:
        assert has_g and not gated and tuple(agp.shape) == (128, C), agp.shape
        agpb = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
        nisa.dma_copy(dst=agpb, src=agp[0:128, 0:C])
    if gated:
        H = agn.shape[0]
        BHz, Tz = dzT.shape
        BCz = NTC * 128 // Tz
        assert BHz * Tz == N * H and (NTC * 128) % Tz == 0 and Tz % 128 == 0 and H <= 128, (N, H, BHz, Tz, NTC)
        agb = nl.ndarray((H, C), dtype=bf, buffer=nl.sbuf)
        nisa.dma_copy(dst=agb, src=agn[0:H, 0:C])
    for tg in range(NTC // TG):
        t0 = (pid * NTC + tg * TG) * 128
        dt = nl.ndarray((128, OC, TW), dtype=bf, buffer=nl.sbuf)
        dzt = nl.ndarray((128, TW), dtype=bf, buffer=nl.sbuf) if has_g else None
        gmx = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
        dzs = nl.ndarray((H, TW), dtype=bf, buffer=nl.sbuf) if gated else None
        for tj in range(TG):
            if gated:
                lt = (tg * TG + tj) * 128
                dzf = nl.ndarray((H, 128), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(dst=dzf, src=dzT[(pid * BCz + lt // Tz) * H:(pid * BCz + lt // Tz) * H + H, lt % Tz:lt % Tz + 128])
                nisa.tensor_copy(dst=dzs[:, tj * 128:(tj + 1) * 128], src=dzf, engine=nisa.engine.vector)
            dr = nl.ndarray((128, O), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=dr, src=dy[t0 + tj * 128:t0 + (tj + 1) * 128, :])
            dj = nl.ndarray((128, QKW), dtype=bf, buffer=nl.sbuf)
            pp = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=dj, data=dr[:, 0:QKW], op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=pp)
            if tj == 0:
                nisa.tensor_copy(dst=gmx, src=pp)
            else:
                nisa.tensor_tensor(dst=gmx, data1=gmx, data2=pp, op=nl.maximum)
            for g0 in range(0, OC, 8):
                gn = min(8, OC - g0)
                tp = nl.ndarray((128, gn, 128), dtype=bf, buffer=nl.psum)
                for j in range(gn):
                    nisa.nc_transpose(dst=tp[:, j, :], data=dr[:, (g0 + j) * 128:(g0 + j + 1) * 128])
                nisa.tensor_copy(dst=dt[:, g0:g0 + gn, tj * 128:(tj + 1) * 128], src=tp,
                                 engine=nisa.engine.vector if (g0 // 8) % 2 == 0 else nisa.engine.scalar)
            if has_g:
                tz = nl.ndarray((128, 128), dtype=bf, buffer=nl.psum)
                nisa.nc_transpose(dst=tz, data=dr[:, QKW:QKW + 128])
                nisa.tensor_copy(dst=dzt[:, tj * 128:(tj + 1) * 128], src=tz, engine=nisa.engine.vector)
        sg, dgs = _k_f8a_scale(gmx, ones_row)
        dq = nl.ndarray((128, OC, TW), dtype=f8, buffer=nl.sbuf)
        nisa.activation(dst=dq, op=nl.copy, data=dt, scale=sg)
        e = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=e, data1=dgs, data2=wsb[:, 7:8], op=nl.multiply)
        if gated:
            ie = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ie, data1=sg, data2=wsb[:, 6:7], op=nl.multiply)
            agt = nl.ndarray((H, C), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=agt, data=agb, op0=nl.multiply, operand0=ie[0:H, 0:1])
        if agp is not None:
            iep = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=iep, data1=sg, data2=wsb[:, 6:7], op=nl.multiply)
            agq = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=agq, data=agpb, op0=nl.multiply, operand0=iep)
        rsg = _k_nf_rs_read(rstd, TG, t0)
        for tj in range(TG):
            r1 = t0 + tj * 128
            rt = rsg[:, tj:tj + 1]
            er = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=er, data1=e, data2=rt, op=nl.multiply)
            xr = nl.ndarray((128, C), dtype=f32, buffer=nl.sbuf)
            xt = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
            nisa.dma_copy(dst=xt, src=xa[r1:r1 + 128, :])
            sks = []
            for kg in range(KG):
                ps = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                for op_ in range(OC // 2):
                    nisa.nc_matmul(dst=ps, stationary=dq[:, 2 * op_:2 * op_ + 2, tj * 128:(tj + 1) * 128],
                                   moving=wn[:, 2 * op_:2 * op_ + 2, kg * 512:(kg + 1) * 512],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=op_ > 0)
                if gated:
                    nisa.nc_matmul(dst=ps, stationary=dzs[:, tj * 128:(tj + 1) * 128], moving=agt[:, kg * 512:(kg + 1) * 512],
                                   accumulate=True)
                if agp is not None:
                    nisa.nc_matmul(dst=ps, stationary=dzt[:, tj * 128:(tj + 1) * 128], moving=agq[:, kg * 512:(kg + 1) * 512],
                                   accumulate=True)
                if has_g and kg == 0:
                    pg = nl.ndarray((128, 128), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=pg, stationary=dzt[:, tj * 128:(tj + 1) * 128], moving=wgn, accumulate=False)
                    pgs = nl.ndarray((128, 128), dtype=f32, buffer=nl.sbuf)
                    nisa.activation(dst=pgs, op=nl.copy, data=pg, scale=rt)
                    nisa.scalar_tensor_tensor(dst=xr[:, 0:128], data=ps[:, 0:128], op0=nl.multiply, operand0=er, op1=nl.add,
                                              operand1=pgs)
                    nisa.tensor_scalar(dst=xr[:, 128:512], data=ps[:, 128:512], op0=nl.multiply, operand0=er)
                else:
                    nisa.tensor_scalar(dst=xr[:, kg * 512:(kg + 1) * 512], data=ps, op0=nl.multiply, operand0=er)
                if nfdbg == 0:
                    pr = nl.ndarray((128, 512), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=pr, data1=xr[:, kg * 512:(kg + 1) * 512], data2=xt[:, kg * 512:(kg + 1) * 512],
                                       op=nl.multiply)
                    sk = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sk, op=nl.add, data=pr, axis=1, keepdims=True)
                    sks.append(sk)
            sd = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            if nfdbg == 1:
                pr = nl.ndarray((128, C), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=pr, data1=xr, data2=xt, op=nl.multiply)
                junk = nl.ndarray((128, C), dtype=f32, buffer=nl.sbuf)
                nisa.activation(dst=junk, op=nl.copy, data=pr, reduce_op=nl.add, reduce_res=sd, reduce_cmd=nisa.reduce_cmd.reset_reduce)
            elif nfdbg == 0:
                if KG == 1:
                    nisa.tensor_copy(dst=sd, src=sks[0], engine=nisa.engine.vector)
                else:
                    nisa.tensor_tensor(dst=sd, data1=sks[0], data2=sks[1], op=nl.add)
                    for sk in sks[2:]:
                        nisa.tensor_tensor(dst=sd, data1=sd, data2=sk, op=nl.add)
            dxo = nl.ndarray((128, C), dtype=bf, buffer=nl.sbuf)
            if nfdbg == 2:
                nisa.tensor_copy(dst=dxo, src=xr, engine=nisa.engine.vector)
            else:
                cf = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=cf, data1=rt, data2=rt, op=nl.multiply)
                nisa.tensor_tensor(dst=cf, data1=cf, data2=sd, op=nl.multiply)
                nisa.tensor_scalar(dst=cf, data=cf, op0=nl.multiply, operand0=-1.0 / C)
                nisa.scalar_tensor_tensor(dst=dxo, data=xt, op0=nl.multiply, operand0=cf, op1=nl.add, operand1=xr)
            nisa.dma_copy(dst=dx[r1:r1 + 128, :], src=dxo)
    return dx
def _k_nf_mlp_norm(x, h_out, rsg, tj, epsn, gbt, r0, C):
    xr = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xr, src=x[r0:r0 + 128, :])
    rt = _k_nf_rstd(xr, epsn, C)
    hr = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
    if gbt is not None:
        nisa.scalar_tensor_tensor(dst=hr, data=xr, op0=nl.multiply, operand0=rt, op1=nl.multiply, operand1=gbt)
    else:
        nisa.tensor_scalar(dst=hr, data=xr, op0=nl.multiply, operand0=rt)
    nisa.dma_copy(dst=h_out[r0:r0 + 128, :], src=hr)
    nisa.tensor_copy(dst=rsg[:, tj:tj + 1], src=rt, engine=nisa.engine.vector)
    return hr
@nki.jit
def _k_mlp_fwd_f8n(x, w1q, w2q, wsc, gb=None, mxo=0):
    N, C = x.shape
    H = w1q.shape[1]
    CC = C // 128
    HW = min(H, 1024)
    HWC = HW // 128
    NHQ = H // HW
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    TG = min(NTC, 8)
    TW = TG * 128
    MB = 512 if TW % 512 == 0 else (256 if TW % 256 == 0 else 128)
    NB = TW // MB
    OG = C // 512
    assert H % HW == 0 and NTC % TG == 0 and C % 512 == 0 and CC % 2 == 0 and HWC % 2 == 0, (N, C, H)
    w1v = w1q.view(nl.float8_e4m3)
    w2v = w2q.view(nl.float8_e4m3)
    y = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    a_out = nl.ndarray((N, H), dtype=x.dtype, buffer=nl.shared_hbm)
    h_out = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    rs_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    if mxo:
        NTG = N // TW
        NTL = NTC // TG
        XB = C // 512
        AB = H // 512
        assert HW == 1024 and N % TW == 0, (N, C, H)
        mx_x = nl.ndarray((128, XB * NTG), dtype=nl.float32, buffer=nl.shared_hbm)
        mx_a = nl.ndarray((128, AB * NTG), dtype=nl.float32, buffer=nl.shared_hbm)
    epsn = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=epsn, value=_NF_EPS)
    ones_row = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    wsb = nl.ndarray((128, 4), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wsb, src=wsc[0:128, 0:4])
    for tg in range(NTC // TG):
        t0 = (pid * NTC + tg * TG) * 128
        xt = nl.ndarray((128, CC, TW), dtype=x.dtype, buffer=nl.sbuf)
        xmx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        if gb is not None:
            gbt = nl.ndarray((128, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=gbt, src=gb[0:128, 0:C])
        rsg = nl.ndarray((128, TG), dtype=nl.float32, buffer=nl.sbuf)
        if mxo:
            xpq = nl.ndarray((128, XB, TG), dtype=nl.float32, buffer=nl.sbuf)
        nxt = _k_nf_mlp_norm(x, h_out, rsg, 0, epsn, gbt if gb is not None else None, t0, C)
        for tj in range(TG):
            hr = nxt
            if tj + 1 < TG:
                nxt = _k_nf_mlp_norm(x, h_out, rsg, tj + 1, epsn, gbt if gb is not None else None, t0 + (tj + 1) * 128, C)
            xj = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
            if mxo:
                for g_ in range(XB):
                    nisa.tensor_scalar_reduce(dst=xj[:, g_ * 512:(g_ + 1) * 512], data=hr[:, g_ * 512:(g_ + 1) * 512], op0=nl.abs,
                                              operand0=0.0, reduce_op=nl.maximum, reduce_res=xpq[:, g_, tj:tj + 1])
            else:
                pp = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar_reduce(dst=xj, data=hr, op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=pp)
                if tj == 0:
                    nisa.tensor_copy(dst=xmx, src=pp)
                else:
                    nisa.tensor_tensor(dst=xmx, data1=xmx, data2=pp, op=nl.maximum)
            for i_ in range(CC):
                tp_ = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp_, data=hr[:, i_ * 128:(i_ + 1) * 128])
                nisa.tensor_copy(dst=xt[:, i_, tj * 128:(tj + 1) * 128], src=tp_)
        _k_nf_rs_write(rs_out, rsg, TG, t0)
        amt = None
        if mxo:
            xbm = nl.ndarray((128, XB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=xbm, op=nl.max, data=xpq, axis=(2,))
            nisa.tensor_reduce(dst=xmx, op=nl.max, data=xbm, axis=(1,))
            nisa.dma_copy(dst=mx_x.ap(pattern=[[XB * NTG, 128], [NTG, XB]], offset=pid * NTL + tg), src=xbm)
            amt = nl.ndarray((128, AB), dtype=nl.float32, buffer=nl.sbuf)
        sx, dxs = _k_f8_scale(xmx, ones_row)
        xq = nl.ndarray((128, CC, TW), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        nisa.activation(dst=xq, op=nl.copy, data=xt, scale=sx)
        d1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=d1, data1=dxs, data2=wsb[:, 1:2], op=nl.multiply)
        yacc = nl.ndarray((128, TG, C), dtype=nl.float32, buffer=nl.sbuf)
        at, rmx, w2t = _k_f8_fwd_first(0, x, w1v, w2v, xq, d1, CC, HW, HWC, TW, NB, MB, C, amt)
        for hq in range(NHQ):
            c_at, c_rmx, c_w2t = at, rmx, w2t
            if hq + 1 < NHQ:
                at, rmx, w2t = _k_f8_fwd_first(hq + 1, x, w1v, w2v, xq, d1, CC, HW, HWC, TW, NB, MB, C, amt)
            _k_f8_fwd_second(hq, c_at, c_rmx, c_w2t, x, a_out, yacc, ones_row, d1, wsb[:, 3:4], t0, HW, HWC, TG, TW, OG)
        if mxo:
            abf = nl.ndarray((128, AB), dtype=x.dtype, buffer=nl.sbuf)
            nisa.activation(dst=abf, op=nl.square, data=amt, scale=d1)
            af = nl.ndarray((128, AB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=af, src=abf)
            nisa.dma_copy(dst=mx_a.ap(pattern=[[AB * NTG, 128], [NTG, AB]], offset=pid * NTL + tg), src=af)
        for tj in range(TG):
            yr = nl.ndarray((128, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=yr, src=yacc[:, tj, :])
            nisa.dma_copy(dst=y[t0 + tj * 128:t0 + (tj + 1) * 128, :], src=yr)
    if mxo:
        return y, a_out, h_out, rs_out, mx_x, mx_a
    return y, a_out, h_out, rs_out
def _k_mbw_ld(w2v, w1v, h0, HW, CC, HWC, C):
    w2n = nl.ndarray((128, CC, HW), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    for cc in range(CC):
        nisa.dma_copy(dst=w2n[:, cc, :], src=w2v[cc * 128:(cc + 1) * 128, h0:h0 + HW])
    w1n = nl.ndarray((128, HWC, C), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    for hc in range(HWC):
        nisa.dma_copy(dst=w1n[:, hc, :], src=w1v[h0 + hc * 128:h0 + (hc + 1) * 128, :])
    return w2n, w1n
@nki.jit
def _k_mlp_bwd_in_f8n(dy, a, w1q, w2q, wsc, idx, hn, rstd, gb=None, gib=None, mxo=0):
    N, C = dy.shape
    H = w1q.shape[0]
    CC = C // 128
    HW = min(H, 1024)
    HWC = HW // 128
    nc = nl.num_programs(0)
    pid = nl.program_id(0)
    NTC = N // 128 // nc
    TG = min(NTC, 8)
    TW = TG * 128
    MB = 512 if TW % 512 == 0 else (256 if TW % 256 == 0 else 128)
    NB = TW // MB
    assert H % HW == 0 and NTC % TG == 0 and C % 512 == 0 and CC % 2 == 0 and HWC % 2 == 0, (N, C, H)
    assert tuple(hn.shape) == (N, C) and tuple(rstd.shape) == (N, 1) and (gb is None) == (gib is None), (hn.shape, rstd.shape)
    w1v = w1q.view(nl.float8_e4m3)
    w2v = w2q.view(nl.float8_e4m3)
    dx = nl.ndarray((N, C), dtype=dy.dtype, buffer=nl.shared_hbm)
    dh_out = nl.ndarray((N, H), dtype=dy.dtype, buffer=nl.shared_hbm)
    dgp = nl.ndarray((nc, C), dtype=nl.float32, buffer=nl.shared_hbm) if gb is not None else None
    dgacc = nl.ndarray((128, C), dtype=nl.float32, buffer=nl.sbuf) if gb is not None else None
    if mxo:
        NTG = N // TW
        NTL = NTC // TG
        OT = C // 128
        GT = 3 if OT % 3 == 0 else (2 if OT % 2 == 0 else 1)
        GB = OT // GT
        GW = GT * 128
        HB = H // 512
        assert HW == 1024 and N % TW == 0, (N, C, H)
        mx_g = nl.ndarray((128, GB * NTG), dtype=nl.float32, buffer=nl.shared_hbm)
        mx_h = nl.ndarray((128, HB * NTG), dtype=nl.float32, buffer=nl.shared_hbm)
    ones_row = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    wsb = nl.ndarray((128, 4), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wsb, src=wsc[0:128, 0:4])
    NHQ = H // HW
    w_nxt = _k_mbw_ld(w2v, w1v, 0, HW, CC, HWC, C)
    for tg in range(NTC // TG):
        t0 = (pid * NTC + tg * TG) * 128
        dt = nl.ndarray((128, CC, TW), dtype=dy.dtype, buffer=nl.sbuf)
        gmx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        if mxo:
            gpq = nl.ndarray((128, GB, TG), dtype=nl.float32, buffer=nl.sbuf)
        for tj in range(TG):
            dr = nl.ndarray((128, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=dr, src=dy[t0 + tj * 128:t0 + (tj + 1) * 128, :])
            dj = nl.ndarray((128, C), dtype=dy.dtype, buffer=nl.sbuf)
            if mxo:
                for g_ in range(GB):
                    nisa.tensor_scalar_reduce(dst=dj[:, g_ * GW:(g_ + 1) * GW], data=dr[:, g_ * GW:(g_ + 1) * GW], op0=nl.abs,
                                              operand0=0.0, reduce_op=nl.maximum, reduce_res=gpq[:, g_, tj:tj + 1])
            else:
                pp = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar_reduce(dst=dj, data=dr, op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=pp)
                if tj == 0:
                    nisa.tensor_copy(dst=gmx, src=pp)
                else:
                    nisa.tensor_tensor(dst=gmx, data1=gmx, data2=pp, op=nl.maximum)
            for i_ in range(CC):
                tp_ = nl.ndarray((128, 128), dtype=dy.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp_, data=dr[:, i_ * 128:(i_ + 1) * 128])
                nisa.tensor_copy(dst=dt[:, i_, tj * 128:(tj + 1) * 128], src=tp_)
        if mxo:
            gbm = nl.ndarray((128, GB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gbm, op=nl.max, data=gpq, axis=(2,))
            nisa.tensor_reduce(dst=gmx, op=nl.max, data=gbm, axis=(1,))
            nisa.dma_copy(dst=mx_g.ap(pattern=[[GB * NTG, 128], [NTG, GB]], offset=pid * NTL + tg), src=gbm)
            hbm = nl.ndarray((128, HB), dtype=nl.float32, buffer=nl.sbuf)
        sg, dgs = _k_f8_scale(gmx, ones_row)
        dq = nl.ndarray((128, CC, TW), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        nisa.activation(dst=dq, op=nl.copy, data=dt, scale=sg)
        e1 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=e1, data1=dgs, data2=wsb[:, 3:4], op=nl.multiply)
        dxacc = nl.ndarray((128, TG, C), dtype=nl.float32, buffer=nl.sbuf)
        for hq in range(NHQ):
            h0 = hq * HW
            w2n, w1n = w_nxt
            if hq + 1 < NHQ:
                w_nxt = _k_mbw_ld(w2v, w1v, (hq + 1) * HW, HW, CC, HWC, C)
            elif tg + 1 < NTC // TG:
                w_nxt = _k_mbw_ld(w2v, w1v, 0, HW, CC, HWC, C)
            atl = nl.ndarray((128, 1, HWC, TW), dtype=a.dtype, buffer=nl.sbuf)
            for tj in range(TG):
                ids = nl.ndarray((128, 1), dtype=nl.uint32, buffer=nl.sbuf)
                nisa.dma_copy(dst=ids, src=idx[t0 + tj * 128:t0 + (tj + 1) * 128, :])
                nisa.dma_transpose(dst=atl[:, :, :, tj * 128:(tj + 1) * 128],
                                   src=a.ap(pattern=[[H, 128], [1, 1], [128, HWC], [1, 128]], offset=h0,
                                            vector_offset=ids, indirect_dim=0),
                                   axes=(3, 1, 2, 0), dge_mode=nisa.dge_mode.swdge)
            dht = nl.ndarray((128, HWC, TW), dtype=dy.dtype, buffer=nl.sbuf)
            hmx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            if mxo:
                HH = HWC // 2
                hpq = nl.ndarray((128, 2, HH), dtype=nl.float32, buffer=nl.sbuf)
            for hc in range(HWC):
                ps = nl.ndarray((128, NB, MB), dtype=nl.float32, buffer=nl.psum)
                for kp in range(CC // 2):
                    for b in range(NB):
                        nisa.nc_matmul(dst=ps[:, b, :], stationary=w2n[:, 2 * kp:2 * kp + 2, hc * 128:(hc + 1) * 128],
                                       moving=dq[:, 2 * kp:2 * kp + 2, b * MB:(b + 1) * MB],
                                       perf_mode=nisa.matmul_perf_mode.double_row, accumulate=kp > 0)
                for b in range(NB):
                    sq = nl.ndarray((128, MB), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.sqrt, data=atl[:, 0, hc, b * MB:(b + 1) * MB], scale=4.0)
                    nisa.scalar_tensor_tensor(dst=dht[:, hc, b * MB:(b + 1) * MB], data=ps[:, b, :], op0=nl.multiply,
                                              operand0=e1, op1=nl.multiply, operand1=sq)
                hj = nl.ndarray((128, TW), dtype=dy.dtype, buffer=nl.sbuf)
                if mxo:
                    nisa.tensor_scalar_reduce(dst=hj, data=dht[:, hc, :], op0=nl.abs, operand0=0.0, reduce_op=nl.maximum,
                                              reduce_res=hpq[:, hc // HH, hc % HH:hc % HH + 1])
                else:
                    pp = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar_reduce(dst=hj, data=dht[:, hc, :], op0=nl.abs, operand0=0.0, reduce_op=nl.maximum,
                                              reduce_res=pp)
                    if hc == 0:
                        nisa.tensor_copy(dst=hmx, src=pp)
                    else:
                        nisa.tensor_tensor(dst=hmx, data1=hmx, data2=pp, op=nl.maximum)
            if mxo:
                nisa.tensor_reduce(dst=hbm[:, 2 * hq:2 * hq + 2], op=nl.max, data=hpq, axis=(2,))
                nisa.tensor_reduce(dst=hmx, op=nl.max, data=hbm[:, 2 * hq:2 * hq + 2], axis=(1,))
            sh, dhs = _k_f8_scale(hmx, ones_row)
            hq8 = nl.ndarray((128, HWC, TW), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            nisa.activation(dst=hq8, op=nl.copy, data=dht, scale=sh)
            e2 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=e2, data1=dhs, data2=wsb[:, 1:2], op=nl.multiply)
            for tj in range(TG):
                dsb = nl.ndarray((128, HW), dtype=dy.dtype, buffer=nl.sbuf)
                for hc in range(HWC):
                    tp_ = nl.ndarray((128, 128), dtype=dy.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp_, data=dht[:, hc, tj * 128:(tj + 1) * 128])
                    nisa.tensor_copy(dst=dsb[:, hc * 128:(hc + 1) * 128], src=tp_)
                nisa.dma_copy(dst=dh_out[t0 + tj * 128:t0 + (tj + 1) * 128, h0:h0 + HW], src=dsb)
            OG = C // 512
            for tj in range(TG):
                ps2 = nl.ndarray((128, OG, 512), dtype=nl.float32, buffer=nl.psum)
                for hp in range(HWC // 2):
                    for og in range(OG):
                        nisa.nc_matmul(dst=ps2[:, og, :], stationary=hq8[:, 2 * hp:2 * hp + 2, tj * 128:(tj + 1) * 128],
                                       moving=w1n[:, 2 * hp:2 * hp + 2, og * 512:(og + 1) * 512],
                                       perf_mode=nisa.matmul_perf_mode.double_row, accumulate=hp > 0)
                for og in range(OG):
                    acc = dxacc[:, tj, og * 512:(og + 1) * 512]
                    if hq == 0:
                        nisa.tensor_scalar(dst=acc, data=ps2[:, og, :], op0=nl.multiply, operand0=e2)
                    else:
                        nisa.scalar_tensor_tensor(dst=acc, data=ps2[:, og, :], op0=nl.multiply, operand0=e2, op1=nl.add,
                                                  operand1=acc)
        if mxo:
            nisa.dma_copy(dst=mx_h.ap(pattern=[[HB * NTG, 128], [NTG, HB]], offset=pid * NTL + tg), src=hbm)
        if gb is not None:
            gbt = nl.ndarray((128, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=gbt, src=gb[0:128, 0:C])
            gibt = nl.ndarray((128, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=gibt, src=gib[0:128, 0:C])
        rsg = _k_nf_rs_read(rstd, TG, t0)
        for tj in range(TG):
            r1 = t0 + tj * 128
            ht = nl.ndarray((128, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=ht, src=hn[r1:r1 + 128, :])
            rt = rsg[:, tj:tj + 1]
            pr = nl.ndarray((128, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=pr, data1=dxacc[:, tj, :], data2=ht, op=nl.multiply)
            sd = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            junk = nl.ndarray((128, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=junk, op=nl.copy, data=pr, reduce_op=nl.add, reduce_res=sd,
                            reduce_cmd=nisa.reduce_cmd.reset_reduce)
            if gb is not None:
                if tg == 0 and tj == 0:
                    nisa.tensor_copy(dst=dgacc, src=pr, engine=nisa.engine.vector)
                else:
                    nisa.tensor_tensor(dst=dgacc, data1=dgacc, data2=pr, op=nl.add)
            cf = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=cf, data1=rt, data2=sd, op=nl.multiply)
            nisa.tensor_scalar(dst=cf, data=cf, op0=nl.multiply, operand0=-1.0 / C)
            xr = nl.ndarray((128, C), dtype=dy.dtype, buffer=nl.sbuf)
            if gb is not None:
                wt = nl.ndarray((128, C), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=wt, data=dxacc[:, tj, :], op0=nl.multiply, operand0=rt, op1=nl.multiply,
                                          operand1=gbt)
                ut = nl.ndarray((128, C), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=ut, data1=ht, data2=gibt, op=nl.multiply)
                nisa.scalar_tensor_tensor(dst=xr, data=ut, op0=nl.multiply, operand0=cf, op1=nl.add, operand1=wt)
            else:
                hcf = nl.ndarray((128, C), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=hcf, op=nl.copy, data=ht, scale=cf)
                nisa.scalar_tensor_tensor(dst=xr, data=dxacc[:, tj, :], op0=nl.multiply, operand0=rt, op1=nl.add, operand1=hcf)
            nisa.dma_copy(dst=dx[r1:r1 + 128, :], src=xr)
    if gb is not None:
        CB = C // 128
        dgc = nl.ndarray((128, CB), dtype=nl.float32, buffer=nl.sbuf)
        for cb in range(CB):
            tq = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=tq, data=dgacc[:, cb * 128:(cb + 1) * 128])
            nisa.tensor_reduce(dst=dgc[:, cb:cb + 1], op=nl.add, data=tq, axis=1, keepdims=True)
        nisa.dma_copy(dst=dgp.ap(pattern=[[1, 128], [128, CB]], offset=pid * C), src=dgc)
        if mxo:
            return dx, dh_out, dgp, mx_g, mx_h
        return dx, dh_out, dgp
    if mxo:
        return dx, dh_out, mx_g, mx_h
    return dx, dh_out
_KW_F8AQ = wrap_nki(_k_f8a_quant)
_KW_APF8 = wrap_nki(_k_attn_pro_fwd_f8)
_KW_NN8A = wrap_nki(_k_mm_nn_f8a)
_KW_EPF8 = wrap_nki(_k_attn_epi_fwd_f8a)
_KW_EPB8 = wrap_nki(_k_attn_epi_bwd_f8a)
_KW_APF8N = wrap_nki(_k_attn_pro_fwd_f8n)
_KW_NN8AN = wrap_nki(_k_mm_nn_f8an)
_KW_MF8N = wrap_nki(_k_mlp_fwd_f8n)
_KW_MB8N = wrap_nki(_k_mlp_bwd_in_f8n)
class _KAttnPro(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wq, wk, wv, wg, wp, wn, cos, sin, keep, ve, shc, accw):
        b, t, c = x.shape
        xf = x.reshape(b * t, c).contiguous()
        vef = ve.reshape(b * t, -1).contiguous() if ve is not None else shc[:1, :1].contiguous()
        out = _KW_APF[(2,)](xf, wp, cos, sin, keep, vef, shc)
        qT, kT, v, vT, qr, kr = out[:6]
        g = out[6] if ve is not None else vef
        ctx.has_ve = ve is not None
        ctx.kacc = accw is not None
        ctx.save_for_backward(xf, qr, kr, g, vef, wq, wk, wn, wg, cos, sin, keep, *((accw,) if ctx.kacc else ()))
        h, hkv = _AP_HEADS
        d = c // h
        return qT.view(b, h, d, t), kT.view(b, hkv, d, t), v.view(b, hkv, t, d), vT.view(b, hkv, d, t)
    @staticmethod
    def backward(ctx, dqT, dkT, dv, dvT):
        saved = ctx.saved_tensors
        xf, qr, kr, g, vef, wq, wk, wn, wg, cos, sin, keep = saved[:12]
        b, h, d, t = dqT.shape
        hkv = dkT.shape[1]
        bf = torch.bfloat16
        out = _KW_APB[(2,)](dqT.to(bf).contiguous().reshape(b * h, d, t), dkT.to(bf).contiguous().reshape(b * hkv, d, t),
                            dvT.to(bf).contiguous().reshape(b * hkv, d, t), qr, kr, g, vef, cos, sin, keep)
        dqkv = out[0] if ctx.has_ve else out
        dw = _KW_TNA[(2,)](dqkv, xf, saved[12]) if ctx.kacc else _KW_TN[(2,)](dqkv, xf)
        dx = _KW_NN[(2,)](dqkv, wn)
        qw, kw = wq.shape[0], wk.shape[0]
        dwg = dve = None
        if ctx.has_ve:
            dwg = dw[qw + 2 * kw:qw + 2 * kw + wg.shape[0], :wg.shape[1]].contiguous()
            dve = out[1].view(b, t, -1)
        if ctx.kacc:
            return (dx.view(b, t, -1), None, None, None, None, None, None, None, None, None, dve, None, dw)
        return (dx.view(b, t, -1), dw[:qw], dw[qw:qw + kw], dw[qw + kw:qw + 2 * kw], dwg, None, None, None, None, None, dve, None, None)
class _KAttnProF8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wq, wk, wv, wg, wp8, wn8, wgb, wsc, cos, sin, keep, ve, shc, accw):
        b, t, c = x.shape
        xf = x.reshape(b * t, c).contiguous()
        vef = ve.reshape(b * t, -1).contiguous() if ve is not None else shc[:1, :1].contiguous()
        if wp8.dtype == torch.uint8:
            out = _KW_APF8[(2,)](xf, wp8, wgb, wsc, cos, sin, keep, vef, shc)
        else:
            out = _KW_APF[(2,)](xf, wp8, cos, sin, keep, vef, shc)
        qT, kT, v, vT, qr, kr = out[:6]
        g = out[6] if ve is not None else vef
        ctx.has_ve = ve is not None
        ctx.kacc = accw is not None
        ctx.save_for_backward(xf, qr, kr, g, vef, wq, wk, wn8, wg, cos, sin, keep, wgb, wsc, *((accw,) if ctx.kacc else ()))
        h, hkv = _AP_HEADS
        d = c // h
        return qT.view(b, h, d, t), kT.view(b, hkv, d, t), v.view(b, hkv, t, d), vT.view(b, hkv, d, t)
    @staticmethod
    def backward(ctx, dqT, dkT, dv, dvT):
        saved = ctx.saved_tensors
        xf, qr, kr, g, vef, wq, wk, wn8, wg, cos, sin, keep, wgb, wsc = saved[:14]
        b, h, d, t = dqT.shape
        hkv = dkT.shape[1]
        bf = torch.bfloat16
        out = _KW_APB[(2,)](dqT.to(bf).contiguous().reshape(b * h, d, t), dkT.to(bf).contiguous().reshape(b * hkv, d, t),
                            dvT.to(bf).contiguous().reshape(b * hkv, d, t), qr, kr, g, vef, cos, sin, keep)
        dqkv = out[0] if ctx.has_ve else out
        dw = _KW_TNA[(2,)](dqkv, xf, saved[14]) if ctx.kacc else _KW_TN[(2,)](dqkv, xf)
        dx = _KW_NN8A[(2,)](dqkv, wn8, wgb, wsc)
        qw, kw = wq.shape[0], wk.shape[0]
        dwg = dve = None
        if ctx.has_ve:
            dwg = dw[qw + 2 * kw:qw + 2 * kw + wg.shape[0], :wg.shape[1]].contiguous()
            dve = out[1].view(b, t, -1)
        if ctx.kacc:
            return (dx.view(b, t, -1), None, None, None, None, None, None, None, None, None, None, None, dve, None, dw)
        return (dx.view(b, t, -1), dw[:qw], dw[qw:qw + kw], dw[qw + kw:qw + 2 * kw], dwg, None, None, None, None, None, None, None,
                dve, None, None)
class _KAttnProF8N(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wq, wk, wv, wg, wp8, wn8, wgb, wsc, cos, sin, keep, ve, shc, accw):
        b, t, c = x.shape
        xa = x.reshape(b * t, c).contiguous()
        vef = ve.reshape(b * t, -1).contiguous() if ve is not None else shc[:1, :1].contiguous()
        assert wp8.dtype == torch.uint8, "--norm-fuse: the input RMSNorm runs in the FP8 forward kernel (--fp8-attn-fwd)"
        out = _KW_APF8N[(2,)](xa, wp8, wgb, wsc, cos, sin, keep, vef, shc)
        qT, kT, v, vT, qr, kr = out[:6]
        g = out[6] if ve is not None else vef
        xf, rstd = out[-2], out[-1]
        ctx.has_ve = ve is not None
        ctx.kacc = accw is not None
        ctx.save_for_backward(xf, qr, kr, g, vef, wq, wk, wn8, wg, cos, sin, keep, wgb, wsc, xa, rstd, *((accw,) if ctx.kacc else ()))
        h, hkv = _AP_HEADS
        d = c // h
        return qT.view(b, h, d, t), kT.view(b, hkv, d, t), v.view(b, hkv, t, d), vT.view(b, hkv, d, t)
    @staticmethod
    def backward(ctx, dqT, dkT, dv, dvT):
        saved = ctx.saved_tensors
        xf, qr, kr, g, vef, wq, wk, wn8, wg, cos, sin, keep, wgb, wsc, xa, rstd = saved[:16]
        b, h, d, t = dqT.shape
        hkv = dkT.shape[1]
        bf = torch.bfloat16
        out = _KW_APB[(2,)](dqT.to(bf).contiguous().reshape(b * h, d, t), dkT.to(bf).contiguous().reshape(b * hkv, d, t),
                            dvT.to(bf).contiguous().reshape(b * hkv, d, t), qr, kr, g, vef, cos, sin, keep)
        dqkv = out[0] if ctx.has_ve else out
        dw = _KW_TNA[(2,)](dqkv, xf, saved[16]) if ctx.kacc else _KW_TN[(2,)](dqkv, xf)
        dx = _KW_NN8AN[(2,)](dqkv, wn8, wgb, wsc, xa, rstd)
        qw, kw = wq.shape[0], wk.shape[0]
        dwg = dve = None
        if ctx.has_ve:
            dwg = dw[qw + 2 * kw:qw + 2 * kw + wg.shape[0], :wg.shape[1]].contiguous()
            dve = out[1].view(b, t, -1)
        if ctx.kacc:
            return (dx.view(b, t, -1), None, None, None, None, None, None, None, None, None, None, None, dve, None, dw)
        return (dx.view(b, t, -1), dw[:qw], dw[qw:qw + kw], dw[qw + kw:qw + 2 * kw], dwg, None, None, None, None, None, None, None,
                dve, None, None)
class _KAttnCoreF8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qT, kT, v, vT, bmin, wp, wpt8, wpn8, wsc, accp, win=0):
        B, H, E, T = qT.shape
        hkv = kT.shape[1]
        bmin_h = bmin[:, None, :].expand(B, H, T).reshape(B * H, T, 1).contiguous()
        bmax_h = torch.full_like(bmin_h, float(T))
        ctx.win = win
        if ATTN_CORE2:
            o, neg_max, recip = _KW_AC2F[(_NKL_LNC,)](
                qT.reshape(B * H, E, T), kT.reshape(B * hkv, E, T), v.reshape(B * hkv, T, E), bmin_h, bmax_h,
                sliding_window=int(win or 0), var=ATTN_CORE2_FV)
        else:
            o, neg_max, recip = _KW_NKL_F[(_NKL_LNC,)](
                qT.reshape(B * H, E, T), kT.reshape(B * hkv, E, T), v.reshape(B * hkv, T, E),
                tp_q=False, tp_k=False, tp_out=False, scale=1.0, causal_mask=True, cache_softmax=True,
                bound_min=bmin_h, bound_max=bmax_h, sliding_window=win or None)
        lse = -(neg_max + torch.log(recip))
        lse = lse.to(torch.float32).reshape(B, H, *lse.shape[-2:]).transpose(-2, -1).reshape(B, H, -1)
        y, o2, oT = _KW_EPF8[(2,)](o, wpt8, wsc)
        ctx.kacc = accp is not None
        ctx.save_for_backward(qT, kT, vT, oT, lse, bmin, o2, wpn8, wsc, *((accp,) if ctx.kacc else ()))
        return y.view(B, T, -1)
    @staticmethod
    def backward(ctx, dy):
        saved = ctx.saved_tensors
        qT, kT, vT, oT, lse, bmin, o2, wpn8, wsc = saved[:9]
        B, H, E, T = qT.shape
        hkv = kT.shape[1]
        dyf = dy.reshape(B * T, -1).to(torch.bfloat16).contiguous()
        doT = _KW_EPB8[(2,)](dyf, wpn8, wsc, bmin)
        dwp = _KW_TNA[(2,)](dyf, o2, saved[9]) if ctx.kacc else _KW_TN[(2,)](dyf, o2)
        lse4 = lse.view(B, H, T // 128, 128).transpose(-2, -1)
        bmax = torch.full_like(bmin, float(T))
        grid = (_NKL_LNC,) if (B * hkv) % _NKL_LNC == 0 else (1,)
        if ATTN_CORE2:
            gq, gk, gv = _KW_AC2B[grid](qT, kT, vT, oT.view(B, H, E, T), doT.view(B, H, E, T), lse4, bmin.contiguous(), bmax,
                                        sliding_window=int(ctx.win or 0), var=ATTN_CORE2_BV)
        else:
            gq, gk, gv = _KW_NKL_B[grid](
                qT, kT, vT, oT.view(B, H, E, T), doT.view(B, H, E, T), lse4, use_causal_mask=True, mixed_precision=True,
                softmax_scale=1.0, bound_min=bmin.contiguous(), bound_max=bmax, sliding_window=ctx.win or None)
        return gq, gk, None, gv, None, dwp, None, None, None, None, None
class _KAttnProF8NG(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wq, wk, wv, wg, wp8, wn8, wgb, wsc, cos, sin, keep, ve, shc, accw, wag, ag8, agp):
        b, t, c = x.shape
        xa = x.reshape(b * t, c).contiguous()
        vef = ve.reshape(b * t, -1).contiguous()
        qT, kT, v, vT, qr, kr, g, g4, xf, rstd = _KW_APF8N[(2,)](xa, wp8, wgb, wsc, cos, sin, keep, vef, shc, ag8=ag8)
        ctx.kacc = accw is not None
        ctx.save_for_backward(xf, qr, kr, g, vef, wq, wk, wn8, wg, cos, sin, keep, wgb, wsc, xa, rstd, agp, *((accw,) if ctx.kacc else ()))
        h, hkv = _AP_HEADS
        d = c // h
        return qT.view(b, h, d, t), kT.view(b, hkv, d, t), v.view(b, hkv, t, d), vT.view(b, hkv, d, t), g4
    @staticmethod
    def backward(ctx, dqT, dkT, dv, dvT, dg4):
        saved = ctx.saved_tensors
        xf, qr, kr, g, vef, wq, wk, wn8, wg, cos, sin, keep, wgb, wsc, xa, rstd, agp = saved[:17]
        b, h, d, t = dqT.shape
        hkv = dkT.shape[1]
        bf = torch.bfloat16
        dqkv, dve = _KW_APB[(2,)](dqT.to(bf).contiguous().reshape(b * h, d, t), dkT.to(bf).contiguous().reshape(b * hkv, d, t),
                                  dvT.to(bf).contiguous().reshape(b * hkv, d, t), qr, kr, g, vef, cos, sin, keep,
                                  agl=dg4.reshape(b * t, h).float().contiguous())
        dw = _KW_TNA[(2,)](dqkv, xf, saved[17]) if ctx.kacc else _KW_TN[(2,)](dqkv, xf)
        dx = _KW_NN8AN[(2,)](dqkv, wn8, wgb, wsc, xa, rstd, agp=agp)
        dve = dve.view(b, t, -1)
        if ctx.kacc:
            return (dx.view(b, t, -1), None, None, None, None, None, None, None, None, None, None, None, dve, None, dw, None, None, None)
        qw, kw = wq.shape[0], wk.shape[0]
        a0 = qw + 2 * kw
        return (dx.view(b, t, -1), dw[:qw], dw[qw:qw + kw], dw[qw + kw:a0], dw[a0:a0 + wg.shape[0], :wg.shape[1]].contiguous(), None,
                None, None, None, None, None, None, dve, None, None, dw[a0 + hkv:a0 + hkv + h].t().contiguous(), None, None)
class _KAttnCoreF8G(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qT, kT, v, vT, bmin, wp, wpt8, wpn8, wsc, accp, win, g4):
        B, H, E, T = qT.shape
        hkv = kT.shape[1]
        bmin_h = bmin[:, None, :].expand(B, H, T).reshape(B * H, T, 1).contiguous()
        bmax_h = torch.full_like(bmin_h, float(T))
        ctx.win = win
        o, neg_max, recip = _KW_AC2F[(_NKL_LNC,)](
            qT.reshape(B * H, E, T), kT.reshape(B * hkv, E, T), v.reshape(B * hkv, T, E), bmin_h, bmax_h,
            sliding_window=int(win or 0), var=ATTN_CORE2_FV, gate_ref=g4.view(B * H, 128, T // 128))
        lse = -(neg_max + torch.log(recip))
        lse = lse.to(torch.float32).reshape(B, H, *lse.shape[-2:]).transpose(-2, -1).reshape(B, H, -1)
        y, o2, oT = _KW_EPF8[(2,)](o, wpt8, wsc)
        ctx.kacc = accp is not None
        ctx.save_for_backward(qT, kT, vT, oT, lse, bmin, o2, wpn8, wsc, g4, *((accp,) if ctx.kacc else ()))
        return y.view(B, T, -1)
    @staticmethod
    def backward(ctx, dy):
        saved = ctx.saved_tensors
        qT, kT, vT, oT, lse, bmin, o2, wpn8, wsc, g4 = saved[:10]
        B, H, E, T = qT.shape
        hkv = kT.shape[1]
        dyf = dy.reshape(B * T, -1).to(torch.bfloat16).contiguous()
        doT = _KW_EPB8[(2,)](dyf, wpn8, wsc, bmin)
        dwp = _KW_TNA[(2,)](dyf, o2, saved[10]) if ctx.kacc else _KW_TN[(2,)](dyf, o2)
        lse4 = lse.view(B, H, T // 128, 128).transpose(-2, -1)
        bmax = torch.full_like(bmin, float(T))
        grid = (_NKL_LNC,) if (B * hkv) % _NKL_LNC == 0 else (1,)
        gq, gk, gv, dl = _KW_AC2B[grid](qT, kT, vT, oT.view(B, H, E, T), doT.view(B, H, E, T), lse4, bmin.contiguous(), bmax,
                                        sliding_window=int(ctx.win or 0), var=ATTN_CORE2_BV, gate_ref=g4)
        return gq, gk, None, gv, None, dwp, None, None, None, None, None, dl.view(g4.shape)
class _KAttnCore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qT, kT, v, vT, bmin, wp, wpt, accp):
        B, H, E, T = qT.shape
        hkv = kT.shape[1]
        bmin_h = bmin[:, None, :].expand(B, H, T).reshape(B * H, T, 1).contiguous()
        bmax_h = torch.full_like(bmin_h, float(T))
        o, neg_max, recip = _KW_NKL_F[(_NKL_LNC,)](
            qT.reshape(B * H, E, T), kT.reshape(B * hkv, E, T), v.reshape(B * hkv, T, E),
            tp_q=False, tp_k=False, tp_out=False, scale=1.0, causal_mask=True, cache_softmax=True,
            bound_min=bmin_h, bound_max=bmax_h, sliding_window=None)
        lse = -(neg_max + torch.log(recip))
        lse = lse.to(torch.float32).reshape(B, H, *lse.shape[-2:]).transpose(-2, -1).reshape(B, H, -1)
        y, o2, oT = _KW_EPF[(2,)](o, wpt)
        ctx.kacc = accp is not None
        ctx.save_for_backward(qT, kT, vT, oT, lse, bmin, o2, wp, *((accp,) if ctx.kacc else ()))
        return y.view(B, T, -1)
    @staticmethod
    def backward(ctx, dy):
        saved = ctx.saved_tensors
        qT, kT, vT, oT, lse, bmin, o2, wp = saved[:8]
        B, H, E, T = qT.shape
        hkv = kT.shape[1]
        dyf = dy.reshape(B * T, -1).to(torch.bfloat16).contiguous()
        doT = _KW_EPB[(2,)](dyf, wp.to(torch.bfloat16).contiguous(), bmin)
        dwp = _KW_TNA[(2,)](dyf, o2, saved[8]) if ctx.kacc else _KW_TN[(2,)](dyf, o2)
        lse4 = lse.view(B, H, T // 128, 128).transpose(-2, -1)
        bmax = torch.full_like(bmin, float(T))
        grid = (_NKL_LNC,) if (B * hkv) % _NKL_LNC == 0 else (1,)
        gq, gk, gv = _KW_NKL_B[grid](
            qT, kT, vT, oT.view(B, H, E, T), doT.view(B, H, E, T), lse4, use_causal_mask=True, mixed_precision=True,
            softmax_scale=1.0, bound_min=bmin.contiguous(), bound_max=bmax, sliding_window=None)
        return gq, gk, None, gv, None, dwp, None, None
class _KFusedReluSqMLPpk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, w2, w1p, w2p, acc1, acc2, ids):
        shp = x.shape
        xf = x.reshape(-1, shp[-1]).contiguous()
        y, a = _KW_MFP[(2,)](xf, w1p, w2p)
        ctx.kacc = acc1 is not None
        ctx.save_for_backward(xf, a, w1, w2, ids, *((acc1, acc2) if ctx.kacc else ()))
        return y.view(*shp[:-1], w2.shape[0])
    @staticmethod
    def backward(ctx, dy):
        saved = ctx.saved_tensors
        xf, a, w1, w2, ids = saved[:5]
        w1c = w1.to(torch.bfloat16).contiguous()
        w2c = w2.to(torch.bfloat16).contiguous()
        dyf = dy.reshape(-1, dy.shape[-1]).to(torch.bfloat16).contiguous()
        dx, dh = _KW_MB[(2,)](dyf, a, w1c, w2c, ids)
        if ctx.kacc:
            dw2 = _KW_TNA[(2,)](dyf, a, saved[6])
            dw1 = _KW_TNA[(2,)](dh, xf, saved[5])
        else:
            dw2 = _KW_TN[(2,)](dyf, a)
            dw1 = _KW_TN[(2,)](dh, xf)
        return dx.view(dy.shape[:-1] + (xf.shape[-1],)), dw1, dw2, None, None, None, None, None
class _KFusedReluSqMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, w2, ids):
        shp = x.shape
        xf = x.reshape(-1, shp[-1]).contiguous()
        w1c = w1.to(torch.bfloat16).contiguous()
        w2c = w2.to(torch.bfloat16).contiguous()
        y, a = _KW_MF[(2,)](xf, w1c, w2c)
        ctx.save_for_backward(xf, a, w1c, w2c, ids)
        return y.view(*shp[:-1], w2c.shape[0])
    @staticmethod
    def backward(ctx, dy):
        xf, a, w1c, w2c, ids = ctx.saved_tensors
        dyf = dy.reshape(-1, dy.shape[-1]).to(torch.bfloat16).contiguous()
        dx, dh = _KW_MB[(2,)](dyf, a, w1c, w2c, ids)
        dw2 = _KW_TN[(2,)](dyf, a)
        dw1 = _KW_TN[(2,)](dh, xf)
        return dx.view(dy.shape[:-1] + (xf.shape[-1],)), dw1, dw2, None
def _f8dw_ok(dyf, a, dh, xf):
    N, C = dyf.shape
    H = a.shape[1]
    return (N % 256 == 0 and N <= 128 * _F8DW_NT and C % 512 == 0 and C <= 1536 and H % 1024 == 0 and C < H
            and tuple(a.shape) == (N, H) and tuple(dh.shape) == (N, H) and tuple(xf.shape) == (N, C))
def _f8dw_mlp(dyf, a, dh, xf, acc2, acc1):
    if acc2 is not None:
        return _KW_TNA8[(2,)](dyf, a, acc2), _KW_TNA8[(2,)](dh, xf, acc1)
    return _KW_TN8[(2,)](dyf, a), _KW_TN8[(2,)](dh, xf)
def _f8dw_up_ok(N, C, H):
    return N % 256 == 0 and N <= 128 * _F8DW_NT and C % 512 == 0 and C <= 1536 and H % 1024 == 0 and C < H
def _f8dw_mlp_up(dyf, a, dh, xf, acc2, acc1, mxg, mxa, mxh, mxx):
    kw = {"dbg": DW8_UPMAX_DEBUG} if DW8_UPMAX_DEBUG else {}
    if acc2 is not None:
        r2 = _KW_TNA8[(2,)](dyf, a, acc2, mxg, mxa, **kw)
        r1 = _KW_TNA8[(2,)](dh, xf, acc1, mxh, mxx, **kw)
    else:
        r2 = _KW_TN8[(2,)](dyf, a, mxg, mxa, **kw)
        r1 = _KW_TN8[(2,)](dh, xf, mxh, mxx, **kw)
    if DW8_UPMAX_DEBUG:
        return r2[0], r1[0], r2[1].sum(0) + r1[1].sum(0)
    return r2, r1, None
def _dw8up_on(N, C, H):
    return DW8_UPMAX and FP8_DW and _f8dw_up_ok(N, C, H)
def _dw8up_sink(x, w1t8):
    if not _DW8UP_SINK or not _dw8up_on(x.numel() // x.shape[-1], x.shape[-1], w1t8.shape[1]):
        return ()
    return (_DW8UP_SINK[0],)
def _dw8up_report(step, rank, world, group=None):
    s = _DW8UP_SINK[0]
    c = s.grad.detach().float().clone() if s.grad is not None else torch.zeros(4, dtype=torch.float32, device=s.device)
    s.grad = None
    if world > 1 and dist.is_available() and dist.is_initialized():
        if group is not None:
            c = c.cpu()
            dist.all_reduce(c, group=group)
        else:
            dist.all_reduce(c)
    v = [float(t) for t in c.cpu().tolist()]
    tot = _DW8UP_TOT
    for i in range(4):
        tot[i] += v[i]
    if rank == 0:
        print(f"dw8up-debug: step {step}: dW blocks checked {v[2]:.0f} (total {tot[2]:.0f}), block max differs {v[0]:.0f} "
              f"(total {tot[0]:.0f}), exported < old amax {v[1]:.0f} (total {tot[1]:.0f}), FP8-rounded exported differs "
              f"{v[3]:.0f} (total {tot[3]:.0f}); scale from the {'old amax' if DW8_UPMAX_DEBUG == 1 else 'exported max'}",
              flush=True)
_DW8UP_TOT = [0.0, 0.0, 0.0, 0.0]
_F8DW_SITES = ["_KFusedReluSqMLPf8"]
_F8DW_SITES.append("_KFusedReluSqMLPf8N")
class _KFusedReluSqMLPf8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, w2, w1t8, w2t8, w1n8, w2n8, wsc, acc1, acc2, ids):
        shp = x.shape
        xf = x.reshape(-1, shp[-1]).contiguous()
        y, a = _KW_MF8[(2,)](xf, w1t8, w2t8, wsc)
        ctx.kacc = acc1 is not None
        ctx.save_for_backward(xf, a, w1n8, w2n8, wsc, ids, *((acc1, acc2) if ctx.kacc else ()))
        return y.view(*shp[:-1], w2.shape[0])
    @staticmethod
    def backward(ctx, dy):
        saved = ctx.saved_tensors
        xf, a, w1n8, w2n8, wsc, ids = saved[:6]
        dyf = dy.reshape(-1, dy.shape[-1]).to(torch.bfloat16).contiguous()
        dx, dh = _KW_MB8[(2,)](dyf, a, w1n8, w2n8, wsc, ids)
        if FP8_DW and _f8dw_ok(dyf, a, dh, xf):
            dw2, dw1 = _f8dw_mlp(dyf, a, dh, xf, saved[7] if ctx.kacc else None, saved[6] if ctx.kacc else None)
        elif ctx.kacc:
            dw2 = _KW_TNA[(2,)](dyf, a, saved[7])
            dw1 = _KW_TNA[(2,)](dh, xf, saved[6])
        else:
            dw2 = _KW_TN[(2,)](dyf, a)
            dw1 = _KW_TN[(2,)](dh, xf)
        return dx.view(dy.shape[:-1] + (xf.shape[-1],)), dw1, dw2, None, None, None, None, None, None, None, None
class _KFusedReluSqMLPf8N(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w1, w2, w1t8, w2t8, w1n8, w2n8, wsc, acc1, acc2, ids, dsink=None):
        shp = x.shape
        xa = x.reshape(-1, shp[-1]).contiguous()
        ctx.upmx = _dw8up_on(xa.shape[0], xa.shape[1], w1t8.shape[1])
        assert dsink is None or ctx.upmx, "mk_dw8up: the debug sink without the exports"
        if ctx.upmx:
            ctx.kacc = acc1 is not None
            ctx.gain = g is not None
            ctx.dsink = dsink is not None
            gx = (g.float().view(1, -1).expand(128, -1).contiguous(),) if g is not None else ()
            y, a, xf, rstd, mxx, mxa = _KW_MF8N[(2,)](xa, w1t8, w2t8, wsc, *gx, mxo=1)
            ctx.save_for_backward(xf, a, w1n8, w2n8, wsc, ids, rstd, g if g is not None else rstd,
                                  *((acc1, acc2) if ctx.kacc else ()), mxx, mxa)
            return y.view(*shp[:-1], w2.shape[0])
        if g is not None:
            y, a, xf, rstd = _KW_MF8N[(2,)](xa, w1t8, w2t8, wsc, g.float().view(1, -1).expand(128, -1).contiguous())
        else:
            y, a, xf, rstd = _KW_MF8N[(2,)](xa, w1t8, w2t8, wsc)
        ctx.kacc = acc1 is not None
        ctx.gain = g is not None
        ctx.save_for_backward(xf, a, w1n8, w2n8, wsc, ids, rstd, g if g is not None else rstd, *((acc1, acc2) if ctx.kacc else ()))
        return y.view(*shp[:-1], w2.shape[0])
    @staticmethod
    def backward(ctx, dy):
        if ctx.upmx:
            return _mlpf8n_bwd_up(ctx, dy)
        saved = ctx.saved_tensors
        xf, a, w1n8, w2n8, wsc, ids, rstd, g = saved[:8]
        dyf = dy.reshape(-1, dy.shape[-1]).to(torch.bfloat16).contiguous()
        dg = None
        if ctx.gain:
            gf = g.float()
            gi = 1.0 / torch.where(gf == 0, torch.ones_like(gf), gf)
            dx, dh, dgp = _KW_MB8N[(2,)](dyf, a, w1n8, w2n8, wsc, ids, xf, rstd, gf.view(1, -1).expand(128, -1).contiguous(),
                                         gi.view(1, -1).expand(128, -1).contiguous())
            dg = (dgp.sum(0) * gi).to(g.dtype)
        else:
            dx, dh = _KW_MB8N[(2,)](dyf, a, w1n8, w2n8, wsc, ids, xf, rstd)
        if FP8_DW and _f8dw_ok(dyf, a, dh, xf):
            dw2, dw1 = _f8dw_mlp(dyf, a, dh, xf, saved[9] if ctx.kacc else None, saved[8] if ctx.kacc else None)
        elif ctx.kacc:
            dw2 = _KW_TNA[(2,)](dyf, a, saved[9])
            dw1 = _KW_TNA[(2,)](dh, xf, saved[8])
        else:
            dw2 = _KW_TN[(2,)](dyf, a)
            dw1 = _KW_TN[(2,)](dh, xf)
        return dx.view(dy.shape[:-1] + (xf.shape[-1],)), dg, dw1, dw2, None, None, None, None, None, None, None, None
def _mlpf8n_bwd_up(ctx, dy):
    saved = ctx.saved_tensors
    xf, a, w1n8, w2n8, wsc, ids, rstd, g = saved[:8]
    k0 = 10 if ctx.kacc else 8
    mxx, mxa = saved[k0], saved[k0 + 1]
    dyf = dy.reshape(-1, dy.shape[-1]).to(torch.bfloat16).contiguous()
    dg = None
    if ctx.gain:
        gf = g.float()
        gi = 1.0 / torch.where(gf == 0, torch.ones_like(gf), gf)
        dx, dh, dgp, mxg, mxh = _KW_MB8N[(2,)](dyf, a, w1n8, w2n8, wsc, ids, xf, rstd,
                                               gf.view(1, -1).expand(128, -1).contiguous(),
                                               gi.view(1, -1).expand(128, -1).contiguous(), mxo=1)
        dg = (dgp.sum(0) * gi).to(g.dtype)
    else:
        dx, dh, mxg, mxh = _KW_MB8N[(2,)](dyf, a, w1n8, w2n8, wsc, ids, xf, rstd, mxo=1)
    cnt = None
    if _f8dw_ok(dyf, a, dh, xf):
        dw2, dw1, cnt = _f8dw_mlp_up(dyf, a, dh, xf, saved[9] if ctx.kacc else None, saved[8] if ctx.kacc else None,
                                     mxg, mxa, mxh, mxx)
    elif ctx.kacc:
        dw2 = _KW_TNA[(2,)](dyf, a, saved[9])
        dw1 = _KW_TNA[(2,)](dh, xf, saved[8])
    else:
        dw2 = _KW_TN[(2,)](dyf, a)
        dw1 = _KW_TN[(2,)](dh, xf)
    return ((dx.view(dy.shape[:-1] + (xf.shape[-1],)), dg, dw1, dw2, None, None, None, None, None, None, None, None)
            + ((cnt,) if ctx.dsink else ()))
def _m2_ans_w(t):
    a = t < -1
    t = torch.where(a, -t - 2, t)
    v = (t != -1).float()
    w = v.masked_fill(a, M2_ANS_W if M2_ANS_W != 1.0 else LMW_W)
    d = w.sum() if M2_ANS_RENORM else v.sum()
    return w, t.clamp_min(0), torch.where(d > 0, d, torch.ones_like(d))
class _KHeadCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, t, cap):
        valid = t != -1
        safe = t.clamp_min(0)
        count = valid.sum().clamp_min(1)
        if M2_ANS_W != 1.0 or LMW_W != 1.0:
            valid, safe, count = _m2_ans_w(t)
        nscale = -(valid.float() / count)
        wb = w.to(torch.bfloat16)
        consts = torch.tensor([1.0 / cap, cap], dtype=torch.float32, device=x.device)
        grad, lse, _ = _KW_HCE[(2,)](x, wb.t().contiguous(), safe.to(torch.int32), nscale, consts)
        gold = cap * torch.tanh((x.float() * wb[safe].float()).sum(-1) / cap)
        loss = ((lse[:, 0] - gold) * valid.float()).sum() / count
        ctx.save_for_backward(x, wb, grad)
        return loss
    @staticmethod
    def backward(ctx, g):
        x, wb, grad = ctx.saved_tensors
        dx = _KW_NNS[(2,)](grad, wb) * g.to(torch.bfloat16)
        dw = _KW_TN[(2,)](grad, x) * g
        return dx, dw, None, None
class _KHeadHX(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, t, cap):
        valid = t != -1
        safe = t.clamp_min(0)
        count = valid.sum().clamp_min(1)
        if M2_ANS_W != 1.0 or LMW_W != 1.0:
            valid, safe, count = _m2_ans_w(t)
        nscale = -(valid.float() / count)
        wb = w.to(torch.bfloat16)
        consts = torch.tensor([1.0 / cap, cap, 0.0, w.shape[0] // 2], dtype=torch.float32, device=x.device)
        out = (_KW_LMF8 if LMCE_FWD8 else _KW_HXF)[(2,)](x, wb, consts, amax=int(HEAD_FP8))
        th, lse = out[0], out[1]
        gold = cap * torch.tanh((x.float() * wb[safe].float()).sum(-1) / cap)
        loss = ((lse[:, 0] - gold) * valid.float()).sum() / count
        ctx.save_for_backward(x, wb, th, lse, safe.to(torch.int32), nscale, consts, *out[2:])
        return loss
    @staticmethod
    def backward(ctx, g):
        x, wb, th, lse, safe, nscale, consts = ctx.saved_tensors[:7]
        gr, dw = (_KW_LMDW if LMCE_DW else _KW_HXDW)[(2,)](th, lse, safe, nscale, x, consts, g.float().reshape(1))
        gb = g.to(torch.bfloat16).float().reshape(1)
        if len(ctx.saved_tensors) > 7:
            return _KW_HXDX8[(2,)](gr, wb, gb, ctx.saved_tensors[7]), dw, None, None
        return _KW_HXDX[(2,)](gr, wb, gb), dw, None, None
class _KSortedEmbedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, idx, perm, slot, tgt, tmeta, *weights):
        ctx.save_for_backward(perm, slot, tgt, tmeta)
        ctx.vocab = weights[0].shape[0]
        return tuple(F.embedding(idx, w) for w in weights)
    @staticmethod
    def backward(ctx, *grads):
        perm, slot, tgt, tmeta = ctx.saved_tensors
        n = perm.shape[0]
        gcat = torch.cat([g.reshape(n, g.shape[-1]).to(torch.bfloat16) for g in grads], dim=1).contiguous()
        zero_rows = torch.zeros(ctx.vocab, dtype=torch.bfloat16, device=gcat.device)
        full = _KW_EMB[(2,)](gcat, perm, slot, tgt, tmeta, zero_rows)[:ctx.vocab]
        return (None, None, None, None, None, *torch.split(full, [g.shape[-1] for g in grads], dim=1))
if HAS_NKI:
    from nkilib.core.attention.attention_bwd import attention_bwd as _nkilib_attention_bwd
    from nkilib.core.attention.attention_cte import attention_cte as _nkilib_attention_cte
    from torch_neuronx.utils import get_logical_neuron_cores
    _KW_NKL_F, _KW_NKL_B = wrap_nki(_nkilib_attention_cte), wrap_nki(_nkilib_attention_bwd)
    _NKL_LNC = int(get_logical_neuron_cores())
else:
    _KW_NKL_F = _KW_NKL_B = None
    _NKL_LNC = 2
# The `_a18_` block below is a modified copy of the attention backward kernel of the AWS NKI
# Library (https://github.com/aws-neuron/nki-library,
# src/nkilib_src/nkilib/core/attention/attention_bwd.py). Changes: identifiers prefixed with
# `_a18_` / `_A18`, comments and docstrings removed, and two of its fifteen top-level definitions
# edited to fit this file. The block ends where `_ac2_reduce_cmd` is imported. Original notice:
#
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
if HAS_NKI:
    from typing import Any, List, Optional, Tuple
    from nkilib.core.utils.kernel_assert import kernel_assert as _a18_kernel_assert
    from nkilib.core.utils.kernel_helpers import div_ceil as _a18_div_ceil
    from nkilib.core.utils.tensor_view import TensorView as _A18TensorView
    _A18_FLOAT32_MIN: float = -3.4028235e38
    @nki.jit
    def _a18_attention_bwd(
        q_ref: nl.ndarray,
        k_ref: nl.ndarray,
        v_ref: nl.ndarray,
        o_ref: nl.ndarray,
        dy_ref: nl.ndarray,
        lse_ref: nl.ndarray,
        sinks_ref: Optional[nl.ndarray] = None,
        bound_min: Optional[nl.ndarray] = None,
        bound_max: Optional[nl.ndarray] = None,
        use_causal_mask: bool = False,
        mixed_precision: bool = False,
        softmax_scale: Optional[float] = None,
        sliding_window: Optional[int] = None,
        transpose_dv: bool = False,
        cp_offset: int = 0,
    ) -> Tuple[nl.ndarray, nl.ndarray, nl.ndarray]:
        bs, nheads, d_head_qk, seqlen_q = q_ref.shape
        _, nheads_kv, _, seqlen_k = k_ref.shape
        d_head_v = v_ref.shape[2]
        sliding_window = sliding_window or 0
        _a18_validate_inputs(
            q_ref,
            k_ref,
            v_ref,
            o_ref,
            dy_ref,
            lse_ref,
            sinks_ref,
            bound_min,
            bound_max,
            use_causal_mask,
            sliding_window,
            cp_offset,
        )
        softmax_scale = softmax_scale or 1.0 / float(d_head_qk**0.5)
        sliding_window = min(sliding_window, seqlen_k)
        out_dq_ref = nl.ndarray((bs, nheads, d_head_qk, seqlen_q), dtype=q_ref.dtype, buffer=nl.shared_hbm)
        out_dk_ref = nl.ndarray((bs, nheads_kv, d_head_qk, seqlen_k), dtype=k_ref.dtype, buffer=nl.shared_hbm)
        if transpose_dv:
            out_dv_ref = nl.ndarray((bs, seqlen_k, nheads_kv, d_head_v), dtype=v_ref.dtype, buffer=nl.shared_hbm)
        else:
            out_dv_ref = nl.ndarray((bs, nheads_kv, d_head_v, seqlen_k), dtype=v_ref.dtype, buffer=nl.shared_hbm)
        out_dsinks_ref = None
        if sinks_ref is not None:
            out_dsinks_ref = nl.ndarray(tuple(sinks_ref.shape), dtype=sinks_ref.dtype, buffer=nl.shared_hbm)
        _a18_flash_attn_bwd(
            out_dq_ref,
            out_dk_ref,
            out_dv_ref,
            out_dsinks_ref,
            q_ref,
            k_ref,
            v_ref,
            o_ref,
            dy_ref,
            lse_ref,
            sinks_ref,
            bound_min,
            bound_max,
            use_causal_mask,
            mixed_precision,
            softmax_scale,
            sliding_window,
            transpose_dv,
            cp_offset,
        )
        if sinks_ref is not None:
            return out_dq_ref, out_dk_ref, out_dv_ref, out_dsinks_ref
        return out_dq_ref, out_dk_ref, out_dv_ref
    def _a18_validate_inputs(
        q_ref: nl.ndarray,
        k_ref: nl.ndarray,
        v_ref: nl.ndarray,
        o_ref: nl.ndarray,
        dy_ref: nl.ndarray,
        lse_ref: nl.ndarray,
        sinks_ref: Optional[nl.ndarray],
        bound_min: Optional[nl.ndarray],
        bound_max: Optional[nl.ndarray],
        use_causal_mask: bool,
        sliding_window: int,
        cp_offset: int = 0,
    ) -> None:
        bs, nheads, d_head_qk, seqlen_q = q_ref.shape
        _, nheads_kv, _, seqlen_k = k_ref.shape
        d_head_v = v_ref.shape[2]
        _a18_kernel_assert(
            (nheads == nheads_kv) or (nheads % nheads_kv == 0),
            (f"Query heads {nheads} should be equal to or divisible by key/value heads ({nheads_kv})"),
        )
        _a18_kernel_assert(
            tuple(k_ref.shape) == (bs, nheads_kv, d_head_qk, seqlen_k), f"Input K shape mismatch, got {k_ref.shape}"
        )
        _a18_kernel_assert(
            tuple(v_ref.shape) == (bs, nheads_kv, d_head_v, seqlen_k), f"Input V shape mismatch, got {v_ref.shape}"
        )
        _a18_kernel_assert(tuple(o_ref.shape) == (bs, nheads, d_head_v, seqlen_q), f"Input o shape mismatch, got {o_ref.shape}")
        _a18_kernel_assert(
            tuple(dy_ref.shape) == (bs, nheads, d_head_v, seqlen_q), f"Input dy shape mismatch, got {dy_ref.shape}"
        )
        _a18_kernel_assert(
            tuple(lse_ref.shape)
            == (
                bs,
                nheads,
                nl.tile_size.pmax,
                seqlen_q // nl.tile_size.pmax,
            ),
            f"Input lse shape mismatch, got {lse_ref.shape}",
        )
        _a18_kernel_assert(
            not use_causal_mask or seqlen_q == seqlen_k or cp_offset > 0,
            (f"Causal attention assumes same sequence length for query and key, got {seqlen_q} and {seqlen_k}"),
        )
        _a18_kernel_assert(
            q_ref.dtype == k_ref.dtype == v_ref.dtype == o_ref.dtype == dy_ref.dtype,
            f"Got multiple input dtypes {q_ref.dtype} {k_ref.dtype} {v_ref.dtype} {o_ref.dtype} {dy_ref.dtype}",
        )
        if sinks_ref is not None:
            sinks_shape = (bs, nheads, sinks_ref.shape[-1]) if len(sinks_ref.shape) == 3 else (bs, nheads)
            _a18_kernel_assert(
                tuple(sinks_ref.shape) == sinks_shape,
                f"Attention sinks may need to be replicated along batch dim, required shape {sinks_shape}, got {sinks_ref.shape}",
            )
        _a18_kernel_assert(sliding_window <= 0 or use_causal_mask, "Sliding window is supported for causal attention only")
        _a18_kernel_assert(
            (bound_min is None) == (bound_max is None),
            "bound_min and bound_max must both be provided (for sequence packing) or both be None",
        )
        if bound_min is not None:
            bs, nheads, _, seqlen_q = q_ref.shape
            _a18_kernel_assert(
                tuple(bound_min.shape) == (bs, seqlen_q),
                f"bound_min must have shape (bs, seqlen_q)=({bs}, {seqlen_q}), got {bound_min.shape}",
            )
            _a18_kernel_assert(
                tuple(bound_max.shape) == (bs, seqlen_q),
                f"bound_max must have shape (bs, seqlen_q)=({bs}, {seqlen_q}), got {bound_max.shape}",
            )
            _a18_kernel_assert(bound_min.dtype == nl.float32, f"bound_min must be float32, got {bound_min.dtype}")
            _a18_kernel_assert(bound_max.dtype == nl.float32, f"bound_max must be float32, got {bound_max.dtype}")
    @dataclass
    class _A18BwdConfig(nl.NKIObject):
        kernel_dtype: Any
        mixed_dtype: Any
        bs: int
        nheads: int
        nheads_kv: int
        nheads_per_kv_head: int
        d_head_qk: int
        d_head_v: int
        seqlen_q: int
        seqlen_k: int
        q_seq_tile_size: int
        k_seq_tile_size: int
        k_seq_tile_size_backward: int
        d_head_qk_tile_size: int
        d_head_v_tile_size: int
        q_tile_group_size: int
        d_head_qk_n_tiles: int
        d_head_v_n_tiles: int
        q_seq_n_tiles: int
        k_seq_n_tiles: int
        k_seq_fwd_bwd_multiplier: int
        offset_q_head: int
        offset_q_bs: int
        offset_k_head: int
        offset_k_bs: int
        offset_v_head: int
        offset_v_bs: int
        offset_lse_head: int
        offset_lse_bs: int
        k_seq_section_len: int
        softmax_scale: float
        num_sinks: int
        offset_sinks_bs: int
        offset_sinks_head: int
        use_sequence_packing: bool
    def _a18_setup_config(
        q_ref: nl.ndarray,
        k_ref: nl.ndarray,
        v_ref: nl.ndarray,
        sinks_ref: Optional[nl.ndarray],
        mixed_precision: bool,
        softmax_scale: float,
        use_sequence_packing: bool = False,
        q_seq_tile_size: int = nl.tile_size.pmax,
        k_seq_tile_size: int = nl.tile_size.psum_fmax,
        k_seq_tile_size_backward: int = nl.tile_size.pmax,
        d_head_tile_size: int = nl.tile_size.pmax,
        q_tile_group_size: int = 4,
        k_seq_section_len: int = 8192,
    ) -> _A18BwdConfig:
        bs, nheads, d_head_qk, seqlen_q = q_ref.shape
        _, nheads_kv, _, seqlen_k = k_ref.shape
        d_head_v = v_ref.shape[2]
        kernel_dtype = q_ref.dtype
        mixed_dtype = nl.float32 if mixed_precision else kernel_dtype
        required_qk_tiles = _a18_div_ceil(d_head_qk, d_head_tile_size)
        d_head_qk_tile_size = _a18_div_ceil(d_head_qk, required_qk_tiles)
        required_v_tiles = _a18_div_ceil(d_head_v, d_head_tile_size)
        d_head_v_tile_size = _a18_div_ceil(d_head_v, required_v_tiles)
        k_seq_tile_size = min(k_seq_tile_size, seqlen_k)
        max_d_head_n_tiles = max(_a18_div_ceil(d_head_qk, d_head_qk_tile_size), _a18_div_ceil(d_head_v, d_head_v_tile_size))
        k_seq_section_len = k_seq_section_len // _a18_power_of_2(max_d_head_n_tiles)
        _a18_kernel_assert(
            d_head_qk % d_head_qk_tile_size == 0,
            f"Can not create tiles of equal size for Q/K head dimension {d_head_qk}",
        )
        _a18_kernel_assert(
            d_head_v % d_head_v_tile_size == 0,
            f"Can not create tiles of equal size for V head dimension {d_head_v}",
        )
        _a18_kernel_assert(
            seqlen_k % k_seq_tile_size == 0, f"Key sequence length should be multiple of {k_seq_tile_size}, got {seqlen_k}"
        )
        _a18_kernel_assert(
            k_seq_section_len % k_seq_tile_size == 0,
            f"Key section length should be multiple of {k_seq_tile_size}, got {k_seq_section_len}",
        )
        _a18_kernel_assert(
            k_seq_tile_size % k_seq_tile_size_backward == 0,
            f"Key sequence tile size should be multiple of {k_seq_tile_size_backward}, got {k_seq_tile_size}",
        )
        _a18_kernel_assert(
            seqlen_q % q_seq_tile_size == 0,
            f"Query sequence length should be multiple of {q_seq_tile_size}, got {seqlen_q}",
        )
        d_head_qk_n_tiles = d_head_qk // d_head_qk_tile_size
        d_head_v_n_tiles = d_head_v // d_head_v_tile_size
        q_seq_n_tiles = seqlen_q // q_seq_tile_size
        k_seq_n_tiles = seqlen_k // k_seq_tile_size
        k_seq_fwd_bwd_multiplier = k_seq_tile_size // k_seq_tile_size_backward
        if sinks_ref is not None:
            num_sinks = sinks_ref.shape[-1] if len(sinks_ref.shape) == 3 else 1
            offset_sinks_head = num_sinks
            offset_sinks_bs = offset_sinks_head * nheads
        else:
            num_sinks, offset_sinks_bs, offset_sinks_head = 0, 0, 0
        return _A18BwdConfig(
            kernel_dtype=kernel_dtype,
            mixed_dtype=mixed_dtype,
            bs=bs,
            nheads=nheads,
            nheads_kv=nheads_kv,
            nheads_per_kv_head=nheads // nheads_kv,
            d_head_qk=d_head_qk,
            d_head_v=d_head_v,
            seqlen_q=seqlen_q,
            seqlen_k=seqlen_k,
            q_seq_tile_size=q_seq_tile_size,
            k_seq_tile_size=k_seq_tile_size,
            k_seq_tile_size_backward=k_seq_tile_size_backward,
            d_head_qk_tile_size=d_head_qk_tile_size,
            d_head_v_tile_size=d_head_v_tile_size,
            q_tile_group_size=q_tile_group_size,
            d_head_qk_n_tiles=d_head_qk_n_tiles,
            d_head_v_n_tiles=d_head_v_n_tiles,
            q_seq_n_tiles=q_seq_n_tiles,
            k_seq_n_tiles=k_seq_n_tiles,
            k_seq_fwd_bwd_multiplier=k_seq_fwd_bwd_multiplier,
            offset_q_head=d_head_qk * seqlen_q,
            offset_q_bs=nheads * d_head_qk * seqlen_q,
            offset_k_head=d_head_qk * seqlen_k,
            offset_k_bs=nheads_kv * d_head_qk * seqlen_k,
            offset_v_head=d_head_v * seqlen_k,
            offset_v_bs=nheads_kv * d_head_v * seqlen_k,
            offset_lse_head=q_seq_tile_size * q_seq_n_tiles,
            offset_lse_bs=nheads * q_seq_tile_size * q_seq_n_tiles,
            k_seq_section_len=k_seq_section_len,
            softmax_scale=softmax_scale,
            num_sinks=num_sinks,
            offset_sinks_bs=offset_sinks_bs,
            offset_sinks_head=offset_sinks_head,
            use_sequence_packing=use_sequence_packing,
        )
    def _a18_power_of_2(n: int) -> int:
        p = 1
        while p < n:
            p *= 2
        return p
    def _a18_ndarray(
        block_dim: Tuple[int, ...],
        tile_shape: Tuple[int, int],
        dtype: Any,
        value: Optional[float] = None,
        buffer: Any = nl.sbuf,
    ) -> List:
        num_tiles = 1
        for dim_size in block_dim:
            num_tiles *= dim_size
        tiles = []
        for _ in range(num_tiles):
            tiles.append(nl.ndarray(tile_shape, dtype=dtype, buffer=buffer))
            if value is not None:
                nisa.memset(tiles[-1], value=value)
        block_dim_len = len(block_dim)
        for dim_idx in range(block_dim_len):
            dim_size = block_dim[block_dim_len - 1 - dim_idx]
            tiles_reshaped = []
            num_tiles = num_tiles // dim_size
            for tile_idx in range(num_tiles):
                tiles_reshaped.append(tiles[tile_idx * dim_size : (tile_idx + 1) * dim_size])
            tiles = tiles_reshaped
        return tiles[0]
    def _a18_transpose_tiles(
        src_tensor: nl.ndarray,
        dst_tensor: nl.ndarray,
        src_tile_size: int,
        engine: Optional[Any] = None,
    ) -> None:
        dst_tile_size = src_tensor.shape[0]
        num_tiles = src_tensor.shape[1] // src_tile_size
        out_row_size = src_tile_size
        step_size = min(nl.tile_size.psum_fmax // dst_tile_size, num_tiles)
        for start_idx in range(0, num_tiles, step_size):
            chunk_size = min(step_size, num_tiles - start_idx)
            end_idx = start_idx + chunk_size
            transposed_psum = nl.ndarray(
                (out_row_size, dst_tile_size * chunk_size),
                dtype=src_tensor.dtype,
                buffer=nl.psum,
            )
            for tile_idx in range(start_idx, end_idx):
                tile_idx_local = tile_idx - start_idx
                nisa.nc_transpose(
                    transposed_psum[:, tile_idx_local * dst_tile_size : (tile_idx_local + 1) * dst_tile_size],
                    src_tensor[:, tile_idx * src_tile_size : (tile_idx + 1) * src_tile_size],
                )
            if engine is not None:
                nisa.tensor_copy(
                    dst_tensor[:, start_idx * dst_tile_size : end_idx * dst_tile_size],
                    transposed_psum,
                    engine=engine,
                )
            else:
                nisa.tensor_copy(
                    dst_tensor[:, start_idx * dst_tile_size : end_idx * dst_tile_size],
                    transposed_psum,
                )
    def _a18_compute_rowsum_single_tile(
        o_tile: nl.ndarray,
        dy_transposed: nl.ndarray,
        dy_o_partial: List[nl.ndarray],
        i_d_head_tile: int,
        q_seq_tile_size: int,
        d_head_v_tile_size: int,
        num_tiles: int,
    ) -> None:
        dy_o_mul = _a18_ndarray((num_tiles,), (q_seq_tile_size, d_head_v_tile_size), nl.float32)
        for tile_idx in range(num_tiles):
            tmp_transpose_psum = nl.ndarray((q_seq_tile_size, d_head_v_tile_size), dtype=o_tile.dtype, buffer=nl.psum)
            nisa.nc_transpose(tmp_transpose_psum, o_tile[:, tile_idx * q_seq_tile_size : (tile_idx + 1) * q_seq_tile_size])
            nisa.tensor_tensor(
                dy_o_mul[tile_idx],
                dy_transposed[:, tile_idx * d_head_v_tile_size : (tile_idx + 1) * d_head_v_tile_size],
                tmp_transpose_psum,
                op=nl.multiply,
            )
        for tile_idx in range(num_tiles):
            nisa.tensor_reduce(dy_o_partial[tile_idx][:, i_d_head_tile], op=nl.add, data=dy_o_mul[tile_idx], axis=1)
    def _a18_load_kv(
        k_ref_hbm_tile: nl.ndarray,
        v_ref_hbm_tile: nl.ndarray,
        dtype: Any,
        d_head_qk_n_tiles: int,
        d_head_v_n_tiles: int,
        d_head_qk_tile_size: int,
        d_head_v_tile_size: int,
        k_seq_tile_size: int,
        seqlen_k: int,
        offset_k: int,
        offset_v: int,
    ) -> Tuple[List[nl.ndarray], List[nl.ndarray]]:
        k_local = _a18_ndarray((d_head_qk_n_tiles,), (d_head_qk_tile_size, k_seq_tile_size), dtype)
        v_local = _a18_ndarray((d_head_v_n_tiles,), (d_head_v_tile_size, k_seq_tile_size), dtype)
        for d_head_tile_idx in range(d_head_qk_n_tiles):
            nisa.dma_copy(
                dst=k_local[d_head_tile_idx],
                src=k_ref_hbm_tile.ap(
                    pattern=[[seqlen_k, d_head_qk_tile_size], [1, k_seq_tile_size]],
                    offset=offset_k + d_head_tile_idx * d_head_qk_tile_size * seqlen_k,
                ),
            )
        for d_head_tile_idx in range(d_head_v_n_tiles):
            nisa.dma_copy(
                dst=v_local[d_head_tile_idx],
                src=v_ref_hbm_tile.ap(
                    pattern=[[seqlen_k, d_head_v_tile_size], [1, k_seq_tile_size]],
                    offset=offset_v + d_head_tile_idx * d_head_v_tile_size * seqlen_k,
                ),
            )
        return k_local, v_local
    def _a18_load_q_dy(
        q_ref_hbm_tile: nl.ndarray,
        dy_ref_hbm_tile: nl.ndarray,
        dtype: Any,
        d_head_qk_n_tiles: int,
        d_head_v_n_tiles: int,
        d_head_qk_tile_size: int,
        d_head_v_tile_size: int,
        q_seq_tile_size: int,
        seqlen_q: int,
        offset_q: int,
        offset_dy: int,
    ) -> Tuple[List[nl.ndarray], List[nl.ndarray]]:
        q_local = _a18_ndarray((d_head_qk_n_tiles,), (d_head_qk_tile_size, q_seq_tile_size), dtype)
        dy_local = _a18_ndarray((d_head_v_n_tiles,), (d_head_v_tile_size, q_seq_tile_size), dtype)
        for d_head_tile_idx in range(d_head_qk_n_tiles):
            nisa.dma_copy(
                dst=q_local[d_head_tile_idx],
                src=q_ref_hbm_tile.ap(
                    pattern=[[seqlen_q, d_head_qk_tile_size], [1, q_seq_tile_size]],
                    offset=offset_q + d_head_tile_idx * d_head_qk_tile_size * seqlen_q,
                ),
            )
        for d_head_tile_idx in range(d_head_v_n_tiles):
            nisa.dma_copy(
                dst=dy_local[d_head_tile_idx],
                src=dy_ref_hbm_tile.ap(
                    pattern=[[seqlen_q, d_head_v_tile_size], [1, q_seq_tile_size]],
                    offset=offset_dy + d_head_tile_idx * d_head_v_tile_size * seqlen_q,
                ),
            )
        return q_local, dy_local
    def _a18_get_required_tiles_mask(
        q_tile_group_size: int,
        use_causal_mask: bool,
        i_q_seq_tile: int,
        q_seq_tile_size: int,
        k_seq_start: int,
        i_k_seq_tile: int,
        k_seq_tile_size: int,
        sliding_window: int,
        cp_offset: int = 0,
    ) -> Tuple[List[bool], bool]:
        tile_required = []
        any_tile_required = False
        for i_q_tile_group_size in range(q_tile_group_size):
            if use_causal_mask:
                q_tile_max_pos = (i_q_seq_tile + i_q_tile_group_size + 1) * q_seq_tile_size - 1 + cp_offset
                k_tile_min_pos = k_seq_start + i_k_seq_tile * k_seq_tile_size
                _tile_required = q_tile_max_pos >= k_tile_min_pos
                if sliding_window > 0:
                    q_tile_min_pos = (i_q_seq_tile + i_q_tile_group_size) * q_seq_tile_size + cp_offset
                    k_tile_max_pos = k_seq_start + (i_k_seq_tile + 1) * k_seq_tile_size - 1
                    earliest_attendable_pos = q_tile_min_pos - sliding_window + 1
                    _tile_required = _tile_required and (k_tile_max_pos >= earliest_attendable_pos)
                tile_required.append(_tile_required)
                any_tile_required = any_tile_required or _tile_required
            else:
                tile_required.append(True)
                any_tile_required = True
        return tile_required, any_tile_required
    def _a18_recompute_qk_softmax(
        cfg: _A18BwdConfig,
        q_local: List[nl.ndarray],
        k_local: List[nl.ndarray],
        softmax_exp_bias: nl.ndarray,
        softmax_y: List[nl.ndarray],
        use_causal_mask: bool,
        sliding_window: int,
        tile_required: List[bool],
        q_tile_group_size: int,
        local_i_q_seq_tile: int,
        local_i_k_seq_tile: int,
        global_k_seq_offset: int = 0,
        range_select_bounds=None,
        bound_min_sbuf: Optional[nl.ndarray] = None,
        bound_max_sbuf: Optional[nl.ndarray] = None,
        cp_offset: int = 0,
    ) -> None:
        q_seq_tile_size = cfg.q_seq_tile_size
        k_seq_tile_size = cfg.k_seq_tile_size
        d_head_n_tiles = cfg.d_head_qk_n_tiles
        use_sequence_packing = cfg.use_sequence_packing
        k_tile_start_pos = global_k_seq_offset + local_i_k_seq_tile * k_seq_tile_size
        qk_res_buf = _a18_ndarray((q_tile_group_size,), (q_seq_tile_size, k_seq_tile_size), nl.float32)
        qk_psum_buf = [None] * q_tile_group_size
        for i_q_tile_group_size in range(q_tile_group_size):
            if not tile_required[i_q_tile_group_size]:
                continue
            qk_psum = nl.ndarray((q_seq_tile_size, k_seq_tile_size), buffer=nl.psum, dtype=nl.float32)
            for i_d_head_tile in range(d_head_n_tiles):
                nisa.nc_matmul(
                    stationary=q_local[i_d_head_tile][
                        :, i_q_tile_group_size * q_seq_tile_size : (i_q_tile_group_size + 1) * q_seq_tile_size
                    ],
                    moving=k_local[i_d_head_tile],
                    dst=qk_psum,
                )
            grp_idx = local_i_q_seq_tile + i_q_tile_group_size
            if use_sequence_packing:
                nisa.range_select(
                    dst=qk_res_buf[i_q_tile_group_size],
                    on_true_tile=qk_psum,
                    on_false_value=_A18_FLOAT32_MIN,
                    comp_op0=nl.greater_equal,
                    comp_op1=nl.less,
                    bound0=bound_min_sbuf[:, grp_idx : grp_idx + 1],
                    bound1=bound_max_sbuf[:, grp_idx : grp_idx + 1],
                    range_start=k_tile_start_pos,
                )
            else:
                if range_select_bounds is not None:
                    qk_psum_buf[i_q_tile_group_size] = qk_psum
                else:
                    nisa.tensor_copy(qk_res_buf[i_q_tile_group_size], qk_psum)
        for i_q_tile_group_size in range(q_tile_group_size):
            if not tile_required[i_q_tile_group_size]:
                continue
            grp_idx = local_i_q_seq_tile + i_q_tile_group_size
            if not use_sequence_packing and use_causal_mask:
                if range_select_bounds is not None:
                    rs_ub, rs_lb = range_select_bounds
                    k_start = local_i_k_seq_tile * k_seq_tile_size
                    reduce_res = nl.ndarray((q_seq_tile_size, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.range_select(
                        qk_res_buf[i_q_tile_group_size],
                        on_true_tile=qk_psum_buf[i_q_tile_group_size],
                        on_false_value=_A18_FLOAT32_MIN,
                        comp_op0=nl.greater_equal,
                        comp_op1=nl.less_equal,
                        bound0=rs_lb,
                        bound1=rs_ub[:q_seq_tile_size, (local_i_q_seq_tile + i_q_tile_group_size)],
                        range_start=k_start,
                    )
                else:
                    min_q_pos = grp_idx * q_seq_tile_size + cp_offset
                    max_k_pos = k_tile_start_pos + k_seq_tile_size - 1
                    if min_q_pos < max_k_pos:
                        nisa.affine_select(
                            qk_res_buf[i_q_tile_group_size],
                            pattern=[[-1, k_seq_tile_size]],
                            offset=grp_idx * q_seq_tile_size + cp_offset - k_tile_start_pos,
                            channel_multiplier=1,
                            cmp_op=nl.greater_equal,
                            on_true_tile=qk_res_buf[i_q_tile_group_size],
                            on_false_value=_A18_FLOAT32_MIN,
                        )
                    else:
                        nisa.tensor_copy(
                            qk_res_buf[i_q_tile_group_size][:, 0:1],
                            qk_res_buf[i_q_tile_group_size][:, 0:1],
                            engine=nisa.scalar_engine,
                        )
                    if sliding_window > 0:
                        min_k_pos = k_tile_start_pos
                        earliest_attendable = min_q_pos - sliding_window + 1
                        if min_k_pos < earliest_attendable:
                            nisa.affine_select(
                                qk_res_buf[i_q_tile_group_size],
                                pattern=[[1, k_seq_tile_size]],
                                offset=k_tile_start_pos - (grp_idx * q_seq_tile_size + cp_offset - sliding_window + 1),
                                channel_multiplier=-1,
                                cmp_op=nl.greater_equal,
                                on_true_tile=qk_res_buf[i_q_tile_group_size],
                                on_false_value=_A18_FLOAT32_MIN,
                            )
                        else:
                            nisa.tensor_copy(
                                qk_res_buf[i_q_tile_group_size][:, 0:1],
                                qk_res_buf[i_q_tile_group_size][:, 0:1],
                                engine=nisa.scalar_engine,
                            )
            nisa.activation(
                dst=softmax_y[i_q_tile_group_size],
                op=nl.exp,
                data=qk_res_buf[i_q_tile_group_size],
                bias=softmax_exp_bias[:, (local_i_q_seq_tile + i_q_tile_group_size)],
                scale=cfg.softmax_scale,
            )
    def _a18_compute_softmax_backward_dx(
        cfg: _A18BwdConfig,
        dy_local: List[nl.ndarray],
        v_local: List[nl.ndarray],
        softmax_y: List[nl.ndarray],
        dy_o_sum: nl.ndarray,
        tile_required: List[bool],
        q_tile_group_size: int,
        softmax_dx_local: List[nl.ndarray],
    ) -> None:
        q_seq_tile_size = cfg.q_seq_tile_size
        k_seq_tile_size = cfg.k_seq_tile_size
        d_head_v_n_tiles = cfg.d_head_v_n_tiles
        for i_q_tile_group_size in range(q_tile_group_size):
            if not tile_required[i_q_tile_group_size]:
                continue
            softmax_dy_psum = nl.ndarray((q_seq_tile_size, k_seq_tile_size), dtype=nl.float32, buffer=nl.psum)
            for i_d_head_tile in range(d_head_v_n_tiles):
                nisa.nc_matmul(
                    stationary=dy_local[i_d_head_tile][
                        :, i_q_tile_group_size * q_seq_tile_size : (i_q_tile_group_size + 1) * q_seq_tile_size
                    ],
                    moving=v_local[i_d_head_tile],
                    dst=softmax_dy_psum,
                )
            nisa.scalar_tensor_tensor(
                dst=softmax_dx_local[i_q_tile_group_size],
                data=softmax_dy_psum,
                op0=nl.subtract,
                operand0=dy_o_sum[:, i_q_tile_group_size],
                op1=nl.multiply,
                operand1=softmax_y[i_q_tile_group_size],
            )
    def _a18_flash_attn_bwd(
        out_dq_ref: nl.ndarray,
        out_dk_ref: nl.ndarray,
        out_dv_ref: nl.ndarray,
        out_dsinks_ref: Optional[nl.ndarray],
        q_ref: nl.ndarray,
        k_ref: nl.ndarray,
        v_ref: nl.ndarray,
        o_ref: nl.ndarray,
        dy_ref: nl.ndarray,
        lse_ref: nl.ndarray,
        sinks_ref: Optional[nl.ndarray],
        bound_min: Optional[nl.ndarray],
        bound_max: Optional[nl.ndarray],
        use_causal_mask: bool,
        mixed_precision: bool,
        softmax_scale: float,
        sliding_window: int,
        transpose_dv: bool = False,
        cp_offset: int = 0,
    ) -> None:
        cfg = _a18_setup_config(
            q_ref,
            k_ref,
            v_ref,
            sinks_ref,
            mixed_precision,
            softmax_scale=softmax_scale,
            use_sequence_packing=bound_min is not None,
        )
        bs = cfg.bs
        seqlen_k = cfg.seqlen_k
        seqlen_q = cfg.seqlen_q
        nheads_kv = cfg.nheads_kv
        nheads_per_kv_head = cfg.nheads_per_kv_head
        d_head_qk_n_tiles = cfg.d_head_qk_n_tiles
        d_head_v_n_tiles = cfg.d_head_v_n_tiles
        d_head_qk_tile_size = cfg.d_head_qk_tile_size
        d_head_v_tile_size = cfg.d_head_v_tile_size
        k_seq_tile_size = cfg.k_seq_tile_size
        q_seq_tile_size = cfg.q_seq_tile_size
        q_seq_n_tiles = cfg.q_seq_n_tiles
        kernel_dtype = cfg.kernel_dtype
        mixed_dtype = cfg.mixed_dtype
        bound_min_sbuf = None
        bound_max_sbuf = None
        if cfg.use_sequence_packing:
            bound_min_sbuf = nl.ndarray((q_seq_tile_size, bs * q_seq_n_tiles), dtype=nl.float32, buffer=nl.sbuf)
            bound_max_sbuf = nl.ndarray((q_seq_tile_size, bs * q_seq_n_tiles), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=bound_min_sbuf,
                src=_A18TensorView(bound_min).reshape((bs * q_seq_n_tiles, q_seq_tile_size)).permute((1, 0)).get_view(),
            )
            nisa.dma_copy(
                dst=bound_max_sbuf,
                src=_A18TensorView(bound_max).reshape((bs * q_seq_n_tiles, q_seq_tile_size)).permute((1, 0)).get_view(),
            )
            causal_ub = None
            swa_lb = None
            if use_causal_mask:
                causal_ub = nl.ndarray((q_seq_tile_size, q_seq_n_tiles), dtype=nl.float32, buffer=nl.sbuf)
                nisa.iota(causal_ub, pattern=[[q_seq_tile_size, q_seq_n_tiles]], offset=1 + cp_offset, channel_multiplier=1)
            if sliding_window > 0:
                swa_lb = nl.ndarray((q_seq_tile_size, q_seq_n_tiles), dtype=nl.float32, buffer=nl.sbuf)
                nisa.iota(
                    swa_lb,
                    pattern=[[q_seq_tile_size, q_seq_n_tiles]],
                    offset=-(sliding_window - 1) + cp_offset,
                    channel_multiplier=1,
                )
            for b in range(bs):
                b_slice = slice(b * q_seq_n_tiles, (b + 1) * q_seq_n_tiles)
                if causal_ub is not None:
                    nisa.tensor_tensor(bound_max_sbuf[:, b_slice], bound_max_sbuf[:, b_slice], causal_ub, op=nl.minimum)
                if swa_lb is not None:
                    nisa.tensor_tensor(bound_min_sbuf[:, b_slice], bound_min_sbuf[:, b_slice], swa_lb, op=nl.maximum)
        if nl.program_ndim() == 0:
            num_shards, shard_id = 1, 0
        else:
            num_shards, shard_id = nl.num_programs(0), nl.program_id(0)
        shard_size = _a18_div_ceil(bs * nheads_kv, num_shards)
        start_idx = shard_id * shard_size
        end_idx = min(start_idx + shard_size, bs * nheads_kv)
        for sample_idx in range(start_idx, end_idx):
            batch_id = sample_idx // nheads_kv
            head_id = sample_idx % nheads_kv
            bound_min_sbuf_slice = None
            bound_max_sbuf_slice = None
            if cfg.use_sequence_packing:
                b_slice = slice(batch_id * q_seq_n_tiles, (batch_id + 1) * q_seq_n_tiles)
                bound_min_sbuf_slice = bound_min_sbuf[:, b_slice]
                bound_max_sbuf_slice = bound_max_sbuf[:, b_slice]
            dy_o_sum = _a18_ndarray((nheads_per_kv_head,), (q_seq_tile_size, q_seq_n_tiles), dtype=nl.float32, value=0.0)
            softmax_exp_bias = _a18_ndarray((nheads_per_kv_head,), (q_seq_tile_size, q_seq_n_tiles), mixed_dtype)
            for i_q_head in range(nheads_per_kv_head):
                offset_lse = batch_id * cfg.offset_lse_bs + (head_id * nheads_per_kv_head + i_q_head) * cfg.offset_lse_head
                nisa.dma_copy(
                    dst=softmax_exp_bias[i_q_head],
                    src=lse_ref.ap(
                        pattern=[[q_seq_n_tiles, q_seq_tile_size], [1, q_seq_n_tiles]],
                        offset=offset_lse,
                    ),
                )
                nisa.tensor_scalar(softmax_exp_bias[i_q_head], softmax_exp_bias[i_q_head], nl.multiply, -1.0)
            max_section_len = min(cfg.k_seq_section_len, seqlen_k)
            kv_k_buf_0 = _a18_ndarray((d_head_qk_n_tiles,), (d_head_qk_tile_size, max_section_len), kernel_dtype)
            kv_v_buf_0 = _a18_ndarray((d_head_v_n_tiles,), (d_head_v_tile_size, max_section_len), kernel_dtype)
            kv_k_buf_1 = _a18_ndarray((d_head_qk_n_tiles,), (d_head_qk_tile_size, max_section_len), kernel_dtype)
            kv_v_buf_1 = _a18_ndarray((d_head_v_n_tiles,), (d_head_v_tile_size, max_section_len), kernel_dtype)
            kv_k_offset_base = batch_id * cfg.offset_k_bs + head_id * cfg.offset_k_head
            kv_v_offset_base = batch_id * cfg.offset_v_bs + head_id * cfg.offset_v_head
            for i_d_head_tile in range(d_head_qk_n_tiles):
                nisa.dma_copy(
                    dst=kv_k_buf_0[i_d_head_tile],
                    src=k_ref.ap(
                        pattern=[[seqlen_k, d_head_qk_tile_size], [1, max_section_len]],
                        offset=kv_k_offset_base + i_d_head_tile * d_head_qk_tile_size * seqlen_k,
                    ),
                )
            for i_d_head_tile in range(d_head_v_n_tiles):
                nisa.dma_copy(
                    dst=kv_v_buf_0[i_d_head_tile],
                    src=v_ref.ap(
                        pattern=[[seqlen_k, d_head_v_tile_size], [1, max_section_len]],
                        offset=kv_v_offset_base + i_d_head_tile * d_head_v_tile_size * seqlen_k,
                    ),
                )
            trans_q_stride = d_head_qk_tile_size * cfg.q_tile_group_size
            trans_q_f = trans_q_stride * d_head_qk_n_tiles
            trans_dy_stride = d_head_v_tile_size * cfg.q_tile_group_size
            trans_dy_f = trans_dy_stride * d_head_v_n_tiles
            dtype_bytes = 4 if kernel_dtype == nl.float32 else 2
            trans_q_bytes = trans_q_f * dtype_bytes
            if d_head_qk_n_tiles <= 1 and d_head_v_n_tiles <= 1:
                trans_q_pinned = nl.ndarray(
                    (q_seq_tile_size, trans_q_f), dtype=kernel_dtype, buffer=nl.sbuf, address=(0, 0)
                )
                dy_trans_pinned = nl.ndarray(
                    (q_seq_tile_size, trans_dy_f), dtype=kernel_dtype, buffer=nl.sbuf, address=(0, trans_q_bytes)
                )
            else:
                trans_q_pinned = nl.ndarray((q_seq_tile_size, trans_q_f), dtype=kernel_dtype, buffer=nl.sbuf)
                dy_trans_pinned = nl.ndarray((q_seq_tile_size, trans_dy_f), dtype=kernel_dtype, buffer=nl.sbuf)
            kv_k_bufs = [kv_k_buf_0, kv_k_buf_1]
            kv_v_bufs = [kv_v_buf_0, kv_v_buf_1]
            for k_seq_start in range(0, seqlen_k, cfg.k_seq_section_len):
                section_idx = k_seq_start // cfg.k_seq_section_len
                cur_k_section_len = min(cfg.k_seq_section_len, seqlen_k - k_seq_start)
                cur_k_seq_n_tiles = cur_k_section_len // k_seq_tile_size
                cur = section_idx % 2
                k_loaded = kv_k_bufs[cur]
                v_loaded = kv_v_bufs[cur]
                a18_kb = cfg.k_seq_tile_size_backward
                a18_ktile = cfg.k_seq_fwd_bwd_multiplier * d_head_qk_tile_size
                k_trans_sec = _a18_ndarray(
                    (d_head_qk_n_tiles,), (a18_kb, d_head_qk_tile_size * (cur_k_section_len // a18_kb)), kernel_dtype
                )
                for i_d_head_tile in range(d_head_qk_n_tiles):
                    _a18_transpose_tiles(
                        k_loaded[i_d_head_tile][:, 0:cur_k_section_len],
                        k_trans_sec[i_d_head_tile],
                        a18_kb,
                        engine=nisa.scalar_engine,
                    )
                next_k_start = k_seq_start + cfg.k_seq_section_len
                if next_k_start < seqlen_k:
                    next_section_len = min(cfg.k_seq_section_len, seqlen_k - next_k_start)
                    nxt = 1 - cur
                    next_k_buf = kv_k_bufs[nxt]
                    next_v_buf = kv_v_bufs[nxt]
                    for i_d_head_tile in range(d_head_qk_n_tiles):
                        nisa.dma_copy(
                            dst=next_k_buf[i_d_head_tile],
                            src=k_ref.ap(
                                pattern=[[seqlen_k, d_head_qk_tile_size], [1, next_section_len]],
                                offset=kv_k_offset_base + i_d_head_tile * d_head_qk_tile_size * seqlen_k + next_k_start,
                            ),
                        )
                    for i_d_head_tile in range(d_head_v_n_tiles):
                        nisa.dma_copy(
                            dst=next_v_buf[i_d_head_tile],
                            src=v_ref.ap(
                                pattern=[[seqlen_k, d_head_v_tile_size], [1, next_section_len]],
                                offset=kv_v_offset_base + i_d_head_tile * d_head_v_tile_size * seqlen_k + next_k_start,
                            ),
                        )
                dk_local_reduced = _a18_ndarray((d_head_qk_n_tiles,), (d_head_qk_tile_size, cur_k_section_len), mixed_dtype)
                dv_local_reduced = _a18_ndarray((d_head_v_n_tiles,), (d_head_v_tile_size, cur_k_section_len), mixed_dtype)
                memset_chunk = k_seq_tile_size
                for i_d_head_tile in range(d_head_qk_n_tiles):
                    for i_chunk in range(cur_k_section_len // memset_chunk):
                        nisa.memset(
                            dk_local_reduced[i_d_head_tile][:, i_chunk * memset_chunk : (i_chunk + 1) * memset_chunk],
                            value=0.0,
                        )
                for i_d_head_tile in range(d_head_v_n_tiles):
                    for i_chunk in range(cur_k_section_len // memset_chunk):
                        nisa.memset(
                            dv_local_reduced[i_d_head_tile][:, i_chunk * memset_chunk : (i_chunk + 1) * memset_chunk],
                            value=0.0,
                        )
                for i_q_head in range(nheads_per_kv_head):
                    q_head_offset = head_id * nheads_per_kv_head
                    for i_q_seq_tile in range(0, q_seq_n_tiles, cfg.q_tile_group_size):
                        cur_q_tile_group_size = min(cfg.q_tile_group_size, q_seq_n_tiles - i_q_seq_tile)
                        offset_q = batch_id * cfg.offset_q_bs + (i_q_head + q_head_offset) * cfg.offset_q_head
                        offset_dy = (
                            batch_id * cfg.nheads * cfg.d_head_v * seqlen_q
                            + (i_q_head + q_head_offset) * cfg.d_head_v * seqlen_q
                        )
                        dq_local = _a18_ndarray(
                            (d_head_qk_n_tiles,),
                            (d_head_qk_tile_size, q_seq_tile_size * cur_q_tile_group_size),
                            dtype=mixed_dtype,
                            value=0.0 if k_seq_start == 0 else None,
                        )
                        if k_seq_start > 0:
                            for i_d_head_tile in range(d_head_qk_n_tiles):
                                nisa.dma_copy(
                                    dq_local[i_d_head_tile],
                                    out_dq_ref.ap(
                                        pattern=[
                                            [seqlen_q, d_head_qk_tile_size],
                                            [1, q_seq_tile_size * cur_q_tile_group_size],
                                        ],
                                        offset=offset_q
                                        + i_d_head_tile * d_head_qk_tile_size * seqlen_q
                                        + i_q_seq_tile * q_seq_tile_size,
                                    ),
                                )
                        q_local, dy_local = _a18_load_q_dy(
                            q_ref_hbm_tile=q_ref,
                            dy_ref_hbm_tile=dy_ref,
                            dtype=cfg.kernel_dtype,
                            d_head_qk_n_tiles=d_head_qk_n_tiles,
                            d_head_v_n_tiles=d_head_v_n_tiles,
                            d_head_qk_tile_size=d_head_qk_tile_size,
                            d_head_v_tile_size=d_head_v_tile_size,
                            q_seq_tile_size=q_seq_tile_size * cur_q_tile_group_size,
                            seqlen_q=seqlen_q,
                            offset_q=offset_q + i_q_seq_tile * q_seq_tile_size,
                            offset_dy=offset_dy + i_q_seq_tile * q_seq_tile_size,
                        )
                        for i_d_head_tile in range(d_head_qk_n_tiles):
                            tq_start = i_d_head_tile * trans_q_stride
                            tq_end = tq_start + d_head_qk_tile_size * cur_q_tile_group_size
                            _a18_transpose_tiles(
                                q_local[i_d_head_tile],
                                trans_q_pinned[:, tq_start:tq_end],
                                q_seq_tile_size,
                                engine=nisa.scalar_engine,
                            )
                        for i_d_head_tile in range(d_head_v_n_tiles):
                            tdy_start = i_d_head_tile * trans_dy_stride
                            tdy_end = tdy_start + d_head_v_tile_size * cur_q_tile_group_size
                            _a18_transpose_tiles(
                                dy_local[i_d_head_tile],
                                dy_trans_pinned[:, tdy_start:tdy_end],
                                q_seq_tile_size,
                                engine=nisa.scalar_engine,
                            )
                        if k_seq_start == 0:
                            o_local = _a18_ndarray(
                                (d_head_v_n_tiles,),
                                (d_head_v_tile_size, q_seq_tile_size * cur_q_tile_group_size),
                                kernel_dtype,
                            )
                            for i_d_head_tile in range(d_head_v_n_tiles):
                                nisa.dma_copy(
                                    dst=o_local[i_d_head_tile],
                                    src=o_ref.ap(
                                        pattern=[
                                            [seqlen_q, d_head_v_tile_size],
                                            [1, q_seq_tile_size * cur_q_tile_group_size],
                                        ],
                                        offset=offset_dy
                                        + i_d_head_tile * d_head_v_tile_size * seqlen_q
                                        + i_q_seq_tile * q_seq_tile_size,
                                    ),
                                )
                            dy_o_partial = _a18_ndarray(
                                (cur_q_tile_group_size,), (q_seq_tile_size, d_head_v_n_tiles), nl.float32
                            )
                            for i_d_head_tile in range(d_head_v_n_tiles):
                                tdy_start = i_d_head_tile * trans_dy_stride
                                tdy_end = tdy_start + d_head_v_tile_size * cur_q_tile_group_size
                                _a18_compute_rowsum_single_tile(
                                    o_local[i_d_head_tile],
                                    dy_trans_pinned[:, tdy_start:tdy_end],
                                    dy_o_partial,
                                    i_d_head_tile=i_d_head_tile,
                                    q_seq_tile_size=q_seq_tile_size,
                                    d_head_v_tile_size=d_head_v_tile_size,
                                    num_tiles=cur_q_tile_group_size,
                                )
                            for i_q_tile_group_size in range(cur_q_tile_group_size):
                                nisa.tensor_reduce(
                                    dy_o_sum[i_q_head][:, i_q_seq_tile + i_q_tile_group_size],
                                    op=nl.add,
                                    data=dy_o_partial[i_q_tile_group_size],
                                    axis=1,
                                )
                        offset_k = batch_id * cfg.offset_k_bs + head_id * cfg.offset_k_head
                        for i_k_seq_tile in range(cur_k_seq_n_tiles):
                            tile_required, any_tile_required = _a18_get_required_tiles_mask(
                                cur_q_tile_group_size,
                                use_causal_mask,
                                i_q_seq_tile,
                                q_seq_tile_size,
                                k_seq_start,
                                i_k_seq_tile,
                                k_seq_tile_size,
                                sliding_window,
                                cp_offset,
                            )
                            if any_tile_required:
                                v_local, k_local = [], []
                                for i_d_head_tile in range(d_head_qk_n_tiles):
                                    k_local.append(
                                        k_loaded[i_d_head_tile][
                                            :, i_k_seq_tile * k_seq_tile_size : (i_k_seq_tile + 1) * k_seq_tile_size
                                        ]
                                    )
                                for i_d_head_tile in range(d_head_v_n_tiles):
                                    v_local.append(
                                        v_loaded[i_d_head_tile][
                                            :, i_k_seq_tile * k_seq_tile_size : (i_k_seq_tile + 1) * k_seq_tile_size
                                        ]
                                    )
                                a18_tk = []
                                for i_d in range(d_head_qk_n_tiles):
                                    a18_tk.append(
                                        k_trans_sec[i_d][:, i_k_seq_tile * a18_ktile : (i_k_seq_tile + 1) * a18_ktile]
                                    )
                                _a18_flash_attn_bwd_core(
                                    cfg,
                                    q_local=q_local,
                                    k_local=k_local,
                                    v_local=v_local,
                                    dy_local=dy_local,
                                    dk_local_reduced=dk_local_reduced,
                                    dv_local_reduced=dv_local_reduced,
                                    dq_local=dq_local,
                                    softmax_exp_bias=softmax_exp_bias[i_q_head],
                                    dy_o_sum=dy_o_sum[i_q_head][:, i_q_seq_tile : i_q_seq_tile + cur_q_tile_group_size],
                                    trans_q_local=trans_q_pinned,
                                    trans_dy=dy_trans_pinned,
                                    local_i_q_seq_tile=i_q_seq_tile,
                                    local_i_k_seq_tile=i_k_seq_tile,
                                    use_causal_mask=use_causal_mask,
                                    sliding_window=sliding_window,
                                    tile_required=tile_required,
                                    q_tile_group_size=cur_q_tile_group_size,
                                    global_k_seq_offset=k_seq_start,
                                    bound_min_sbuf=bound_min_sbuf_slice,
                                    bound_max_sbuf=bound_max_sbuf_slice,
                                    cp_offset=cp_offset,
                                    trans_k_local=a18_tk,
                                )
                        for i_d_head_tile in range(d_head_qk_n_tiles):
                            nisa.dma_copy(
                                out_dq_ref.ap(
                                    pattern=[[seqlen_q, d_head_qk_tile_size], [1, q_seq_tile_size * cur_q_tile_group_size]],
                                    offset=offset_q
                                    + i_d_head_tile * d_head_qk_tile_size * seqlen_q
                                    + i_q_seq_tile * q_seq_tile_size,
                                ),
                                dq_local[i_d_head_tile],
                            )
                for i_d_head_tile in range(d_head_qk_n_tiles):
                    offset_k = batch_id * cfg.offset_k_bs + head_id * cfg.offset_k_head
                    nisa.dma_copy(
                        out_dk_ref.ap(
                            pattern=[[seqlen_k, d_head_qk_tile_size], [1, cur_k_section_len]],
                            offset=offset_k + i_d_head_tile * d_head_qk_tile_size * seqlen_k + k_seq_start,
                        ),
                        dk_local_reduced[i_d_head_tile],
                    )
                if transpose_dv:
                    d_head_v = cfg.d_head_v
                    offset_dv_batch = batch_id * seqlen_k * nheads_kv * d_head_v
                    offset_dv_head = head_id * d_head_v
                    seq_chunk = min(nl.tile_size.pmax, cur_k_section_len)
                    n_seq_chunks = cur_k_section_len // seq_chunk
                    for i_d_head_tile in range(d_head_v_n_tiles):
                        for i_seq_chunk in range(n_seq_chunks):
                            src_chunk = dv_local_reduced[i_d_head_tile][
                                :, i_seq_chunk * seq_chunk : (i_seq_chunk + 1) * seq_chunk
                            ]
                            transposed_chunk = nl.ndarray(
                                (seq_chunk, d_head_v_tile_size), dtype=src_chunk.dtype, buffer=nl.psum
                            )
                            nisa.nc_transpose(transposed_chunk, src_chunk)
                            dst_chunk = nl.ndarray((seq_chunk, d_head_v_tile_size), dtype=src_chunk.dtype, buffer=nl.sbuf)
                            nisa.tensor_copy(dst_chunk, transposed_chunk)
                            seq_offset = k_seq_start + i_seq_chunk * seq_chunk
                            nisa.dma_copy(
                                out_dv_ref.ap(
                                    pattern=[[nheads_kv * d_head_v, seq_chunk], [1, d_head_v_tile_size]],
                                    offset=offset_dv_batch
                                    + seq_offset * nheads_kv * d_head_v
                                    + offset_dv_head
                                    + i_d_head_tile * d_head_v_tile_size,
                                ),
                                dst_chunk,
                            )
                else:
                    for i_d_head_tile in range(d_head_v_n_tiles):
                        offset_v = batch_id * cfg.offset_v_bs + head_id * cfg.offset_v_head
                        nisa.dma_copy(
                            out_dv_ref.ap(
                                pattern=[[seqlen_k, d_head_v_tile_size], [1, cur_k_section_len]],
                                offset=offset_v + i_d_head_tile * d_head_v_tile_size * seqlen_k + k_seq_start,
                            ),
                            dv_local_reduced[i_d_head_tile],
                        )
            if cfg.num_sinks > 0:
                dsinks_local = nl.ndarray((q_seq_tile_size, nheads_per_kv_head, cfg.num_sinks), dtype=mixed_dtype)
                nisa.memset(dsinks_local, value=0.0)
                sink_sigma = nl.ndarray((q_seq_tile_size, nheads_per_kv_head, cfg.num_sinks), dtype=mixed_dtype)
                nisa.dma_copy(
                    sink_sigma,
                    sinks_ref.ap(
                        pattern=[
                            [0, q_seq_tile_size],
                            [cfg.num_sinks, nheads_per_kv_head],
                            [1, cfg.num_sinks],
                        ],
                        offset=batch_id * cfg.offset_sinks_bs + head_id * nheads_per_kv_head * cfg.offset_sinks_head,
                    ),
                )
                for i_q_head in range(nheads_per_kv_head):
                    for i_q_seq_tile in range(q_seq_n_tiles):
                        p_sink = nl.ndarray((q_seq_tile_size, cfg.num_sinks), dtype=cfg.mixed_dtype)
                        nisa.activation(
                            dst=p_sink,
                            op=nl.exp,
                            data=sink_sigma[:, i_q_head],
                            bias=softmax_exp_bias[i_q_head][:, i_q_seq_tile],
                            scale=1.0,
                        )
                        nisa.scalar_tensor_tensor(
                            dsinks_local[:, i_q_head],
                            data=p_sink,
                            op0=nl.multiply,
                            operand0=dy_o_sum[i_q_head][:, i_q_seq_tile],
                            op1=nl.subtract,
                            operand1=dsinks_local[:, i_q_head],
                            reverse1=True,
                        )
                dsinks_reduced = nl.ndarray((1, nheads_per_kv_head, cfg.num_sinks), dtype=mixed_dtype)
                nisa.tensor_partition_reduce(dsinks_reduced, nl.add, dsinks_local)
                nisa.dma_copy(
                    out_dsinks_ref.ap(
                        pattern=[[0, 1], [cfg.num_sinks, nheads_per_kv_head], [1, cfg.num_sinks]],
                        offset=batch_id * cfg.offset_sinks_bs + head_id * nheads_per_kv_head * cfg.offset_sinks_head,
                    ),
                    dsinks_reduced,
                )
    def _a18_flash_attn_bwd_core(
        cfg: _A18BwdConfig,
        q_local: List[nl.ndarray],
        k_local: List[nl.ndarray],
        v_local: List[nl.ndarray],
        dy_local: List[nl.ndarray],
        dk_local_reduced: List[nl.ndarray],
        dv_local_reduced: List[nl.ndarray],
        dq_local: List[nl.ndarray],
        softmax_exp_bias: nl.ndarray,
        dy_o_sum: nl.ndarray,
        trans_q_local: nl.ndarray,
        trans_dy: nl.ndarray,
        local_i_q_seq_tile: int,
        local_i_k_seq_tile: int,
        use_causal_mask: bool,
        sliding_window: int,
        tile_required: List[bool],
        q_tile_group_size: int = 1,
        global_k_seq_offset: int = 0,
        range_select_bounds=None,
        bound_min_sbuf: Optional[nl.ndarray] = None,
        bound_max_sbuf: Optional[nl.ndarray] = None,
        cp_offset: int = 0,
        trans_k_local: Optional[List[nl.ndarray]] = None,
    ) -> None:
        q_seq_tile_size = cfg.q_seq_tile_size
        k_seq_tile_size = cfg.k_seq_tile_size
        k_seq_tile_size_backward = cfg.k_seq_tile_size_backward
        k_seq_fwd_bwd_tile_multiplier = cfg.k_seq_fwd_bwd_multiplier
        d_head_qk_n_tiles = cfg.d_head_qk_n_tiles
        d_head_v_n_tiles = cfg.d_head_v_n_tiles
        d_head_qk_tile_size = cfg.d_head_qk_tile_size
        d_head_v_tile_size = cfg.d_head_v_tile_size
        kernel_dtype = cfg.kernel_dtype
        trans_q_stride = d_head_qk_tile_size * cfg.q_tile_group_size
        trans_dy_stride = d_head_v_tile_size * cfg.q_tile_group_size
        softmax_y = _a18_ndarray((q_tile_group_size,), (q_seq_tile_size, k_seq_tile_size), kernel_dtype)
        _a18_recompute_qk_softmax(
            cfg,
            q_local,
            k_local,
            softmax_exp_bias,
            softmax_y,
            use_causal_mask,
            sliding_window,
            tile_required,
            q_tile_group_size,
            local_i_q_seq_tile,
            local_i_k_seq_tile,
            global_k_seq_offset=global_k_seq_offset,
            range_select_bounds=range_select_bounds,
            bound_min_sbuf=bound_min_sbuf,
            bound_max_sbuf=bound_max_sbuf,
            cp_offset=cp_offset,
        )
        softmax_dx_local = _a18_ndarray((q_tile_group_size,), (q_seq_tile_size, k_seq_tile_size), kernel_dtype)
        _a18_compute_softmax_backward_dx(
            cfg=cfg,
            dy_local=dy_local,
            v_local=v_local,
            softmax_y=softmax_y,
            dy_o_sum=dy_o_sum,
            tile_required=tile_required,
            q_tile_group_size=q_tile_group_size,
            softmax_dx_local=softmax_dx_local,
        )
        if trans_k_local is not None:
            transposed_k_local = trans_k_local
        else:
            transposed_k_local = _a18_ndarray(
                (d_head_qk_n_tiles,),
                (k_seq_tile_size_backward, d_head_qk_tile_size * k_seq_fwd_bwd_tile_multiplier),
                k_local[0].dtype,
            )
            for i_d_head_tile in range(d_head_qk_n_tiles):
                _a18_transpose_tiles(
                    k_local[i_d_head_tile],
                    transposed_k_local[i_d_head_tile],
                    k_seq_tile_size_backward,
                    engine=nisa.scalar_engine,
                )
        transposed_softmax_dx_local = _a18_ndarray(
            (k_seq_fwd_bwd_tile_multiplier,),
            (k_seq_tile_size_backward, q_seq_tile_size * q_tile_group_size),
            softmax_dx_local[0].dtype,
        )
        for i_k_seq_tile_backward in range(k_seq_fwd_bwd_tile_multiplier):
            transposed_softmax_dx_local_psum = nl.ndarray(
                (k_seq_tile_size_backward, q_seq_tile_size * q_tile_group_size),
                dtype=softmax_dx_local[0].dtype,
                buffer=nl.psum,
            )
            for i_q_tile_group_size in range(q_tile_group_size):
                if not tile_required[i_q_tile_group_size]:
                    continue
                nisa.nc_transpose(
                    transposed_softmax_dx_local_psum[
                        :, i_q_tile_group_size * q_seq_tile_size : (i_q_tile_group_size + 1) * q_seq_tile_size
                    ],
                    softmax_dx_local[i_q_tile_group_size][
                        :,
                        i_k_seq_tile_backward * k_seq_tile_size_backward : (i_k_seq_tile_backward + 1)
                        * k_seq_tile_size_backward,
                    ],
                )
            nisa.tensor_copy(
                transposed_softmax_dx_local[i_k_seq_tile_backward],
                transposed_softmax_dx_local_psum,
                engine=nisa.scalar_engine,
            )
        any_tile_skipped = False
        for i in range(q_tile_group_size):
            if not tile_required[i]:
                any_tile_skipped = True
        for i_d_head_tile in range(d_head_qk_n_tiles):
            dq_psum = nl.ndarray(
                (d_head_qk_tile_size, q_seq_tile_size * q_tile_group_size), dtype=nl.float32, buffer=nl.psum
            )
            if any_tile_skipped:
                nisa.memset(dq_psum, value=0.0)
            a18_first = -1
            a18_last = -1
            a18_gap = False
            for i_q_tile_group_size in range(q_tile_group_size):
                if tile_required[i_q_tile_group_size]:
                    if a18_first < 0:
                        a18_first = i_q_tile_group_size
                    elif i_q_tile_group_size != a18_last + 1:
                        a18_gap = True
                    a18_last = i_q_tile_group_size
            a18_run = a18_first >= 0 and not a18_gap
            for i_k_seq_tile_backward in range(k_seq_fwd_bwd_tile_multiplier):
                if a18_run:
                    a18_q0 = a18_first * q_seq_tile_size
                    a18_q1 = (a18_last + 1) * q_seq_tile_size
                    nisa.nc_matmul(
                        stationary=transposed_k_local[i_d_head_tile][
                            :,
                            i_k_seq_tile_backward * d_head_qk_tile_size : (i_k_seq_tile_backward + 1) * d_head_qk_tile_size,
                        ],
                        moving=transposed_softmax_dx_local[i_k_seq_tile_backward][:, a18_q0:a18_q1],
                        dst=dq_psum[:, a18_q0:a18_q1],
                    )
                    continue
                for i_q_tile_group_size in range(q_tile_group_size):
                    if not tile_required[i_q_tile_group_size]:
                        continue
                    nisa.nc_matmul(
                        stationary=transposed_k_local[i_d_head_tile][
                            :,
                            i_k_seq_tile_backward * d_head_qk_tile_size : (i_k_seq_tile_backward + 1) * d_head_qk_tile_size,
                        ],
                        moving=transposed_softmax_dx_local[i_k_seq_tile_backward][
                            :, i_q_tile_group_size * q_seq_tile_size : (i_q_tile_group_size + 1) * q_seq_tile_size
                        ],
                        dst=dq_psum[:, i_q_tile_group_size * q_seq_tile_size : (i_q_tile_group_size + 1) * q_seq_tile_size],
                    )
            nisa.scalar_tensor_tensor(
                dst=dq_local[i_d_head_tile],
                data=dq_psum,
                op0=nl.multiply,
                operand0=cfg.softmax_scale,
                op1=nl.add,
                operand1=dq_local[i_d_head_tile],
            )
        for i_d_head_tile in range(d_head_v_n_tiles):
            dv_psum = nl.ndarray((d_head_v_tile_size, k_seq_tile_size), dtype=nl.float32, buffer=nl.psum)
            tdy_base = i_d_head_tile * trans_dy_stride
            for i_q_tile_group_size in range(q_tile_group_size):
                if not tile_required[i_q_tile_group_size]:
                    continue
                nisa.nc_matmul(
                    stationary=trans_dy[
                        :,
                        tdy_base + i_q_tile_group_size * d_head_v_tile_size : tdy_base
                        + (i_q_tile_group_size + 1) * d_head_v_tile_size,
                    ],
                    moving=softmax_y[i_q_tile_group_size][:, :],
                    dst=dv_psum,
                )
            nisa.tensor_tensor(
                dv_local_reduced[i_d_head_tile][
                    :, local_i_k_seq_tile * k_seq_tile_size : (local_i_k_seq_tile + 1) * k_seq_tile_size
                ],
                data1=dv_local_reduced[i_d_head_tile][
                    :, local_i_k_seq_tile * k_seq_tile_size : (local_i_k_seq_tile + 1) * k_seq_tile_size
                ],
                data2=dv_psum,
                op=nl.add,
            )
        for i_d_head_tile in range(d_head_qk_n_tiles):
            dk_psum = nl.ndarray((d_head_qk_tile_size, k_seq_tile_size), dtype=nl.float32, buffer=nl.psum)
            tq_base = i_d_head_tile * trans_q_stride
            for i_q_tile_group_size in range(q_tile_group_size):
                if not tile_required[i_q_tile_group_size]:
                    continue
                nisa.nc_matmul(
                    stationary=trans_q_local[
                        :,
                        tq_base + i_q_tile_group_size * d_head_qk_tile_size : tq_base
                        + (i_q_tile_group_size + 1) * d_head_qk_tile_size,
                    ],
                    moving=softmax_dx_local[i_q_tile_group_size],
                    dst=dk_psum,
                )
            nisa.scalar_tensor_tensor(
                dst=dk_local_reduced[i_d_head_tile][
                    :, local_i_k_seq_tile * k_seq_tile_size : (local_i_k_seq_tile + 1) * k_seq_tile_size
                ],
                data=dk_psum,
                op0=nl.multiply,
                operand0=cfg.softmax_scale,
                op1=nl.add,
                operand1=dk_local_reduced[i_d_head_tile][
                    :, local_i_k_seq_tile * k_seq_tile_size : (local_i_k_seq_tile + 1) * k_seq_tile_size
                ],
            )
    from nki.isa import reduce_cmd as _ac2_reduce_cmd
    from nki.language.opcode import maximum as _AC2_OPMAX
    _AC2_FMIN = -3.4028235e38
    def _ac2_fwd_ranges(g, W, T):
        hi = 128 * (g + 1)
        lo = 0
        if W > 0:
            j = 0
            while not (128 * g < 128 * j + 127 + W):
                j += 1
            lo = 128 * j
        chunks = []
        c = lo // 512
        while 512 * c < hi:
            chunks.append((c, max(lo, 512 * c), min(hi, 512 * c + 512)))
            c += 1
        return lo, hi, chunks
    @nki.jit
    def _ac2_fwd(q, k, v, bound_min, bound_max, sliding_window=0, var=0, gate_ref=None):
        BH, D, T = q.shape
        BKV = k.shape[0]
        G = BH // BKV
        NG = T // 128
        ND = D // 128
        NC = T // 512
        W = sliding_window
        obf = (var // 16) % 2 == 1
        var = var % 16
        if var == 12:
            var = 4 if W > 0 else 8
        o = nl.ndarray((BH, T, D), dtype=q.dtype, buffer=nl.shared_hbm)
        o_nm = nl.ndarray((BH, 128, NG), dtype=nl.float32, buffer=nl.shared_hbm)
        o_rc = nl.ndarray((BH, 128, NG), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() == 0:
            nsh, sid = 1, 0
        else:
            nsh, sid = nl.num_programs(0), nl.program_id(0)
        per = (BH + nsh - 1) // nsh
        b0 = sid * per
        b1 = min(b0 + per, BH)
        ks = None
        vs = None
        cur_kv = -1
        if gate_ref is not None and NG <= 8:
            gts = nl.ndarray((128, b1 - b0, NG), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=gts, src=gate_ref.ap(pattern=[[NG, 128], [128 * NG, b1 - b0], [1, NG]], offset=b0 * 128 * NG))
        for bh in range(b0, b1):
            kv = bh // G
            if kv != cur_kv:
                cur_kv = kv
                ks = []
                for dt in range(ND):
                    kt = nl.ndarray((128, T), dtype=k.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=kt, src=k.ap(pattern=[[T, 128], [1, T]], offset=kv * D * T + dt * 128 * T))
                    ks.append(kt)
                vs = nl.ndarray((128, NG, D), dtype=v.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=vs, src=v.ap(pattern=[[D, 128], [128 * D, NG], [1, D]], offset=kv * T * D))
            qs = []
            for dt in range(ND):
                qt = nl.ndarray((128, T), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=qt, src=q.ap(pattern=[[T, 128], [1, T]], offset=bh * D * T + dt * 128 * T))
                qs.append(qt)
            lbs = nl.ndarray((128, NG), dtype=nl.float32, buffer=nl.sbuf)
            ubs = nl.ndarray((128, NG), dtype=nl.float32, buffer=nl.sbuf)
            tmp = nl.ndarray((128, NG), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=lbs, src=bound_min.ap(pattern=[[1, 128], [128, NG]], offset=bh * T))
            nisa.dma_copy(dst=tmp, src=bound_max.ap(pattern=[[1, 128], [128, NG]], offset=bh * T))
            nisa.iota(ubs, pattern=[[128, NG]], channel_multiplier=1)
            nisa.tensor_tensor(dst=ubs, data1=ubs, data2=tmp, op=nl.minimum)
            if W > 0:
                nisa.scalar_tensor_tensor(dst=lbs, data=ubs, op0=nl.add, operand0=-(W - 1.0), op1=nl.maximum, operand1=lbs)
            nm = nl.ndarray((128, NG), dtype=nl.float32, buffer=nl.sbuf)
            if gate_ref is not None and NG <= 8:
                gt = gts[:, bh - b0, :]
            elif gate_ref is not None:
                gt = nl.ndarray((128, NG), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=gt, src=gate_ref.ap(pattern=[[NG, 128], [1, NG]], offset=bh * 128 * NG))
            rc = nl.ndarray((128, NG), dtype=nl.float32, buffer=nl.sbuf)
            st_s = [None] * NG
            st_m = [None] * NG
            st_p = [None] * NG
            st_t = [None] * NG
            for step in range(NG + 3):
                g = step
                if g < NG:
                    lo, hi, chunks = _ac2_fwd_ranges(g, W, T)
                    pm = nl.ndarray((128, NC), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.memset(pm, value=_AC2_FMIN)
                    sl = [None] * NC
                    for ci in range(len(chunks)):
                        c = chunks[ci][0]
                        a = chunks[ci][1] - 512 * c
                        b = chunks[ci][2] - 512 * c
                        ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                        for dt in range(ND):
                            nisa.nc_matmul(dst=ps[:, a:b], stationary=qs[dt][:, 128 * g:128 * g + 128],
                                           moving=ks[dt][:, 512 * c + a:512 * c + b], accumulate=dt > 0)
                        sm = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.range_select(dst=sm[:, a:b], on_true_tile=ps[:, a:b], comp_op0=nl.greater_equal,
                                          comp_op1=nl.less_equal, bound0=lbs[:, g:g + 1], bound1=ubs[:, g:g + 1],
                                          reduce_op=_AC2_OPMAX, reduce_res=pm[:, c:c + 1], reduce_cmd=_ac2_reduce_cmd.reset_reduce,
                                          range_start=512 * c + a, on_false_value=_AC2_FMIN)
                        sl[c] = sm
                    st_s[g] = sl
                    st_m[g] = pm
                g = step - 1
                if 0 <= g < NG:
                    lo, hi, chunks = _ac2_fwd_ranges(g, W, T)
                    nisa.tensor_reduce(dst=nm[:, g:g + 1], op=nl.maximum, data=st_m[g], axis=1, negate=True)
                    es = nl.ndarray((128, NC), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.memset(es, value=0.0)
                    pl = [None] * NC
                    for ci in range(len(chunks)):
                        c = chunks[ci][0]
                        a = chunks[ci][1] - 512 * c
                        b = chunks[ci][2] - 512 * c
                        pt = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.activation_reduce(dst=pt[:, a:b], op=nl.exp, data=st_s[g][c][:, a:b], reduce_op=nl.add,
                                               reduce_res=es[:, c:c + 1], bias=nm[:, g:g + 1])
                        pl[c] = pt
                    ss = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=ss, op=nl.add, data=es, axis=1)
                    nisa.reciprocal(dst=rc[:, g:g + 1], data=ss)
                    st_p[g] = pl
                g = step - 2
                if 0 <= g < NG:
                    lo, hi, chunks = _ac2_fwd_ranges(g, W, T)
                    tl = [None] * NC
                    for ci in range(len(chunks)):
                        c = chunks[ci][0]
                        a = chunks[ci][1] - 512 * c
                        b = chunks[ci][2] - 512 * c
                        tt = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nb = (b - a) // 128
                        if (var // 8) % 2 == 1 or ((var // 4) % 2 == 1 and nb == 4):
                            nisa.dma_transpose(dst=tt.ap([[512, 128], [1, 1], [128, nb], [1, 128]], offset=a),
                                               src=st_p[g][c].ap([[512, 128], [1, 1], [128, nb], [1, 128]], offset=a))
                        else:
                            tp = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.psum)
                            for j in range(a // 128, b // 128):
                                nisa.nc_transpose(dst=tp[:, 128 * j:128 * j + 128], data=st_p[g][c][:, 128 * j:128 * j + 128])
                            if var % 2 == 1 or ((var // 2) % 2 == 1 and c % 2 == 1):
                                nisa.tensor_copy(dst=tt[:, a:b], src=tp[:, a:b], engine=nisa.vector_engine)
                            else:
                                nisa.tensor_copy(dst=tt[:, a:b], src=tp[:, a:b], engine=nisa.scalar_engine)
                        tl[c] = tt
                    st_t[g] = tl
                g = step - 3
                if 0 <= g < NG:
                    lo, hi, chunks = _ac2_fwd_ranges(g, W, T)
                    op = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.psum)
                    for j in range(lo // 128, hi // 128):
                        c = j // 4
                        jj = j % 4
                        nisa.nc_matmul(dst=op, stationary=st_t[g][c][:, 128 * jj:128 * jj + 128], moving=vs[:, j, :],
                                       accumulate=j > lo // 128)
                    of = nl.ndarray((128, D), dtype=q.dtype if obf else nl.float32, buffer=nl.sbuf)
                    if gate_ref is not None:
                        nisa.tensor_scalar(dst=of, data=op, op0=nl.multiply, operand0=rc[:, g:g + 1], op1=nl.multiply,
                                           operand1=gt[:, g:g + 1], engine=nisa.vector_engine)
                    else:
                        nisa.tensor_scalar(dst=of, data=op, op0=nl.multiply, operand0=rc[:, g:g + 1], engine=nisa.vector_engine)
                    nisa.dma_copy(dst=o.ap(pattern=[[D, 128], [1, D]], offset=bh * T * D + 128 * g * D), src=of)
            nisa.dma_copy(dst=o_nm.ap(pattern=[[NG, 128], [1, NG]], offset=bh * 128 * NG), src=nm)
            if gate_ref is not None:
                nisa.tensor_tensor(dst=rc, data1=rc, data2=gt, op=nl.multiply)
            nisa.dma_copy(dst=o_rc.ap(pattern=[[NG, 128], [1, NG]], offset=bh * 128 * NG), src=rc)
        return o, o_nm, o_rc
    def _ac2_bwd_cols(qt, kt, W):
        qmin = 128 * qt
        qmax = qmin + 127
        k0 = 512 * kt
        if qmax < k0:
            return None
        if W > 0 and k0 + 511 < qmin - W + 1:
            return None
        cb = min(512, qmax + 1 - k0)
        ca = 0
        if W > 0:
            e = qmin - W + 1 - k0
            if e > 0:
                ca = (e // 128) * 128
        return (ca, cb)
    def _ac2_acc_plan(ranges):
        lo = ranges[0][0]
        hi = ranges[0][1]
        need = False
        for r in ranges[1:]:
            if r[0] < ranges[0][0] or r[1] > ranges[0][1]:
                need = True
            lo = min(lo, r[0])
            hi = max(hi, r[1])
        return need, lo, hi
    @nki.jit
    def _ac2_bwd(q_ref, k_ref, v_ref, o_ref, dy_ref, lse_ref, bound_min, bound_max, sliding_window=0, var=0, gate_ref=None):
        B, H, D, T = q_ref.shape
        HKV = k_ref.shape[1]
        G = H // HKV
        ND = D // 128
        NQ = T // 128
        NK = T // 512
        W = sliding_window
        bf = q_ref.dtype
        f32 = nl.float32
        v_dma = (var // 2) % 2 == 1
        v_pad = (var // 4) % 2 == 1
        v_stt = (var // 8) % 2 == 1
        v_dsum = (var // 16) % 2 == 1
        v_first = (var // 64) % 2 == 1
        meng = nisa.gpsimd_engine if v_pad else nisa.vector_engine
        out_dq = nl.ndarray((B, H, D, T), dtype=bf, buffer=nl.shared_hbm)
        out_dk = nl.ndarray((B, HKV, D, T), dtype=bf, buffer=nl.shared_hbm)
        out_dv = nl.ndarray((B, HKV, D, T), dtype=bf, buffer=nl.shared_hbm)
        gated = gate_ref is not None
        dlt = nl.ndarray((B * T, H), dtype=f32, buffer=nl.shared_hbm) if gated else None
        bmin = nl.ndarray((128, B * NQ), dtype=f32, buffer=nl.sbuf)
        bmax = nl.ndarray((128, B * NQ), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=bmin, src=bound_min.ap(pattern=[[1, 128], [128, B * NQ]], offset=0))
        nisa.dma_copy(dst=bmax, src=bound_max.ap(pattern=[[1, 128], [128, B * NQ]], offset=0))
        cub = nl.ndarray((128, NQ), dtype=f32, buffer=nl.sbuf)
        nisa.iota(cub, pattern=[[128, NQ]], offset=1, channel_multiplier=1)
        if W > 0:
            slb = nl.ndarray((128, NQ), dtype=f32, buffer=nl.sbuf)
            nisa.iota(slb, pattern=[[128, NQ]], offset=-(W - 1), channel_multiplier=1)
        for b in range(B):
            nisa.tensor_tensor(bmax[:, b * NQ:(b + 1) * NQ], bmax[:, b * NQ:(b + 1) * NQ], cub, op=nl.minimum)
            if W > 0:
                nisa.tensor_tensor(bmin[:, b * NQ:(b + 1) * NQ], bmin[:, b * NQ:(b + 1) * NQ], slb, op=nl.maximum)
        if nl.program_ndim() == 0:
            nsh, sid = 1, 0
        else:
            nsh, sid = nl.num_programs(0), nl.program_id(0)
        per = (B * HKV + nsh - 1) // nsh
        for smp in range(sid * per, min(sid * per + per, B * HKV)):
            b = smp // HKV
            hk = smp % HKV
            bo = b * NQ
            dyo = []
            seb = []
            igs = []
            hgs = []
            dl4 = nl.ndarray((128, G, NQ), dtype=f32, buffer=nl.sbuf) if gated else None
            for i in range(G):
                h = hk * G + i
                dz = nl.ndarray((128, NQ), dtype=f32, buffer=nl.sbuf)
                nisa.memset(dz, value=0.0, engine=meng)
                dyo.append(dz)
                sb_ = nl.ndarray((128, NQ), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(dst=sb_, src=lse_ref.ap(pattern=[[NQ, 128], [1, NQ]], offset=(b * H + h) * 128 * NQ))
                nisa.tensor_scalar(sb_, sb_, nl.multiply, -1.0)
                seb.append(sb_)
                if gated:
                    gg = nl.ndarray((128, NQ), dtype=f32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=gg, src=gate_ref.ap(pattern=[[NQ, 128], [1, NQ]], offset=(b * H + h) * 128 * NQ))
                    ig = nl.ndarray((128, NQ), dtype=f32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=ig, data=gg)
                    hg = nl.ndarray((128, NQ), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=hg, data=gg, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.0)
                    igs.append(ig)
                    hgs.append(hg)
            kk = []
            vv = []
            kT = []
            dka = []
            dva = []
            for dt in range(ND):
                t_ = nl.ndarray((128, T), dtype=bf, buffer=nl.sbuf)
                nisa.dma_copy(dst=t_, src=k_ref.ap(pattern=[[T, 128], [1, T]], offset=((b * HKV + hk) * D + dt * 128) * T))
                kk.append(t_)
                t_ = nl.ndarray((128, T), dtype=bf, buffer=nl.sbuf)
                nisa.dma_copy(dst=t_, src=v_ref.ap(pattern=[[T, 128], [1, T]], offset=((b * HKV + hk) * D + dt * 128) * T))
                vv.append(t_)
            for dt in range(ND):
                t_ = nl.ndarray((128, 128 * NQ), dtype=bf, buffer=nl.sbuf)
                for c4 in range(NQ // 4):
                    tp = nl.ndarray((128, 512), dtype=bf, buffer=nl.psum)
                    for j in range(4):
                        nisa.nc_transpose(tp[:, 128 * j:128 * j + 128], kk[dt][:, 128 * (4 * c4 + j):128 * (4 * c4 + j) + 128])
                    nisa.tensor_copy(t_[:, 512 * c4:512 * c4 + 512], tp, engine=nisa.scalar_engine)
                kT.append(t_)
            for dt in range(ND):
                t_ = nl.ndarray((128, T), dtype=f32, buffer=nl.sbuf)
                u_ = nl.ndarray((128, T), dtype=f32, buffer=nl.sbuf)
                for c4 in range(NK):
                    if not v_first:
                        nisa.memset(t_[:, 512 * c4:512 * c4 + 512], value=0.0, engine=meng)
                        nisa.memset(u_[:, 512 * c4:512 * c4 + 512], value=0.0, engine=meng)
                dka.append(t_)
                dva.append(u_)
            units = []
            for i in range(G):
                for g in range(NQ // 4):
                    kts = []
                    for kt in range(NK):
                        cols = []
                        anyr = False
                        for t in range(4):
                            cr = _ac2_bwd_cols(4 * g + t, kt, W)
                            cols.append(cr)
                            if cr is not None:
                                anyr = True
                        if anyr:
                            kts.append((kt, cols))
                    for n in range(len(kts)):
                        units.append((i, g, kts[n][0], kts[n][1], n == 0, n == len(kts) - 1))
            grp = [None] * (G * (NQ // 4))
            st = [None] * len(units)
            kt_seen = [False] * NK
            for n in range(len(units) + 1):
                if n < len(units):
                    i = units[n][0]
                    g = units[n][1]
                    kt = units[n][2]
                    cols = units[n][3]
                    h = hk * G + i
                    gi = i * (NQ // 4) + g
                    if units[n][4]:
                        ql = []
                        dyl = []
                        dqa = []
                        for dt in range(ND):
                            off = ((b * H + h) * D + dt * 128) * T + 512 * g
                            t_ = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                            nisa.dma_copy(dst=t_, src=q_ref.ap(pattern=[[T, 128], [1, 512]], offset=off))
                            ql.append(t_)
                            t_ = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                            nisa.dma_copy(dst=t_, src=dy_ref.ap(pattern=[[T, 128], [1, 512]], offset=off))
                            dyl.append(t_)
                            t_ = nl.ndarray((128, 512), dtype=f32, buffer=nl.sbuf)
                            if not v_first:
                                nisa.memset(t_, value=0.0, engine=meng)
                            dqa.append(t_)
                        tq = nl.ndarray((128, 512 * ND), dtype=bf, buffer=nl.sbuf)
                        tdy = nl.ndarray((128, 512 * ND), dtype=bf, buffer=nl.sbuf)
                        for dt in range(ND):
                            tp = nl.ndarray((128, 512), dtype=bf, buffer=nl.psum)
                            for t in range(4):
                                nisa.nc_transpose(tp[:, 128 * t:128 * t + 128], ql[dt][:, 128 * t:128 * t + 128])
                            nisa.tensor_copy(tq[:, 512 * dt:512 * dt + 512], tp, engine=nisa.scalar_engine)
                            tp = nl.ndarray((128, 512), dtype=bf, buffer=nl.psum)
                            for t in range(4):
                                nisa.nc_transpose(tp[:, 128 * t:128 * t + 128], dyl[dt][:, 128 * t:128 * t + 128])
                            nisa.tensor_copy(tdy[:, 512 * dt:512 * dt + 512], tp, engine=nisa.scalar_engine)
                        part = []
                        for t in range(4):
                            part.append(nl.ndarray((128, ND), dtype=f32, buffer=nl.sbuf))
                        pall = nl.ndarray((128, 4, ND), dtype=f32, buffer=nl.sbuf)
                        for dt in range(ND):
                            ol = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                            nisa.dma_copy(dst=ol, src=o_ref.ap(pattern=[[T, 128], [1, 512]],
                                                               offset=((b * H + h) * D + dt * 128) * T + 512 * g))
                            if v_dsum:
                                tp = nl.ndarray((128, 512), dtype=bf, buffer=nl.psum)
                                for t in range(4):
                                    nisa.nc_transpose(tp[:, 128 * t:128 * t + 128], ol[:, 128 * t:128 * t + 128])
                                m4 = nl.ndarray((128, 512), dtype=f32, buffer=nl.sbuf)
                                nisa.tensor_tensor(m4, tdy[:, 512 * dt:512 * dt + 512], tp, op=nl.multiply)
                                nisa.tensor_reduce(pall[:, :, dt], op=nl.add, data=m4.reshape((128, 4, 128)), axis=2)
                                continue
                            mul = []
                            for t in range(4):
                                tp = nl.ndarray((128, 128), dtype=bf, buffer=nl.psum)
                                nisa.nc_transpose(tp, ol[:, 128 * t:128 * t + 128])
                                m_ = nl.ndarray((128, 128), dtype=f32, buffer=nl.sbuf)
                                nisa.tensor_tensor(m_, tdy[:, 512 * dt + 128 * t:512 * dt + 128 * t + 128], tp, op=nl.multiply)
                                mul.append(m_)
                            for t in range(4):
                                nisa.tensor_reduce(part[t][:, dt:dt + 1], op=nl.add, data=mul[t], axis=1)
                        if v_dsum:
                            nisa.tensor_reduce(dyo[i][:, 4 * g:4 * g + 4], op=nl.add, data=pall, axis=2)
                        else:
                            for t in range(4):
                                nisa.tensor_reduce(dyo[i][:, 4 * g + t:4 * g + t + 1], op=nl.add, data=part[t], axis=1)
                        if gated:
                            nisa.tensor_tensor(dst=dl4[:, i, 4 * g:4 * g + 4], data1=dyo[i][:, 4 * g:4 * g + 4],
                                               data2=hgs[i][:, 4 * g:4 * g + 4], op=nl.multiply)
                            nisa.tensor_tensor(dst=dyo[i][:, 4 * g:4 * g + 4], data1=dyo[i][:, 4 * g:4 * g + 4],
                                               data2=igs[i][:, 4 * g:4 * g + 4], op=nl.multiply)
                        grp[gi] = (ql, dyl, dqa, tq, tdy)
                    ql = grp[gi][0]
                    dyl = grp[gi][1]
                    ys = [None] * 4
                    xs = [None] * 4
                    for t in range(4):
                        if cols[t] is None:
                            continue
                        ca = cols[t][0]
                        cb = cols[t][1]
                        qp = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                        for dt in range(ND):
                            nisa.nc_matmul(dst=qp[:, ca:cb], stationary=ql[dt][:, 128 * t:128 * t + 128],
                                           moving=kk[dt][:, 512 * kt + ca:512 * kt + cb], accumulate=dt > 0)
                        rs = nl.ndarray((128, 512), dtype=f32, buffer=nl.sbuf)
                        nisa.range_select(dst=rs[:, ca:cb], on_true_tile=qp[:, ca:cb], on_false_value=_AC2_FMIN,
                                          comp_op0=nl.greater_equal, comp_op1=nl.less,
                                          bound0=bmin[:, bo + 4 * g + t:bo + 4 * g + t + 1],
                                          bound1=bmax[:, bo + 4 * g + t:bo + 4 * g + t + 1], range_start=512 * kt + ca)
                        y_ = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                        nisa.activation(dst=y_[:, ca:cb], op=nl.exp, data=rs[:, ca:cb],
                                        bias=seb[i][:, 4 * g + t:4 * g + t + 1], scale=1.0)
                        ys[t] = y_
                        dp = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                        for dt in range(ND):
                            nisa.nc_matmul(dst=dp[:, ca:cb], stationary=dyl[dt][:, 128 * t:128 * t + 128],
                                           moving=vv[dt][:, 512 * kt + ca:512 * kt + cb], accumulate=dt > 0)
                        x_ = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=x_[:, ca:cb], data=dp[:, ca:cb], op0=nl.subtract,
                                                  operand0=dyo[i][:, 4 * g + t:4 * g + t + 1], op1=nl.multiply,
                                                  operand1=y_[:, ca:cb])
                        xs[t] = x_
                    st[n] = (ys, xs)
                m = n - 1
                if m >= 0:
                    i = units[m][0]
                    g = units[m][1]
                    kt = units[m][2]
                    cols = units[m][3]
                    gi = i * (NQ // 4) + g
                    dqa = grp[gi][2]
                    tq = grp[gi][3]
                    tdy = grp[gi][4]
                    ys = st[m][0]
                    xs = st[m][1]
                    req = []
                    for t in range(4):
                        if cols[t] is not None:
                            req.append(t)
                    xT = [None] * 4
                    runs = []
                    if (var // 2) % 2 == 1:
                        xa = nl.ndarray((128, 2048), dtype=bf, buffer=nl.sbuf)
                        for t in req:
                            ca = cols[t][0]
                            nbk = (cols[t][1] - ca) // 128
                            nisa.dma_transpose(dst=xa.ap([[2048, 128], [1, 1], [512, nbk], [1, 128]], offset=4 * ca + 128 * t),
                                               src=xs[t].ap([[512, 128], [1, 1], [128, nbk], [1, 128]], offset=ca))
                        for jb in range(4):
                            xT[jb] = xa[:, 512 * jb:512 * jb + 512]
                    for jb in range(4):
                        t0 = -1
                        t1 = -1
                        for t in req:
                            if cols[t][0] <= 128 * jb and 128 * jb < cols[t][1]:
                                if t0 < 0:
                                    t0 = t
                                t1 = t
                        if t0 < 0:
                            continue
                        runs.append((jb, 128 * t0, 128 * t1 + 128))
                        if (var // 2) % 2 == 1:
                            continue
                        tp = nl.ndarray((128, 512), dtype=bf, buffer=nl.psum)
                        for t in range(t0, t1 + 1):
                            nisa.nc_transpose(tp[:, 128 * t:128 * t + 128], xs[t][:, 128 * jb:128 * jb + 128])
                        xt = nl.ndarray((128, 512), dtype=bf, buffer=nl.sbuf)
                        if var % 2 == 1:
                            nisa.tensor_copy(xt[:, 128 * t0:128 * t1 + 128], tp[:, 128 * t0:128 * t1 + 128], engine=nisa.vector_engine)
                        else:
                            nisa.tensor_copy(xt[:, 128 * t0:128 * t1 + 128], tp[:, 128 * t0:128 * t1 + 128], engine=nisa.scalar_engine)
                        xT[jb] = xt
                    need, u0, u1 = _ac2_acc_plan(_ac2_runs(runs))
                    pad_q = need and v_pad
                    if pad_q:
                        jb0 = runs[0][0]
                        if runs[0][1] > u0:
                            nisa.memset(xT[jb0][:, u0:runs[0][1]], value=0.0, engine=nisa.gpsimd_engine)
                        if runs[0][2] < u1:
                            nisa.memset(xT[jb0][:, runs[0][2]:u1], value=0.0, engine=nisa.gpsimd_engine)
                    for dt in range(ND):
                        pq_ = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                        if need and not pad_q:
                            nisa.memset(pq_[:, u0:u1], value=0.0)
                        for r in range(len(runs)):
                            jb = runs[r][0]
                            c0 = runs[r][1]
                            c1 = runs[r][2]
                            if pad_q and r == 0:
                                c0 = u0
                                c1 = u1
                            nisa.nc_matmul(dst=pq_[:, c0:c1],
                                           stationary=kT[dt][:, 128 * (4 * kt + jb):128 * (4 * kt + jb) + 128],
                                           moving=xT[jb][:, c0:c1], accumulate=(need and not pad_q) or r > 0)
                        if v_first and units[m][4]:
                            if u0 > 0:
                                nisa.memset(dqa[dt][:, 0:u0], value=0.0, engine=nisa.gpsimd_engine)
                            if u1 < 512:
                                nisa.memset(dqa[dt][:, u1:512], value=0.0, engine=nisa.gpsimd_engine)
                            nisa.tensor_copy(dqa[dt][:, u0:u1], pq_[:, u0:u1], engine=nisa.scalar_engine)
                        else:
                            nisa.scalar_tensor_tensor(dst=dqa[dt][:, u0:u1], data=pq_[:, u0:u1], op0=nl.multiply, operand0=1.0,
                                                      op1=nl.add, operand1=dqa[dt][:, u0:u1])
                    rg = []
                    for t in req:
                        rg.append(cols[t])
                    need, u0, u1 = _ac2_acc_plan(rg)
                    pad_v = need and v_pad
                    kfirst = v_first and not kt_seen[kt]
                    kt_seen[kt] = True
                    t0 = req[0]
                    if pad_v:
                        if cols[t0][0] > u0:
                            nisa.memset(ys[t0][:, u0:cols[t0][0]], value=0.0, engine=nisa.gpsimd_engine)
                            nisa.memset(xs[t0][:, u0:cols[t0][0]], value=0.0, engine=nisa.gpsimd_engine)
                        if cols[t0][1] < u1:
                            nisa.memset(ys[t0][:, cols[t0][1]:u1], value=0.0, engine=nisa.gpsimd_engine)
                            nisa.memset(xs[t0][:, cols[t0][1]:u1], value=0.0, engine=nisa.gpsimd_engine)
                    for dt in range(ND):
                        pv_ = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                        if need and not pad_v:
                            nisa.memset(pv_[:, u0:u1], value=0.0)
                        for r in range(len(req)):
                            t = req[r]
                            c0 = cols[t][0]
                            c1 = cols[t][1]
                            if pad_v and r == 0:
                                c0 = u0
                                c1 = u1
                            nisa.nc_matmul(dst=pv_[:, c0:c1],
                                           stationary=tdy[:, 512 * dt + 128 * t:512 * dt + 128 * t + 128],
                                           moving=ys[t][:, c0:c1], accumulate=(need and not pad_v) or r > 0)
                        if kfirst:
                            if u0 > 0:
                                nisa.memset(dva[dt][:, 512 * kt:512 * kt + u0], value=0.0, engine=nisa.gpsimd_engine)
                            if u1 < 512:
                                nisa.memset(dva[dt][:, 512 * kt + u1:512 * kt + 512], value=0.0, engine=nisa.gpsimd_engine)
                            nisa.tensor_copy(dva[dt][:, 512 * kt + u0:512 * kt + u1], pv_[:, u0:u1], engine=nisa.scalar_engine)
                        elif v_stt:
                            nisa.scalar_tensor_tensor(dst=dva[dt][:, 512 * kt + u0:512 * kt + u1], data=pv_[:, u0:u1], op0=nl.multiply,
                                                      operand0=1.0, op1=nl.add, operand1=dva[dt][:, 512 * kt + u0:512 * kt + u1])
                        else:
                            nisa.tensor_tensor(dst=dva[dt][:, 512 * kt + u0:512 * kt + u1], data1=dva[dt][:, 512 * kt + u0:512 * kt + u1],
                                               data2=pv_[:, u0:u1], op=nl.add)
                    for dt in range(ND):
                        pk_ = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                        if need and not pad_v:
                            nisa.memset(pk_[:, u0:u1], value=0.0)
                        for r in range(len(req)):
                            t = req[r]
                            c0 = cols[t][0]
                            c1 = cols[t][1]
                            if pad_v and r == 0:
                                c0 = u0
                                c1 = u1
                            nisa.nc_matmul(dst=pk_[:, c0:c1],
                                           stationary=tq[:, 512 * dt + 128 * t:512 * dt + 128 * t + 128],
                                           moving=xs[t][:, c0:c1], accumulate=(need and not pad_v) or r > 0)
                        if kfirst:
                            if u0 > 0:
                                nisa.memset(dka[dt][:, 512 * kt:512 * kt + u0], value=0.0, engine=nisa.gpsimd_engine)
                            if u1 < 512:
                                nisa.memset(dka[dt][:, 512 * kt + u1:512 * kt + 512], value=0.0, engine=nisa.gpsimd_engine)
                            nisa.tensor_copy(dka[dt][:, 512 * kt + u0:512 * kt + u1], pk_[:, u0:u1], engine=nisa.scalar_engine)
                        else:
                            nisa.scalar_tensor_tensor(dst=dka[dt][:, 512 * kt + u0:512 * kt + u1], data=pk_[:, u0:u1], op0=nl.multiply,
                                                      operand0=1.0, op1=nl.add, operand1=dka[dt][:, 512 * kt + u0:512 * kt + u1])
                    if units[m][5]:
                        h = hk * G + i
                        for dt in range(ND):
                            nisa.dma_copy(dst=out_dq.ap(pattern=[[T, 128], [1, 512]], offset=((b * H + h) * D + dt * 128) * T + 512 * g),
                                          src=dqa[dt])
            if gated:
                nisa.dma_copy(dst=dlt.ap(pattern=[[H, 128], [1, G], [128 * H, NQ]], offset=b * T * H + hk * G), src=dl4)
            for dt in range(ND):
                nisa.dma_copy(dst=out_dk.ap(pattern=[[T, 128], [1, T]], offset=((b * HKV + hk) * D + dt * 128) * T), src=dka[dt])
                nisa.dma_copy(dst=out_dv.ap(pattern=[[T, 128], [1, T]], offset=((b * HKV + hk) * D + dt * 128) * T), src=dva[dt])
        if gated:
            return out_dq, out_dk, out_dv, dlt
        return out_dq, out_dk, out_dv
    def _ac2_runs(runs):
        rr = []
        for r in runs:
            rr.append((r[1], r[2]))
        return rr
    _KW_NKL_B_A18 = wrap_nki(_a18_attention_bwd)
    _KW_AC2F, _KW_AC2B = wrap_nki(_ac2_fwd), wrap_nki(_ac2_bwd)
else:
    _KW_NKL_B_A18 = None
    _KW_AC2F = _KW_AC2B = None
class _NkilibDocAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bmin, win=0):
        B, H, T, E = q.shape
        hkv = k.shape[1]
        bmin_h = bmin[:, None, :].expand(B, H, T).reshape(B * H, T, 1).contiguous()
        bmax_h = torch.full_like(bmin_h, float(T))
        ctx.win = win
        out, neg_max, recip = _KW_NKL_F[(_NKL_LNC,)](
            q.reshape(B * H, T, E), k.reshape(B * hkv, T, E), v.reshape(B * hkv, T, E),
            tp_q=True, tp_k=True, scale=1.0, causal_mask=True, cache_softmax=True,
            bound_min=bmin_h, bound_max=bmax_h, sliding_window=win or None)
        lse = -(neg_max + torch.log(recip))
        lse = lse.to(torch.float32).reshape(B, H, *lse.shape[-2:]).transpose(-2, -1).reshape(B, H, -1)
        out = out.reshape(B, H, T, E)
        ctx.save_for_backward(q, k, v, out, lse, bmin)
        return out
    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, bmin = ctx.saved_tensors
        B, H, T, _ = q.shape
        hkv = k.shape[1]
        lse4 = lse.view(B, H, T // 128, 128).transpose(-2, -1)
        bmax = torch.full_like(bmin, float(T))
        grid = (_NKL_LNC,) if (B * hkv) % _NKL_LNC == 0 else (1,)
        gq, gk, gv = _KW_NKL_B[grid](
            q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1), out.transpose(-2, -1),
            dout.contiguous().transpose(-2, -1), lse4, use_causal_mask=True, mixed_precision=True,
            softmax_scale=1.0, bound_min=bmin.contiguous(), bound_max=bmax, sliding_window=ctx.win or None)
        return gq.transpose(-2, -1), gk.transpose(-2, -1), gv.transpose(-2, -1), None, None
@dataclass
class GPTConfig:
    sequence_len: int
    vocab_size: int
    n_layer: int
    n_head: int
    n_kv_head: int
    n_embd: int
    ffn_hidden: int
    bos_id: int
    n_special: int = 0
    softcap: float = LOGIT_SOFTCAP
    key_offset: int = 32
    smear: bool = True
    ve_layers: tuple = ()
    ve_tables: int = 0
    cache_layer: int = -1
    cache3_fresh_from: int = -1
    bigram_buckets: int = 0
    bigram_dim: int = 64
    trigram: bool = True
    bigram_sign: bool = True
    bigram_layers: tuple = ()
    engram: bool = False
    bigram_last: bool = False
    ngram_head: bool = False
    ngram_head_only: bool = False
    ngram_canon: bool = False
    doc_mask: bool = True
    attn_window: int = 0
    attn_full_every: int = 0
    attn_gate: bool = False
    attn_gate_resid: bool = False
    value_residual: bool = False
    backout: bool = False
    rmsnorm_gain: bool = False
    logit_temp: float = 1.0
    ngram_orders: tuple = ()
    ngram_buckets: tuple = ()
    engram_ctx_gate: str = "off"
    fp8_mlp: bool = False
def padded_vocab(vocab_size: int) -> int:
    return (vocab_size + 63) // 64 * 64
def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))
class _RmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s=1.0):
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps)
        ctx.save_for_backward(x, rstd)
        ctx.s = s
        return (xf * (rstd * s)).to(x.dtype)
    @staticmethod
    def backward(ctx, dy):
        x, rstd = ctx.saved_tensors
        xh = x.float() * rstd
        dyf = dy.float()
        return ((rstd * ctx.s) * (dyf - xh * (dyf * xh).mean(-1, keepdim=True))).to(x.dtype), None
class _RmsGainFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g):
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps)
        y = (xf * rstd * g.float()).to(x.dtype)
        ctx.save_for_backward(y, rstd, g)
        return y
    @staticmethod
    def backward(ctx, dy):
        y, rstd, g = ctx.saved_tensors
        gf = g.float()
        dyf = dy.float()
        xh = y.float() / torch.where(gf == 0, torch.ones_like(gf), gf)
        gx = dyf * gf
        dx = rstd * (gx - xh * (gx * xh).mean(-1, keepdim=True))
        return dx.to(y.dtype), (dyf * xh).reshape(-1, xh.shape[-1]).sum(0).to(g.dtype)
def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat((x1 * cos + x2 * sin, x1 * -sin + x2 * cos), dim=-1)
class _M1Weight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, wc):
        return wc.view_as(wc)
    @staticmethod
    def backward(ctx, g):
        return g.to(torch.float32), None
class Linear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _M1_ON and getattr(self, "wc", None) is not None:
            return F.linear(x.to(dtype=COMPUTE_DTYPE), _M1Weight.apply(self.weight, self.wc), None)
        return F.linear(x.to(dtype=COMPUTE_DTYPE), self.weight.to(dtype=COMPUTE_DTYPE), None)
class _ReluSqMLPFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, w2):
        w1c = w1.to(COMPUTE_DTYPE)
        w2c = w2.to(COMPUTE_DTYPE)
        h = F.linear(x, w1c)
        ctx.save_for_backward(x, h, w1c, w2c)
        return F.linear(F.relu(h).square(), w2c)
    @staticmethod
    def backward(ctx, dy):
        x, h, w1c, w2c = ctx.saved_tensors
        r = F.relu(h)
        a = r.square()
        dy2 = dy.reshape(-1, dy.shape[-1])
        dw2 = dy2.t().matmul(a.reshape(-1, a.shape[-1])).float()
        dh = dy.matmul(w2c) * (2.0 * r)
        dw1 = dh.reshape(-1, dh.shape[-1]).t().matmul(x.reshape(-1, x.shape[-1])).float()
        return dh.matmul(w1c), dw1, dw2
class _CapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, t, cap):
        th = torch.tanh(raw.float() * (1.0 / cap))
        z = cap * th
        lse = torch.log(torch.exp(z).sum(-1))
        valid = t != -1
        safe = t.clamp_min(0)
        gold = z.gather(1, safe[:, None]).squeeze(1)
        count = valid.sum().clamp_min(1)
        if M2_ANS_W != 1.0 or LMW_W != 1.0:
            valid, safe, count = _m2_ans_w(t)
            gold = z.gather(1, safe[:, None]).squeeze(1)
        ctx.save_for_backward(raw, safe, lse, valid, count)
        ctx.cap = cap
        return ((lse - gold) * valid.to(lse.dtype)).sum() / count
    @staticmethod
    def backward(ctx, g):
        raw, safe, lse, valid, count = ctx.saved_tensors
        cap = ctx.cap
        th = torch.tanh(raw.float() * (1.0 / cap))
        p = torch.exp(cap * th - lse[:, None])
        hot = (torch.arange(raw.shape[1], device=raw.device)[None, :] == safe[:, None]).to(p.dtype)
        scale = (g / count) * valid.to(p.dtype)
        grad = (p - hot) * (1.0 - th * th) * scale[:, None]
        return grad.to(raw.dtype), None, None
class _OneHotEmbedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, idx, *weights):
        ctx.save_for_backward(idx)
        ctx.vocab = weights[0].shape[0]
        return tuple(F.embedding(idx, w) for w in weights)
    @staticmethod
    def backward(ctx, *grads):
        idx, = ctx.saved_tensors
        flat = idx.reshape(1, -1)
        vocab_ids = torch.arange(ctx.vocab, device=idx.device, dtype=idx.dtype).view(-1, 1)
        onehot_t = (vocab_ids == flat).to(torch.bfloat16)
        outs = []
        for g in grads:
            gb = g.reshape(flat.shape[1], g.shape[-1]).to(torch.bfloat16)
            outs.append(torch.matmul(onehot_t, gb).to(torch.float32))
        return (None, *outs)
_F_ONEHOT, _B_ONEHOT = _OneHotEmbedFn.forward, _OneHotEmbedFn.backward
_F_SORTED, _B_SORTED = _KSortedEmbedFn.forward, _KSortedEmbedFn.backward
_F_RELUSQ, _B_RELUSQ = _ReluSqMLPFn.forward, _ReluSqMLPFn.backward
_F_KMLP, _B_KMLP = _KFusedReluSqMLP.forward, _KFusedReluSqMLP.backward
_F_KMLPPK, _B_KMLPPK = _KFusedReluSqMLPpk.forward, _KFusedReluSqMLPpk.backward
_F_ACORE, _B_ACORE = _KAttnCore.forward, _KAttnCore.backward
_F_HEAD, _B_HEAD = _KHeadCE.forward, _KHeadCE.backward
_F_HX, _B_HX = _KHeadHX.forward, _KHeadHX.backward
class _OneHotEmbedFnM1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, idx, n, *ws):
        return _F_ONEHOT(ctx, idx, *ws[n:])
    @staticmethod
    def backward(ctx, *grads):
        out = _B_ONEHOT(ctx, *grads)
        return (None, None, *out[1:], *([None] * len(grads)))
class _EmbSinkFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sink, idx, *weights):
        ctx.n = sink.shape[0]
        return tuple(F.embedding(idx, w) for w in weights)
    @staticmethod
    def backward(ctx, *grads):
        n = ctx.n
        gcat = torch.cat([g.reshape(n, g.shape[-1]).to(torch.bfloat16) for g in grads], dim=1).contiguous()
        return (gcat, None, *([None] * len(grads)))
EMB_EMPTY = os.environ.get("R2_EMB_EMPTY", "1") == "1"
class EmbGradAcc:
    def __init__(self, tables, vocab):
        self.tables = list(tables)
        self.widths = [t.shape[1] for t in self.tables]
        self.vocab = vocab
        self.acc = None
        self.pending = False
        if EMB_EMPTY:
            print0(f"emb-empty: on (R2_EMB_EMPTY=1): the per-micro-step emb-acc sink [n_tok, {sum(self.widths):,}] BF16 is "
                   f"torch.empty, not a zero fill (_EmbSinkFn reads only its shape; its gradient is gcat)", flush=True)
    def new(self, n_tok, device):
        if EMB_EMPTY:
            return torch.empty((n_tok, sum(self.widths)), dtype=torch.bfloat16, device=device, requires_grad=True)
        return torch.zeros((n_tok, sum(self.widths)), dtype=torch.bfloat16, device=device, requires_grad=True)
    def add(self, g, meta):
        if g is None:
            raise RuntimeError("--emb-acc: the stem's sink got no gradient")
        if not self.pending:
            if self.acc is None:
                self.acc = torch.empty((self.vocab + 128, sum(self.widths)), dtype=torch.float32, device=g.device)
            _zero_rows_(self.acc)
            self.pending = True
        _KW_ACC[(2,)](g, *meta, self.acc)
    def finish(self):
        if not self.pending:
            return
        c = 0
        for p, w in zip(self.tables, self.widths):
            p.grad = self.acc[:self.vocab, c:c + w]
            c += w
        self.pending = False
class _KSortedEmbedFnM1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, idx, perm, slot, tgt, tmeta, n, *ws):
        return _F_SORTED(ctx, idx, perm, slot, tgt, tmeta, *ws[n:])
    @staticmethod
    def backward(ctx, *grads):
        out = _B_SORTED(ctx, *grads)
        return (None, None, None, None, None, None, *out[5:], *([None] * len(grads)))
class _ReluSqMLPFnM1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, w2, w1c, w2c):
        return _F_RELUSQ(ctx, x, w1c, w2c)
    @staticmethod
    def backward(ctx, dy):
        return (*_B_RELUSQ(ctx, dy), None, None)
class _KFusedReluSqMLPM1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, w2, w1c, w2c, ids):
        return _F_KMLP(ctx, x, w1c, w2c, ids)
    @staticmethod
    def backward(ctx, dy):
        return (*_B_KMLP(ctx, dy), None, None)
class _KFusedReluSqMLPpkM1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, w2, w1p, w2p, acc1, acc2, w1c, w2c, ids):
        return _F_KMLPPK(ctx, x, w1c, w2c, w1p, w2p, acc1, acc2, ids)
    @staticmethod
    def backward(ctx, dy):
        return (*_B_KMLPPK(ctx, dy), None, None)
class _KAttnCoreM1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qT, kT, v, vT, bmin, wp, wpt, accp, wpc):
        return _F_ACORE(ctx, qT, kT, v, vT, bmin, wpc, wpt, accp)
    @staticmethod
    def backward(ctx, dy):
        return (*_B_ACORE(ctx, dy), None)
class _KHeadCEM1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, wb, t, cap):
        return _F_HEAD(ctx, x, wb, t, cap)
    @staticmethod
    def backward(ctx, g):
        dx, dw, _t, _cap = _B_HEAD(ctx, g)
        return dx, dw, None, None, None
class _KHeadHXM1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, wb, t, cap):
        return _F_HX(ctx, x, wb, t, cap)
    @staticmethod
    def backward(ctx, g):
        dx, dw, _t, _cap = _B_HX(ctx, g)
        return dx, dw, None, None, None
class _KHeadLMKM1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, wb, t, cap, hacc):
        valid = t != -1
        safe = t.clamp_min(0)
        count = valid.sum().clamp_min(1)
        if M2_ANS_W != 1.0 or LMW_W != 1.0:
            valid, safe, count = _m2_ans_w(t)
        nscale = -(valid.float() / count)
        consts = torch.tensor([1.0 / cap, cap, 0.0, wb.shape[0] // 2], dtype=torch.float32, device=x.device)
        out = (_KW_LMF8 if LMCE_FWD8 else _KW_HXF)[(2,)](x, wb, consts, amax=int(HEAD_FP8))
        th, lse = out[0], out[1]
        gold = cap * torch.tanh((x.float() * wb[safe].float()).sum(-1) / cap)
        loss = ((lse[:, 0] - gold) * valid.float()).sum() / count
        ctx.save_for_backward(x, wb, th, lse, safe.to(torch.int32), nscale, consts, hacc, *out[2:])
        return loss
    @staticmethod
    def backward(ctx, g):
        x, wb, th, lse, safe, nscale, consts, hacc = ctx.saved_tensors[:8]
        gr, dw = _KW_LMDWA[(2,)](th, lse, safe, nscale, x, consts, g.float().reshape(1), hacc, sq=int(LMCE_DW))
        gb = g.to(torch.bfloat16).float().reshape(1)
        if len(ctx.saved_tensors) > 8:
            return _KW_HXDX8[(2,)](gr, wb, gb, ctx.saved_tensors[8]), dw, None, None, None, None
        return _KW_HXDX[(2,)](gr, wb, gb), dw, None, None, None, None
def _lm_hacc(model, targets):
    if not (LMCE_KACC and _M1_ON and targets is not None and model.training and torch.is_grad_enabled()):
        return {}
    w = model.lm_head.weight
    g = w.grad
    if g is None or g.device.type != "neuron" or g.dtype != torch.float32 or tuple(g.shape) != tuple(w.shape):
        return {}
    w.grad = None
    return {"hacc": g}
class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        assert self.head_dim * self.n_head == config.n_embd and config.n_head % config.n_kv_head == 0
        self.c_q = Linear(config.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(config.n_embd, config.n_embd, bias=False)
        self.ve_gate = Linear(VE_GATE_CHANNELS, self.n_kv_head, bias=False) if layer_idx in tuple(config.ve_layers) else None
        self.key_offset = config.key_offset
        self.attn_window = attn_window_of(config, layer_idx)
        self.attn_gate = nn.Parameter(torch.zeros(config.n_embd, self.n_head)) if config.attn_gate else None
        self.emit_v = bool(config.value_residual) and layer_idx == 0
        if ATTN_PRO and FP8_ATTN:
            n_out = (self.n_head + 2 * self.n_kv_head) * self.head_dim + (256 if self.ve_gate is not None else 0)
            self.register_buffer("wqkvp", torch.zeros(config.n_embd, n_out, dtype=torch.uint8 if FP8_ATTN_FWD else torch.bfloat16),
                                 persistent=False)
            self.register_buffer("wqkvn", torch.zeros(n_out, config.n_embd, dtype=torch.uint8), persistent=False)
            self.register_buffer("ap_shc", _ap_shift_consts(), persistent=False)
            self.register_buffer("wpp", torch.zeros(config.n_embd, config.n_embd, dtype=torch.uint8 if FP8_ATTN_OUT else torch.bfloat16),
                                 persistent=False)
            self.register_buffer("ap_wpn8", torch.zeros(*((config.n_embd, config.n_embd) if FP8_ATTN_OUT else (1, 1)), dtype=torch.uint8),
                                 persistent=False)
            self.register_buffer("ap_gb", torch.zeros(128, 256, dtype=torch.bfloat16), persistent=False)
            self.register_buffer("ap_f8s", torch.zeros(128, _F8A_NS, dtype=torch.float32), persistent=False)
            if config.attn_gate and ATTN_GATE_FUSED:
                self.register_buffer("ap_ag8", torch.zeros(config.n_embd, 16, dtype=torch.uint8), persistent=False)
                self.register_buffer("ap_agp", torch.zeros(128, config.n_embd, dtype=torch.bfloat16), persistent=False)
        elif ATTN_PRO:
            n_out = (self.n_head + 2 * self.n_kv_head) * self.head_dim + (256 if self.ve_gate is not None else 0)
            self.register_buffer("wqkvp", torch.zeros(config.n_embd, n_out, dtype=torch.bfloat16), persistent=False)
            self.register_buffer("wqkvn", torch.zeros(n_out, config.n_embd, dtype=torch.bfloat16), persistent=False)
            self.register_buffer("ap_shc", _ap_shift_consts(), persistent=False)
            self.register_buffer("wpp", torch.zeros(config.n_embd, config.n_embd, dtype=torch.bfloat16), persistent=False)
    def nf_kernel(self, x, doc_start, gate_x, v_first):
        return (ATTN_PRO and FP8_ATTN and FP8_ATTN_FWD and self.training and x.device.type == "neuron" and doc_start is not None
                and v_first is None and not self.emit_v and (self.attn_gate is None or (ATTN_GATE_FUSED and gate_x is None)))
    def _head_gate(self, gx):
        z = torch.matmul(gx.to(dtype=COMPUTE_DTYPE), self.attn_gate.to(dtype=COMPUTE_DTYPE))
        return 2.0 * torch.sigmoid(z.float())
    @staticmethod
    def _gated(y, head_gate, head_axis):
        g = head_gate.to(y.dtype)
        return y * (g if head_axis == 2 else g.transpose(1, 2)).unsqueeze(-1)
    def _offset_keys(self, k, kshift, doc_start):
        b, t, h, d = k.shape
        half, p_ = d // 2, self.key_offset
        shift = kshift[:t, :t].to(k.dtype)
        kf = k.reshape(b, t, h * d)
        prev = torch.stack([torch.matmul(shift, kf[i]) for i in range(b)])
        if doc_start is not None:
            pos = torch.arange(t, device=k.device, dtype=doc_start.dtype)
            prev = prev * (pos[None, :] != doc_start).to(k.dtype)[:, :, None]
        j = torch.arange(d, device=k.device)
        offset_dims = ((j >= half - p_) & (j < half)) | (j >= d - p_)
        return torch.where(offset_dims, prev.view(b, t, h, d), k)
    def forward(self, x, cos, sin, ve=None, doc_start=None, kshift=None, v_first=None, v_lambda=None, gate_x=None, kacc_p=None, kacc_w=None,
                prenorm=False):
        b, t, c = x.shape
        win = self.attn_window if 0 < self.attn_window < t else 0
        if (ATTN_PRO and self.training and x.device.type == "neuron" and doc_start is not None and v_first is None
                and not self.emit_v):
            gated = self.attn_gate is not None
            assert (ve is None) == (self.ve_gate is None) and self.key_offset and (not gated or (
                ATTN_GATE_FUSED and prenorm and gate_x is None and ve is not None and FP8_ATTN and FP8_ATTN_FWD and FP8_ATTN_OUT
                and ATTN_CORE2)), "mk_gate1: the kernel-path gate needs --attn-gate-fused, --norm-fuse-attn, " \
                "--fp8-attn(-fwd/-out), --attn-core2 and VE in the layer, no --attn-gate-resid"
            pos = torch.arange(t, device=x.device, dtype=doc_start.dtype)
            keep = (pos[None, :] != doc_start).to(torch.float32).reshape(b * t, 1)
            if prenorm:
                assert FP8_ATTN and FP8_ATTN_FWD, "--norm-fuse-attn: needs the FP8 prologue"
                if gated:
                    qT, kT, v, vT, g4 = _KAttnProF8NG.apply(x.to(dtype=COMPUTE_DTYPE), self.c_q.weight, self.c_k.weight, self.c_v.weight,
                                                            self.ve_gate.weight, self.wqkvp, self.wqkvn, self.ap_gb, self.ap_f8s,
                                                            cos.reshape(t, -1), sin.reshape(t, -1), keep, ve, self.ap_shc, kacc_w,
                                                            self.attn_gate, self.ap_ag8, self.ap_agp)
                    return _KAttnCoreF8G.apply(qT, kT, v, vT, doc_start, self.c_proj.weight, self.wpp, self.ap_wpn8, self.ap_f8s,
                                               kacc_p, win, g4)
                qT, kT, v, vT = _KAttnProF8N.apply(x.to(dtype=COMPUTE_DTYPE), self.c_q.weight, self.c_k.weight, self.c_v.weight,
                                                   None if self.ve_gate is None else self.ve_gate.weight, self.wqkvp, self.wqkvn,
                                                   self.ap_gb, self.ap_f8s, cos.reshape(t, -1), sin.reshape(t, -1), keep, ve,
                                                   self.ap_shc, kacc_w)
            elif FP8_ATTN:
                qT, kT, v, vT = _KAttnProF8.apply(x.to(dtype=COMPUTE_DTYPE), self.c_q.weight, self.c_k.weight, self.c_v.weight,
                                                  None if self.ve_gate is None else self.ve_gate.weight, self.wqkvp, self.wqkvn,
                                                  self.ap_gb, self.ap_f8s, cos.reshape(t, -1), sin.reshape(t, -1), keep, ve,
                                                  self.ap_shc, kacc_w)
            else:
                qT, kT, v, vT = _KAttnPro.apply(x.to(dtype=COMPUTE_DTYPE), self.c_q.weight, self.c_k.weight, self.c_v.weight,
                                                None if self.ve_gate is None else self.ve_gate.weight, self.wqkvp, self.wqkvn,
                                                cos.reshape(t, -1), sin.reshape(t, -1), keep, ve, self.ap_shc, kacc_w)
            if FP8_ATTN and FP8_ATTN_OUT:
                if win:
                    return _KAttnCoreF8.apply(qT, kT, v, vT, doc_start, self.c_proj.weight, self.wpp, self.ap_wpn8, self.ap_f8s,
                                              kacc_p, win)
                return _KAttnCoreF8.apply(qT, kT, v, vT, doc_start, self.c_proj.weight, self.wpp, self.ap_wpn8, self.ap_f8s, kacc_p)
            if win:
                raise RuntimeError("--attn-window: the window runs through the FP8 attention cores only (--fp8-attn --fp8-attn-out); "
                                   "_KAttnCore / _KAttnCoreM1 take none")
            if _M1_ON:
                return _KAttnCoreM1.apply(qT, kT, v, vT, doc_start, self.c_proj.weight, self.wpp, kacc_p, self.c_proj.wc)
            return _KAttnCore.apply(qT, kT, v, vT, doc_start, self.c_proj.weight, self.wpp, kacc_p)
        assert not prenorm, "--norm-fuse-attn: a raw attention input outside the FP8 prologue kernel (nf_kernel)"
        assert kacc_p is None and kacc_w is None, "--kacc: the attention ran outside the --attn-pro path"
        head_gate = None if self.attn_gate is None else self._head_gate(x if gate_x is None else gate_x)
        q = self.c_q(x).view(b, t, self.n_head, self.head_dim)
        k = self.c_k(x).view(b, t, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(b, t, self.n_kv_head, self.head_dim)
        v_proj = v
        if ve is not None:
            gw = self.ve_gate.weight
            z = F.linear(x.to(dtype=COMPUTE_DTYPE), F.pad(gw, (0, x.shape[-1] - gw.shape[1])).to(dtype=COMPUTE_DTYPE))
            gate = 3.0 * torch.sigmoid(z)
            hd = self.head_dim
            v = torch.stack([v[:, :, h] + gate[..., h:h + 1] * ve[..., h * hd:(h + 1) * hd]
                             for h in range(self.n_kv_head)], dim=2)
        if v_first is not None:
            v = v + v_lambda.to(dtype=v.dtype) * v_first.to(dtype=v.dtype)
        q = apply_rotary_emb(_RmsNormFn.apply(q, QK_SHARP / math.sqrt(self.head_dim)), cos, sin)
        k = apply_rotary_emb(_RmsNormFn.apply(k, 1.0), cos, sin)
        if self.key_offset:
            k = self._offset_keys(k, kshift, doc_start)
        on_neuron_training = self.training and q.device.type == "neuron" and doc_start is not None
        if (on_neuron_training and KERNELS.attn and self.head_dim == 256 and t in ATTN256_SEQS
                and self.n_kv_head % 2 == 0 and not win):
            y = _KDocAttn256.apply(q.contiguous(), k.contiguous(), v.contiguous(), doc_start)
            if head_gate is not None:
                y = self._gated(y, head_gate, 2)
            out = self.c_proj(y.reshape(b, t, c))
            return (out, v_proj) if self.emit_v else out
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if on_neuron_training:
            if win:
                y = _NkilibDocAttn.apply(q, k, v, doc_start, win)
            else:
                y = _NkilibDocAttn.apply(q, k, v, doc_start)
        elif doc_start is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=doc_mask(doc_start, t, win), enable_gqa=True, scale=1.0)
        elif win:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=window_causal_mask(t, win, q.device), enable_gqa=True,
                                               scale=1.0)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, scale=1.0)
        if head_gate is not None:
            y = self._gated(y, head_gate, 1)
        out = self.c_proj(y.transpose(1, 2).contiguous().view(b, t, c))
        return (out, v_proj) if self.emit_v else out
class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = Linear(config.n_embd, config.ffn_hidden, bias=False)
        self.c_proj = Linear(config.ffn_hidden, config.n_embd, bias=False)
        if MLP_PK and FP8_MLP:
            C, H = config.n_embd, config.ffn_hidden
            self.register_buffer("w1t8", torch.zeros(C, H, dtype=torch.uint8), persistent=False)
            self.register_buffer("w2t8", torch.zeros(H, C, dtype=torch.uint8), persistent=False)
            self.register_buffer("w1n8", torch.zeros(H, C, dtype=torch.uint8), persistent=False)
            self.register_buffer("w2n8", torch.zeros(C, H, dtype=torch.uint8), persistent=False)
            self.register_buffer("f8s", torch.zeros(128, 4, dtype=torch.float32), persistent=False)
        elif MLP_PK:
            C, H = config.n_embd, config.ffn_hidden
            self.register_buffer("w1p", torch.zeros(C, H, dtype=torch.bfloat16), persistent=False)
            self.register_buffer("w2p", torch.zeros(H, C, dtype=torch.bfloat16), persistent=False)
        self.register_buffer("mlp_ids", torch.arange(8 * config.sequence_len, dtype=torch.int32).view(-1, 1), persistent=False)
    def nf_kernel(self, x) -> bool:
        return self.training and x.device.type == "neuron" and MLP_PK and KERNELS.mlp and FP8_MLP
    def forward(self, x: torch.Tensor, kacc=None, prenorm=None) -> torch.Tensor:
        if prenorm is not None:
            if not self.nf_kernel(x):
                raise RuntimeError("--norm-fuse: a raw MLP input outside the FP8 MLP kernels (nf_kernel)")
            a1, a2 = kacc if kacc is not None else (None, None)
            return _KFusedReluSqMLPf8N.apply(x.to(COMPUTE_DTYPE), prenorm[0], self.c_fc.weight, self.c_proj.weight, self.w1t8,
                                             self.w2t8, self.w1n8, self.w2n8, self.f8s, a1, a2, self.mlp_ids,
                                             *_dw8up_sink(x, self.w1t8))
        if self.training and x.device.type == "neuron":
            if MLP_PK and KERNELS.mlp:
                a1, a2 = kacc if kacc is not None else (None, None)
                if FP8_MLP:
                    return _KFusedReluSqMLPf8.apply(x.to(COMPUTE_DTYPE), self.c_fc.weight, self.c_proj.weight, self.w1t8,
                                                    self.w2t8, self.w1n8, self.w2n8, self.f8s, a1, a2, self.mlp_ids)
                if _M1_ON:
                    return _KFusedReluSqMLPpkM1.apply(x.to(COMPUTE_DTYPE), self.c_fc.weight, self.c_proj.weight, self.w1p,
                                                      self.w2p, a1, a2, self.c_fc.wc, self.c_proj.wc, self.mlp_ids)
                return _KFusedReluSqMLPpk.apply(x.to(COMPUTE_DTYPE), self.c_fc.weight, self.c_proj.weight, self.w1p, self.w2p, a1, a2,
                                                self.mlp_ids)
            assert kacc is None, "--kacc needs the --mlp-pk MLP kernel"
            if _M1_ON:
                if KERNELS.mlp:
                    return _KFusedReluSqMLPM1.apply(x.to(COMPUTE_DTYPE), self.c_fc.weight, self.c_proj.weight, self.c_fc.wc,
                                                    self.c_proj.wc, self.mlp_ids)
                return _ReluSqMLPFnM1.apply(x.to(COMPUTE_DTYPE), self.c_fc.weight, self.c_proj.weight, self.c_fc.wc, self.c_proj.wc)
            if KERNELS.mlp:
                return _KFusedReluSqMLP.apply(x.to(COMPUTE_DTYPE), self.c_fc.weight, self.c_proj.weight, self.mlp_ids)
            return _ReluSqMLPFn.apply(x.to(COMPUTE_DTYPE), self.c_fc.weight, self.c_proj.weight)
        return self.c_proj(F.relu(self.c_fc(x)).square())
def _mlp_pack_lists(w1s, w2s, w1ps, w2ps):
    for w, p in zip(w1s, w1ps):
        p.copy_(w.t().to(torch.bfloat16))
    for w, p in zip(w2s, w2ps):
        p.copy_(w.t().to(torch.bfloat16))
_MLP_PACK = neuron_compile(_mlp_pack_lists)
def _attn_pack_lists(wqs, wks, wvs, wgs, ps, pns, wos, pos_):
    for wq, wk, wv, wg, p, pn in zip(wqs, wks, wvs, wgs, ps, pns):
        ws = [wq, wk, wv] if wg is None else [wq, wk, wv, F.pad(wg, (0, wq.shape[1] - wg.shape[1], 0, 256 - wg.shape[0]))]
        nat = torch.cat(ws, 0).to(torch.bfloat16)
        pn.copy_(nat)
        p.copy_(nat.t())
    for w, p in zip(wos, pos_):
        p.copy_(w.t().to(torch.bfloat16))
_ATTN_PACK = neuron_compile(_attn_pack_lists)
def _attn_pack_lists_m1(wqs, wks, wvs, wgs, ps, pns, wos, pos_):
    for wq, wk, wv, wg, p, pn in zip(wqs, wks, wvs, wgs, ps, pns):
        ws = [wq, wk, wv] if wg is None else [wq, wk, wv, F.pad(wg, (0, wq.shape[1] - wg.shape[1], 0, 256 - wg.shape[0])).to(wq.dtype)]
        nat = torch.cat(ws, 0).to(torch.bfloat16)
        pn.copy_(nat)
        p.copy_(nat.t())
    for w, p in zip(wos, pos_):
        p.copy_(w.t().to(torch.bfloat16))
_ATTN_PACK_M1 = neuron_compile(_attn_pack_lists_m1)
def _attn_pack_f8_lists(wqs, wks, wvs, wgs, ps, pns, gbs, scs, wos, pos_, pwns, ags=None, ag8s=None, agps=None):
    for wq, wk, wv, wg, p, pn, gb, sc, wo, po, pwn in zip(wqs, wks, wvs, wgs, ps, pns, gbs, scs, wos, pos_, pwns):
        wqb, wkb, wvb = wq.to(torch.bfloat16), wk.to(torch.bfloat16), wv.to(torch.bfloat16)
        aq = wqb.abs().amax().float().clamp_min(_F8A_TINY)
        ak = wkb.abs().amax().float().clamp_min(_F8A_TINY)
        av = wvb.abs().amax().float().clamp_min(_F8A_TINY)
        an = torch.maximum(torch.maximum(aq, ak), av)
        sq, sk, sv, sn = _F8A_Q / aq, _F8A_Q / ak, _F8A_Q / av, _F8A_Q / an
        qw, kw = wqb.shape[0], wkb.shape[0]
        cols = torch.cat([sq.view(1).expand(qw // 512), sk.view(1).expand(kw // 512), sv.view(1).expand(kw // 512)])
        nb = cols.shape[0]
        wob = wo.to(torch.bfloat16)
        ap_ = wob.abs().amax().float().clamp_min(_F8A_TINY)
        sp_ = _F8A_Q / ap_
        row = torch.cat([torch.stack([sq, aq / _F8A_Q, sk, ak / _F8A_Q, sv, av / _F8A_Q, sn, an / _F8A_Q]), cols,
                         cols.new_zeros(24 - 8 - nb), torch.stack([sp_, ap_ / _F8A_Q]), cols.new_zeros(_F8A_NS - 26)])
        sc.copy_(row.view(1, _F8A_NS).expand(sc.shape[0], _F8A_NS))
        if po.dtype == torch.uint8:
            spc = sp_.view(1, 1).expand(128, 1).contiguous()
            po.copy_(_KW_F8AQ[(2,)](wob.t().contiguous(), spc))
            pwn.copy_(_KW_F8AQ[(2,)](wob.contiguous(), spc))
        else:
            po.copy_(wob.t())
        nat = torch.cat([wqb, wkb, wvb], 0)
        qkw = nat.shape[0]
        if p.dtype == torch.uint8:
            p[:, :qkw].copy_(_KW_F8AQ[(2,)](nat.t().contiguous(), cols.view(1, nb).expand(128, nb).contiguous()))
        else:
            gp = [] if wg is None else [F.pad(wg, (0, nat.shape[1] - wg.shape[1], 0, 256 - wg.shape[0])).to(torch.bfloat16)]
            p.copy_(torch.cat([nat] + gp, 0).t())
        qn = _KW_F8AQ[(2,)](nat, sn.view(1, 1).expand(128, 1).contiguous())
        pn.copy_(torch.cat([qn, qn.new_zeros(pn.shape[0] - qkw, qn.shape[1])], 0) if pn.shape[0] > qkw else qn)
        if wg is not None:
            g = F.pad(wg, (0, 128 - wg.shape[1], 0, 128 - wg.shape[0])).to(torch.bfloat16)
            gb.copy_(torch.cat([g.t(), g], 1))
    for ag, a8, ap, sc, wg in zip(ags or (), ag8s or (), agps or (), scs, wgs):
        agb = ag.to(torch.bfloat16)
        aa = agb.abs().amax().float().clamp_min(_F8A_TINY)
        sg_ = _F8A_Q / aa
        sc[:, 26:28].copy_(torch.stack([sg_, aa / _F8A_Q]).view(1, 2).expand(sc.shape[0], 2))
        a8.copy_(_KW_F8AQ[(2,)](F.pad(agb, (0, a8.shape[1] - agb.shape[1])).contiguous(), sg_.view(1, 1).expand(128, 1).contiguous()))
        ap.copy_(F.pad(agb.t(), (0, 0, wg.shape[0], ap.shape[0] - wg.shape[0] - agb.shape[1])))
_ATTN_PACK_F8 = neuron_compile(_attn_pack_f8_lists)
_MLP_PACK_M1 = neuron_compile(_mlp_pack_lists)
def _mlp_pack_f8_lists(w1s, w2s, t1s, t2s, n1s, n2s, scs):
    for w1, w2, t1, t2, n1, n2, sc in zip(w1s, w2s, t1s, t2s, n1s, n2s, scs):
        w1b, w2b = w1.to(torch.bfloat16), w2.to(torch.bfloat16)
        a1 = w1b.abs().amax().float().clamp_min(_F8_TINY)
        a2 = w2b.abs().amax().float().clamp_min(_F8_TINY)
        s1, s2 = _F8_Q / a1, _F8_Q / a2
        sc.copy_(torch.stack([s1, a1 / _F8_Q, s2, a2 / _F8_Q]).view(1, 4).expand(sc.shape[0], 4))
        s1c = s1.view(1, 1).expand(128, 1).contiguous()
        s2c = s2.view(1, 1).expand(128, 1).contiguous()
        t1.copy_(_KW_F8Q[(2,)](w1b.t().contiguous(), s1c))
        t2.copy_(_KW_F8Q[(2,)](w2b.t().contiguous(), s2c))
        n1.copy_(_KW_F8Q[(2,)](w1b.contiguous(), s1c))
        n2.copy_(_KW_F8Q[(2,)](w2b.contiguous(), s2c))
_MLP_PACK_F8 = neuron_compile(_mlp_pack_f8_lists)
def _mlp_pack_f8_own_lists(masters):
    ts, ns, vals = [], [], []
    for m in masters:
        wb = m.to(torch.bfloat16)
        a = wb.abs().amax().float().clamp_min(_F8_TINY)
        s_ = _F8_Q / a
        vals += [s_, a / _F8_Q]
        sc = s_.view(1, 1).expand(128, 1).contiguous()
        ts.append(_KW_F8Q[(2,)](wb.t().contiguous(), sc))
        ns.append(_KW_F8Q[(2,)](wb.contiguous(), sc))
    return ts, ns, torch.stack(vals)
_F8_OWN_PACK = neuron_compile(_mlp_pack_f8_own_lists)
def _f8_scales_lists(all_, idx, scs):
    v = all_[idx]
    for i, sc in enumerate(scs):
        sc.copy_(v[i].view(1, 4).expand(sc.shape[0], 4))
_F8_SCALES = neuron_compile(_f8_scales_lists)
@torch.no_grad()
def attn_pack(model) -> None:
    ats = [blk.attn for blk in model.transformer.h]
    if FP8_ATTN:
        _ATTN_PACK_F8([a.c_q.wc for a in ats] if _M1_ON else [a.c_q.weight.detach() for a in ats],
                      [a.c_k.wc for a in ats] if _M1_ON else [a.c_k.weight.detach() for a in ats],
                      [a.c_v.wc for a in ats] if _M1_ON else [a.c_v.weight.detach() for a in ats],
                      [None if a.ve_gate is None else a.ve_gate.weight.detach() for a in ats], [a.wqkvp for a in ats],
                      [a.wqkvn for a in ats], [a.ap_gb for a in ats], [a.ap_f8s for a in ats],
                      [a.c_proj.wc for a in ats] if _M1_ON else [a.c_proj.weight.detach() for a in ats], [a.wpp for a in ats],
                      [a.ap_wpn8 for a in ats], *(([a.attn_gate.detach() for a in ats], [a.ap_ag8 for a in ats], [a.ap_agp for a in ats])
                                                  if hasattr(ats[0], "ap_ag8") and ats[0].attn_gate is not None else ()))
        return
    if _M1_ON:
        _ATTN_PACK_M1([a.c_q.wc for a in ats], [a.c_k.wc for a in ats], [a.c_v.wc for a in ats],
                      [None if a.ve_gate is None else a.ve_gate.weight.detach() for a in ats], [a.wqkvp for a in ats],
                      [a.wqkvn for a in ats], [a.c_proj.wc for a in ats], [a.wpp for a in ats])
        return
    _ATTN_PACK([a.c_q.weight.detach() for a in ats], [a.c_k.weight.detach() for a in ats], [a.c_v.weight.detach() for a in ats],
               [None if a.ve_gate is None else a.ve_gate.weight.detach() for a in ats], [a.wqkvp for a in ats], [a.wqkvn for a in ats],
               [a.c_proj.weight.detach() for a in ats], [a.wpp for a in ats])
def attn_pack_check(model, n: int) -> None:
    for i in (0, 1):
        a = model.transformer.h[i].attn
        val = (lambda m: m.wc.float()) if _M1_ON else (lambda m: m.weight)
        ws = [val(a.c_q), val(a.c_k), val(a.c_v)]
        if a.ve_gate is not None:
            g = a.ve_gate.weight
            ws.append(F.pad(g, (0, ws[0].shape[1] - g.shape[1], 0, 256 - g.shape[0])))
        ref = torch.cat(ws, 0).t().to(torch.bfloat16).float().cpu()
        got = a.wqkvp.float().cpu()
        gotn = a.wqkvn.float().cpu().t()
        print(f"AP_DEBUG pack {n} block {i}: max |pack - fresh| {(got - ref).abs().max().item():.3e} natural {(gotn - ref).abs().max().item():.3e} "
              f"|fresh| {ref.abs().max().item():.3e}", flush=True)
@torch.no_grad()
def mlp_pack(model) -> None:
    if _F8_OWN_ON[0]:
        return
    mlps = [blk.mlp for blk in model.transformer.h]
    if FP8_MLP:
        _MLP_PACK_F8([m.c_fc.wc for m in mlps] if _M1_ON else [m.c_fc.weight.detach() for m in mlps],
                     [m.c_proj.wc for m in mlps] if _M1_ON else [m.c_proj.weight.detach() for m in mlps],
                     [m.w1t8 for m in mlps], [m.w2t8 for m in mlps], [m.w1n8 for m in mlps], [m.w2n8 for m in mlps],
                     [m.f8s for m in mlps])
        return
    if _M1_ON:
        _MLP_PACK_M1([m.c_fc.wc for m in mlps], [m.c_proj.wc for m in mlps], [m.w1p for m in mlps], [m.w2p for m in mlps])
        return
    _MLP_PACK([m.c_fc.weight.detach() for m in mlps], [m.c_proj.weight.detach() for m in mlps],
              [m.w1p for m in mlps], [m.w2p for m in mlps])
class _EngramMixFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, e, w_k, w_v):
        ec = e.to(dtype=COMPUTE_DTYPE)
        k = F.linear(ec, w_k.to(dtype=COMPUTE_DTYPE), None)
        v = F.linear(ec, w_v.to(dtype=COMPUTE_DTYPE), None)
        gate = torch.sigmoid((norm(x).float() * norm(k).float()).sum(-1, keepdim=True) * x.shape[-1] ** -0.5)
        ctx.save_for_backward(x, e, w_k, w_v)
        return gate.to(v.dtype) * v
    @staticmethod
    def _rms_grad(t, dy):
        tf = t.float()
        r = torch.rsqrt(tf.pow(2).mean(-1, keepdim=True).add(torch.finfo(torch.float32).eps))
        dr = (dy * tf).sum(-1, keepdim=True)
        ds = -0.5 * dr * r.pow(3)
        dsq = ds.expand(tf.shape) / tf.shape[-1]
        return (dy * r + dsq * (2.0 * tf)).to(t.dtype)
    @staticmethod
    def backward(ctx, dout):
        x, e, w_k, w_v = ctx.saved_tensors
        ec = e.to(dtype=COMPUTE_DTYPE)
        wkc, wvc = w_k.to(dtype=COMPUTE_DTYPE), w_v.to(dtype=COMPUTE_DTYPE)
        k = F.linear(ec, wkc, None)
        v = F.linear(ec, wvc, None)
        s = x.shape[-1] ** -0.5
        a, b = norm(x).float(), norm(k).float()
        gate = torch.sigmoid((a * b).sum(-1, keepdim=True) * s)
        gc = gate.to(v.dtype)
        dv = dout * gc
        dz = ((dout * v).sum(-1, keepdim=True).float() * (1 - gate) * gate) * s
        dx = _EngramMixFn._rms_grad(x, (dz * b).to(x.dtype).float())
        dk = _EngramMixFn._rms_grad(k, (dz * a).to(k.dtype).float())
        de = (dk.matmul(wkc) + dv.matmul(wvc)).to(e.dtype)
        e2 = ec.reshape(-1, ec.shape[-1])
        dwk = e2.t().matmul(dk.reshape(-1, dk.shape[-1])).t().to(w_k.dtype)
        dwv = e2.t().matmul(dv.reshape(-1, dv.shape[-1])).t().to(w_v.dtype)
        return dx, de, dwk, dwv
_F_ENGRAM, _B_ENGRAM = _EngramMixFn.forward, _EngramMixFn.backward
class _EngramMixFnM1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, e, w_k, w_v, wkc, wvc):
        return _F_ENGRAM(ctx, x, e, wkc, wvc)
    @staticmethod
    def backward(ctx, dout):
        return (*_B_ENGRAM(ctx, dout), None, None)
class EngramMix(nn.Module):
    def __init__(self, d_mem: int, d_model: int, n_ch: int = 1, ctx_gate: str = "off"):
        super().__init__()
        self.w_k = Linear(d_mem, d_model, bias=False)
        self.w_v = Linear(d_mem, d_model, bias=False)
        if ctx_gate not in ("off", "ctx", "static") or d_mem % n_ch:
            raise ValueError(f"EngramMix: ctx_gate {ctx_gate!r} (off / ctx / static), d_mem {d_mem} over {n_ch} channels")
        self.n_ch, self.ctx_gate = n_ch, ctx_gate
        if ctx_gate == "ctx":
            self.ctx_w = nn.Parameter(torch.zeros(d_model, n_ch))
        elif ctx_gate == "static":
            self.ctx_s = nn.Parameter(torch.zeros(n_ch))
    def gate_params(self) -> list:
        return [self.ctx_w] if self.ctx_gate == "ctx" else [self.ctx_s] if self.ctx_gate == "static" else []
    def _gated_rows(self, x, e):
        if self.ctx_gate == "ctx":
            z = torch.matmul(norm(x).to(dtype=COMPUTE_DTYPE), self.ctx_w.to(dtype=COMPUTE_DTYPE))
            g = (1.0 + torch.tanh(z.float())).unsqueeze(-1)
        else:
            g = (1.0 + torch.tanh(self.ctx_s.float())).unsqueeze(-1)
        ef = e.float().reshape(*e.shape[:-1], self.n_ch, e.shape[-1] // self.n_ch) * g
        return ef.reshape(e.shape).to(dtype=e.dtype)
    def forward(self, x, e):
        if self.ctx_gate != "off":
            e = self._gated_rows(x, e)
        if ENGRAM_LOWMEM and torch.is_grad_enabled():
            if _M1_ON and getattr(self.w_k, "wc", None) is not None:
                return _EngramMixFnM1.apply(x, e, self.w_k.weight, self.w_v.weight, self.w_k.wc, self.w_v.wc)
            return _EngramMixFn.apply(x, e, self.w_k.weight, self.w_v.weight)
        k, v = self.w_k(e), self.w_v(e)
        gate = torch.sigmoid((norm(x).float() * norm(k).float()).sum(-1, keepdim=True) * x.shape[-1] ** -0.5)
        return gate.to(v.dtype) * v
BLOCK_GROUP = int(os.environ.get("R2_BLOCK_GROUP", "2"))
def _bgroup_plan(n_layer: int, cache_layer: int, k: int) -> list:
    cuts = [(0, cache_layer + 1), (cache_layer + 1, n_layer)] if 0 <= cache_layer < n_layer - 1 else [(0, n_layer)]
    return [tuple(range(a0, min(a0 + k, b))) for a, b in cuts for a0 in range(a, b, k)]
class _BGroup(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
    def forward(self, x, cos, sin, doc_start, kshift, args):
        for blk, (x0_i, ve, src, bg, ka) in zip(self.blocks, args):
            if ka is None:
                x = blk.forward(x, x0_i, cos, sin, ve, src, doc_start, kshift, bg)
            else:
                x = blk.forward(x, x0_i, cos, sin, ve, src, doc_start, kshift, bg, kacc=ka)
        return x
class Block(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)
        self.engram = None
        self.bigram_last = config.bigram_last
        if config.engram and config.bigram_buckets and layer_idx in (config.bigram_layers or range(config.n_layer)):
            rng = torch.random.get_rng_state()
            self.engram = EngramMix(config.bigram_dim * len(ngram_orders(config)), config.n_embd, len(ngram_orders(config)),
                                    config.engram_ctx_gate)
            torch.random.set_rng_state(rng)
        self.resid_lambda = nn.Parameter(torch.ones(1))
        self.x0_lambda = nn.Parameter(torch.zeros(1))
        self.gate_resid = config.attn_gate and config.attn_gate_resid
        self.v1_lambda = nn.Parameter(torch.zeros(1)) if (config.value_residual and layer_idx > 0) else None
        self.mlp_norm_gain = nn.Parameter(torch.ones(config.n_embd)) if config.rmsnorm_gain else None
    def forward(self, x, x0, cos, sin, ve=None, attn_source=None, doc_start=None, kshift=None, bigram=None, v_first=None, kacc=None):
        x = self.resid_lambda.to(dtype=x.dtype) * x + self.x0_lambda.to(dtype=x0.dtype) * x0
        if bigram is not None and self.engram is not None:
            x = x + self.engram(x, bigram)
        elif bigram is not None:
            rows, lam = bigram[0], bigram[1]
            wide = bigram[2] if len(bigram) > 2 else None
            if wide is not None:
                x = x + lam.to(dtype=x.dtype) * wide
            else:
                xb = lam.to(dtype=x.dtype) * rows
                if xb.shape[-1] != x.shape[-1]:
                    n_pad = x.shape[-1] - xb.shape[-1]
                    xb = F.pad(xb, (n_pad, 0) if self.bigram_last else (0, n_pad))
                x = x + xb
        attn_x = x if attn_source is None else attn_source
        gate_x = norm(x) if (self.gate_resid and attn_source is not None) else None
        assert kacc is None or not self.attn.emit_v, "--kacc: no value-residual block 0"
        kp = None if kacc is None else kacc[2]
        kw_ = None if kacc is None else kacc[3]
        if self.attn.emit_v:
            a, v1 = self.attn(norm(attn_x), cos, sin, ve, doc_start, kshift, gate_x=gate_x)
            x = x + a
            return x + self.mlp(norm(x) if self.mlp_norm_gain is None else _RmsGainFn.apply(x, self.mlp_norm_gain)), v1
        if NORM_FUSE_ATTN and self.training:
            return self._forward_nf(x, attn_x, cos, sin, ve, doc_start, kshift, v_first, gate_x, kp, kw_, kacc)
        if v_first is not None and self.v1_lambda is not None:
            x = x + self.attn(norm(attn_x), cos, sin, ve, doc_start, kshift, v_first, self.v1_lambda, gate_x=gate_x, kacc_p=kp, kacc_w=kw_)
        else:
            x = x + self.attn(norm(attn_x), cos, sin, ve, doc_start, kshift, gate_x=gate_x, kacc_p=kp, kacc_w=kw_)
        if NORM_FUSE_MLP and self.training and self.mlp.nf_kernel(x):
            return x + self.mlp(x, None if kacc is None else kacc[:2], prenorm=(self.mlp_norm_gain,))
        h = norm(x) if self.mlp_norm_gain is None else _RmsGainFn.apply(x, self.mlp_norm_gain)
        return x + self.mlp(h, None if kacc is None else kacc[:2])
    def _forward_nf(self, x, attn_x, cos, sin, ve, doc_start, kshift, v_first, gate_x, kp, kw_, kacc):
        pa = self.attn.nf_kernel(attn_x, doc_start, gate_x, v_first)
        xa = attn_x if pa else norm(attn_x)
        if v_first is not None and self.v1_lambda is not None:
            x = x + self.attn(xa, cos, sin, ve, doc_start, kshift, v_first, self.v1_lambda, gate_x=gate_x, kacc_p=kp, kacc_w=kw_,
                              prenorm=pa)
        else:
            x = x + self.attn(xa, cos, sin, ve, doc_start, kshift, gate_x=gate_x, kacc_p=kp, kacc_w=kw_, prenorm=pa)
        if NORM_FUSE_MLP and self.training and self.mlp.nf_kernel(x):
            return x + self.mlp(x, None if kacc is None else kacc[:2], prenorm=(self.mlp_norm_gain,))
        h = norm(x) if self.mlp_norm_gain is None else _RmsGainFn.apply(x, self.mlp_norm_gain)
        return x + self.mlp(h, None if kacc is None else kacc[:2])
class HostEmbedding(nn.Embedding):
    def _apply(self, fn, recurse=True):
        return self
def table_q8_pack(t: torch.Tensor, chunk: int = 1 << 23) -> torch.Tensor:
    R, D = t.shape
    out = torch.empty((R, D + 4), dtype=torch.int8)
    n0 = torch.get_num_threads()
    torch.set_num_threads(max(n0, min(96, os.cpu_count() or 1)))
    try:
        for i in range(0, R, chunk):
            r8 = t[i:i + chunk].float()
            s8 = r8.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
            out[i:i + chunk, :D] = torch.round(r8 / s8).clamp(-127, 127).to(torch.int8)
            out[i:i + chunk, D:] = s8.view(torch.int8)
    finally:
        torch.set_num_threads(n0)
    return out
def table_q8_unpack(p: torch.Tensor, dtype) -> torch.Tensor:
    D = p.shape[-1] - 4
    return (p[..., :D].float() * p[..., D:].contiguous().view(torch.float32)).to(dtype)
class GPT(nn.Module):
    def __init__(self, config: GPTConfig, table_rows: int | None = None, table_device=None):
        super().__init__()
        if config.ngram_head and not config.bigram_buckets:
            raise ValueError("ngram_head needs the n-gram table (bigram_buckets > 0)")
        if config.ngram_head_only and not config.ngram_head:
            raise ValueError("ngram_head_only needs ngram_head")
        if config.ngram_head_only and config.engram:
            raise ValueError("ngram_head_only keeps the rows out of the residual: no engram")
        if config.bigram_buckets:
            check_ngram_table(ngram_orders(config), ngram_buckets(config))
        elif config.ngram_orders or config.ngram_buckets:
            raise ValueError("ngram_orders / ngram_buckets need the n-gram table (bigram_buckets > 0)")
        self.config = config
        self.table_sharded = table_rows is not None
        self.table_sparse = False
        vocab = padded_vocab(config.vocab_size)
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(vocab, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.d_mem = config.bigram_dim * len(ngram_orders(config)) if config.ngram_head else 0
        self.lm_head = Linear(config.n_embd, vocab, bias=False)
        if self.d_mem:
            self.lm_head.in_features = config.n_embd + self.d_mem
            self.lm_head.weight = nn.Parameter(F.pad(self.lm_head.weight.detach(), (0, self.d_mem)))
            self.head_lambda = nn.Parameter(torch.ones(1))
        head_dim = config.n_embd // config.n_head
        ve_layers = [i for i in range(config.n_layer) if i in tuple(config.ve_layers)]
        n_tab = config.ve_tables if config.ve_tables > 0 else len(ve_layers)
        self.ve_owner = {str(l): str(ve_layers[j % n_tab]) for j, l in enumerate(ve_layers)}
        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(vocab, config.n_kv_head * head_dim) for i in ve_layers[:n_tab]})
        if config.bigram_buckets:
            rows = ngram_rows(config) if table_rows is None else table_rows
            self.bigram_embed = nn.Embedding(rows, config.bigram_dim, device=table_device)
            self.bigram_at = () if config.ngram_head_only else (tuple(config.bigram_layers) or tuple(range(config.n_layer)))
            self.bigram_lambdas = nn.ParameterList([] if config.engram else [nn.Parameter(torch.full((1,), 0.1)) for _ in self.bigram_at])
            if config.bigram_sign:
                gen = torch.Generator().manual_seed(360)
                pool = torch.randint(0, 2, (SIGN_POOL, config.bigram_dim), generator=gen) * 2 - 1
                self.register_buffer("bigram_sign_pool", pool.to(torch.bfloat16))
            if config.ngram_canon:
                self.register_buffer("ngram_canon", torch.arange(config.vocab_size, dtype=torch.int32))
        if config.smear:
            self.smear_gate = Linear(VE_GATE_CHANNELS, 1, bias=False)
            self.smear_lambda = nn.Parameter(torch.zeros(1))
        if config.backout:
            if not 0 <= config.cache_layer < config.n_layer:
                raise ValueError("--backout reads the CACHE3 cache (block cache_layer's output): needs 0 <= cache_layer < n_layer")
            self.backout_lambda = nn.Parameter(torch.full((1,), BACKOUT_INIT))
        if config.rmsnorm_gain:
            self.final_norm_gain = nn.Parameter(torch.ones(config.n_embd))
        if config.smear or config.key_offset:
            self.register_buffer("shift_mat", torch.diag(torch.ones(config.sequence_len - 1), -1).to(torch.bfloat16), persistent=False)
        cos, sin = self._rotary(config.sequence_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
    def _rotary(self, seq_len: int, head_dim: int, base: int = 100000):
        device = self.transformer.wte.weight.device
        inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
        table = torch.outer(torch.arange(seq_len, dtype=torch.float32, device=device), inv_freq)
        return table.cos().to(COMPUTE_DTYPE)[None, :, None, :], table.sin().to(COMPUTE_DTYPE)[None, :, None, :]
    @torch.no_grad()
    def init_weights(self) -> None:
        cfg = self.config
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        if self.d_mem:
            w = torch.empty(self.lm_head.weight.shape[0], cfg.n_embd, device=self.lm_head.weight.device)
            torch.nn.init.normal_(w, mean=0.0, std=0.001)
            self.lm_head.weight[:, :cfg.n_embd].copy_(w)
            if cfg.ngram_head_only:
                gen = torch.Generator().manual_seed(torch.initial_seed() + 25002)
                torch.nn.init.normal_(self.lm_head.weight[:, cfg.n_embd:], mean=0.0, std=0.001, generator=gen)
            else:
                self.lm_head.weight[:, cfg.n_embd:].zero_()
            self.head_lambda.fill_(1.0)
        else:
            torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        s = math.sqrt(3.0) * cfg.n_embd ** -0.5
        ve_gen = torch.Generator().manual_seed(torch.initial_seed() + 25001)
        eng_gen = torch.Generator().manual_seed(torch.initial_seed() + 25003)
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -0.4 * s, 0.4 * s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
            if block.attn.ve_gate is not None:
                torch.nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02, generator=ve_gen)
            if block.attn.attn_gate is not None:
                torch.nn.init.zeros_(block.attn.attn_gate)
            block.resid_lambda.fill_(1.0)
            block.x0_lambda.fill_(0.05)
            if block.v1_lambda is not None:
                block.v1_lambda.fill_(0.0)
            if block.engram is not None:
                se = math.sqrt(3.0) * block.engram.w_k.weight.shape[1] ** -0.5
                torch.nn.init.uniform_(block.engram.w_k.weight, -se, se, generator=eng_gen)
                torch.nn.init.uniform_(block.engram.w_v.weight, -se, se, generator=eng_gen)
                for p in block.engram.gate_params():
                    torch.nn.init.zeros_(p)
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s, generator=ve_gen)
        if cfg.bigram_buckets:
            torch.nn.init.zeros_(self.bigram_embed.weight)
            for lam in self.bigram_lambdas:
                lam.fill_(0.1)
        if cfg.smear:
            torch.nn.init.zeros_(self.smear_gate.weight)
            self.smear_lambda.fill_(0.0)
        if cfg.backout:
            self.backout_lambda.fill_(BACKOUT_INIT)
        if cfg.rmsnorm_gain:
            self.final_norm_gain.fill_(1.0)
            for block in self.transformer.h:
                block.mlp_norm_gain.fill_(1.0)
        cos, sin = self._rotary(cfg.sequence_len, cfg.n_embd // cfg.n_head)
        self.cos.copy_(cos)
        self.sin.copy_(sin)
    def estimate_flops(self) -> int:
        dense = sum(p.numel() for n, p in self.named_parameters() if p.ndim == 2 and "embed" not in n and "wte" not in n)
        cfg = self.config
        attn = 6 * cfg.n_layer * cfg.n_embd * cfg.sequence_len
        return 6 * dense + attn
    def setup_optimizer(self) -> "MuonAdamW":
        cfg = self.config
        matrix_params, resid, x0s, attn_gates, v1s = [], [], [], [], []
        eg_gates = []
        for block in self.transformer.h:
            resid.append(block.resid_lambda)
            x0s.append(block.x0_lambda)
            if block.v1_lambda is not None:
                v1s.append(block.v1_lambda)
            gate_w = block.attn.attn_gate
            if gate_w is not None:
                attn_gates.append(gate_w)
            matrix_params.extend(p for p in block.attn.parameters() if p is not gate_w)
            matrix_params.extend(block.mlp.parameters())
            if block.engram is not None:
                eg_g = block.engram.gate_params()
                eg_gates.extend(eg_g)
                matrix_params.extend(p for p in block.engram.parameters() if not any(p is q for q in eg_g))
        scale = (cfg.n_embd / 768) ** -0.5
        groups = [
            dict(kind="adamw", params=list(self.transformer.wte.parameters()), lr=EMBEDDING_LR * scale, betas=(0.8, 0.995), weight_decay=0.001),
            dict(kind="adamw", params=list(self.lm_head.parameters()), lr=UNEMBEDDING_LR * scale, betas=(0.8, 0.96), weight_decay=0.01),
            dict(kind="adamw", params=resid, lr=0.005, betas=(0.8, 0.95), weight_decay=0.0),
            dict(kind="adamw", params=x0s, lr=0.5, betas=(0.96, 0.95), weight_decay=0.0),
        ]
        if v1s:
            groups.append(dict(kind="adamw", params=v1s, lr=VALUE_RESIDUAL_LR, betas=(0.8, 0.95), weight_decay=0.0))
        if cfg.smear:
            groups.append(dict(kind="adamw", params=[self.smear_lambda, self.smear_gate.weight], lr=0.04, betas=(0.8, 0.95), weight_decay=0.0))
        if attn_gates:
            gate_lr = ATTN_GATE_LR if ATTN_GATE_LR >= 0 else 0.04 * math.sqrt(VE_GATE_CHANNELS / cfg.n_embd)
            groups.append(dict(kind="adamw", params=attn_gates, lr=gate_lr, betas=(0.8, 0.95), weight_decay=0.0,
                               replicate=True))
        if eg_gates:
            eg_lr = (ENGRAM_CTX_GATE_LR if ENGRAM_CTX_GATE_LR >= 0 else
                     0.04 if cfg.engram_ctx_gate == "static" else 0.04 * math.sqrt(VE_GATE_CHANNELS / cfg.n_embd))
            groups.append(dict(kind="adamw", params=eg_gates, lr=eg_lr, betas=(0.8, 0.95), weight_decay=0.0, replicate=True))
        if len(self.value_embeds):
            groups.append(dict(kind="adamw", params=list(self.value_embeds.parameters()), lr=EMBEDDING_LR * scale * 0.5, betas=(0.8, 0.995), weight_decay=0.01))
        if cfg.bigram_buckets:
            table_group = dict(kind="adamw", params=[self.bigram_embed.weight], lr=EMBEDDING_LR * scale * BIGRAM_LR_MULT, betas=(0.8, 0.995), weight_decay=BIGRAM_WD,
                               local=self.table_sharded)
            if self.table_sparse:
                table_group["sparse"] = True
            groups.append(table_group)
            scalars = list(self.bigram_lambdas) + ([self.head_lambda] if self.d_mem else [])
            if scalars:
                groups.append(dict(kind="adamw", params=scalars, lr=0.5, betas=(0.96, 0.95), weight_decay=0.0))
        if cfg.backout:
            groups.append(dict(kind="adamw", params=[self.backout_lambda], lr=BACKOUT_LR, betas=(0.8, 0.95), weight_decay=0.0))
        if cfg.rmsnorm_gain:
            rg = next(g for g in groups if any(p is self.transformer.h[0].resid_lambda for p in g["params"]))
            rg["params"] = rg["params"] + [b.mlp_norm_gain for b in self.transformer.h] + [self.final_norm_gain]
            rg["replicate"] = True
        grouped = [p for g in groups for p in g["params"]] + matrix_params
        assert len(grouped) == len(list(self.parameters())) and len({id(p) for p in grouped}) == len(grouped)
        eng = {id(p) for block in self.transformer.h if block.engram is not None for p in block.engram.parameters()}
        for shape in sorted({tuple(p.shape) for p in matrix_params}):
            params = [p for p in matrix_params if tuple(p.shape) == shape]
            group = dict(kind="muon", params=params, lr=MATRIX_LR, momentum=MOMENTUM_FINAL, weight_decay=WEIGHT_DECAY)
            if ENGRAM_MUON_REPLICATED and all(id(p) in eng for p in params):
                group["replicate"] = True
            groups.append(group)
        opt = MuonAdamW(groups)
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
        return opt
    def compile_parts(self, backend: str, n_shapes: int = 1) -> None:
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, (3 + n_shapes) * len(self.transformer.h))
        self._stem = torch.compile(self._stem, backend=backend, dynamic=False)
        self._tail = torch.compile(self._tail, backend=backend, dynamic=False)
        for block in self.transformer.h:
            block.compile(backend=backend, dynamic=False)
        if BLOCK_GROUP > 1:
            plan = _bgroup_plan(len(self.transformer.h), self.config.cache_layer, BLOCK_GROUP)
            fns = [torch.compile(_BGroup([self.transformer.h[i] for i in g]), backend=backend, dynamic=False) for g in plan]
            object.__setattr__(self, "_bgroup_plan", plan)
            object.__setattr__(self, "_bgroup_fns", fns)
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, (3 + n_shapes) * (len(self.transformer.h) + len(plan)))
            print0(f"block-group: {BLOCK_GROUP} blocks per compiled training graph, {len(plan)} groups {plan}")
    def forward(self, idx, targets=None, doc_start=None, emb=None, bigram=None, bemb=None, bsink=None, brows=None, kacc=None,
                esink=None):
        cfg = self.config
        _b, t = idx.shape
        assert t <= cfg.sequence_len
        if doc_start is None:
            doc_start = doc_starts(idx, cfg.bos_id) if cfg.doc_mask else torch.zeros(idx.shape, dtype=torch.float32, device=idx.device)
        x, x0, x0b, ves, hrows = (self._stem(idx, emb, bigram, bemb, bsink, brows) if esink is None else
                                  self._stem(idx, emb, bigram, bemb, bsink, brows, esink))
        cos, sin = self.cos[:, :t], self.sin[:, :t]
        kshift = self.shift_mat if cfg.key_offset else None
        cache = None
        v1 = None
        x0b_wide = None
        if x0b is not None and not cfg.engram and x0b.shape[-1] != x.shape[-1]:
            n_pad = x.shape[-1] - x0b.shape[-1]
            x0b_wide = F.pad(x0b, (n_pad, 0) if cfg.bigram_last else (0, n_pad))
        sh = None
        if SHSUM and self.training and torch.is_grad_enabled() and x.device.type in _SHSUM_DEVICES:
            assert not cfg.value_residual and hrows is None and x0 is x
            sh = {"T": x, "wide": x0b_wide if x0b_wide is not None else x0b, "ves": ves, "x0": [], "w": [], "w_late": [],
                  "c": [], "cache": None, "cin": None, "nl": 0}
            x = x.detach().requires_grad_(True)
            sh["xin"] = x
            ves = {k: v.detach().requires_grad_(True) for k, v in ves.items()}
            sh["ve_leaves"] = ves
            sh["ve_uses"] = []
        bgf = self.__dict__.get("_bgroup_fns") if (BLOCK_GROUP > 1 and self.training and torch.is_grad_enabled()
                                                   and x.device.type == "neuron") else None
        if bgf is not None:
            assert not cfg.value_residual, "mk_bgroup: value_residual is not grouped"
            bgp, bgq, bgi = self.__dict__["_bgroup_plan"], [], 0
        for i, block in enumerate(self.transformer.h):
            key = self.ve_owner.get(str(i))
            late = cfg.cache_layer >= 0 and i > cfg.cache_layer
            attn_source = cache if (late and not 0 <= cfg.cache3_fresh_from <= i) else None
            bg = None
            if x0b is not None and i in self.bigram_at:
                bg = x0b if cfg.engram else (x0b, self.bigram_lambdas[self.bigram_at.index(i)], x0b_wide)
            ve = None if key is None else ves[key]
            if sh is not None and ve is not None:
                ve = ve.detach().requires_grad_(True)
                sh["ve_uses"].append((key, ve))
            x0_i = x0
            if sh is not None:
                x0_i = sh["T"].detach().requires_grad_(True)
                sh["x0"].append(x0_i)
                sh["nl"] += int(late)
                if bg is not None:
                    w_i = sh["wide"].detach().requires_grad_(True)
                    sh["w"].append(w_i)
                    sh["w_late"].append(cfg.cache_layer >= 0 and i > cfg.cache_layer)
                    if cfg.engram:
                        bg = w_i
                    elif x0b_wide is not None:
                        bg = (x0b.detach(), bg[1], w_i)
                    else:
                        bg = (w_i, bg[1], None)
                if attn_source is not None:
                    attn_source = attn_source.detach().requires_grad_(True)
                    sh["c"].append(attn_source)
            kk = {} if kacc is None else {"kacc": kacc[i]}
            if bgf is not None:
                bgq.append((x0_i, ve, attn_source, bg, kk.get("kacc")))
                if len(bgq) == len(bgp[bgi]):
                    x = bgf[bgi](x, cos, sin, doc_start, kshift, bgq)
                    bgq, bgi = [], bgi + 1
            elif cfg.value_residual and i == 0:
                x, v1 = block(x, x0_i, cos, sin, ve, attn_source, doc_start, kshift, bg, **kk)
            elif v1 is not None:
                x = block(x, x0_i, cos, sin, ve, attn_source, doc_start, kshift, bg, v1, **kk)
            else:
                x = block(x, x0_i, cos, sin, ve, attn_source, doc_start, kshift, bg, **kk)
            if i == cfg.cache_layer:
                cache = x
                if sh is not None:
                    sh["cache"] = x
                    x = x.detach().requires_grad_(True)
                    sh["cin"] = x
        if sh is not None:
            self._shsum = sh
        if cfg.backout:
            xb = cache
            if sh is not None:
                xb = sh["bo"] = cache.detach().requires_grad_(True)
            return self._tail(x, targets, hrows, xb, **_lm_hacc(self, targets))
        return self._tail(x, targets, hrows, **_lm_hacc(self, targets))
    def _stem(self, idx, emb=None, bigram=None, bemb=None, bsink=None, brows=None, esink=None):
        cfg = self.config
        t = idx.shape[1]
        training = self.training and torch.is_grad_enabled()
        ve_keys = sorted(self.value_embeds.keys(), key=int)
        tables = [self.transformer.wte.weight, *[self.value_embeds[k].weight for k in ve_keys]]
        if _M1_ON:
            copies = [self.transformer.wte.wc, *[self.value_embeds[k].wc for k in ve_keys]]
            if training and esink is not None:
                embs = _EmbSinkFn.apply(esink, idx, *copies)
            elif training and emb is not None and idx.device.type == "neuron" and KERNELS.embed:
                embs = _KSortedEmbedFnM1.apply(idx, *emb, len(tables), *tables, *copies)
            elif training:
                embs = _OneHotEmbedFnM1.apply(idx, len(tables), *tables, *copies)
            else:
                embs = [F.embedding(idx, w) for w in copies]
        elif training and esink is not None:
            embs = _EmbSinkFn.apply(esink, idx, *[w.detach() for w in tables])
        elif training and emb is not None and idx.device.type == "neuron" and KERNELS.embed:
            embs = _KSortedEmbedFn.apply(idx, *emb, *tables)
        elif training:
            embs = _OneHotEmbedFn.apply(idx, *tables)
        else:
            embs = [F.embedding(idx, w) for w in tables]
        x = embs[0].to(COMPUTE_DTYPE)
        ves = {k: e.to(COMPUTE_DTYPE) for k, e in zip(ve_keys, embs[1:])}
        x = norm(x)
        if cfg.smear:
            shift = self.shift_mat[:t, :t].to(x.dtype)
            prev = torch.stack([torch.matmul(shift, x[i]) for i in range(x.shape[0])])
            sw = self.smear_gate.weight
            g = torch.sigmoid(F.linear(x.to(dtype=COMPUTE_DTYPE), F.pad(sw, (0, x.shape[-1] - sw.shape[1])).to(dtype=COMPUTE_DTYPE)))
            x = x + (self.smear_lambda.to(x.dtype) * g.to(x.dtype)) * prev
        x0 = x
        x0b = None
        hrows = None
        if cfg.bigram_buckets:
            weight = self.bigram_embed.weight
            host = weight.device != idx.device
            if bigram is not None:
                bids, bsg = bigram
            else:
                bids, bsg = ngram_ids_for(idx.cpu() if host else idx, cfg, self.ngram_canon if cfg.ngram_canon else None)
            if brows is not None:
                rows = brows.to(COMPUTE_DTYPE) + bsink
            elif weight.dtype == torch.int8:
                rows = table_q8_unpack(weight.index_select(0, bids.reshape(-1).to(weight.device)).view(*bids.shape, weight.shape[1]),
                                       COMPUTE_DTYPE).to(device=idx.device)
                bsg = bsg.to(idx.device)
            elif host:
                rows = F.embedding(bids.to(weight.device), weight).to(device=idx.device, dtype=COMPUTE_DTYPE)
                bsg = bsg.to(idx.device)
            elif bsink is not None:
                if KERNELS.table and idx.device.type == "neuron":
                    rows = _KW_GAT[(1,)](weight.detach(), bids.reshape(-1).contiguous()).view(*bids.shape, weight.shape[1])
                else:
                    rows = F.embedding(bids, weight.detach())
                rows = rows.to(COMPUTE_DTYPE) + bsink
            elif training and bemb is not None and idx.device.type == "neuron" and KERNELS.embed:
                rows = _KSortedEmbedFn.apply(bids, *bemb, weight)[0].to(COMPUTE_DTYPE)
            else:
                rows = F.embedding(bids, weight).to(COMPUTE_DTYPE)
            if cfg.bigram_sign:
                rows = rows * F.embedding(bsg, self.bigram_sign_pool).to(COMPUTE_DTYPE)
            if cfg.engram:
                x0b = rows.permute(1, 2, 0, 3).reshape(*rows.shape[1:3], -1)
            else:
                x0b = rows[0] if rows.shape[0] == 1 else rows.sum(0)
            if self.d_mem:
                hrows = x0b if cfg.engram else rows.permute(1, 2, 0, 3).reshape(*rows.shape[1:3], -1)
                if cfg.ngram_head_only:
                    x0b = None
        return x, x0, x0b, ves, hrows
    def _tail(self, x, targets=None, hrows=None, xb=None, hacc=None):
        cfg = self.config
        training = self.training and torch.is_grad_enabled()
        if xb is not None:
            x = x - self.backout_lambda.to(dtype=x.dtype) * xb
        x = norm(x) if not cfg.rmsnorm_gain else _RmsGainFn.apply(x, self.final_norm_gain)
        if hrows is not None:
            x = torch.cat([x, self.head_lambda.to(dtype=x.dtype) * hrows.to(dtype=x.dtype)], dim=-1)
        n_sp = cfg.n_special
        if targets is not None and n_sp:
            targets = targets.masked_fill(targets >= cfg.vocab_size - n_sp, -1)
        if (targets is not None and training and KERNELS.head and x.device.type == "neuron"
                and self.lm_head.weight.shape[0] == cfg.vocab_size):
            if _M1_ON and hacc is not None:
                return _KHeadLMKM1.apply(x.reshape(-1, x.shape[-1]).to(COMPUTE_DTYPE).contiguous(), self.lm_head.weight, self.lm_head.wc, targets.reshape(-1), float(cfg.softcap), hacc)
            if _M1_ON:
                return (_KHeadHXM1 if HEAD_HX else _KHeadCEM1).apply(x.reshape(-1, x.shape[-1]).to(COMPUTE_DTYPE).contiguous(), self.lm_head.weight,
                                        self.lm_head.wc, targets.reshape(-1), float(cfg.softcap))
            return (_KHeadHX if HEAD_HX else _KHeadCE).apply(x.reshape(-1, x.shape[-1]).to(COMPUTE_DTYPE).contiguous(), self.lm_head.weight,
                                  targets.reshape(-1), float(cfg.softcap))
        raw = self.lm_head(x)[..., :cfg.vocab_size]
        if targets is not None:
            if training:
                return _CapCEFn.apply(raw.reshape(-1, raw.shape[-1]), targets.reshape(-1), float(cfg.softcap))
            logits = cfg.softcap * torch.tanh(raw.float() / cfg.softcap)
            if cfg.logit_temp != 1.0:
                logits = logits / cfg.logit_temp
            return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        logits = cfg.softcap * torch.tanh(raw.float() / cfg.softcap)
        if cfg.logit_temp != 1.0:
            logits = logits / cfg.logit_temp
        if n_sp:
            logits = torch.cat([logits[..., :-n_sp], torch.full_like(logits[..., -n_sp:], -1.0e4)], dim=-1)
        return logits
BIGRAM_LR_MULT = 1.1
BIGRAM_WD = 0.02
POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]
def _muon_update(g, w, momentum_buffer, second, scalars):
    momentum, one_minus_momentum, lr, lr_wd = scalars[0], scalars[1], scalars[2], scalars[3]
    momentum_new = torch.lerp(momentum_buffer, g, one_minus_momentum)
    x = torch.lerp(g, momentum_new, momentum)
    x = x.bfloat16() if COMPUTE_DTYPE == torch.bfloat16 else x
    if S2["muoneq"]:
        target = x.float().norm(dim=(-2, -1), keepdim=True) / (x.size(-2) ** 0.5)
        row_norm = x.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        x = x * (target / row_norm).to(x.dtype)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if x.shape[-2] > x.shape[-1]:
        for a, b, c in POLAR_EXPRESS_COEFFS:
            xtx = x.mT @ x
            x = a * x + x @ (b * xtx + c * (xtx @ xtx))
    else:
        for a, b, c in POLAR_EXPRESS_COEFFS:
            xxt = x @ x.mT
            x = a * x + (b * xxt + c * (xxt @ xxt)) @ x
    if S2["muoneq"]:
        current = x.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        x = x * (min(x.size(-2), x.size(-1)) ** 0.5 / current).to(x.dtype)
    red_dim = -1 if x.shape[-2] >= x.shape[-1] else -2
    v_mean = x.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = x.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    second_new = torch.lerp(second, v_mean, 0.1)
    step_size = second_new.clamp_min(1e-10).rsqrt()
    v_norm_new = (v_mean * red_dim_size * step_size.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    g3 = x * (step_size * (v_norm / v_norm_new.clamp_min(1e-10))).to(x.dtype)
    mask = g3 * w >= 0
    return w - (lr * g3 + lr_wd * w * mask), momentum_new, second_new
def _adamw_update(ws, gs, ms, vs, sc):
    nws, nms, nvs = [], [], []
    for i in range(len(ws)):
        m1 = torch.lerp(ms[i], gs[i], sc[i, 4])
        v1 = torch.lerp(vs[i], gs[i].square(), sc[i, 5])
        upd = m1 / sc[i, 1] / ((v1 / sc[i, 2]).sqrt() + 1e-10)
        nws.append(ws[i] * sc[i, 0] + upd * sc[i, 3])
        nms.append(m1)
        nvs.append(v1)
    return nws, nms, nvs
_MUON_UPDATE = neuron_compile(_muon_update)
_ADAMW_UPDATE = neuron_compile(_adamw_update)
_ADAMW_UPDATE_LOCAL = neuron_compile(_adamw_update)
LOCAL_CHUNK_ROWS = 131072
def _zero_rows_(t: torch.Tensor) -> None:
    for s in range(0, t.shape[0], LOCAL_CHUNK_ROWS):
        t[s:s + LOCAL_CHUNK_ROWS].zero_()
def _xchunk_pos(pos, jt, N: int, P: int, W: int):
    s, i = pos // N, pos % N
    k = torch.arange(pos.shape[0], dtype=torch.int32, device=pos.device) % 128
    ok = (pos < W * N) & (i // P == jt)
    return torch.where(ok, s * P + i - jt * P, W * P + k).to(torch.int32)
_XCHUNK_POS = neuron_compile(_xchunk_pos)
def _sr_bf16(x, idx, t):
    n, d = x.shape
    if TABLE_SR_FAST and d % 2 == 0:
        key = idx.view(n, 1).to(torch.int32) * (d // 2) + torch.arange(d // 2, dtype=torch.int32, device=x.device).view(1, d // 2)
        h = key ^ (t.to(torch.int32) * -1640531535)
        h = h ^ (h >> 16)
        h = h * -2048144789
        h = h ^ (h >> 13)
        h = h * -1028477387
        r = torch.stack([(h ^ (h >> 16)) & 0xFFFF, (h >> 16) & 0xFFFF], dim=-1).view(n, d)
        return ((x.contiguous().view(torch.int32) + r) & -65536).view(torch.float32).to(torch.bfloat16)
    key = idx.view(n, 1).to(torch.int32) * d + torch.arange(d, dtype=torch.int32, device=x.device).view(1, d)
    h = key ^ (t.to(torch.int32) * -1640531535)
    h = h ^ (h >> 16)
    h = h * -2048144789
    h = h ^ (h >> 13)
    h = h * -1028477387
    h = h ^ (h >> 16)
    bits = x.contiguous().view(torch.int32) + (h & 0xFFFF)
    return (bits & -65536).view(torch.float32).to(torch.bfloat16)
def _table_update(w, v, g, idx, sf, si):
    lr, b2, c2, eps, k0 = sf[0], sf[1], sf[2], sf[3], sf[4]
    m2 = g.square().mean(1, keepdim=True)
    v0 = v[:, :1]
    v1 = torch.where(v0 > 0, b2 * v0 + c2 * m2, m2 * k0)
    w1 = w.float() - lr * (g / (v1.sqrt() + eps))
    if w.dtype == torch.bfloat16:
        w1 = _sr_bf16(w1, idx, si[0])
    if v.shape[1] > 1:
        v1 = v1.expand(v.shape).contiguous()
    return w1, v1
_TABLE_UPDATE = neuron_compile(_table_update)
TAIL_NICE = True
TAIL_NICE_SIDE = 19
def _tail_nice_child(pid):
    if not TAIL_NICE:
        return
    try:
        os.setpriority(os.PRIO_PROCESS, pid, TAIL_NICE_SIDE)
    except OSError:
        pass
MUON_SINGLE_CALL_SEGMENT_BYTES = 512 << 20
MUON_CHUNK_SEGMENT_BYTES = 64 << 20
MUON_FLAT_MIN_NUMEL = 1024
class _EvStamp(threading.Thread):
    def __init__(self, dt=0.0002):
        super().__init__(name="lb-event-stamp", daemon=True)
        self.dt, self.items, self.cv = dt, [], threading.Condition()
        self.start()
    def add(self, ev, out, key):
        with self.cv:
            self.items.append((ev, out, key))
            self.cv.notify()
    def run(self):
        while True:
            with self.cv:
                while not self.items:
                    self.cv.wait()
                items = list(self.items)
            done = []
            for item in items:
                if item[0].query():
                    item[1][item[2]] = time.perf_counter()
                    done.append(item)
            with self.cv:
                for item in done:
                    self.items.remove(item)
            time.sleep(self.dt)
def _lb_mark(stamps, key):
    if _EV_WATCH[0] is None:
        _EV_WATCH[0] = _EvStamp()
    ev = torch.neuron.Event()
    ev.record()
    _EV_WATCH[0].add(ev, stamps, key)
TAIL_TRACE = 0
TAIL_TRACE_FROM = 200
TAIL_TRACE_DEVICES = ("neuron",)
_TT = [None]
_TT_WATCH = [None]
class _TtStamp(threading.Thread):
    def __init__(self, dt=0.0002):
        super().__init__(name="tail-trace-stamp", daemon=True)
        self.dt, self.items, self.cv = dt, collections.deque(), threading.Condition()
        self.start()
    def add(self, ev, out, key):
        with self.cv:
            self.items.append((ev, out, key))
            self.cv.notify()
    def run(self):
        while True:
            with self.cv:
                while not self.items:
                    self.cv.wait()
                ev, out, key = self.items[0]
            if ev.query():
                out[key] = time.perf_counter()
                with self.cv:
                    self.items.popleft()
            else:
                time.sleep(self.dt)
def _tt(name, m=None):
    tr = _TT[0]
    if tr is None:
        return
    h = time.perf_counter()
    ev = torch.neuron.Event()
    ev.record()
    tr["marks"].append((name if m is None else f"mb{m}.{name}", h))
    _TT_WATCH[0].add(ev, tr["dev"], len(tr["marks"]) - 1)
def _tt_wrap(fn, tag):
    def call(*a, **kw):
        t = a[0] if a else None
        if (_TT[0] is None or threading.current_thread() is not threading.main_thread() or not isinstance(t, torch.Tensor)
                or t.device.type not in TAIL_TRACE_DEVICES):
            return fn(*a, **kw)
        import sys
        f = sys._getframe(1)
        site = f.f_code.co_name
        if site == "_muon_collective" and f.f_back is not None:
            site += "<" + f.f_back.f_code.co_name
        _tt(f"->{tag}@{site}")
        out = fn(*a, **kw)
        _tt(f"{tag}@{site}")
        return out
    call.tt_orig = fn
    return call
class TailTrace:
    OPS = dict(reduce_scatter_tensor="rs", all_gather_into_tensor="ag", all_to_all_single="a2a", all_reduce="ar")
    def __init__(self, n, s0, rank, world, group, same_clock=True):
        self.n, self.s0, self.rank, self.world, self.group, self.same_clock = n, s0, rank, world, group, same_clock
        self.steps, self.cycles, self.saved, self.done = {}, {}, None, False
    def _wrap(self, on):
        if on and self.saved is None:
            self.saved = {op: getattr(dist, op) for op in self.OPS}
            for op, fn in self.saved.items():
                setattr(dist, op, _tt_wrap(fn, self.OPS[op]))
        elif not on and self.saved is not None:
            for op, fn in self.saved.items():
                setattr(dist, op, fn)
            self.saved = None
    def begin(self, step):
        if self.done or not self.s0 <= step <= self.s0 + self.n:
            return
        if _TT_WATCH[0] is None:
            _TT_WATCH[0] = _TtStamp()
        self._wrap(step < self.s0 + self.n)
        _TT[0] = self.steps[step] = dict(marks=[], dev={})
        _tt("step")
        if step == self.s0 + self.n:
            _TT[0] = None
    def retire(self, k, cycle):
        if self.done:
            return
        if self.s0 - self.n <= k < self.s0 + self.n:
            self.cycles[k] = cycle
        if k >= self.s0 + self.n:
            self.done = True
            self.report()
    def close(self):
        _TT[0] = None
        self._wrap(False)
        self.done = True
    def report(self):
        t_end = time.monotonic() + 10.0
        while any(len(r["dev"]) < len(r["marks"]) for r in self.steps.values()) and time.monotonic() < t_end:
            time.sleep(0.001)
        mine = dict(rank=self.rank, cycles=dict(self.cycles),
                    steps={s_: [(nm, h, r["dev"].get(i)) for i, (nm, h) in enumerate(r["marks"])]
                           for s_, r in sorted(self.steps.items())})
        got = [None] * self.world if self.rank == 0 else None
        if self.group is not None:
            dist.gather_object(mine, got, dst=0, group=self.group)
        else:
            got = [mine]
        if self.rank == 0:
            for line in tail_trace_table(got, self.s0, self.n, self.same_clock):
                print(line, flush=True)
        self.steps = {}
def _tt_kind(name: str) -> str:
    if name.startswith("mb"):
        return "micro"
    if name == "boundary":
        return "gap"
    if "@" in name and not name.startswith("->"):
        return "coll"
    return "comp"
def _tt_med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else float("nan")
def tail_trace_table(payloads, s0: int, n_steps: int, same_clock: bool = True) -> list:
    ms = 1e3
    pays = sorted(payloads, key=lambda p: p["rank"])
    per = {}
    for p in pays:
        for st in range(s0, s0 + n_steps):
            cur, nxt = p["steps"].get(st), p["steps"].get(st + 1)
            if not cur or not nxt or any(d is None for _nm, _h, d in cur) or nxt[0][2] is None:
                continue
            seq = list(cur) + [("boundary", nxt[0][1], nxt[0][2])]
            per[(p["rank"], st)] = [(n1, d1 - d0, max(0.0, min(h1, d1) - d0), d0, d1)
                                    for (_n0, _h0, d0), (n1, h1, d1) in zip(seq, seq[1:])]
    lines = [f"tail-trace: steps {s0}..{s0 + n_steps - 1} x {len(pays)} ranks ({len(per)} of {len(pays) * n_steps} rank-steps "
             f"with every stamp); ms; per phase the median / max over ranks of each rank's median over steps"]
    if not per:
        return lines + ["tail-trace: no complete step (missing stamps)"]
    occ = {}
    for (r, st), ph in per.items():
        seen = {}
        for nm, _e, _host, d0, d1 in ph:
            if _tt_kind(nm) == "coll":
                j = seen.get(nm, 0)
                seen[nm] = j + 1
                occ.setdefault((st, nm, j), {})[r] = (d0, d1)
    wait, last_of, spread, first_coll = {}, {}, {}, {}
    for (st, nm, j), arr in occ.items():
        if len(arr) < 2 or not same_clock:
            continue
        top = max(a for a, _c in arr.values())
        lr = max(arr, key=lambda r_: arr[r_][0])
        lo = last_of.setdefault(nm, {})
        lo[lr] = lo.get(lr, 0) + 1
        spread.setdefault(nm, []).append(top - min(a for a, _c in arr.values()))
        for r, (a, c) in arr.items():
            wait[(r, st, nm, j)] = min(max(0.0, top - a), c - a)
    rows, order = {}, []
    tot = dict(span=[], micro=[], tail=[], comp=[], coll=[], wait=[], host=[], wait1=[])
    for (r, st), ph in sorted(per.items()):
        acc, seen, t_ = {}, {}, dict.fromkeys(tot, 0.0)
        last_micro = max([i for i, x in enumerate(ph) if _tt_kind(x[0]) == "micro"], default=-1)
        after = True
        for i, (nm, e, host, _d0, _d1) in enumerate(ph):
            kd = _tt_kind(nm)
            key = "mb*." + nm.split(".", 1)[1] if kd == "micro" else nm
            a_ = acc.setdefault(key, [kd, 0, 0.0, 0.0, 0.0, 0.0])
            a_[1] += 1
            a_[2] += e
            t_["span"] += e
            if kd == "micro":
                t_["micro"] += e
                a_[3] += host
            elif kd == "coll":
                j = seen.get(nm, 0)
                seen[nm] = j + 1
                w = wait.get((r, st, nm, j), 0.0)
                a_[4] += w
                a_[5] += e - w
                t_["wait"] += w
                t_["coll"] += e - w
                if i > last_micro and after:
                    t_["wait1"] += w
                    after = False
            else:
                t_["comp"] += e - host
                t_["host"] += host
                a_[3] += host
        t_["tail"] = t_["span"] - t_["micro"]
        for k_, v in t_.items():
            tot[k_].append(v)
        for key, a_ in acc.items():
            if key not in rows:
                rows[key] = (a_[0], a_[1], {})
                order.append(key)
            rows[key][2].setdefault(r, []).append(a_[2:])
    lines.append(f"{'phase':<36}{'kind':<6}{'n':>3}{'med':>8}{'max':>8}{'wait':>8}{'wmax':>8}{'xfer':>8}{'host':>8}  last to arrive")
    sum_med = 0.0
    for key in order:
        kd, cnt, by_rank = rows[key]
        m_ = {f: [_tt_med([x[f] for x in v]) for v in by_rank.values()] for f in range(4)}
        med_e = _tt_med(m_[0])
        sum_med += med_e
        txt = f"{key[:35]:<36}{kd:<6}{cnt:>3}{ms * med_e:>8.1f}{ms * max(m_[0]):>8.1f}"
        if kd == "coll":
            lo = last_of.get(key, {})
            top = max(lo, key=lo.get) if lo else None
            txt += (f"{ms * _tt_med(m_[2]):>8.1f}{ms * max(m_[2]):>8.1f}{ms * _tt_med(m_[3]):>8.1f}{'':>8}"
                    + (f"  r{top} {lo[top] / sum(lo.values()):.0%} (spread med {ms * _tt_med(spread[key]):.1f})" if top is not None else ""))
        else:
            txt += f"{'':>24}{ms * _tt_med(m_[1]):>8.1f}"
        lines.append(txt)
    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")
    p0 = pays[0]["cycles"]
    cyc = [p0[k] for k in range(s0, s0 + n_steps) if k in p0]
    base = [p0[k] for k in range(s0 - n_steps, s0) if k in p0]
    c_, b_ = _tt_med(cyc), _tt_med(base)
    lines.append(f"tail-trace: device span median {ms * _tt_med(tot['span']):.1f} (mean {ms * mean(tot['span']):.1f}); retire "
                 f"cycle median {ms * c_:.1f} (untraced steps {s0 - n_steps}..{s0 - 1}: {ms * b_:.1f}, trace overhead "
                 f"{(c_ / b_ - 1) if b_ == b_ and b_ > 0 else float('nan'):+.1%}); sum of the phase medians {ms * sum_med:.1f}")
    lines.append(f"tail-trace: split (mean over rank-steps): micro-steps {ms * mean(tot['micro']):.1f} + tail "
                 f"{ms * mean(tot['tail']):.1f}; tail = compute {ms * mean(tot['comp']):.1f} + collective "
                 f"{ms * mean(tot['coll']):.1f} + wait {ms * mean(tot['wait']):.1f} (of which at the first collective after "
                 f"the micro-steps {ms * mean(tot['wait1']):.1f}) + host-gap {ms * mean(tot['host']):.1f} (host: an upper bound)")
    if same_clock and last_of:
        allr = {}
        for lo in last_of.values():
            for r, c in lo.items():
                allr[r] = allr.get(r, 0) + c
        n_all = sum(allr.values())
        top5 = sorted(allr, key=lambda r_: -allr[r_])[:5]
        lines.append("tail-trace: critical path (the last rank to reach a collective; every other rank waits for it): ranks most "
                     "often last " + ", ".join(f"r{r} {allr[r] / n_all:.0%}" for r in top5) + f" of {n_all} collectives")
    elif not same_clock:
        lines.append("tail-trace: ranks on more than one machine: no cross-rank arrival comparison (wait 0, xfer = the whole)")
    return lines
def _h2d(dst, src):
    _E1_CNT[0] += 1
    if _PIPE_ON[0]:
        src = src.pin_memory()
        dst.copy_(src, non_blocking=True)
        _PIPE_KEEP.append(src)
    else:
        dst.copy_(src)
def _e1_feed_arena(dev):
    refs = [(dev, k) for k in ("x", "y", "doc_start")]
    if "bigram" in dev:
        refs += [(dev, "bigram"), (dev, "bigram_sign")]
    for key in ("emb", "bemb", "emb_half"):
        if key in dev:
            refs += [(dev, (key, i)) for i in range(len(dev[key]))]
    if "route" in dev:
        refs += [(dev["route"], k) for k in dev["route"]]
    def get(c, k):
        return c[k[0]][k[1]] if isinstance(k, tuple) else c[k]
    lay, ni, nf = [], 0, 0
    for c, k in refs:
        b = get(c, k)
        if b.dtype == torch.int32:
            lay.append((0, ni, b.numel()))
            ni += b.numel()
        elif b.dtype == torch.float32:
            lay.append((1, nf, b.numel()))
            nf += b.numel()
        else:
            lay.append((None, 0, b.numel()))
    d = dev["x"].device
    arenas = [torch.zeros(max(ni, 1), dtype=torch.int32, device=d), torch.zeros(max(nf, 1), dtype=torch.float32, device=d)]
    bufs = []
    for (a, o, n), (c, k) in zip(lay, refs):
        b = get(c, k)
        if a is None:
            bufs.append(b)
            continue
        v = arenas[a][o:o + n].view(b.shape)
        if isinstance(k, tuple):
            t = list(c[k[0]])
            t[k[1]] = v
            c[k[0]] = tuple(t)
        else:
            c[k] = v
        bufs.append(v)
    return arenas, lay, bufs, (ni, nf)
def _e1_feed_upload(arena, pend) -> bool:
    arenas, lay, bufs, (ni, nf) = arena
    if len(pend) != len(bufs) or any(b is not v for (b, _s), v in zip(pend, bufs)):
        return False
    hi = [s_.reshape(-1).to(torch.int32) for (a, _o, _n), (_b, s_) in zip(lay, pend) if a == 0]
    hf = [s_.reshape(-1).to(torch.float32) for (a, _o, _n), (_b, s_) in zip(lay, pend) if a == 1]
    if hi:
        _h2d(arenas[0], torch.cat(hi) if len(hi) > 1 else hi[0].contiguous())
    if hf:
        _h2d(arenas[1], torch.cat(hf) if len(hf) > 1 else hf[0].contiguous())
    for (a, _o, _n), (b, s_) in zip(lay, pend):
        if a is None:
            _h2d(b, s_)
    return True
def _e1_scalar_upload(pairs):
    sig, offs, ni, nf = [], [], 0, 0
    for buf, _src in pairs:
        n = buf.numel()
        if buf.dtype == torch.int32:
            offs.append((0, ni, n))
            ni += n
        elif buf.dtype == torch.float32:
            offs.append((1, nf, n))
            nf += n
        else:
            raise TypeError(f"--scalar-arena: unsupported scalar buffer dtype {buf.dtype}")
        sig.append((tuple(buf.shape), buf.dtype))
    key = (tuple(sig), str(pairs[0][0].device))
    ent = _E1_UNPACK.get(key)
    if ent is None:
        d = pairs[0][0].device
        arenas = [torch.zeros(max(ni, 1), dtype=torch.int32, device=d), torch.zeros(max(nf, 1), dtype=torch.float32, device=d)]
        lay = tuple(offs)
        def unpack(ars, bufs):
            for (a, o, n), b in zip(lay, bufs):
                b.copy_(ars[a][o:o + n].view(b.shape))
        ent = _E1_UNPACK[key] = (arenas, neuron_compile(unpack), ni, nf)
    arenas, fn, ni, nf = ent
    hi = [s_.reshape(-1) for (b, s_) in pairs if b.dtype == torch.int32]
    hf = [s_.reshape(-1) for (b, s_) in pairs if b.dtype == torch.float32]
    if hi:
        _h2d(arenas[0], torch.cat(hi))
    if hf:
        _h2d(arenas[1], torch.cat(hf))
    fn(arenas, [b for b, _s in pairs])
def _scalars_to(buf, values, key):
    if STAGE_SC:
        base = buf._base if buf._base is not None else buf
        hit = _SC_CACHE.get(key)
        if hit is not None and hit[0] is base and hit[1] == values:
            return
        _SC_CACHE[key] = (base, values)
    _h2d(buf, torch.tensor(values, dtype=buf.dtype))
ADAMW_RS_BF16 = True
SMALL_FLAT = False
MUON_FLAT_CAT = False
TABLE_SUMS_USED = True
TABLE_SR_FAST = True
def _tw_flat_params(params):
    params = list(params)
    if len(params) < 2 or len({(p.dtype, p.device) for p in params}) != 1:
        return None
    with torch.no_grad():
        flat = torch.cat([p.detach().reshape(-1) for p in params])
        o = 0
        for p in params:
            p.data = flat[o:o + p.numel()].view(p.shape)
            o += p.numel()
    return flat
def _tw_writeback(opt, ws, nws):
    m1 = opt.m1
    nc = len(m1.csegs) if (m1 is not None and m1.coalesce) else 0
    if getattr(opt, "tw_pos", None) is None:
        rank = {id(p): k for k, p in enumerate(opt.tw_small)} if opt.tw_sflat is not None else {}
        pos = [i for i in range(len(ws) - nc) if id(ws[i]) in rank]
        opt.tw_pos = pos if [rank[id(ws[i])] for i in pos] == list(range(len(rank))) else []
        opt.tw_cb = []
        for bi in range(len(m1.cbuckets) if nc else 0):
            ks = [k for k, sg in enumerate(m1.csegs) if sg[0] == bi]
            if ks and ks == list(range(ks[0], ks[-1] + 1)) and all(
                    m1.csegs[k][4] + m1.csegs[k][3] == m1.csegs[k + 1][4] for k in ks[:-1]):
                opt.tw_cb.append((ks[0], ks[-1] + 1, m1.csegs[ks[0]][4], m1.csegs[ks[-1]][4] + m1.csegs[ks[-1]][3]))
    done = set()
    pos = opt.tw_pos
    if pos and len(pos) == len(opt.tw_small) and all(ws[i] is p for i, p in zip(pos, opt.tw_small)):
        torch.cat([nws[i].reshape(-1) for i in pos], out=opt.tw_sflat)
        done.update(pos)
    if nc:
        start = len(ws) - nc
        for k0, k1, a, b in opt.tw_cb:
            torch.cat([nws[start + k].reshape(-1) for k in range(k0, k1)], out=m1.cmaster[a:b])
            done.update(range(start + k0, start + k1))
    if not done:
        return ws, nws
    rest = [i for i in range(len(ws)) if i not in done]
    return [ws[i] for i in rest], [nws[i] for i in rest]
def _tw_muon_cat(m1, params):
    plan = getattr(m1, "tw_cat", None)
    if plan is None:
        pieces = sorted([(o, 0, k, p.numel()) for k, (p, o) in enumerate(m1.opt.muon_slots)]
                        + [(a, 1, (a, b), b - a) for a, b in m1.pad])
        at = 0
        for o, _z, _x, n in pieces:
            if o != at:
                raise RuntimeError(f"--muon-flat-cat: the Muon slots and pads do not tile the flat (gap at {at})")
            at += n
        if at != m1.gflat.numel():
            raise RuntimeError(f"--muon-flat-cat: slots and pads cover {at} of {m1.gflat.numel()} elements")
        plan = m1.tw_cat = [(k, None) if z == 0 else (None, torch.zeros(n, dtype=torch.float32, device=m1.gflat.device))
                            for _o, z, k, n in pieces]
    parts = []
    for k, zero in plan:
        if zero is not None:
            parts.append(zero)
        else:
            g = params[k].grad
            parts.append((g if g is not None else torch.zeros_like(params[k])).reshape(-1))
    torch.cat(parts, out=m1.gflat)
TAIL_UPD = True
FB_WARM = os.environ.get("R2_FB_WARM", "1") == "1"
def _tail_zero_sums(t, n):
    t[:n].zero_()
    t[t.shape[0] - 128:].zero_()
def _tw_zero_sums(tab, n_chunks):
    if TABLE_SUMS_USED and tab.lowmem and E1_TABLE_USED and tab.chunk > 0 and getattr(tab, "tw_sums_init", False):
        if TAIL_UPD and tab.sums.device.type == "neuron":
            fns = getattr(tab, "tail_zero_fns", None)
            if fns is None:
                fns = tab.tail_zero_fns = {}
                for k in range(SHARD_MAX_CHUNKS, 0, -1):
                    m = min(k * tab.chunk, tab.sums.shape[0] - 128)
                    fns[m] = neuron_compile(lambda t, m=m: _tail_zero_sums(t, m))
                    fns[m](tab.sums)
            fns[min(n_chunks * tab.chunk, tab.sums.shape[0] - 128)](tab.sums)
            return
        _zero_rows_(tab.sums[:n_chunks * tab.chunk])
        tab.sums[-128:].zero_()
        return
    tab.tw_sums_init = True
    _zero_rows_(tab.sums)
class MuonAdamW(torch.optim.Optimizer):
    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self.world = dist.get_world_size() if is_distributed() else 1
        self.rank = dist.get_rank() if is_distributed() else 0
        self._buffers: dict = {}
        self.m1 = None
        self._plan_muon()
        self.tw_small, self.tw_sflat, self.tw_mflat = [], None, None
        if SMALL_FLAT:
            self.tw_small = [p for g in self.param_groups if g["kind"] == "adamw" and not g.get("local")
                             for p in g["params"] if p.numel() < 1024 or g.get("replicate")]
            self.tw_sflat = _tw_flat_params(self.tw_small)
            self.tw_mflat = _tw_flat_params([p for _g, run in self.muon_small for p in run])
    def _plan_muon(self) -> None:
        mats = [(p, g) for g in self.param_groups if g["kind"] == "muon" for p in g["params"]]
        self.muon_small = [(g, g["params"]) for g in self.param_groups
                           if g["kind"] == "muon" and g["params"] and (g["params"][0].numel() < MUON_FLAT_MIN_NUMEL or g.get("replicate"))]
        mats = [(p, g) for p, g in mats if p.numel() >= MUON_FLAT_MIN_NUMEL and not g.get("replicate")]
        load = [0] * self.world
        owner = [0] * len(mats)
        for i in sorted(range(len(mats)), key=lambda i: -mats[i][0].numel()):
            owner[i] = min(range(self.world), key=load.__getitem__)
            load[owner[i]] += mats[i][0].numel()
        segment = max(load, default=0)
        elem = mats[0][0].element_size() if mats else 4
        if segment * elem <= MUON_SINGLE_CALL_SEGMENT_BYTES:
            self.muon_chunks = 1
            self.muon_segment = segment
        else:
            per = MUON_CHUNK_SEGMENT_BYTES // elem
            unit = min(1 << 20, per)
            self.muon_chunks = -(-segment // per)
            self.muon_segment = -(-segment // (self.muon_chunks * unit)) * (self.muon_chunks * unit)
        self.muon_slots = []
        self.muon_runs = []
        for r in range(self.world):
            pos = 0
            for group in self.param_groups:
                run = [p for (p, g), o in zip(mats, owner) if g is group and o == r]
                if not run:
                    continue
                if r == self.rank:
                    self.muon_runs.append((group, run, pos))
                for p in run:
                    self.muon_slots.append((p, r * self.muon_segment + pos))
                    pos += p.numel()
        self.muon_own = {id(p) for _g, run, _pos in self.muon_runs for p in run}
    def _buffer(self, name, shape, dtype, device):
        n = math.prod(shape)
        buf = self._buffers.get(name)
        if buf is None or buf.numel() < n or buf.dtype != dtype or buf.device != device:
            buf = torch.zeros(n, dtype=dtype, device=device)
            self._buffers[name] = buf
        return buf[:n].view(shape)
    @torch.no_grad()
    def _adamw_step(self):
        ws, gs, ms, vs, sc, gathers, small = [], [], [], [], [], [], []
        pending = []
        cflat = self.m1.cset if (self.m1 is not None and self.m1.coalesce) else None
        cpend = []
        for group in self.param_groups:
            if group["kind"] != "adamw" or group.get("local"):
                continue
            b1, b2 = group["betas"]
            for p in group["params"]:
                if cflat is not None and id(p) in cflat:
                    cpend.append((p, p.grad))
                    state = self.state[p]
                    state["step"] = state.get("step", 0) + 1
                    p.grad = None
                    continue
                g = p.grad if p.grad is not None else torch.zeros_like(p)
                if self.world > 1 and p.numel() >= 1024 and not group.get("replicate"):
                    if p.shape[0] % self.world:
                        raise ValueError(f"AdamW tensor rows {p.shape[0]} must be divisible by world size {self.world}")
                    rows = p.shape[0] // self.world
                    shard = (self.m1.adamw_master[id(p)] if self.m1 is not None and id(p) in self.m1.adamw_master
                             else p[self.rank * rows:(self.rank + 1) * rows])
                    if COALESCE_OPT:
                        pending.append((len(gs), p, g, rows))
                        g_shard = None
                    else:
                        g_shard = torch.empty_like(g[:rows])
                        dist.reduce_scatter_tensor(g_shard, g.contiguous(), op=dist.ReduceOp.AVG)
                    gathers.append((p, shard))
                else:
                    if self.world > 1:
                        small.append(len(gs))
                    shard, g_shard = p, g
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(shard)
                    state["exp_avg_sq"] = torch.zeros_like(shard)
                state["step"] += 1
                t_, lr, wd = state["step"], group["lr"], group["weight_decay"]
                ws.append(shard)
                gs.append(g_shard)
                ms.append(state["exp_avg"])
                vs.append(state["exp_avg_sq"])
                sc.append([1 - lr * wd, 1 - b1 ** t_, 1 - b2 ** t_, -lr, 1 - b1, 1 - b2])
                p.grad = None
        for group in self.param_groups:
            if group["kind"] == "adamw" and group.get("local"):
                if group.get("sparse"):
                    continue
                for p in group["params"]:
                    self._adamw_local(p, group)
        if cpend:
            gflat = self.m1.flat_reduce_scatter(cpend)
            self.m1.cdue = True
            for k, (_bi, t, _st, ln, at) in enumerate(self.m1.csegs):
                group = self.m1.cgroup[t]
                b1, b2 = group["betas"]
                t_, lr, wd = self.state[self.m1.adamw_params[t]]["step"], group["lr"], group["weight_decay"]
                ws.append(self.m1.cmaster[at:at + ln])
                gs.append(gflat[at:at + ln])
                ms.append(self.m1.cm[k])
                vs.append(self.m1.cv[k])
                sc.append([1 - lr * wd, 1 - b1 ** t_, 1 - b2 ** t_, -lr, 1 - b1, 1 - b2])
        if not ws:
            return
        aflat = segment = None
        if pending:
            W, ns = self.world, [g.numel() // self.world for _i, _p, g, _r in pending]
            seg = sum(ns)
            segp = -(-seg // (1 << 20)) * (1 << 20)
            if self.muon_slots and self.world * self.muon_segment >= W * segp and self.muon_slots[0][0].dtype == torch.float32:
                aflat = self._buffer("muon_flat", (self.world * self.muon_segment,), torch.float32, ws[0].device)[:W * segp].view(W, segp)
            else:
                aflat = self._buffer("adamw_flat", (W, segp), torch.float32, ws[0].device)
            segment = self._buffer("adamw_segment", (segp,), torch.float32, ws[0].device)
            offs = [sum(ns[:k]) for k in range(len(ns))]
            torch._foreach_copy_([aflat[:, o:o + n_] for o, n_ in zip(offs, ns)],
                                 [g.reshape(W, n_) for (_i, _p, g, _r), n_ in zip(pending, ns)])
            if segp > seg:
                aflat[:, seg:].zero_()
            dist.reduce_scatter_tensor(segment, aflat.view(-1), op=dist.ReduceOp.AVG)
            for (i, p, _g, rows), o, n_ in zip(pending, offs, ns):
                gs[i] = segment[o:o + n_].view((rows,) + tuple(p.shape[1:]))
        if small and getattr(self, "_small_reduced", False):
            small = []
        if small:
            flat = torch.cat([gs[i].reshape(-1) for i in small])
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
            parts = flat.split([gs[i].numel() for i in small])
            if SMALL_FLAT:
                for i, part in zip(small, parts):
                    gs[i] = part.view_as(gs[i])
            else:
                torch._foreach_copy_([gs[i] for i in small], [part.view_as(gs[i]) for i, part in zip(small, parts)])
        scalars = self._buffer("adamw_scalars", (len(ws), 6), torch.float32, ws[0].device)
        _scalars_to(scalars, sc, "adamw")
        nws, nms, nvs = _ADAMW_UPDATE(ws, gs, ms, vs, scalars)
        if SMALL_FLAT:
            ws, nws = _tw_writeback(self, ws, nws)
        if ws:
            torch._foreach_copy_(ws, nws)
        _tt("adamw.upd")
        i = 0
        for group in self.param_groups:
            if group["kind"] != "adamw" or group.get("local"):
                continue
            for p in group["params"]:
                if cflat is not None and id(p) in cflat:
                    continue
                self.state[p]["exp_avg"], self.state[p]["exp_avg_sq"] = nms[i], nvs[i]
                i += 1
        if cpend:
            self.m1.cm, self.m1.cv = list(nms[i:]), list(nvs[i:])
        if pending:
            W = self.world
            torch._foreach_copy_([segment[o:o + n_].view_as(shard) for o, n_, (p, shard) in zip(offs, ns, gathers)],
                                 [shard for _p, shard in gathers])
            dist.all_gather_into_tensor(aflat.view(-1), segment)
            torch._foreach_copy_([p.view(W, n_) for (p, _s), n_ in zip(gathers, ns)], [aflat[:, o:o + n_] for o, n_ in zip(offs, ns)])
        elif self.m1 is not None:
            self.m1.pending = [(p, shard) for p, shard in gathers if id(p) in self.m1.adamw_master]
            self.m1.cdue = bool(cpend)
            for p, shard in gathers:
                if id(p) not in self.m1.adamw_master:
                    dist.all_gather_into_tensor(p, shard)
        else:
            for p, shard in gathers:
                dist.all_gather_into_tensor(p, shard)
    def _adamw_local(self, p, group):
        g = p.grad
        p.grad = None
        state = self.state[p]
        if not state:
            state["step"] = 0
            state["exp_avg"], state["exp_avg_sq"] = torch.empty_like(p), torch.empty_like(p)
            _zero_rows_(state["exp_avg"])
            _zero_rows_(state["exp_avg_sq"])
        state["step"] += 1
        if g is None:
            return
        b1, b2 = group["betas"]
        t_, lr, wd = state["step"], group["lr"], group["weight_decay"]
        scalars = self._buffer("adamw_scalars_local", (1, 6), torch.float32, p.device)
        _h2d(scalars, torch.tensor([[1 - lr * wd, 1 - b1 ** t_, 1 - b2 ** t_, -lr, 1 - b1, 1 - b2]], dtype=torch.float32))
        m, v = state["exp_avg"], state["exp_avg_sq"]
        for s in range(0, p.shape[0], LOCAL_CHUNK_ROWS):
            e = min(p.shape[0], s + LOCAL_CHUNK_ROWS)
            nw, nm, nv = _ADAMW_UPDATE_LOCAL([p[s:e]], [g[s:e]], [m[s:e]], [v[s:e]], scalars)
            torch._foreach_copy_([p[s:e], m[s:e], v[s:e]], [nw[0], nm[0], nv[0]])
    def _muon_collective(self, flat, segment, reduce, op=None):
        op = dist.ReduceOp.AVG if op is None else op
        if self.muon_chunks == 1:
            if reduce:
                dist.reduce_scatter_tensor(segment, flat, op=op)
            else:
                dist.all_gather_into_tensor(flat, segment)
            return
        c = self.muon_segment // self.muon_chunks
        grid = flat.view(self.world, self.muon_segment)
        stage = self._buffer(f"muon_stage_{flat.dtype}", (self.world, c), flat.dtype, flat.device)
        for a in range(0, self.muon_segment, c):
            if reduce:
                stage.copy_(grid[:, a:a + c])
                dist.reduce_scatter_tensor(segment[a:a + c], stage.view(-1), op=op)
            else:
                dist.all_gather_into_tensor(stage.view(-1), segment[a:a + c])
                grid[:, a:a + c].copy_(stage)
    def _muon_gather(self, flat, segment):
        if COMPUTE_DTYPE != torch.bfloat16 or flat.dtype == torch.bfloat16:
            self._muon_collective(flat, segment, reduce=False)
            return flat
        full = flat.view(torch.bfloat16)[:flat.numel()]
        seg16 = self._buffer("muon_segment16", (self.muon_segment,), torch.bfloat16, flat.device)
        seg16.copy_(segment)
        self._muon_collective(full, seg16, reduce=False)
        return full
    def _muon_run(self, group, run, g, w=None):
        shape = tuple(g.shape)
        if w is not None:
            weights = w
        else:
            weights = self._buffer("muon_weights", shape, g.dtype, g.device)
            torch._foreach_copy_(list(weights.unbind(0)), run)
        state = self.state[run[0]]
        if "momentum" not in state:
            state["momentum"] = torch.zeros(shape, dtype=g.dtype, device=g.device)
            sshape = shape[:2] + (1,) if shape[-2] >= shape[-1] else (shape[0], 1, shape[-1])
            state["second"] = torch.zeros(sshape, dtype=torch.float32, device=g.device)
            state["scalars"] = torch.zeros(4, dtype=torch.float32, device=g.device)
        lr = group["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5
        _scalars_to(state["scalars"], [group["momentum"], 1 - group["momentum"], lr, lr * group["weight_decay"]],
                    ("muon", id(run[0])))
        w_new, state["momentum"], state["second"] = _MUON_UPDATE(g, weights, state["momentum"], state["second"],
                                                                state["scalars"])
        if _TT[0] is not None:
            _tt("muon.small" if any(gr is group for gr, _r in self.muon_small) else "muon.upd")
        return w_new
    @torch.no_grad()
    def _muon_small_step(self):
        if not self.muon_small:
            return
        params = [p for _g, run in self.muon_small for p in run]
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
        if self.world > 1 and not getattr(self, "_small_reduced", False):
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
        for p in params:
            p.grad = None
        pos, new = 0, []
        for group, run in self.muon_small:
            shape = (len(run),) + tuple(run[0].shape)
            new += list(self._muon_run(group, run, flat[pos:pos + math.prod(shape)].view(shape)).unbind(0))
            pos += math.prod(shape)
        if SMALL_FLAT and self.tw_mflat is not None:
            torch.cat([t.reshape(-1) for t in new], out=self.tw_mflat)
        else:
            torch._foreach_copy_(params, new)
    @torch.no_grad()
    def _muon_step(self):
        if not self.muon_slots:
            return
        params = [p for p, _ in self.muon_slots]
        p0 = params[0]
        flat = self._buffer("muon_flat", (self.world * self.muon_segment,), p0.dtype, p0.device)
        views = [flat[o:o + p.numel()].view_as(p) for p, o in self.muon_slots]
        torch._foreach_copy_(views, [p.grad if p.grad is not None else torch.zeros_like(p) for p in params])
        for p in params:
            p.grad = None
        if self.world > 1:
            segment = self._buffer("muon_segment", (self.muon_segment,), p0.dtype, p0.device)
            self._muon_collective(flat, segment, reduce=True)
        else:
            segment = flat
        for group, run, pos in self.muon_runs:
            shape = (len(run),) + tuple(run[0].shape)
            mine = segment[pos:pos + math.prod(shape)].view(shape)
            mine.copy_(self._muon_run(group, run, mine))
        if self.world == 1:
            torch._foreach_copy_(params, views)
            return
        full = self._muon_gather(flat, segment)
        base = self.rank * self.muon_segment
        torch._foreach_copy_(params, [(segment[o - base:o - base + p.numel()] if id(p) in self.muon_own else
                                       full[o:o + p.numel()]).view_as(p) for p, o in self.muon_slots])
    @torch.no_grad()
    def stage_scalars(self, extra=()):
        jobs, sc, dev = [], [], None
        for group in self.param_groups:
            if group["kind"] != "adamw" or group.get("local"):
                continue
            b1, b2 = group["betas"]
            for p in group["params"]:
                state = self.state[p]
                if not state:
                    return
                if self.m1 is not None and self.m1.coalesce and id(p) in self.m1.cset:
                    continue
                t_, lr, wd = state["step"] + 1, group["lr"], group["weight_decay"]
                sc.append([1 - lr * wd, 1 - b1 ** t_, 1 - b2 ** t_, -lr, 1 - b1, 1 - b2])
                dev = p.device
        if self.m1 is not None and self.m1.coalesce:
            for _bi, t, _st, _ln, _at in self.m1.csegs:
                group = self.m1.cgroup[t]
                b1, b2 = group["betas"]
                t_, lr, wd = self.state[self.m1.adamw_params[t]]["step"] + 1, group["lr"], group["weight_decay"]
                sc.append([1 - lr * wd, 1 - b1 ** t_, 1 - b2 ** t_, -lr, 1 - b1, 1 - b2])
                dev = self.m1.cmaster.device
        if sc:
            jobs.append(("adamw", self._buffer("adamw_scalars", (len(sc), 6), torch.float32, dev), sc))
        for group, run in [(g, r) for g, r, _pos in self.muon_runs] + list(self.muon_small):
            state = self.state[run[0]]
            if "scalars" not in state:
                return
            shape = (len(run),) + tuple(run[0].shape)
            lr = group["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5
            jobs.append((("muon", id(run[0])), state["scalars"],
                         [group["momentum"], 1 - group["momentum"], lr, lr * group["weight_decay"]]))
        jobs = jobs + list(extra)
        if E1_SCALAR_ARENA and jobs and jobs[0][1].device.type == "neuron":
            pairs = []
            for key, buf, values in jobs:
                pairs.append((buf, torch.tensor(values, dtype=buf.dtype)))
                base = buf._base if buf._base is not None else buf
                _SC_CACHE[key] = (base, values)
            _e1_scalar_upload(pairs)
            return
        for key, buf, values in jobs:
            _scalars_to(buf, values, key)
    @torch.no_grad()
    def step(self):
        self._small_reduced = False
        if (COALESCE_OPT or E1_SMALL_AR) and self.world > 1:
            small = [p for g in self.param_groups if g["kind"] == "adamw" and not g.get("local")
                     for p in g["params"] if p.numel() < 1024 or g.get("replicate")]
            small += [p for _g, run in self.muon_small for p in run]
            if small:
                for p in small:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                flat = torch.cat([p.grad.reshape(-1) for p in small])
                dist.all_reduce(flat, op=dist.ReduceOp.AVG)
                if SMALL_FLAT:
                    for p, part in zip(small, flat.split([p.numel() for p in small])):
                        p.grad = part.view_as(p)
                else:
                    torch._foreach_copy_([p.grad for p in small], [part.view_as(p) for p, part in zip(small, flat.split([p.numel() for p in small]))])
                self._small_reduced = True
        self._adamw_step()
        if self.m1 is not None:
            self.m1.muon_step()
            self.m1.gather_adamw()
        else:
            self._muon_step()
        _tt("muon.done")
        self._muon_small_step()
        self._small_reduced = False
def _m1c_flat_plan(numels, W, pad, cap):
    def c_min(lo, hi):
        return -(-sum(numels[lo:hi]) // (W * pad)) * pad
    spans, first = [], 0
    for i in range(1, len(numels) + 1):
        if i == len(numels) or c_min(first, i + 1) > cap:
            spans.append((first, i))
            first = i
    out, O, base = [], 0, 0
    for lo, hi in spans:
        N = sum(numels[lo:hi])
        offs = [sum(numels[lo:k]) for k in range(lo, hi)]
        c0 = c_min(lo, hi)
        g = 0
        for o in offs:
            g = math.gcd(g, o)
        c, aligned = c0, g == 0
        if g:
            top, d, best = max(c0, min(2 * c0, cap)), 1, None
            while d * d <= g:
                if g % d == 0:
                    for q in (d, g // d):
                        if q % pad == 0 and c0 <= q <= top and (best is None or q < best):
                            best = q
                d += 1
            if best is not None:
                c, aligned = best, True
        out.append(dict(first=lo, end=hi, O=O, N=N, c=c, base=base, aligned=aligned))
        O, base = O + N, base + c
    return out
TAIL_PADS = True
def _tail_pow2(w: int) -> bool:
    return w > 0 and (w & (w - 1)) == 0
def _tail_cast_scale(src, out, inv):
    out.copy_(src.to(torch.float32) * inv)
_TAIL_CAST_SCALE: dict = {}
def _tail_scale_inplace(t, inv):
    t.copy_(t * inv)
_TAIL_SCALE_IP: dict = {}
def _tail_scale_(t, world):
    if t.device.type != "neuron":
        t.mul_(1.0 / world)
        return
    fn = _TAIL_SCALE_IP.get(world)
    if fn is None:
        inv = 1.0 / world
        fn = _TAIL_SCALE_IP[world] = neuron_compile(lambda a: _tail_scale_inplace(a, inv))
    fn(t)
def _tail_cast_scale_into(src, out, world):
    fn = _TAIL_CAST_SCALE.get(world)
    if fn is None:
        inv = 1.0 / world
        fn = _TAIL_CAST_SCALE[world] = neuron_compile(lambda a, b: _tail_cast_scale(a, b, inv))
    fn(src, out)
def _tail_zero_pads(m1):
    st = getattr(m1, "tail_pads", None)
    if st is None:
        n = max(b - a for a, b in m1.pad)
        z = torch.zeros(n, dtype=m1.gflat.dtype, device=m1.gflat.device)
        st = m1.tail_pads = ([m1.gflat[a:b] for a, b in m1.pad], [z[:b - a] for a, b in m1.pad])
    torch._foreach_copy_(st[0], st[1])
class Zero1Masters:
    def __init__(self, opt: "MuonAdamW", model: "GPT"):
        if opt.world < 2:
            raise ValueError("--zero1-masters needs more than one rank")
        if not opt.muon_slots:
            raise ValueError("--zero1-masters: no Muon matrices in the flat buffer")
        if COALESCE_OPT:
            raise ValueError("--zero1-masters does not support --coalesce-opt (its AdamW collectives borrow the flat buffer)")
        self.opt, self.world, self.rank = opt, opt.world, opt.rank
        W, S = opt.world, opt.muon_segment
        dev = opt.muon_slots[0][0].device
        cdt = COMPUTE_DTYPE
        csize = torch.empty(0, dtype=cdt).element_size()
        tbl = getattr(model, "bigram_embed", None)
        skip = {id(tbl.weight)} if tbl is not None else set()
        self.adamw_params = [p for g in opt.param_groups if g["kind"] == "adamw" and not g.get("local") and not g.get("replicate")
                             for p in g["params"] if p.numel() >= 1024 and id(p) not in skip]
        managed = [p for p, _o in opt.muon_slots] + self.adamw_params
        owner = {}
        for mod in model.modules():
            w = mod._parameters.get("weight") if isinstance(mod, (nn.Linear, nn.Embedding)) else None
            if w is not None:
                owner.setdefault(id(w), mod)
        missing = [tuple(p.shape) for p in managed if id(p) not in owner]
        if missing:
            raise ValueError(f"--zero1-masters: parameters that are no Linear / Embedding weight: {missing[:4]}")
        for p in self.adamw_params:
            if p.shape[0] % W:
                raise ValueError(f"AdamW tensor rows {p.shape[0]} must be divisible by world size {W}")
        A = sum(p.numel() for p in self.adamw_params)
        self.rs16 = bool(M1_RS_BF16)
        n_buf = -(-max(W * S * (2 if self.rs16 else 4) // csize, W * S + A) // 1024) * 1024
        self.buf = torch.zeros(n_buf, dtype=cdt, device=dev)
        if self.rs16:
            self.flat32 = None
            self.gflat = (self.buf if cdt == torch.bfloat16 else self.buf.view(torch.bfloat16))[:W * S]
            self.stage32 = self.buf if cdt == torch.float32 else self.buf.view(torch.float32)
        else:
            self.flat32 = (self.buf if cdt == torch.float32 else self.buf.view(torch.float32))[:W * S]
            self.gflat = self.stage32 = self.flat32
        self.full16 = self.buf[:W * S]
        self.muon_master = torch.zeros(S, dtype=torch.float32, device=dev)
        base = self.rank * S
        self.work = {}
        load = [0] * W
        for p, o in opt.muon_slots:
            if id(p) in opt.muon_own:
                self.muon_master[o - base:o - base + p.numel()].copy_(p.detach().reshape(-1))
            self.work[id(p)] = self.full16[o:o + p.numel()].view(p.shape)
            self.work[id(p)].copy_(p.detach())
            load[o // S] += p.numel()
        self.adamw_master = {}
        off = W * S
        self._flat_setup(dev)
        for p in self.adamw_params:
            rows = p.shape[0] // W
            if not self.coalesce:
                self.adamw_master[id(p)] = p.detach()[self.rank * rows:(self.rank + 1) * rows].clone()
            self.work[id(p)] = self.buf[off:off + p.numel()].view(p.shape)
            self.work[id(p)].copy_(p.detach())
            off += p.numel()
        self.pad = [(r * S + load[r], (r + 1) * S) for r in range(W) if load[r] < S]
        self.ghost = torch.full((max(p.numel() for p in managed),), float("nan"), dtype=torch.float32, device=dev)
        for p in managed:
            p.data = self.ghost[:p.numel()].view(p.shape)
        self.modules = []
        for p in managed:
            mod = owner[id(p)]
            mod.register_buffer("wc", self.work[id(p)], persistent=False)
            self.modules.append(mod)
        self.pending = []
        self.f8 = None
        opt.m1 = self
        _M1_REF[0] = self.buf
    @torch.no_grad()
    def muon_step(self) -> None:
        opt = self.opt
        params = [p for p, _ in opt.muon_slots]
        if MUON_FLAT_CAT:
            _tw_muon_cat(self, params)
        else:
            views = [self.gflat[o:o + p.numel()].view_as(p) for p, o in opt.muon_slots]
            torch._foreach_copy_(views, [p.grad if p.grad is not None else torch.zeros_like(p) for p in params])
        for p in params:
            p.grad = None
        if TAIL_PADS and not MUON_FLAT_CAT and len(self.pad) > 1:
            _tail_zero_pads(self)
        else:
            for a, b in ([] if MUON_FLAT_CAT else self.pad):
                self.gflat[a:b].zero_()
        segment = opt._buffer("muon_segment", (opt.muon_segment,), torch.float32, self.gflat.device)
        if self.rs16:
            seg_rs = opt._buffer("muon_segment16" if COMPUTE_DTYPE == torch.bfloat16 else "muon_rs16", (opt.muon_segment,),
                                 torch.bfloat16, self.gflat.device)
            opt._muon_collective(self.gflat, seg_rs, reduce=True, op=dist.ReduceOp.SUM)
            if TAIL_PADS and _tail_pow2(self.world):
                _tail_cast_scale_into(seg_rs, segment, self.world)
            else:
                segment.copy_(seg_rs)
                segment.mul_(_tail_s(1.0 / self.world, segment))
        else:
            opt._muon_collective(self.flat32, segment, reduce=True)
        for group, run, pos in opt.muon_runs:
            shape = (len(run),) + tuple(run[0].shape)
            n = math.prod(shape)
            master = self.muon_master[pos:pos + n].view(shape)
            master.copy_(opt._muon_run(group, run, segment[pos:pos + n].view(shape), master))
        if self.cdue:
            self.cdue = False
            self.flat_gather()
        seg16 = opt._buffer("muon_segment16", (opt.muon_segment,), COMPUTE_DTYPE, self.gflat.device)
        seg16.copy_(self.muon_master)
        if self.f8 is not None:
            self.f8_gather(seg16)
        else:
            opt._muon_collective(self.full16, seg16, reduce=False)
    def f8_setup(self, model) -> str:
        opt, W, S = self.opt, self.world, self.opt.muon_segment
        if not (FP8_MLP and MLP_PK):
            return "f8-own: off (needs --fp8-mlp and --mlp-pk)"
        offs = {id(p): o for p, o in opt.muon_slots}
        mlps = [m for m in model.modules() if all(n in m._buffers for n in ("w1t8", "w1n8", "w2t8", "w2n8", "f8s"))
                and isinstance(getattr(m, "c_fc", None), nn.Linear) and isinstance(getattr(m, "c_proj", None), nn.Linear)]
        if not mlps:
            return "f8-own: off (no module with FP8 MLP packs)"
        mats = []
        for mlp in mlps:
            for p, names in ((mlp.c_fc.weight, ("w1t8", "w1n8")), (mlp.c_proj.weight, ("w2t8", "w2n8"))):
                if id(p) not in offs or (2 * offs[id(p)]) % 512 or any(n not in mlp._buffers for n in names):
                    return "f8-own: off (an MLP matrix outside the Muon flat buffer, unaligned, or without packs)"
                mats.append((mlp, names, p, offs[id(p)]))
        dev = self.full16.device
        if self.full16.dtype != torch.bfloat16:
            return "f8-own: off (needs the BF16 working copies of a Neuron run)"
        b8 = self.full16.view(torch.uint8)
        seg16 = opt._buffer("muon_segment16", (S,), COMPUTE_DTYPE, dev)
        base = self.rank * S
        cnt, loc = [0] * W, []
        for _m, _n, _p, o in mats:
            loc.append((o // S, cnt[o // S]))
            cnt[o // S] += 1
        K = -(-max(2, 2 * max(cnt)) // 32) * 32
        ref = None
        if os.environ.get("F8OWN_CHECK") == "1":
            ref = [(torch.zeros_like(m.w1t8), torch.zeros_like(m.w2t8), torch.zeros_like(m.w1n8), torch.zeros_like(m.w2n8),
                    torch.zeros_like(m.f8s)) for m in mlps]
            _MLP_PACK_F8([m.c_fc.wc for m in mlps], [m.c_proj.wc for m in mlps], [x[0] for x in ref], [x[1] for x in ref],
                         [x[2] for x in ref], [x[3] for x in ref], [x[4] for x in ref])
        self.f8_masters, self.f8_seg, bufs, idx = [], [], [], []
        freed = 0
        for (mlp, (tn, nn_), p, o), (r, k) in zip(mats, loc):
            R, C = p.shape
            n = R * C
            for nm, shp in ((tn, (C, R)), (nn_, (R, C))):
                bufs.append((mlp, nm, tuple(mlp._buffers[nm].shape)))
                freed += mlp._buffers[nm].numel()
            mlp._buffers[tn] = b8[2 * o:2 * o + n].view(C, R)
            mlp._buffers[nn_] = b8[2 * o + n:2 * o + 2 * n].view(R, C)
            if r == self.rank:
                q = o - base
                self.f8_masters.append(self.muon_master[q:q + n].view(R, C))
                self.f8_seg += [seg16[q:q + n // 2], seg16[q + n // 2:q + n]]
            idx += [r * K + 2 * k, r * K + 2 * k + 1]
        self.f8_own = torch.zeros(K, dtype=torch.float32, device=dev)
        self.f8_all = torch.zeros(W * K, dtype=torch.float32, device=dev)
        self.f8_idx = torch.tensor(idx, dtype=torch.int64, device=dev).view(len(mlps), 4)
        self.f8_scs = [m.f8s for m in mlps]
        self.f8 = dict(K=K, bufs=bufs)
        _F8_OWN_ON[0] = True
        seg16.copy_(self.muon_master)
        self.f8_gather(seg16)
        msg = (f"f8-own: on ({len(mats)} MLP matrices' E4M3 packs in their working-copy slots of the M1 buffer, {freed / 2**30:.3f} GiB "
               f"of pack buffers released per rank; this rank packs {len(self.f8_masters)}, scale pairs all-gathered [{W} x {K}])")
        if ref is not None:
            ok = all(torch.equal(getattr(m, nm), rx) for m, x in zip(mlps, ref)
                     for nm, rx in zip(("w1t8", "w2t8", "w1n8", "w2n8", "f8s"), x))
            print(f"f8-own check (F8OWN_CHECK=1) rank {self.rank}: the gathered packs and scale rows are "
                  f"{'BITWISE equal to' if ok else 'DIFFERENT from'} mlp_pack's", flush=True)
        return msg
    @torch.no_grad()
    def f8_gather(self, seg16) -> None:
        opt = self.opt
        if self.f8_masters:
            ts, ns, vals = _F8_OWN_PACK(self.f8_masters)
            outs = []
            for t_, n_ in zip(ts, ns):
                outs += [t_.view(torch.bfloat16).view(-1), n_.view(torch.bfloat16).view(-1)]
            torch._foreach_copy_(self.f8_seg, outs)
            self.f8_own[:vals.numel()].copy_(vals)
        opt._muon_collective(self.full16, seg16, reduce=False)
        if self.world > 1:
            dist.all_gather_into_tensor(self.f8_all, self.f8_own)
        else:
            self.f8_all.copy_(self.f8_own)
        _F8_SCALES(self.f8_all, self.f8_idx, self.f8_scs)
    @torch.no_grad()
    def f8_restore16(self) -> None:
        opt = self.opt
        seg16 = opt._buffer("muon_segment16", (opt.muon_segment,), COMPUTE_DTYPE, self.full16.device)
        seg16.copy_(self.muon_master)
        opt._muon_collective(self.full16, seg16, reduce=False)
        for m, nm, shp in self.f8["bufs"]:
            m._buffers[nm] = torch.zeros(shp, dtype=torch.uint8, device=self.full16.device)
        self.f8 = None
        _F8_OWN_ON[0] = False
    def _flat_setup(self, dev) -> None:
        self.coalesce = bool(M1_COALESCE_ADAMW) and bool(self.adamw_params)
        self.cdue = False
        self.cmaster, self.cm, self.cv = None, [], []
        if not self.coalesce:
            return
        W, S, r = self.world, self.opt.muon_segment, self.rank
        numels = [p.numel() for p in self.adamw_params]
        self.ccap = max(M1_COALESCE_PAD, M1_COALESCE_BUCKET_BYTES // 4)
        if self.rs16:
            self.ccap = max(M1_COALESCE_PAD, min(self.ccap, S // 2 // M1_COALESCE_PAD * M1_COALESCE_PAD))
        self.cbuckets = _m1c_flat_plan(numels, W, M1_COALESCE_PAD, self.ccap)
        self.cset = {id(p) for p in self.adamw_params}
        self.cids = [id(p) for p in self.adamw_params]
        self.coffs = [sum(numels[:i]) for i in range(len(numels))]
        self.cT = sum(b["c"] for b in self.cbuckets)
        self.cmax = max(b["c"] for b in self.cbuckets)
        group_of = {id(p): g for g in self.opt.param_groups for p in g["params"]}
        self.cgroup = [group_of[id(p)] for p in self.adamw_params]
        self.csegs = []
        for bi, b in enumerate(self.cbuckets):
            lo, hi = b["O"] + r * b["c"], b["O"] + (r + 1) * b["c"]
            for t in range(b["first"], b["end"]):
                s, e = max(lo, self.coffs[t]), min(hi, self.coffs[t] + numels[t])
                if s < e:
                    self.csegs.append((bi, t, s - self.coffs[t], e - s, b["base"] + s - lo))
        self.cmaster = torch.zeros(self.cT, dtype=torch.float32, device=dev)
        for _bi, t, st, ln, at in self.csegs:
            self.cmaster[at:at + ln].copy_(self.adamw_params[t].detach().reshape(-1)[st:st + ln])
        self.cm = [torch.zeros(ln, dtype=torch.float32, device=dev) for _bi, _t, _st, ln, _at in self.csegs]
        self.cv = [torch.zeros(ln, dtype=torch.float32, device=dev) for _bi, _t, _st, ln, _at in self.csegs]
        csize = torch.empty(0, dtype=COMPUTE_DTYPE).element_size()
        self.c_stage, self.c_seg = self.cmax <= S and W * self.cmax <= self.stage32.numel(), self.cT <= S
        self.c_direct = [W * S + b["O"] + W * b["c"] <= self.buf.numel() for b in self.cbuckets]
        own = sum(ln for _bi, _t, _st, ln, _at in self.csegs)
        self.cextra = ((self.cT - sum(numels) // W) * 4 + (own - sum(numels) // W) * 8
                       + (0 if self.c_stage else W * self.cmax * (4 + csize) + self.cmax * csize) + (0 if self.c_seg else self.cT * 4))
    def rs16_info(self) -> str:
        W, S = self.world, self.opt.muon_segment
        gib = self.buf.numel() * self.buf.element_size() / 2**30
        if not self.rs16:
            return (f"m1-rs-bf16: off (the Muon gradient flat in FP32: {W * S:,} elements, {W * S * 4 / 2**30:.3f} GiB; M1 buffer "
                    f"{gib:.3f} GiB)")
        cap = getattr(self, "ccap", None)
        cmax = max((b["c"] for b in getattr(self, "cbuckets", [])), default=0)
        return (f"m1-rs-bf16: on (the Muon gradient flat in BF16: {W * S:,} elements, {W * S * 2 / 2**30:.3f} GiB; reduce-scatter SUM "
                f"in BF16 in {self.opt.muon_chunks} call(s) per step, the mean scaled by 1/{W} in FP32; the AdamW buckets FP32, per-rank "
                f"ranges capped at {cap if cap is None else format(cap, ',')} elements (S / 2), largest {cmax:,}; M1 buffer {gib:.3f} GiB "
                f"({self.buf.dtype}), staging {'borrowed' if getattr(self, 'c_stage', True) else 'own'})")
    def coalesce_info(self) -> str:
        al = sum(1 for b in self.cbuckets if b["aligned"])
        return (f"m1-coalesce-adamw: on (flat), {len(self.adamw_params)} sharded AdamW tensors in {len(self.cbuckets)} bucket(s): "
                f"{len(self.cbuckets)} reduce-scatter(s) + {len(self.cbuckets)} all-gather(s) per step; per-rank ranges "
                f"{[b['c'] for b in self.cbuckets]} elements ({al} aligned); rank {self.rank}: {len(self.csegs)} segment(s), "
                f"{sum(s[3] for s in self.csegs):,} elements; contiguous pack into "
                f"{'flat32' if self.c_stage else 'an own buffer'}, segments {'muon_segment' if self.c_seg else 'own'}, "
                f"gathers straight into the working copies {sum(self.c_direct)} of {len(self.c_direct)}; extra bytes per rank "
                f"{self.cextra:,} ({COMPUTE_DTYPE})")
    @torch.no_grad()
    def flat_reduce_scatter(self, cpend):
        if [id(p) for p, _g in cpend] != self.cids:
            raise RuntimeError("--m1-coalesce-adamw: the sharded AdamW tensors differ from Zero1Masters' plan")
        W, S, opt, dev = self.world, self.opt.muon_segment, self.opt, self.cmaster.device
        out = (opt._buffer("muon_segment", (S,), torch.float32, dev) if self.c_seg
               else opt._buffer("m1c_segment", (self.cT,), torch.float32, dev))[:self.cT]
        stage_all = self.stage32 if self.c_stage else opt._buffer("m1c_stage32", (W * self.cmax,), torch.float32, dev)
        if ADAMW_RS_BF16:
            stage_all = ((self.buf if self.buf.dtype == torch.bfloat16 else self.buf.view(torch.bfloat16)) if self.c_stage
                         else opt._buffer("m1c_stage16rs", (W * self.cmax,), torch.bfloat16, dev))
            own16 = not (COMPUTE_DTYPE == torch.bfloat16 and self.cmax <= S)
            rs16 = opt._buffer("m1c_rs16" if own16 else "muon_segment16", (self.cmax if own16 else S,), torch.bfloat16, dev)
        for b in self.cbuckets:
            stage = stage_all[:W * b["c"]]
            dst, src = [], []
            for t in range(b["first"], b["end"]):
                p, g = cpend[t]
                o = self.coffs[t] - b["O"]
                if g is None:
                    stage[o:o + p.numel()].zero_()
                elif not g.is_contiguous():
                    dst.append(stage[o:o + p.numel()].view(g.shape))
                    src.append(g)
                else:
                    dst.append(stage[o:o + p.numel()])
                    src.append(g.reshape(-1))
            torch._foreach_copy_(dst, src)
            if ADAMW_RS_BF16:
                dist.reduce_scatter_tensor(rs16[:b["c"]], stage, op=dist.ReduceOp.SUM)
                if TAIL_PADS and _tail_pow2(W):
                    _tail_cast_scale_into(rs16[:b["c"]], out[b["base"]:b["base"] + b["c"]], W)
                else:
                    out[b["base"]:b["base"] + b["c"]].copy_(rs16[:b["c"]]).mul_(_tail_s(1.0 / W, out))
            else:
                dist.reduce_scatter_tensor(out[b["base"]:b["base"] + b["c"]], stage, op=dist.ReduceOp.AVG)
        return out
    @torch.no_grad()
    def flat_gather(self) -> None:
        W, S, opt, dev = self.world, self.opt.muon_segment, self.opt, self.cmaster.device
        src_all = (opt._buffer("muon_segment16", (S,), COMPUTE_DTYPE, dev) if self.c_stage
                   else opt._buffer("m1c_segment16", (self.cmax,), COMPUTE_DTYPE, dev))
        for bi, b in enumerate(self.cbuckets):
            c, lo = b["c"], W * S + b["O"]
            src = src_all[:c]
            src.copy_(self.cmaster[b["base"]:b["base"] + c])
            if self.c_direct[bi]:
                dist.all_gather_into_tensor(self.buf[lo:lo + W * c], src)
            else:
                stage = (self.full16 if self.c_stage else opt._buffer("m1c_stage16", (W * self.cmax,), COMPUTE_DTYPE, dev))[:W * c]
                dist.all_gather_into_tensor(stage, src)
                self.buf[lo:lo + b["N"]].copy_(stage[:b["N"]])
    @torch.no_grad()
    def _flat_full(self, chunks, scratch=None) -> dict:
        W, out = self.world, {}
        for bi, b in enumerate(self.cbuckets):
            full = scratch[:W * b["c"]] if scratch is not None else torch.empty(W * b["c"], dtype=torch.float32, device=self.cmaster.device)
            dist.all_gather_into_tensor(full, chunks(bi))
            for t in range(b["first"], b["end"]):
                p = self.adamw_params[t]
                v = full[self.coffs[t] - b["O"]:self.coffs[t] - b["O"] + p.numel()].view(p.shape)
                out[id(p)] = v.clone() if scratch is not None else v
        return out
    @torch.no_grad()
    def logical_moments(self) -> dict:
        res = []
        for moments in (self.cm, self.cv):
            def chunk(bi, moments=moments):
                b = self.cbuckets[bi]
                x = torch.zeros(b["c"], dtype=torch.float32, device=self.cmaster.device)
                for (sbi, _t, _st, ln, at), m in zip(self.csegs, moments):
                    if sbi == bi:
                        x[at - b["base"]:at - b["base"] + ln].copy_(m)
                return x
            res.append(self._flat_full(chunk))
        return {k: (res[0][k], res[1][k]) for k in res[0]}
    @torch.no_grad()
    def gather_adamw(self) -> None:
        for p, shard in self.pending:
            dist.all_gather_into_tensor(self.work[id(p)], shard.to(COMPUTE_DTYPE))
        self.pending = []
    @torch.no_grad()
    def logical(self, params) -> list:
        opt = self.opt
        base = self.rank * opt.muon_segment
        slot = {id(p): o for p, o in opt.muon_slots}
        out = []
        fulls = (self._flat_full(lambda bi: self.cmaster[self.cbuckets[bi]["base"]:self.cbuckets[bi]["base"] + self.cbuckets[bi]["c"]])
                 if self.coalesce else {})
        for p in params:
            if id(p) in fulls:
                out.append(fulls[id(p)])
                continue
            if id(p) in slot and id(p) in opt.muon_own:
                o = slot[id(p)]
                out.append(self.muon_master[o - base:o - base + p.numel()].view(p.shape))
            elif id(p) in slot:
                out.append(self.work[id(p)].float())
            elif id(p) in self.adamw_master:
                full = torch.empty(p.shape, dtype=torch.float32, device=self.buf.device)
                dist.all_gather_into_tensor(full, self.adamw_master[id(p)])
                out.append(full)
            else:
                out.append(p)
        return out
    def nbytes(self) -> dict:
        def nb(*ts):
            return sum(t.numel() * t.element_size() for t in ts)
        flat = [self.cmaster] if self.coalesce else []
        return dict(masters=nb(self.muon_master, *self.adamw_master.values(), *flat), buffer=nb(self.buf), ghost=nb(self.ghost),
                    network_fp32=4 * sum(p.numel() for p, _o in self.opt.muon_slots) + 4 * sum(p.numel() for p in self.adamw_params))
    @torch.no_grad()
    def unshard(self) -> None:
        if self.f8 is not None:
            self.f8_restore16()
        opt = self.opt
        base = self.rank * opt.muon_segment
        for p, o in opt.muon_slots:
            if id(p) in opt.muon_own:
                p.data = self.muon_master[o - base:o - base + p.numel()].view(p.shape).clone()
            else:
                p.data = self.work[id(p)].to(dtype=torch.float32, copy=True)
        fulls = {}
        if self.coalesce:
            fulls = self._flat_full(lambda bi: self.cmaster[self.cbuckets[bi]["base"]:self.cbuckets[bi]["base"] + self.cbuckets[bi]["c"]],
                                    scratch=self.stage32 if self.c_stage else None)
        for p in self.adamw_params:
            if id(p) in fulls:
                p.data = fulls[id(p)] if self.c_stage else fulls[id(p)].clone()
                continue
            full = torch.empty(p.shape, dtype=torch.float32, device=self.buf.device)
            dist.all_gather_into_tensor(full, self.adamw_master[id(p)])
            p.data = full
        for mod in self.modules:
            del mod._buffers["wc"]
        opt.m1 = None
        self.work, self.adamw_master, self.modules = {}, {}, []
        self.buf = self.flat32 = self.full16 = self.ghost = self.muon_master = None
        _M1_REF[0] = None
        self.gflat = self.stage32 = None
        self.cmaster, self.cm, self.cv = None, [], []
def _ema_update(emas, ws, coef):
    for e, w in zip(emas, ws):
        e.mul_(coef[0]).add_(w * coef[1])
_EMA_UPDATE = neuron_compile(_ema_update)
class WeightEMA:
    def __init__(self, optimizer: "MuonAdamW", exclude, decay: float, start: float, every: int = 1):
        if not 0.0 < decay < 1.0 or every < 1 or not 0.0 <= start <= 1.0:
            raise ValueError(f"EMA needs 0 < decay < 1, every >= 1 and 0 <= start <= 1 (got {decay}, {every}, {start})")
        self.opt, self.decay, self.start, self.every = optimizer, decay, start, every
        self.world, self.rank = optimizer.world, optimizer.rank
        skip = {id(p) for p in exclude}
        self.direct = []
        self.gather = []
        with torch.no_grad():
            for group in optimizer.param_groups:
                if group.get("local"):
                    continue
                for p in group["params"]:
                    if id(p) in skip:
                        continue
                    if group["kind"] == "adamw":
                        if self.world > 1 and p.numel() >= 1024 and not group.get("replicate"):
                            rows = p.shape[0] // self.world
                            self.gather.append((p, p.detach()[self.rank * rows:(self.rank + 1) * rows]))
                        else:
                            self.direct.append((p, p.detach()))
                    elif id(p) in optimizer.muon_own or p.numel() < MUON_FLAT_MIN_NUMEL or group.get("replicate"):
                        self.direct.append((p, p.detach()))
        self.srcs = [s for _p, s in self.direct + self.gather]
        self.emas = [torch.zeros(s.shape, dtype=torch.float32, device=s.device) for s in self.srcs]
        dev = self.srcs[0].device if self.srcs else torch.device("cpu")
        self.coef_start = torch.tensor([0.0, 1.0], dtype=torch.float32).to(dev)
        self.coef = torch.tensor([decay, 1.0 - decay], dtype=torch.float32).to(dev)
        self.start_step, self.start_progress, self.since, self.updates = -1, None, 0, 0
        if self.srcs:
            with torch.no_grad():
                _EMA_UPDATE(self.emas, self.srcs, self.coef_start)
    def nbytes(self) -> int:
        return sum(e.numel() * e.element_size() for e in self.emas)
    @torch.no_grad()
    def update(self, step: int, progress: float) -> None:
        if self.start_step < 0:
            if progress < self.start:
                return
            self.start_step, self.start_progress = step, progress
            if self.srcs:
                _EMA_UPDATE(self.emas, self.srcs, self.coef_start)
            print0(f"ema: started at step {step} (progress {progress:.3f}), decay {self.decay}, every {self.every} "
                   f"step(s), {self.nbytes() / 2**20:.1f} MiB per rank")
            return
        self.since += 1
        if self.since % self.every == 0:
            if self.srcs:
                _EMA_UPDATE(self.emas, self.srcs, self.coef)
            self.updates += 1
    def info(self) -> dict:
        return dict(decay=self.decay, start=self.start, every=self.every, start_step=self.start_step,
                    start_progress=self.start_progress, updates=self.updates)
    @torch.no_grad()
    def finalize(self) -> dict | None:
        if self.start_step < 0:
            print0("ema: never started (progress stayed below --ema-start): the trained weights are saved")
            return None
        n_direct = len(self.direct)
        if n_direct:
            torch._foreach_copy_([p for p, _s in self.direct], self.emas[:n_direct])
        for (p, _s), e in zip(self.gather, self.emas[n_direct:]):
            dist.all_gather_into_tensor(p, e)
        opt = self.opt
        if self.world > 1 and opt.muon_slots:
            p0 = opt.muon_slots[0][0]
            flat = opt._buffer("muon_flat", (self.world * opt.muon_segment,), p0.dtype, p0.device)
            segment = opt._buffer("muon_segment", (opt.muon_segment,), p0.dtype, p0.device)
            base = self.rank * opt.muon_segment
            own = [(p, o) for p, o in opt.muon_slots if id(p) in opt.muon_own]
            rest = [(p, o) for p, o in opt.muon_slots if id(p) not in opt.muon_own]
            if own:
                torch._foreach_copy_([segment[o - base:o - base + p.numel()].view_as(p) for p, o in own], [p for p, _o in own])
            full = opt._muon_gather(flat, segment)
            if rest:
                torch._foreach_copy_([p for p, _o in rest], [full[o:o + p.numel()].view_as(p) for p, o in rest])
        info = self.info()
        print0(f"ema: the average ({info['updates']} updates since step {self.start_step}) written into the model")
        return info
ZEMA_DECAY = 0.997
ZEMA_START = 0.8
ZEMA_WARM = os.environ.get("R2_ZEMA_WARM", "1") == "1"
LR_TAIL_FLOOR = 0.4
class ShardEMA:
    def __init__(self, opt, m1, exclude, decay: float, start: float):
        if not 0.0 < decay < 1.0 or not 0.0 <= start <= 1.0:
            raise ValueError(f"shard EMA needs 0 < decay < 1 and 0 <= start <= 1 (got {decay}, {start})")
        self.opt, self.m1, self.decay, self.start = opt, m1, decay, start
        skip = {id(p) for p in exclude} | {id(p) for p, _o in opt.muon_slots} | {id(p) for p in m1.adamw_params}
        self.direct = [p for g in opt.param_groups if not g.get("local") for p in g["params"] if id(p) not in skip]
        masters = [m1.muon_master] + ([m1.cmaster] if m1.coalesce else list(m1.adamw_master.values()))
        self.n_masters = len(masters)
        self.srcs = masters + [p.detach() for p in self.direct]
        self.emas = [torch.zeros(s.shape, dtype=torch.float32, device=s.device) for s in self.srcs]
        dev = self.srcs[0].device
        self.coef_start = torch.tensor([0.0, 1.0], dtype=torch.float32).to(dev)
        self.coef = torch.tensor([decay, 1.0 - decay], dtype=torch.float32).to(dev)
        self.start_step, self.start_progress, self.updates, self.done = -1, None, 0, None
        if ZEMA_WARM and self.srcs and self.srcs[0].device.type == "neuron":
            with torch.no_grad():
                _EMA_UPDATE(self.emas, self.srcs, self.coef)
                torch._foreach_zero_(self.emas)
    def nbytes(self) -> int:
        return sum(e.numel() * e.element_size() for e in self.emas)
    @torch.no_grad()
    def update(self, step: int, progress: float) -> None:
        if self.start_step < 0:
            if progress < self.start:
                return
            self.start_step, self.start_progress = step, progress
            print0(f"shard-ema: started at step {step} (progress {progress:.3f}), decay {self.decay}, zero-initialised with bias "
                   f"correction 1 / (1 - decay^n), {self.nbytes() / 2**20:.1f} MiB per rank")
        _EMA_UPDATE(self.emas, self.srcs, self.coef)
        self.updates += 1
    def info(self) -> dict:
        return dict(kind="shard", decay=self.decay, start=self.start, start_step=self.start_step, start_progress=self.start_progress,
                    updates=self.updates)
    @torch.no_grad()
    def to_masters(self) -> None:
        if self.start_step < 0:
            print0("shard-ema: never started (progress stayed below its start): the trained weights are saved")
            return
        m1, opt = self.m1, self.opt
        scale = 1.0 / (1.0 - self.decay ** self.updates)
        torch._foreach_copy_(self.srcs[:self.n_masters], self.emas[:self.n_masters])
        torch._foreach_mul_(self.srcs[:self.n_masters], scale)
        if self.direct:
            torch._foreach_copy_(self.direct, self.emas[self.n_masters:])
            torch._foreach_mul_(self.direct, scale)
        if m1.f8 is None:
            seg16 = opt._buffer("muon_segment16", (opt.muon_segment,), COMPUTE_DTYPE, m1.full16.device)
            seg16.copy_(m1.muon_master)
            opt._muon_collective(m1.full16, seg16, reduce=False)
        self.done = self.info()
        print0(f"shard-ema: the average ({self.updates} updates since step {self.start_step}, bias correction x{scale:.4f}) written into the masters")
    def finalize(self):
        return self.done
def lr_net(lrm: float, step: int) -> float:
    return max(lrm, LR_TAIL_FLOOR) if step >= WARMUP_STEPS else lrm
SPAN_LM = True
SPAN_LM_K8 = True
SPAN_LM_ANCHOR = 8 if SPAN_LM_K8 else 10
SPAN_LM_LBIN16 = True
SPAN_LM_LBIN12 = True
SPAN_LM_LOAD = 0.95
SPAN_LM_DMAX = 63
SPAN_LM_COMPRESS = 'lzma'
SPAN_LM_ZBLOCK = 16384
SPAN_LM_ZRATIO = 0.0
SPAN_LM_ZTHREADS = 4
SPAN_LM_SHARDS = 0
SPAN_LM_PHASES_Z = dict(tap=0.02, reduce=0.62, sub=0.06, select=0.03, layout=0.08, compress=0.07, index=0.07, fit=0.025, write=0.025)
SPAN_LM_SAMPLE = 8
SPAN_LM_REPEAT = 2
SPAN_LM_MAX_RUN = 0
SPAN_LM_GAP_MAX = 512
SPAN_LM_RANK = "count"
SPAN_LM_TAP = False
SPAN_LM_DENSITY = True
SPAN_LM_WORKERS = 4
SPAN_LM_SHM_GB = 400.0
SPAN_LM_BYTES = 1_060_000_000
SPAN_LM_WINDOW_GUARD = True
SPAN_LM_POST = 1050.0 if SPAN_LM_WINDOW_GUARD else 900.0
SPAN_LM_DONE_MARGIN = 60.0
SPAN_LM_FIT_SCAN = 4096
SPAN_LM_FIT_ROWS = 512
SPAN_LM_FIT = "device"
SPAN_LM_FIT_UPDATES = 1
SPAN_LM_FIT_POSITIONS = 2048
SPAN_LM_FIT_BUDGET = 30.0
SPAN_LM_FIT_MIN_N = 100
SPAN_LM_FIT_MIN_T = 2.0
SPAN_LM_FIT_MIN_ROWS = 4
SPAN_LM_CPU_PROBE = 128
SPAN_LM_HARD_MARGIN = 5.0
SPAN_LM_GLOO_TIMEOUT = 70.0
SPAN_LM_CLEANUP_JOIN = 60.0
SPAN_LM_RESERVE = 50.0
SPAN_LM_EARLY_FINISH = True
SPAN_LM_GLOO_BOUND = True
SPAN_LM_GLOO_MIN = 5.0
SPAN_LM_LAUNCH_STEP = 40
SPAN_LM_PROBE_START = 600.0
SPAN_LM_PROBE_EVERY = 1800.0
SPAN_LM_MAX_SLOW = 0.03
SPAN_LM_TAP_SEG_ROWS = 4096
SPAN_LM_PHASES = dict(tap=0.10, reduce=0.50, sub=0.10, select=0.04, layout=0.10, index=0.08, fit=0.04, write=0.04)
SPAN_LM_PHASE_MIN = 0.9
SPAN_LM_REDUCE_SAFE = 0.7 if SPAN_LM_WINDOW_GUARD else 0.8
SPAN_LM_CALIB_RECORDS = 20_000_000
_SL_DIR = [None]
_SL_TAP = [None]
_SL_RESERVED = [-1]
_SL_GLOO = [None]
_SL_RESERVE0 = [0.0]
COUNT_LM_LAM_MAX = 0.98
_CL_U64 = _np.uint64
def _cl_fmix64(z):
    z ^= z >> _CL_U64(33)
    z *= _CL_U64(0xFF51AFD7ED558CCD)
    z ^= z >> _CL_U64(33)
    z *= _CL_U64(0xC4CEB9FE1A85EC53)
    z ^= z >> _CL_U64(33)
    return z
def count_lm_mix(z, ts, lam):
    m = lam > 0
    c = _np.zeros(lam.shape, dtype=_np.float32)
    c[m] = _np.log(lam[m] / (1.0 - lam[m]))
    dev = z.device
    t = torch.from_numpy(ts).to(dev)[..., None]
    mk = torch.from_numpy(m).to(dev)[..., None]
    cc = torch.from_numpy(c).to(device=dev, dtype=z.dtype)[..., None]
    hot = torch.arange(z.shape[-1], device=dev) == t
    zt = torch.where(hot, z, torch.zeros((), dtype=z.dtype, device=dev)).sum(-1, keepdim=True)
    b = cc + torch.logsumexp(z, dim=-1, keepdim=True)
    lae = torch.maximum(zt, b) + torch.log1p(torch.exp(-(zt - b).abs()))
    return torch.where(hot & mk, lae, z)
def count_lm_solve(q, wrong: float, lam_max: float = COUNT_LM_LAM_MAX) -> float:
    q = _np.asarray(q, dtype=_np.float64)
    def deriv(lam):
        return float(((1.0 - q) / ((1.0 - lam) * q + lam)).sum() - wrong / (1.0 - lam))
    if len(q) == 0 or deriv(0.0) <= 0.0:
        return 0.0
    if deriv(lam_max) >= 0.0:
        return lam_max
    lo, hi = 0.0, lam_max
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if deriv(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
def count_lm_gain(q, wrong: float, lam: float) -> float:
    if lam <= 0.0:
        return 0.0
    q = _np.asarray(q, dtype=_np.float64)
    return float(_np.log((1.0 - lam) * q + lam).sum() - _np.log(q).sum() + wrong * math.log(1.0 - lam))
def _cl_child_setup():
    try:
        os.nice(19)
    except OSError:
        pass
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass
    torch.set_num_threads(1)
    try:
        import pyarrow as _pa
        _pa.set_cpu_count(1)
        _pa.set_io_thread_count(1)
    except Exception:
        pass
def _cl_alive(ppid: int) -> bool:
    return os.getppid() == ppid
def count_lm_reserved_shard() -> int:
    allowed = [i for i in _prepare.PUBLIC_TRAIN_SHARDS if i < TRAIN_SHARD_LIMIT and i not in _prepare.PUBLIC_VAL_SHARDS]
    paths = _prepare.list_shard_paths(allowed, require_all=False)
    return max(_shard_index(p) for p in paths) if paths else -1
def count_lm_nontrained_bytes(state: dict, trained: set, extra: int) -> int:
    return sum(v.numel() * v.element_size() for k, v in state.items() if k not in trained) + extra
_SP_B = 0x9E3779B97F4A7C15
_SP_WSALT = 0x5851F42D4C957F2D
_SP_CSALT = 0x2545F4914F6CDD1D
_SP_ISALT = 0x94D049BB133111EB
_SP_RT0 = 0x1234567887654321
_SP_M64 = (1 << 64) - 1
_SP_SEP = -1
_SP_POSBITS = 29
_SP_POSMASK = (1 << 29) - 1
_SP_DMAX = 15
_SP_LOAD = 0.8
_SP_NPART = 256
_SP_OFFBITS = 38
_SP_GAPBITS = 10
_SP_LBINS = (24, 32, 48, 64, 128, 256)
_SP_NCODES = 8
_SP_BLOCK = 1 << 20
_SP_REC = _np.dtype([("k", "<u8"), ("p", "<u8")])
_SP_POW = [None, None]
def _sp_inv64(b: int) -> int:
    x = b
    for _ in range(7):
        x = (x * (2 - b * x)) & _SP_M64
    assert (x * b) & _SP_M64 == 1
    return x
def span_rt_table():
    s = _CL_U64(_SP_RT0) + _CL_U64(_SP_B) * _np.arange(1, 65537, dtype=_np.uint64)
    return _cl_fmix64(s) | _CL_U64(1)
_SP_RT = span_rt_table()
def _sp_pow(n: int):
    if _SP_POW[0] is None or len(_SP_POW[0]) < n:
        m = max(n, 1 << 16)
        b = _np.full(m, _SP_B, dtype=_np.uint64)
        b[0] = 1
        bi = _np.full(m, _sp_inv64(_SP_B), dtype=_np.uint64)
        bi[0] = 1
        _SP_POW[0], _SP_POW[1] = _np.multiply.accumulate(b), _np.multiply.accumulate(bi)
    return _SP_POW[0], _SP_POW[1]
def _sp_rt(x):
    return _SP_RT[_np.asarray(x).astype(_np.int64) & 0xFFFF]
def _sp_key(P, salt: int):
    k = _cl_fmix64(P ^ _CL_U64(salt))
    k[k == 0] = 1
    return k
def span_window_keys(x, k: int, block: int = _SP_BLOCK):
    n = len(x)
    keys = _np.zeros(n, dtype=_np.uint64)
    if n < k or k < 1:
        return keys
    pw, ipw = _sp_pow(block + k)
    for e0 in range(k - 1, n, block):
        e1 = min(n, e0 + block)
        o = e0 - (k - 1)
        m = e1 - o
        S = _np.cumsum(_sp_rt(x[o:e1]) * ipw[:m])
        Sp = _np.empty(m - k + 1, dtype=_np.uint64)
        Sp[0] = 0
        Sp[1:] = S[:m - k]
        keys[e0:e1] = _sp_key((S[k - 1:] - Sp) * pw[k - 1:m], _SP_WSALT)
    return keys
def span_poly_spans(x, l, r, maxlen: int, block: int = _SP_BLOCK):
    l = _np.asarray(l, dtype=_np.int64)
    r = _np.asarray(r, dtype=_np.int64)
    out = _np.zeros(len(l), dtype=_np.uint64)
    if not len(l):
        return out
    n = len(x)
    pw, ipw = _sp_pow(block + maxlen + 1)
    i = 0
    for o in range(int(l[0]) // block * block, n, block):
        j = int(_np.searchsorted(l, o + block, side="left"))
        if j > i:
            hi = min(n, o + block + maxlen)
            S = _np.cumsum(_sp_rt(x[o:hi]) * ipw[:hi - o])
            ll, rr = l[i:j] - o, r[i:j] - o
            Sl = _np.where(ll > 0, S[_np.maximum(ll - 1, 0)], _CL_U64(0))
            out[i:j] = (S[rr] - Sl) * pw[rr]
            i = j
        if i >= len(l):
            break
    return out
def span_doc_start(x, bos: int, row: int = 0):
    x = _np.asarray(x)
    pos = _np.arange(len(x), dtype=_np.int64)
    ds = _np.where(x == bos, pos, 0)
    _np.maximum.accumulate(ds, out=ds)
    if row:
        ds = _np.maximum(ds, pos - pos % row)
    return ds
def span_anchors(keys, x, k: int, S: int, bos: int, row: int = 0):
    n = len(x)
    if n < k:
        return _np.zeros(0, dtype=_np.int64)
    ds = span_doc_start(x, bos, row)
    t = _np.arange(n, dtype=_np.int64)
    ok = (t - ds >= k - 1) & (((keys >> _CL_U64(40)) % _CL_U64(S)) == 0)
    return _np.flatnonzero(ok)
def span_chunk_records(x, k: int, S: int, bos: int, row: int = 0, gap_max: int = 512):
    assert 1 <= gap_max < (1 << _SP_GAPBITS) and len(x) < (1 << _SP_OFFBITS)
    rec = _np.zeros(0, dtype=_SP_REC)
    keys = span_window_keys(x, k)
    e = span_anchors(keys, x, k, S, bos, row)
    del keys
    if len(e) < 2:
        return rec, int(len(e))
    ds = span_doc_start(x, bos, row)
    s = e - (k - 1)
    gap = s[1:] - s[:-1]
    i = _np.flatnonzero((ds[e[1:]] == ds[e[:-1]]) & (gap <= gap_max))
    if not len(i):
        return rec, int(len(e))
    lo, hi = s[i], e[i + 1]
    rec = _np.empty(len(i), dtype=_SP_REC)
    rec["k"] = _sp_key(span_poly_spans(x, lo, hi, gap_max + k), _SP_CSALT)
    rec["p"] = (lo.astype(_np.uint64) << _CL_U64(_SP_GAPBITS)) | gap[i].astype(_np.uint64)
    return rec, int(len(e))
def span_partition(rec):
    part = (rec["k"] >> _CL_U64(56)).astype(_np.uint8)
    o = _np.argsort(part, kind="stable")
    cnt = _np.bincount(part, minlength=_SP_NPART)
    off = _np.zeros(_SP_NPART + 1, dtype=_np.int64)
    off[1:] = _np.cumsum(cnt)
    return rec[o], off
def span_reduce_partition(keys, pos, r: int, tap_from: int):
    if not len(keys):
        z = _np.zeros(0, dtype=_np.uint32)
        return _np.zeros(0, dtype=_np.uint64), z, z
    o = _np.argsort(keys)
    ks = keys[o]
    ps = pos[o]
    del o
    st = _np.flatnonzero(_np.r_[True, ks[1:] != ks[:-1]])
    cnt = _np.diff(_np.r_[st, len(ks)])
    keep = cnt >= r
    first = _np.minimum.reduceat(ps, st)[keep]
    tap = _np.add.reduceat(((ps >> _CL_U64(48)) >= _CL_U64(tap_from)).astype(_np.int64), st)[keep]
    cnt = cnt[keep]
    o = _np.argsort(first)
    return first[o], cnt[o].astype(_np.uint32), tap[o].astype(_np.uint32)
def span_code3(cnt):
    c = _np.maximum(_np.asarray(cnt, dtype=_np.int64), 1)
    return _np.minimum(7, 1 + (_np.floor(_np.log2(c.astype(_np.float64)))).astype(_np.int64))
def span_unpack(pos):
    pos = _np.asarray(pos, dtype=_np.uint64)
    return ((pos >> _CL_U64(48)).astype(_np.int64), ((pos >> _CL_U64(_SP_GAPBITS)) & _CL_U64((1 << _SP_OFFBITS) - 1)).astype(_np.int64),
            (pos & _CL_U64((1 << _SP_GAPBITS) - 1)).astype(_np.int64))
def span_subruns(pos, cnt, tapcnt, k: int, max_run: int = 0):
    seg, off, gap = span_unpack(pos)
    n = len(pos)
    cont = _np.zeros(n, dtype=bool)
    if n > 1:
        cont[1:] = (seg[1:] == seg[:-1]) & (off[1:] == off[:-1] + gap[:-1])
    if max_run > 0 and n:
        cid = _np.cumsum(~cont) - 1
        c0 = _np.flatnonzero(~cont)
        piece = (off - off[c0][cid]) // max_run
        brk = _np.zeros(n, dtype=bool)
        brk[1:] = piece[1:] != piece[:-1]
        cont &= ~brk
    st = _np.flatnonzero(~cont)
    if not len(st):
        z = _np.zeros(0, dtype=_np.int64)
        return dict(seg=z, start=z, ntok=z, nanch=z, mean=_np.zeros(0), fresh=_np.zeros(0), pos0=_np.zeros(0, dtype=_np.uint64),
                    c0=z, nc=z)
    last = _np.r_[st[1:], n] - 1
    g = gap.astype(_np.float64)
    c = cnt.astype(_np.float64)
    gs = _np.add.reduceat(g, st)
    return dict(seg=seg[st], start=off[st], ntok=off[last] + gap[last] + k - off[st], nanch=last - st + 2,
                mean=_np.add.reduceat(g * c, st) / gs, fresh=_np.add.reduceat(g * (c - tapcnt.astype(_np.float64)), st) / gs,
                pos0=_np.asarray(pos, dtype=_np.uint64)[st], c0=st, nc=last - st + 1)
def span_density_c(k: int, S: int, load: float) -> float:
    ib = 4.0 / float(load)
    return (1.325 * (int(k) + 1) + ib) / (1.325 + ib / (int(S) + 0.56))
def span_rank_score(z, spec: dict):
    sc = z["fresh"] if spec["rank"] == "fresh" else z["mean"]
    if not SPAN_LM_DENSITY:
        return sc
    gs = _np.maximum(_np.asarray(z["ntok"], dtype=_np.float64) - int(spec["k"]), 0.0)
    return sc * gs / (gs + span_density_c(spec["k"], spec["S"], spec["load"]))
def span_bytes(ntok, nanch, load: float = _SP_LOAD):
    if load != _SP_LOAD:
        idx_b = _np.ceil(4.0 * _np.asarray(nanch, dtype=_np.float64) / load).astype(_np.int64)
        return 2 * (_np.asarray(ntok, dtype=_np.int64) + 1) + idx_b
    return 2 * (_np.asarray(ntok, dtype=_np.int64) + 1) + 5 * _np.asarray(nanch, dtype=_np.int64)
def span_select(score, pos0, ntok, nanch, budget: int, load: float = _SP_LOAD):
    if not len(score):
        return _np.zeros(0, dtype=_np.int64)
    o = _np.lexsort((pos0, -_np.asarray(score, dtype=_np.float64)))
    cum = _np.cumsum(span_bytes(ntok, nanch, load)[o])
    take = o[cum <= budget]
    return take[_np.argsort(pos0[take], kind="stable")]
def span_layout_offsets(ntok):
    ln = _np.asarray(ntok, dtype=_np.int64) + 1
    off = _np.zeros(len(ln), dtype=_np.int64)
    if len(ln):
        off[1:] = _np.cumsum(ln)[:-1]
    return off, int(ln.sum())
def span_layout(T, toff, start, ntok, tokens, c_off, c_gap, c_cnt, c0, nc):
    if not len(toff):
        z = _np.zeros(0, dtype=_np.int64)
        return z, z
    toff, start, ntok = [_np.asarray(x, dtype=_np.int64) for x in (toff, start, ntok)]
    c0, nc = _np.asarray(c0, dtype=_np.int64), _np.asarray(nc, dtype=_np.int64)
    if nc.min() < 1:
        raise ValueError("span_layout: a sub-run without chunks")
    rel = _np.arange(int(ntok.sum()), dtype=_np.int64) - _np.repeat(_np.cumsum(ntok) - ntok, ntok)
    T[_np.repeat(toff, ntok) + rel] = tokens[_np.repeat(start, ntok) + rel]
    T[toff + ntok] = _SP_SEP
    a = _np.repeat(c0, nc) + _np.arange(int(nc.sum()), dtype=_np.int64) - _np.repeat(_np.cumsum(nc) - nc, nc)
    b = c0 + nc - 1
    d = toff - start
    ap = _np.concatenate((_np.repeat(d, nc) + c_off[a], d + c_off[b] + c_gap[b]))
    ac = _np.concatenate((span_code3(c_cnt[a]), span_code3(c_cnt[b])))
    return ap.astype(_np.int64), ac.astype(_np.int64)
def span_slot_home(keys, n_slots: int):
    g = _cl_fmix64(_np.asarray(keys, dtype=_np.uint64) ^ _CL_U64(_SP_ISALT))
    return (((g >> _CL_U64(32)) * _CL_U64(n_slots)) >> _CL_U64(32)).astype(_np.int64)
def span_anchor_keys(T, apos, k: int, block: int = 1 << 18):
    apos = _np.asarray(apos, dtype=_np.int64)
    out = _np.empty(len(apos), dtype=_np.uint64)
    ar = _np.arange(k, dtype=_np.int64)
    B = _CL_U64(_SP_B)
    for b0 in range(0, len(apos), block):
        w = _np.asarray(T[apos[b0:b0 + block, None] + ar]).astype(_np.int64) & 0xFFFF
        P = _np.zeros(len(w), dtype=_np.uint64)
        for j in range(k):
            P = P * B + _SP_RT[w[:, j]]
        out[b0:b0 + len(w)] = _sp_key(P, _SP_WSALT)
    return out
def span_build_index(T, apos, acode, k: int, load: float = _SP_LOAD, dmax: int = _SP_DMAX):
    apos = _np.asarray(apos, dtype=_np.int64)
    acode = _np.asarray(acode, dtype=_np.int64)
    assert len(T) <= _SP_POSMASK + 1, "T too long for 29-bit positions"
    wk = span_anchor_keys(T, apos, k)
    o = _np.lexsort((apos, -acode, wk))
    wk, apos, acode = wk[o], apos[o], acode[o]
    first = _np.r_[True, wk[1:] != wk[:-1]] if len(wk) else _np.zeros(0, dtype=bool)
    dup = int((~first).sum())
    wk, apos, acode = wk[first], apos[first], acode[first]
    n_slots = max(1024, int(_np.ceil(len(wk) / load)))
    home = span_slot_home(wk, n_slots)
    o = _np.lexsort((wk, home))
    home, apos, acode = home[o], apos[o], acode[o]
    idx = _np.arange(len(home), dtype=_np.int64)
    at = idx + _np.maximum.accumulate(home - idx) if len(home) else idx
    disp = at - home
    ok = disp <= dmax
    slots = _np.zeros(n_slots + dmax + 1, dtype=_np.uint32)
    slots[at[ok]] = (acode[ok].astype(_np.uint32) << _np.uint32(_SP_POSBITS)) | apos[ok].astype(_np.uint32)
    info = dict(anchors=int(len(o)), dup_anchor_keys=dup, entries=int(ok.sum()), dropped=int((~ok).sum()), n_slots=int(n_slots),
                mean_disp=round(float(disp[ok].mean()), 3) if ok.any() else 0.0)
    return slots.view(_np.int32), n_slots, info
def span_lookup_row(x, T, slots, n_slots: int, k: int, S: int, bos: int, dmax: int = _SP_DMAX, cap: int = 64):
    x = _np.asarray(x).astype(_np.int64)
    n = len(x)
    ts = _np.full(n, -1, dtype=_np.int64)
    Lm = _np.zeros(n, dtype=_np.int64)
    cd = _np.zeros(n, dtype=_np.int64)
    nT = len(T)
    if n < k or nT == 0:
        return ts, Lm, cd
    keys = span_window_keys(x, k)
    e = span_anchors(keys, x, k, S, bos, 0)
    if not len(e):
        return ts, Lm, cd
    s = e - (k - 1)
    cand = span_slot_home(keys[e], n_slots)[:, None] + _np.arange(dmax + 1)
    w = _np.asarray(slots).view(_np.uint32)[cand]
    pos = (w & _np.uint32(_SP_POSMASK)).astype(_np.int64)
    m = (w != 0) & (T[pos] == x[s][:, None])
    ii, jj = _np.nonzero(m)
    if not len(ii):
        return ts, Lm, cd
    P = pos[ii, jj]
    ar = _np.arange(k)
    good = (T[P[:, None] + ar] == x[s[ii][:, None] + ar]).all(1)
    ii, jj, P = ii[good], jj[good], P[good]
    if not len(ii):
        return ts, Lm, cd
    fst = _np.r_[True, ii[1:] != ii[:-1]]
    a, q = ii[fst], P[fst]
    code = (w[a, jj[fst]] >> _np.uint32(_SP_POSBITS)).astype(_np.int64)
    sa = s[a]
    f = _np.full(len(a), k, dtype=_np.int64)
    act = _np.arange(len(a))
    rng0 = _np.arange(cap)
    while len(act):
        rng = f[act][:, None] + rng0
        xi = sa[act][:, None] + rng
        ti = q[act][:, None] + rng
        eq = (xi < n) & (ti < nT) & (x[_np.minimum(xi, n - 1)] == T[_np.minimum(ti, nT - 1)])
        run = _np.where(eq.all(1), cap, _np.argmin(eq, axis=1))
        f[act] += run
        act = act[run == cap]
    ds = span_doc_start(x, bos, 0)
    lim = sa - ds[sa]
    b = _np.zeros(len(a), dtype=_np.int64)
    act = _np.arange(len(a))
    while len(act):
        rng = b[act][:, None] + 1 + rng0
        xi = sa[act][:, None] - rng
        ti = q[act][:, None] - rng
        eq = (rng <= lim[act][:, None]) & (ti >= 0) & (x[_np.maximum(xi, 0)] == T[_np.maximum(ti, 0)])
        run = _np.where(eq.all(1), cap, _np.argmin(eq, axis=1))
        b[act] += run
        act = act[run == cap]
    j0 = sa + k - 1
    j1 = _np.minimum(sa + f - 1, n - 1)
    ln = _np.maximum(j1 - j0 + 1, 0)
    h = _np.repeat(_np.arange(len(a)), ln)
    j = j0[h] + (_np.arange(len(h)) - _np.repeat(_np.cumsum(ln) - ln, ln))
    ti = q[h] + (j - sa[h]) + 1
    nx = T[_np.minimum(ti, nT - 1)].astype(_np.int64)
    ok = (ti < nT) & (nx != _SP_SEP)
    h, j, nx = h[ok], j[ok], nx[ok]
    L = j - sa[h] + 1 + b[h]
    o = _np.lexsort((sa[h], -L, j))
    h, j, nx, L = h[o], j[o], nx[o], L[o]
    first = _np.r_[True, j[1:] != j[:-1]] if len(j) else _np.zeros(0, dtype=bool)
    ts[j[first]], Lm[j[first]], cd[j[first]] = nx[first], L[first], code[h[first]]
    return ts, Lm, cd
def span_lookup_ref(x, T, slots, n_slots: int, k: int, S: int, bos: int, dmax: int = _SP_DMAX):
    x = [int(v) for v in _np.asarray(x)]
    T_ = [int(v) for v in _np.asarray(T)]
    sl = _np.asarray(slots).view(_np.uint32)
    n, nT = len(x), len(T_)
    ts, Lm, cd = [-1] * n, [0] * n, [0] * n
    if n < k or nT == 0:
        return _np.array(ts), _np.array(Lm), _np.array(cd)
    xa = _np.asarray(x, dtype=_np.int64)
    keys = span_window_keys(xa, k)
    ds = span_doc_start(xa, bos, 0)
    hits = []
    for e in range(k - 1, n):
        st = e - k + 1
        if st < ds[e] or (int(keys[e]) >> 40) % S:
            continue
        h0 = int(span_slot_home(keys[e:e + 1], n_slots)[0])
        for d in range(dmax + 1):
            w = int(sl[h0 + d])
            if w == 0:
                continue
            p = w & _SP_POSMASK
            if T_[p:p + k] == x[st:st + k]:
                hits.append((st, p, w >> _SP_POSBITS))
                break
    for j in range(n):
        for (st, p, c) in hits:
            if st + k - 1 > j:
                continue
            if not all(p + u < nT and T_[p + u] == x[st + u] for u in range(j - st + 1)):
                continue
            if p + j - st + 1 >= nT or T_[p + j - st + 1] == _SP_SEP:
                continue
            bb = 0
            while st - 1 - bb >= ds[st] and p - 1 - bb >= 0 and T_[p - 1 - bb] == x[st - 1 - bb]:
                bb += 1
            L = j - st + 1 + bb
            if L > Lm[j]:
                ts[j], Lm[j], cd[j] = T_[p + j - st + 1], L, c
    return _np.array(ts), _np.array(Lm), _np.array(cd)
def span_lbin(L, lbins: tuple = _SP_LBINS):
    return _np.searchsorted(_np.asarray(lbins), _np.asarray(L), side="right")
def span_lm_lbins(args) -> tuple:
    if getattr(args, "span_lm_lbin12", False):
        return (12, 16) + _SP_LBINS
    return ((16,) + _SP_LBINS) if getattr(args, "span_lm_lbin16", False) else _SP_LBINS
_SPZ_VERSION = 2
_SPZ_CODECS = dict(lzma=1, zlib=2)
_SPZ_ZRATIO = {1: 1.6, 2: 1.4}
_SPZ_TSALT = 0xD6E8FEB86659FD93
_SLZ_KEYS = ("span_lm.zblob", "span_lm.zoff", "span_lm.zslots", "span_lm.zinv", "span_lm.lam", "span_lm.cfg", "span_lm.lbins")
def spanz_filters(B: int) -> list:
    import lzma
    return [dict(id=lzma.FILTER_LZMA2, preset=6, lc=1, lp=1, pb=1, dict_size=max(4096, 1 << int(math.ceil(math.log2(2 * int(B))))))]
def spanz_rank_tables(T, chunk: int = 1 << 26):
    freq = _np.zeros(65536, dtype=_np.int64)
    for a0 in range(0, len(T), chunk):
        freq += _np.bincount(_np.asarray(T[a0:a0 + chunk], dtype=_np.int16).view(_np.uint16), minlength=65536)
    order = _np.argsort(-freq, kind="stable")
    rank = _np.empty(65536, dtype=_np.uint16)
    rank[order] = _np.arange(65536, dtype=_np.uint16)
    return rank, order.astype(_np.uint16).view(_np.int16)
def spanz_encode_block(tokens, rank, codec: int, B: int) -> bytes:
    raw = _np.asarray(rank)[_np.asarray(tokens, dtype=_np.int16).view(_np.uint16)].tobytes()
    if codec == 1:
        import lzma
        return lzma.compress(raw, format=lzma.FORMAT_RAW, filters=spanz_filters(B))
    if codec == 2:
        import zlib
        return zlib.compress(raw, 9)[2:-4]
    raise ValueError(f"span store codec {codec}")
def spanz_decode_block(zb, inv, codec: int, B: int, ntok: int):
    if codec == 1:
        import lzma
        raw = lzma.decompress(bytes(zb), format=lzma.FORMAT_RAW, filters=spanz_filters(B))
    elif codec == 2:
        import zlib
        raw = zlib.decompress(bytes(zb), -15)
    else:
        raise ValueError(f"span store codec {codec}")
    r = _np.frombuffer(raw, dtype=_np.uint16)
    if len(r) != int(ntok):
        raise RuntimeError(f"span store: a block decoded to {len(r)} tokens (want {ntok})")
    return _np.asarray(inv)[r]
def spanz_tag(keys):
    return (_cl_fmix64(_np.asarray(keys, dtype=_np.uint64) ^ _CL_U64(_SPZ_TSALT)) >> _CL_U64(51)).astype(_np.int64)
class SpanZT:
    def __init__(self, nT: int, B: int, T=None, blob=None, zoff=None, inv=None, codec: int = 0):
        self.nT, self.B, self.T = int(nT), int(B), T
        self.blob, self.zoff, self.inv, self.codec = blob, zoff, inv, int(codec)
        self.blocks, self.bkeys, self.decoded = {}, {}, 0
    def block(self, b: int):
        t = self.blocks.get(b)
        if t is None:
            lo = b * self.B
            n = min(self.B, self.nT - lo)
            if n <= 0:
                raise IndexError(f"span store block {b} beyond T ({self.nT} tokens)")
            if self.T is not None:
                t = _np.asarray(self.T[lo:lo + n], dtype=_np.int16)
            else:
                t = spanz_decode_block(self.blob[int(self.zoff[b]):int(self.zoff[b + 1])], self.inv, self.codec, self.B, n)
                self.decoded += 1
            self.blocks[b] = t
        return t
    def get(self, idx):
        idx = _np.asarray(idx, dtype=_np.int64)
        if self.T is not None:
            return _np.asarray(self.T[idx.reshape(-1)], dtype=_np.int16).reshape(idx.shape)
        flat = idx.reshape(-1)
        out = _np.empty(flat.shape, dtype=_np.int16)
        bl = flat // self.B
        for b in _np.unique(bl):
            m = bl == b
            out[m] = self.block(int(b))[flat[m] - int(b) * self.B]
        return out.reshape(idx.shape)
    def block_keys(self, b: int, k: int):
        kk = self.bkeys.get(b)
        if kk is None:
            lo = b * self.B
            nw = min(self.B, self.nT - lo)
            hi = min(self.nT, lo + nw + k - 1)
            toks = self.block(b)
            if hi > lo + nw:
                toks = _np.concatenate([toks, self.block(b + 1)[:hi - lo - nw]])
            keys = span_window_keys(toks, k)
            kk = _np.zeros(nw, dtype=_np.uint64)
            m = min(nw, len(toks) - k + 1)
            if m > 0:
                kk[:m] = keys[k - 1:k - 1 + m]
            self.bkeys[b] = kk
        return kk
def spanz_lookup_row(x, acc, slots, n_slots: int, k: int, S: int, bos: int, dmax: int = _SP_DMAX, cap: int = 64):
    x = _np.asarray(x).astype(_np.int64)
    n = len(x)
    ts = _np.full(n, -1, dtype=_np.int64)
    Lm = _np.zeros(n, dtype=_np.int64)
    cd = _np.zeros(n, dtype=_np.int64)
    nT, B = acc.nT, acc.B
    if n < k or nT == 0:
        return ts, Lm, cd
    keys = span_window_keys(x, k)
    e = span_anchors(keys, x, k, S, bos, 0)
    if not len(e):
        return ts, Lm, cd
    s = e - (k - 1)
    kq = keys[e]
    cand = span_slot_home(kq, n_slots)[:, None] + _np.arange(dmax + 1)
    w = _np.asarray(slots).view(_np.uint32)[cand]
    hit = (w != 0) & (((w >> _np.uint32(3)) & _np.uint32(0x1FFF)).astype(_np.int64) == spanz_tag(kq)[:, None])
    ii, jj = _np.nonzero(hit)
    if not len(ii):
        return ts, Lm, cd
    wb = w[ii, jj]
    blk = (wb >> _np.uint32(16)).astype(_np.int64)
    ccode = (wb & _np.uint32(7)).astype(_np.int64)
    ar = _np.arange(k)
    qc = _np.full(len(ii), -1, dtype=_np.int64)
    done = _np.zeros(len(e), dtype=bool)
    for c_ in range(len(ii)):
        a_ = int(ii[c_])
        b_ = int(blk[c_])
        if done[a_] or b_ * B >= nT:
            continue
        hits = _np.flatnonzero(acc.block_keys(b_, k) == kq[a_])
        if not len(hits):
            continue
        P = b_ * B + hits
        ok = (acc.get(P[:, None] + ar) == x[s[a_] + ar][None, :]).all(1)
        if ok.any():
            qc[c_] = int(P[ok][0])
            done[a_] = True
    good = qc >= 0
    if not good.any():
        return ts, Lm, cd
    ii, qc, ccode = ii[good], qc[good], ccode[good]
    a, q, code = ii, qc, ccode
    sa = s[a]
    f = _np.full(len(a), k, dtype=_np.int64)
    act = _np.arange(len(a))
    rng0 = _np.arange(cap)
    while len(act):
        rng = f[act][:, None] + rng0
        xi = sa[act][:, None] + rng
        ti = q[act][:, None] + rng
        eq = (xi < n) & (ti < nT) & (x[_np.minimum(xi, n - 1)] == acc.get(_np.minimum(ti, nT - 1)))
        run = _np.where(eq.all(1), cap, _np.argmin(eq, axis=1))
        f[act] += run
        act = act[run == cap]
    ds = span_doc_start(x, bos, 0)
    lim = sa - ds[sa]
    bb = _np.zeros(len(a), dtype=_np.int64)
    act = _np.arange(len(a))
    while len(act):
        rng = bb[act][:, None] + 1 + rng0
        xi = sa[act][:, None] - rng
        ti = q[act][:, None] - rng
        eq = (rng <= lim[act][:, None]) & (ti >= 0) & (x[_np.maximum(xi, 0)] == acc.get(_np.maximum(ti, 0)))
        run = _np.where(eq.all(1), cap, _np.argmin(eq, axis=1))
        bb[act] += run
        act = act[run == cap]
    j0 = sa + k - 1
    j1 = _np.minimum(sa + f - 1, n - 1)
    ln = _np.maximum(j1 - j0 + 1, 0)
    h = _np.repeat(_np.arange(len(a)), ln)
    j = j0[h] + (_np.arange(len(h)) - _np.repeat(_np.cumsum(ln) - ln, ln))
    ti = q[h] + (j - sa[h]) + 1
    nx = acc.get(_np.minimum(ti, nT - 1)).astype(_np.int64)
    ok = (ti < nT) & (nx != _SP_SEP)
    h, j, nx = h[ok], j[ok], nx[ok]
    L = j - sa[h] + 1 + bb[h]
    o = _np.lexsort((sa[h], -L, j))
    h, j, nx, L = h[o], j[o], nx[o], L[o]
    first = _np.r_[True, j[1:] != j[:-1]] if len(j) else _np.zeros(0, dtype=bool)
    ts[j[first]], Lm[j[first]], cd[j[first]] = nx[first], L[first], code[h[first]]
    return ts, Lm, cd
def spanz_build_index(T, apos, acode, k: int, B: int, load: float = _SP_LOAD, dmax: int = _SP_DMAX):
    apos = _np.asarray(apos, dtype=_np.int64)
    acode = _np.asarray(acode, dtype=_np.int64)
    if len(apos) and int(apos.max()) // int(B) >= 1 << 16:
        raise RuntimeError(f"T too long for 16-bit block ids ({int(apos.max()):,} tokens, blocks of {B})")
    wk = span_anchor_keys(T, apos, k)
    o = _np.lexsort((apos, -acode, wk))
    wk, apos, acode = wk[o], apos[o], acode[o]
    first = _np.r_[True, wk[1:] != wk[:-1]] if len(wk) else _np.zeros(0, dtype=bool)
    st = _np.flatnonzero(first)
    ku, pu, cu = wk[st], apos[st].copy(), acode[st].copy()
    cnt = _np.diff(_np.r_[st, len(wk)])
    moved = 0
    multi = _np.flatnonzero(cnt > 1)
    if len(multi):
        sel = _np.repeat(cnt > 1, cnt)
        kr = _np.repeat(_np.arange(len(ku), dtype=_np.int64), cnt)[sel]
        ap_, ac_ = apos[sel], acode[sel]
        g = kr * (1 << 16) + ap_ // int(B)
        o2 = _np.lexsort((ap_, g))
        gs = g[o2]
        gf = _np.r_[True, gs[1:] != gs[:-1]]
        gk, gp, gc = gs[gf], ap_[o2][gf], ac_[o2][gf]
        jx = _np.searchsorted(gk, multi * (1 << 16) + pu[multi] // int(B))
        moved = int((gp[jx] != pu[multi]).sum())
        pu[multi], cu[multi] = gp[jx], gc[jx]
    n_slots = max(1024, int(_np.ceil(len(ku) / load)))
    home = span_slot_home(ku, n_slots)
    o = _np.lexsort((ku, home))
    home, ku, pu, cu = home[o], ku[o], pu[o], cu[o]
    idx = _np.arange(len(home), dtype=_np.int64)
    at = idx + _np.maximum.accumulate(home - idx) if len(home) else idx
    disp = at - home
    ok = disp <= dmax
    slots = _np.zeros(n_slots + dmax + 1, dtype=_np.uint32)
    slots[at[ok]] = (((pu[ok] // int(B)).astype(_np.uint32) << _np.uint32(16)) | (spanz_tag(ku[ok]).astype(_np.uint32) << _np.uint32(3))
                     | cu[ok].astype(_np.uint32))
    info = dict(anchors=int(len(apos)), dup_anchor_keys=int(len(wk) - len(ku)), entries=int(ok.sum()), dropped=int((~ok).sum()),
                n_slots=int(n_slots), mean_disp=round(float(disp[ok].mean()), 3) if ok.any() else 0.0, moved_in_block=moved)
    return slots.view(_np.int32), n_slots, info
def spanz_select(score, pos0, ntok, nanch, budget: int, ratio: float, load: float, tok_cap: int):
    if not len(score):
        return _np.zeros(0, dtype=_np.int64)
    o = _np.lexsort((_np.asarray(pos0), -_np.asarray(score, dtype=_np.float64)))
    nt = _np.asarray(ntok, dtype=_np.int64)[o] + 1
    proj = _np.cumsum(2.0 * nt / float(ratio) + 4.0 * _np.asarray(nanch, dtype=_np.float64)[o] / float(load))
    return o[(proj <= float(budget)) & (_np.cumsum(nt) <= int(tok_cap))]
def spanz_index_bytes(n_anchors, load: float, dmax: int):
    n = _np.asarray(n_anchors, dtype=_np.int64)
    return 4 * (_np.maximum(1024, _np.ceil(n / float(load)).astype(_np.int64)) + int(dmax) + 1)
def spanz_prefix(sizes: dict, nb: int, B: int, nT: int, apos_sorted, k: int, avail: int, load: float, dmax: int) -> tuple:
    cum, n, ib = 0, 0, 0
    for b in range(int(nb)):
        if b not in sizes:
            break
        end = min(int(nT), (b + 1) * int(B))
        ib_b = int(spanz_index_bytes(int(_np.searchsorted(apos_sorted, end - k, side="right")), load, dmax))
        if cum + int(sizes[b]) + 8 * (b + 2) + ib_b > avail:
            break
        cum += int(sizes[b])
        ib = ib_b
        n = b + 1
    return n, cum, ib
def spanz_state(res: dict, lam, k: int, S: int, bos: int, dmax: int, lbins: tuple) -> dict:
    nb = len(res["zoff"]) - 1
    if (len(res["slots"]) != int(res["n_slots"]) + dmax + 1 or tuple(_np.shape(lam)) != (len(lbins) + 1, _SP_NCODES)
            or nb != -(-int(res["nT"]) // int(res["B"])) or int(res["zoff"][-1]) != len(res["blob"]) or len(res["inv"]) != 65536):
        raise RuntimeError(f"spanz_state: inconsistent store ({len(res['slots'])} slots, n_slots {res['n_slots']}, dmax {dmax}, "
                           f"{nb} blocks for {res['nT']} tokens of {res['B']}, lam {_np.shape(lam)})")
    def arr(a, dt):
        a = _np.ascontiguousarray(a, dtype=dt)
        return torch.from_numpy(a if a.flags.writeable else a.copy())
    return {
        "span_lm.zblob": arr(res["blob"], _np.uint8),
        "span_lm.zoff": arr(res["zoff"], _np.int64),
        "span_lm.zslots": arr(res["slots"], _np.int32),
        "span_lm.zinv": arr(res["inv"], _np.int16),
        "span_lm.lam": arr(lam, _np.float32),
        "span_lm.cfg": torch.tensor([_SPZ_VERSION, k, S, int(res["n_slots"]), dmax, int(res["B"]), int(res["codec"]), bos,
                                     int(res["nT"]), nb, 0, 0], dtype=torch.int64),
        "span_lm.lbins": torch.tensor(lbins, dtype=torch.int64),
    }
def _sp_cv_test(rec, cells, min_n: int, min_t: float):
    cells = _np.asarray(sorted(cells), dtype=_np.int64)
    qs = [qq[_np.isin(a, cells)] for a, qq, _ in rec]
    ws = [float(_np.isin(c, cells).sum()) for _, _, c in rec]
    n = int(sum(len(v) for v in qs) + sum(ws))
    k = len(rec)
    out = dict(n=n, correct=int(sum(len(v) for v in qs)), lam=0.0, t=None, cv_gain_nats=0.0, applied=False)
    if n < min_n or k < 2:
        return out
    full = count_lm_solve(_np.concatenate(qs), sum(ws))
    odd = count_lm_solve(_np.concatenate(qs[1::2]), sum(ws[1::2]))
    even = count_lm_solve(_np.concatenate(qs[0::2]), sum(ws[0::2]))
    g = [count_lm_gain(qs[r], ws[r], odd if r % 2 == 0 else even) for r in range(k)]
    mean = sum(g) / k
    se = (sum((v - mean) ** 2 for v in g) / max(1, k - 1) / k) ** 0.5
    out.update(lam=round(float(full), 6), t=round(mean / se, 2) if se > 0 else None, cv_gain_nats=round(float(sum(g)), 4),
               applied=bool(full > 0.0 and mean > 0.0 and mean > min_t * se))
    return out
def span_fit_lam(rec, n_lbins: int = 7, n_codes: int = _SP_NCODES, min_n: int = 100, min_t: float = 2.0):
    lam = _np.zeros((n_lbins, n_codes), dtype=_np.float32)
    done = _np.zeros(n_lbins * n_codes, dtype=bool)
    info = dict(rows=len(rec), levels=[])
    present = sorted(set(int(v) for a, _, c in rec for v in _np.concatenate([a, c]).tolist()))
    for b in present:
        r = _sp_cv_test(rec, [b], min_n, min_t)
        if r["n"] >= min_n:
            info["levels"].append(dict(level="bucket", cells=[b], **r))
        if r["applied"]:
            lam.flat[b] = r["lam"]
            done[b] = True
    for lb in range(n_lbins):
        cells = [lb * n_codes + c for c in range(n_codes) if not done[lb * n_codes + c]]
        if not cells or not any(b in cells for b in present):
            continue
        r = _sp_cv_test(rec, cells, min_n, min_t)
        info["levels"].append(dict(level="length_bin", lbin=lb, cells=cells, **r))
        if r["applied"]:
            lam.flat[cells] = r["lam"]
            done[cells] = True
    cells = [int(b) for b in _np.flatnonzero(~done)]
    if cells and any(b in cells for b in present):
        r = _sp_cv_test(rec, cells, min_n, min_t)
        info["levels"].append(dict(level="global", n_cells=len(cells), **r))
        if r["applied"]:
            lam.flat[cells] = r["lam"]
            done[cells] = True
    info["applied_cells"] = int((lam > 0).sum())
    return lam, info
class SpanValve:
    def __init__(self, t_first: float, every: float, block: int = 20, drop: int = 3, slow: float = 0.03, hard: float = 0.10,
                 need: int = 2):
        self.next_t, self.every, self.block, self.drop = t_first, every, block, drop
        self.slow, self.hard, self.need = slow, hard, need
        self.phase = None
        self.cnt = 0
        self.blocks = [[], [], [], []]
        self.over = 0
        self.history = []
    def on_step(self, now: float, cycle: float, allowed: bool = True):
        if self.phase is None:
            if allowed and now >= self.next_t:
                self.phase, self.cnt, self.blocks = 0, 0, [[], [], [], []]
            return None
        if not allowed:
            paused = self.phase % 2 == 1
            self.phase = None
            return "resume" if paused else None
        self.cnt += 1
        if self.cnt > self.drop:
            self.blocks[self.phase].append(cycle)
        if self.cnt < self.block:
            return None
        self.phase += 1
        self.cnt = 0
        if self.phase < 4:
            return "pause" if self.phase % 2 == 1 else "resume"
        self.phase = None
        self.next_t = now + self.every
        med = [sorted(b)[len(b) // 2] if b else float("nan") for b in self.blocks]
        ratio = (med[0] + med[2]) / (med[1] + med[3])
        self.over = self.over + 1 if ratio > 1.0 + self.slow else 0
        stop = ratio > 1.0 + self.hard or self.over >= self.need
        self.history.append(dict(t=round(now, 1), ratio=round(ratio, 4), run_s=[round(med[0], 4), round(med[2], 4)],
                                 pause_s=[round(med[1], 4), round(med[3], 4)], stop=bool(stop)))
        return "stop" if stop else "resume"
def span_lm_dir(out_dir: str, shm_gb: float) -> Path:
    import hashlib
    name = f"span_{hashlib.md5(str(Path(out_dir).resolve()).encode()).hexdigest()[:8]}_{os.getppid()}"
    shm = Path("/dev/shm")
    try:
        st = os.statvfs(shm)
        if shm.is_dir() and os.access(shm, os.W_OK) and st.f_blocks * st.f_frsize >= 1.25 * shm_gb * 2 ** 30 \
                and st.f_bavail * st.f_frsize >= shm_gb * 2 ** 30:
            return shm / name
    except OSError:
        pass
    return Path(out_dir) / "span_tmp" / name
def _sl_rmtree(p: Path) -> None:
    p = Path(p)
    if not p.is_dir():
        return
    for root, dirs, files in os.walk(p, topdown=False):
        for f in files:
            try:
                os.unlink(os.path.join(root, f))
            except OSError:
                pass
        for dd in dirs:
            try:
                os.rmdir(os.path.join(root, dd))
            except OSError:
                pass
    try:
        os.rmdir(p)
    except OSError:
        pass
def span_lm_clean_stale(d: Path) -> list:
    import re
    out = []
    try:
        for p in d.parent.iterdir():
            m = re.fullmatch(r"span_[0-9a-f]{8}_(\d+)", p.name)
            if not m or p == d or not p.is_dir():
                continue
            try:
                os.kill(int(m.group(1)), 0)
            except ProcessLookupError:
                _sl_rmtree(p)
                out.append(p.name)
            except OSError:
                pass
    except OSError:
        pass
    return out
class SpanTap:
    def __init__(self, path: Path, row: int, fault: bool = False):
        self.path, self.row, self.fault = Path(path), row, fault
        self.f = None
        self.tokens = 0
        self.writes = 0
        self.error = ""
        self.finished = False
    def write(self, x) -> None:
        if self.error or self.finished:
            return
        self.writes += 1
        if self.writes % 64 == 0 and (self.path.parent / "out" / "done.json").exists():
            self.finished = True
            self.close()
            return
        try:
            if self.fault:
                raise OSError("injected tap fault (--span-lm-fault tap)")
            a = x.reshape(-1).numpy().astype(_np.uint16)
            if len(a) % self.row:
                raise ValueError(f"update of {len(a)} tokens is not whole rows of {self.row}")
            if self.f is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.f = open(self.path, "ab", buffering=0)
            self.f.write(a.tobytes())
            self.tokens += len(a)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.close()
    def close(self) -> None:
        try:
            if self.f is not None:
                self.f.close()
        except OSError:
            pass
        self.f = None
def _sl_write_seg(d: Path, name: str, rec, meta: dict, tokens=None) -> int:
    rp, off = span_partition(rec)
    tmp = f".{os.getpid()}.tmp"
    files = []
    if tokens is not None:
        tokens.astype(_np.uint16).tofile(d / (name + ".tok" + tmp))
        files.append(".tok")
    rp.tofile(d / (name + ".rec" + tmp))
    off.tofile(d / (name + ".off" + tmp))
    files += [".rec", ".off"]
    for f in files:
        os.replace(d / (name + f + tmp), d / (name + f))
    (d / (name + ".ok" + tmp)).write_text(json.dumps(meta))
    os.replace(d / (name + ".ok" + tmp), d / (name + ".ok"))
    return int(rp.nbytes + off.nbytes + (tokens.size * 2 if tokens is not None else 0))
def _sl_tap_slice(spec: dict, rank: int, j: int, nrows: int) -> dict:
    import zlib
    d = Path(spec["dir"])
    row, R = spec["tap_row"], spec["tap_seg_rows"]
    start = j * R * row
    x = _np.fromfile(d / f"tap_r{rank:03d}.u16", dtype=_np.uint16, count=nrows * row, offset=2 * start)
    if len(x) != nrows * row:
        raise RuntimeError(f"tap r{rank} slice {j}: {len(x)} of {nrows * row} tokens")
    rec, na = span_chunk_records(x, spec["k"], spec["S"], spec["bos"], row, spec["gap_max"])
    meta = dict(kind="tap", rank=rank, j=j, nrows=nrows, start=start, ntok=int(len(x)), records=int(len(rec)), anchors=na,
                crc32=zlib.crc32(x.tobytes()))
    meta["bytes"] = _sl_write_seg(d / "seg", f"t_{rank:03d}_{j:05d}_{nrows:05d}", rec, meta)
    return meta
def _sl_g_shard(spec: dict, s: int, tok, stop) -> dict | None:
    import itertools
    if not (0 <= s < TRAIN_SHARD_LIMIT) or s == spec["reserved"] or s in _prepare.PUBLIC_VAL_SHARDS:
        raise RuntimeError(f"G shard {s} is not a permitted, unreserved training shard")
    t0 = time.time()
    bos = spec["bos"]
    pf = pq.ParquetFile(_prepare.DATA_DIR / _prepare.shard_filename(s))
    parts = []
    for rg in range(pf.num_row_groups):
        if stop():
            return None
        texts = pf.read_row_group(rg, use_threads=False).column("text").to_pylist()
        ids = tok.encode(texts, prepend=bos, num_threads=1)
        parts.append(_np.fromiter(itertools.chain.from_iterable(ids), dtype=_np.uint16))
    x = _np.concatenate(parts) if parts else _np.zeros(0, dtype=_np.uint16)
    rec, na = span_chunk_records(x, spec["k"], spec["S"], bos, 0, spec["gap_max"])
    meta = dict(kind="g", shard=s, ntok=int(len(x)), records=int(len(rec)), anchors=na, seconds=round(time.time() - t0, 1))
    meta["bytes"] = _sl_write_seg(Path(spec["dir"]) / "seg", f"g_{s:05d}", rec, meta, tokens=x)
    return meta
def _sl_trainer_shard(d: Path) -> int:
    try:
        return int((d / "trainer_shard.txt").read_text())
    except (OSError, ValueError):
        return -1
def _sl_used_bytes(d: Path) -> int:
    n = 0
    for sub in (d, d / "seg"):
        try:
            with os.scandir(sub) as it:
                for e in it:
                    if e.is_file():
                        n += e.stat().st_size
        except OSError:
            pass
    return n
def _sl_reduce_core(spec: dict, p: int, names: list, offs, tap_from: int) -> tuple:
    d = Path(spec["dir"])
    ks, ps, skipped = [], [], 0
    for i, name in enumerate(names):
        a, b = int(offs[i, p]), int(offs[i, p + 1])
        if b <= a:
            continue
        try:
            r = _np.fromfile(d / "seg" / (name + ".rec"), dtype=_SP_REC, count=b - a, offset=16 * a)
        except (OSError, ValueError):
            skipped += 1
            continue
        if len(r) != b - a:
            skipped += 1
            continue
        ks.append(r["k"])
        ps.append(r["p"] | (_CL_U64(i) << _CL_U64(48)))
    keys = _np.concatenate(ks) if ks else _np.zeros(0, dtype=_np.uint64)
    pos = _np.concatenate(ps) if ps else _np.zeros(0, dtype=_np.uint64)
    del ks, ps
    first, cnt, tap = span_reduce_partition(keys, pos, spec["r"], tap_from)
    if spec.get("fault") == "slowreduce":
        time.sleep(len(keys) * float(spec.get("fault_rate", 3e-5)))
    return first, cnt, tap, int(len(keys)), skipped
def _sl_tasks_reduce(spec: dict, p: int, names: list, tap_from: int) -> dict:
    d = Path(spec["dir"])
    offs = _np.load(d / "win" / "offsets.npy", mmap_mode="r")
    first, cnt, tap, n_rec, skipped = _sl_reduce_core(spec, p, names, offs, tap_from)
    for nm, a in (("cnt", cnt), ("tap", tap), ("pos", first)):
        tmp = d / "win" / f"surv_{p:03d}_{nm}.{os.getpid()}.tmp.npy"
        _np.save(tmp, a)
        os.replace(tmp, d / "win" / f"surv_{p:03d}_{nm}.npy")
    return dict(records=n_rec, survivors=int(len(first)), skipped=skipped)
def _sl_committed_records(seg: Path) -> int:
    n = 0
    try:
        with os.scandir(seg) as it:
            for e in it:
                if e.name.endswith(".rec"):
                    n += e.stat().st_size
    except OSError:
        pass
    return n // 16
def _sl_calibrate(spec: dict) -> dict:
    d = Path(spec["dir"])
    seg = d / "seg"
    names = sorted(f.name[:-3] for f in seg.glob("*.ok"))
    offs, used = [], []
    for nm in names:
        try:
            o_ = _np.fromfile(seg / (nm + ".off"), dtype=_np.int64)
        except OSError:
            continue
        if len(o_) == _SP_NPART + 1:
            offs.append(o_)
            used.append(nm)
    if not used:
        return {}
    offs = _np.stack(offs)
    t0 = time.time()
    n = 0
    for p in range(4):
        n += _sl_reduce_core(spec, p, used, offs, len(used))[3]
    sec = time.time() - t0
    out = dict(records=int(n), seconds=round(sec, 3), rate=round(n / max(sec, 1e-3), 1), segments=len(used),
               committed_records=int(offs[:, -1].sum()), t=round(time.time() - spec["wall0"], 1))
    tmp = d / f"calib.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(out))
    os.replace(tmp, d / "calib.json")
    return out
def _sl_record_cap(d: Path, spec: dict):
    try:
        c = json.loads((d / "calib.json").read_text())
    except (OSError, ValueError):
        return None
    return int(0.85 * float(c["rate"]) * spec["n_proc"] * SPAN_LM_REDUCE_SAFE * spec["reduce_alloc"])
def _sl_tasks_sub(spec: dict, j: int, lo: int, hi: int, parts: list) -> dict:
    d = Path(spec["dir"])
    P, C, A = [], [], []
    for p in parts:
        pos = _np.load(d / "win" / f"surv_{p:03d}_pos.npy", mmap_mode="r")
        a, b = (int(v) for v in _np.searchsorted(pos, [_CL_U64(lo) << _CL_U64(48), _CL_U64(hi) << _CL_U64(48)]))
        P.append(_np.array(pos[a:b]))
        C.append(_np.array(_np.load(d / "win" / f"surv_{p:03d}_cnt.npy", mmap_mode="r")[a:b]))
        A.append(_np.array(_np.load(d / "win" / f"surv_{p:03d}_tap.npy", mmap_mode="r")[a:b]))
        del pos
    pos = _np.concatenate(P) if P else _np.zeros(0, dtype=_np.uint64)
    cnt = _np.concatenate(C) if C else _np.zeros(0, dtype=_np.uint32)
    tap = _np.concatenate(A) if A else _np.zeros(0, dtype=_np.uint32)
    o = _np.argsort(pos)
    pos, cnt, tap = pos[o], cnt[o], tap[o]
    sr = span_subruns(pos, cnt, tap, spec["k"], spec["max_run"])
    _, c_off, c_gap = span_unpack(pos)
    tmp = d / "win" / f"sub_{j:03d}.{os.getpid()}.tmp.npz"
    _np.savez(tmp, c_off=c_off, c_gap=c_gap, c_cnt=cnt, **sr)
    os.replace(tmp, d / "win" / f"sub_{j:03d}.npz")
    return dict(chunks=int(len(pos)), subruns=int(len(sr["seg"])))
def _sl_tasks_layout(spec: dict, j: int, nT: int, names: list) -> dict:
    d = Path(spec["dir"])
    sel = _np.load(d / "win" / f"sel_{j:03d}.npz")
    idx, toff = sel["idx"], sel["toff"]
    z = _np.load(d / "win" / f"sub_{j:03d}.npz")
    T = _np.memmap(d / "win" / "T.i16", dtype=_np.int16, mode="r+", shape=(nT,))
    segs = z["seg"][idx]
    z_start, z_ntok, z_off, z_gap, z_cnt, z_c0, z_nc = (z[c] for c in ("start", "ntok", "c_off", "c_gap", "c_cnt", "c0", "nc"))
    aps, acs = [], []
    for sg in _np.unique(segs):
        name = names[int(sg)]
        if name.startswith("g_"):
            tokens = _np.memmap(d / "seg" / (name + ".tok"), dtype=_np.uint16, mode="r")
        else:
            m = json.loads((d / "seg" / (name + ".ok")).read_text())
            tokens = _np.memmap(d / f"tap_r{m['rank']:03d}.u16", dtype=_np.uint16, mode="r", offset=2 * m["start"],
                                shape=(m["ntok"],))
        w = _np.flatnonzero(segs == sg)
        i = idx[w]
        ap, ac = span_layout(T, toff[w], z_start[i], z_ntok[i], tokens, z_off, z_gap, z_cnt, z_c0[i], z_nc[i])
        aps.append(ap)
        acs.append(ac)
        del tokens
    T.flush()
    del T
    ap = _np.concatenate(aps) if aps else _np.zeros(0, dtype=_np.int64)
    ac = _np.concatenate(acs) if acs else _np.zeros(0, dtype=_np.int64)
    tmp = d / "win" / f"anc_{j:03d}.{os.getpid()}.tmp.npz"
    _np.savez(tmp, apos=ap, acode=ac)
    os.replace(tmp, d / "win" / f"anc_{j:03d}.npz")
    return dict(subruns=int(len(idx)), anchors=int(len(ap)))
def _slz_zblock(spec: dict, g: int, rng: tuple) -> dict:
    from concurrent.futures import ThreadPoolExecutor
    win = Path(spec["dir"]) / "win"
    B, zc = int(spec["zblock"]), int(spec["zc"])
    T = _np.memmap(win / "T.snap.i16", dtype=_np.int16, mode="r")
    rank = _np.load(win / "zrank.npy")
    nT = len(T)
    def one(b):
        fn = win / "z" / f"b_{b:07d}.bin"
        if fn.exists():
            return b, fn.stat().st_size
        zb = spanz_encode_block(T[b * B:min(nT, (b + 1) * B)], rank, zc, B)
        tmp = win / "z" / f".b_{b:07d}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_bytes(zb)
        os.replace(tmp, fn)
        return b, len(zb)
    with ThreadPoolExecutor(max(1, min(int(rng[1]) - int(rng[0]), int(spec["zthreads"])))) as ex:
        sizes = dict(ex.map(one, range(int(rng[0]), int(rng[1]))))
    return dict(sizes=sizes)
class _SlzWindowDone(Exception):
    pass
def _slz_after_sub(spec: dict, d: Path, win: Path, out: Path, info: dict, subs: list, names: list, phase, local, dl, fx: list,
                   fy: list, seq: int) -> None:
    k, S, bos, B, zc = spec["k"], spec["S"], spec["bos"], int(spec["zblock"]), int(spec["zc"])
    load, dmax = float(spec["load"]), int(spec["dmax"])
    avail = int(spec["budget"]) - 2 * 65536
    t0 = time.time()
    cols = dict(score=[], mean=[], pos0=[], ntok=[], nanch=[], rid=[], idx=[])
    for j in subs:
        z = _np.load(win / f"sub_{j:03d}.npz")
        cols["score"].append(span_rank_score(z, spec))
        cols["mean"].append(z["mean"])
        for c in ("pos0", "ntok", "nanch"):
            cols[c].append(z[c])
        cols["rid"].append(_np.full(len(z["pos0"]), j, dtype=_np.int64))
        cols["idx"].append(_np.arange(len(z["pos0"]), dtype=_np.int64))
    cols = {c: _np.concatenate(v) for c, v in cols.items()}
    sel = spanz_select(cols["score"], cols["pos0"], cols["ntok"], cols["nanch"], avail, spec["zratio"], load, (1 << 16) * B)
    nt = cols["ntok"][sel]
    toff, nT = span_layout_offsets(nt)
    if nT == 0:
        raise RuntimeError("nothing selected")
    info.update(subruns=int(len(cols["pos0"])), selected=int(len(sel)), T_selected_tokens=int(nT),
                supply_tokens=int((cols["ntok"] + 1).sum()), supply_bound=bool(len(sel) == len(cols["pos0"])), avail=avail,
                selected_anchors=int(cols["nanch"][sel].sum()), min_score_kept=round(float(cols["score"][sel].min()), 3),
                min_mean_kept=round(float(cols["mean"][sel].min()), 3), mean_kept=round(float(cols["mean"][sel].mean()), 3),
                density=bool(SPAN_LM_DENSITY), median_ntok_kept=int(_np.median(cols["ntok"][sel])))
    T = _np.memmap(win / "T.i16", dtype=_np.int16, mode="w+", shape=(nT,))
    T[:] = _SP_SEP
    T.flush()
    del T
    lay = []
    for j in subs:
        m = cols["rid"][sel] == j
        if m.any():
            tmp = win / f"sel_{j:03d}.tmp.npz"
            _np.savez(tmp, idx=cols["idx"][sel][m], toff=toff[m])
            os.replace(tmp, win / f"sel_{j:03d}.npz")
            lay.append(("layout", j, nT, names))
    del cols
    local("select", t0)
    lays, _ = phase("layout", lay, dl("layout"))
    aps, acs = [], []
    for j in lays:
        z = _np.load(win / f"anc_{j:03d}.npz")
        aps.append(z["apos"])
        acs.append(z["acode"])
    if not aps:
        raise RuntimeError("no layout done in time")
    info["layout_ranges_missing"] = len(lay) - len(lays)
    apos = _np.concatenate(aps)
    acode = _np.concatenate(acs)
    del aps, acs
    o_ = _np.argsort(apos, kind="stable")
    apos, acode = apos[o_], acode[o_]
    t0 = time.time()
    src_ = _np.memmap(win / "T.i16", dtype=_np.int16, mode="r", shape=(nT,))
    dst_ = _np.memmap(win / "T.snap.i16", dtype=_np.int16, mode="w+", shape=(nT,))
    for a_ in range(0, nT, 1 << 26):
        dst_[a_:a_ + (1 << 26)] = src_[a_:a_ + (1 << 26)]
    dst_.flush()
    del src_, dst_
    Ts = _np.memmap(win / "T.snap.i16", dtype=_np.int16, mode="r", shape=(nT,))
    rank, inv = spanz_rank_tables(Ts)
    tmp = win / "zrank.tmp.npy"
    _np.save(tmp, rank)
    os.replace(tmp, win / "zrank.npy")
    info["snapshot_s"] = round(time.time() - t0, 2)
    t_c = time.time()
    nb = -(-nT // B)
    G = max(1, -(-nb // (4 * spec["n_proc"])))
    groups = [(b0, min(nb, b0 + G)) for b0 in range(0, nb, G)]
    (win / "z").mkdir(exist_ok=True)
    ok_, got = phase("compress", [("zblock", g, r) for g, r in enumerate(groups)], dl("compress"))
    sizes = {}
    for g in ok_:
        sizes.update(got[g][1]["sizes"])
    for b in range(nb):
        fn = win / "z" / f"b_{b:07d}.bin"
        if b not in sizes and fn.exists():
            sizes[b] = fn.stat().st_size
    n, cum, ib = spanz_prefix(sizes, nb, B, nT, apos, k, avail, load, dmax)
    if n == 0:
        raise RuntimeError("no block compressed in time")
    nTf = min(nT, n * B)
    na = int(_np.searchsorted(apos, nTf - k, side="right"))
    info["compress"] = dict(codec=zc, block=B, blocks=nb, blocks_compressed=len(sizes), blocks_kept=n, zbytes=int(cum),
                            index_bytes_bound=int(ib), raw_tokens=int(nTf), ratio=round(2.0 * nTf / max(1, cum), 4),
                            seconds=round(time.time() - t_c, 2),
                            prefix_end=("all blocks" if n >= nb else "budget" if n in sizes else "block not compressed in time"))
    info["T_tokens"] = int(nTf)
    if time.time() > spec["t_done"]:
        raise RuntimeError("deadline passed in the compress phase")
    t0 = time.time()
    Tf = _np.array(Ts[:nTf])
    slots, n_slots, iinfo = spanz_build_index(Tf, apos[:na], acode[:na], k, B, load, dmax)
    del apos, acode
    info["index"] = iinfo
    if int(cum) + 8 * (n + 1) + 4 * len(slots) > avail:
        raise RuntimeError(f"zblob {cum:,} + offsets + index {4 * len(slots):,} bytes > {avail:,}")
    local("index", t0)
    t0 = time.time()
    fdl = dl("fit")
    acc = SpanZT(nTf, B, T=Tf)
    keepr, F, scanned = [], dict(tstar=[], L=[], code=[], last=[]), 0
    for i in range(len(fx)):
        if len(keepr) >= spec["fit_rows"] or time.time() > fdl:
            break
        scanned += 1
        t_, L_, c_ = spanz_lookup_row(fx[i], acc, slots, n_slots, k, S, bos, dmax)
        hit = _np.flatnonzero(t_ >= 0)
        if len(hit):
            keepr.append(i)
            F["tstar"].append(t_)
            F["L"].append(L_)
            F["code"].append(c_)
            F["last"].append(int(hit[-1]))
    xs = _np.stack([fx[i] for i in keepr]) if keepr else _np.zeros((0, seq), dtype=_np.int32)
    ys = _np.stack([fy[i] for i in keepr]) if keepr else _np.zeros((0, seq), dtype=_np.int64)
    fit = dict(x=xs, y=ys, last=_np.asarray(F["last"], dtype=_np.int64),
               **{c: _np.stack(F[c]) if keepr else _np.zeros((0, seq), dtype=_np.int64) for c in ("tstar", "L", "code")})
    info.update(fit_rows_scanned=scanned, fit_rows=len(keepr), fit_matched=int(sum((v >= 0).sum() for v in F["tstar"])),
                fit_correct=int(sum(((F["tstar"][n_] == ys[n_]) & (F["tstar"][n_] >= 0)).sum() for n_ in range(len(keepr)))))
    local("fit", t0)
    t0 = time.time()
    zb = [(win / "z" / f"b_{b:07d}.bin").read_bytes() for b in range(n)]
    zoff = _np.zeros(n + 1, dtype=_np.int64)
    zoff[1:] = _np.cumsum([len(v) for v in zb])
    _np.save(out / "zblob.npy", _np.frombuffer(b"".join(zb), dtype=_np.uint8))
    _np.save(out / "zoff.npy", zoff)
    _np.save(out / "zslots.npy", slots)
    _np.save(out / "zinv.npy", inv)
    _np.savez(out / "fit.npz", **fit)
    info.update(z=True, zc=zc, zblock=B, nT=int(nTf), n_slots=int(n_slots), n_blocks=int(n), zblob_bytes=int(zoff[-1]),
                store_bytes_est=int(zoff[-1] + zoff.nbytes + 4 * len(slots) + inv.nbytes))
    local("write", t0)
def _sl_task(spec: dict, task: tuple):
    kind = task[0]
    if kind == "zblock":
        return _slz_zblock(spec, task[1], task[2])
    if kind == "tap":
        return _sl_tap_slice(spec, *task[1])
    if kind == "reduce":
        return _sl_tasks_reduce(spec, task[1], task[2], task[3])
    if kind == "sub":
        return _sl_tasks_sub(spec, task[1], task[2], task[3], task[4])
    if kind == "layout":
        return _sl_tasks_layout(spec, task[1], task[2], task[3])
    raise ValueError(f"unknown span task {kind!r}")
def _sl_worker(w: int, spec: dict, task_q, res_q, stop_ev, counter, ppid: int, phase_v) -> None:
    _cl_child_setup()
    info = dict(worker=w, tap_slices=0, g_shards=0, g_tokens=0, tasks=0, error="")
    d = Path(spec["dir"])
    seg = d / "seg"
    try:
        if spec.get("fault") == "worker" and w == spec["n_proc"] - 1 and spec["n_proc"] > 1:
            raise RuntimeError("injected worker fault (--span-lm-fault worker)")
        seg.mkdir(parents=True, exist_ok=True)
        tok = None
        row, R = spec["tap_row"], spec["tap_seg_rows"]
        def stop():
            return stop_ev.is_set() or time.time() >= spec["t_stop"] or not _cl_alive(ppid)
        while not stop():
            did = False
            for tp in sorted(d.glob("tap_r*.u16")):
                rk = int(tp.stem[5:])
                for j in range(os.path.getsize(tp) // (2 * row) // R):
                    name = f"t_{rk:03d}_{j:05d}_{R:05d}"
                    if (seg / (name + ".ok")).exists():
                        continue
                    try:
                        os.close(os.open(seg / (name + ".claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                    except FileExistsError:
                        continue
                    _sl_tap_slice(spec, rk, j, R)
                    info["tap_slices"] += 1
                    did = True
                    break
                if did or stop():
                    break
            if did or stop():
                continue
            committed = _sl_committed_records(seg) if spec["g"] else 0
            if spec["g"] and committed >= SPAN_LM_CALIB_RECORDS and not (d / "calib.json").exists():
                try:
                    os.close(os.open(d / "calib.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                    info["calibration"] = _sl_calibrate(spec)
                    continue
                except FileExistsError:
                    pass
            cap = _sl_record_cap(d, spec) if spec["g"] else None
            if cap is not None and committed >= cap:
                info["g_capped"] = info.get("g_capped", 0) + 1
                time.sleep(2.0)
                continue
            if spec["g"] and _sl_used_bytes(d) < spec["shm_cap"]:
                with counter.get_lock():
                    i = counter.value
                    counter.value += 1
                tr = _sl_trainer_shard(d)
                if i < len(spec["g_shards"]) and tr >= 0 and int(spec["g_shards"][i]) <= tr + spec["g_gap"]:
                    info["g_skipped_near_trainer"] = info.get("g_skipped_near_trainer", 0) + 1
                elif i < len(spec["g_shards"]):
                    if tok is None:
                        tok = _prepare.ensure_tokenizer(build_if_missing=False)
                    m = _sl_g_shard(spec, int(spec["g_shards"][i]), tok, stop)
                    if m is not None:
                        info["g_shards"] += 1
                        info["g_tokens"] += m["ntok"]
                    did = True
            if not did:
                time.sleep(0.5)
        while True:
            try:
                task = task_q.get(timeout=1.0)
            except queue.Empty:
                if not _cl_alive(ppid) or time.time() > spec["t_done"] + 60:
                    break
                continue
            if task is None:
                break
            ph, task = task
            if ph != phase_v.value:
                continue
            t0 = time.time()
            try:
                out = _sl_task(spec, task)
                res_q.put((task[0], task[1] if task[0] != "tap" else tuple(task[1]), True, out, round(time.time() - t0, 3), ph))
            except Exception as exc:
                res_q.put((task[0], task[1] if task[0] != "tap" else tuple(task[1]), False, f"{type(exc).__name__}: {exc}",
                           round(time.time() - t0, 3), ph))
            info["tasks"] += 1
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    try:
        res_q.put(("worker", w, True, info, 0.0, 0), timeout=10.0)
    except Exception:
        pass
def _sl_run(tasks: list, task_q, res_q, deadline: float, ppid: int, workers: dict, phase_v) -> dict:
    want = {(t[1] if t[0] != "tap" else tuple(t[1])) for t in tasks}
    kind = tasks[0][0] if tasks else None
    with phase_v.get_lock():
        phase_v.value += 1
        ph = phase_v.value
    for t in tasks:
        task_q.put((ph, t))
    got = {}
    while len(got) < len(want) and time.time() < deadline and _cl_alive(ppid):
        try:
            k_, key, ok, out, sec, ph_ = res_q.get(timeout=0.5)
        except queue.Empty:
            continue
        if k_ == "worker":
            workers[key] = out
        elif k_ == kind and key in want and ph_ == ph:
            got[key] = (ok, out, sec)
    with phase_v.get_lock():
        phase_v.value += 1
    while True:
        try:
            task_q.get_nowait()
        except queue.Empty:
            break
    return got
def _sl_manager(spec: dict, task_q, res_q, stop_ev, ppid: int, phase_v) -> None:
    _cl_child_setup()
    d = Path(spec["dir"])
    seg, win, out = d / "seg", d / "win", d / "out"
    info = dict(error="", phases={}, workers={})
    t_start = time.time()
    try:
        seg.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        if spec.get("fault") == "manager":
            raise RuntimeError("injected manager fault (--span-lm-fault manager)")
        seq, fx, fy = spec["fit_seq"], [], []
        if spec["reserved"] >= 0 and spec["fit_rows"] > 0 and spec["fit_scan"] > 0:
            t0 = time.time()
            try:
                tok = _prepare.ensure_tokenizer(build_if_missing=False)
                for x_, y_ in fit_temp_rows(tok, int(spec["reserved"]), int(spec["fit_scan"]), seq):
                    fx.append(x_[0].numpy())
                    fy.append(y_.numpy())
            except Exception as exc:
                info["fit_rows_error"] = f"{type(exc).__name__}: {exc}"
            info.update(fit_rows_tokenized=len(fx), fit_rows_tokenize_s=round(time.time() - t0, 2))
        while not (stop_ev.is_set() or time.time() >= spec["t_stop"]):
            if not _cl_alive(ppid):
                return
            time.sleep(0.25)
        tw0 = time.time()
        info["window_start_s"] = round(tw0 - spec["wall0"], 1)
        info["window_early"] = bool(tw0 < spec["t_stop"] - 1.0)
        if spec.get("fault") == "slow":
            while time.time() < spec["t_done"] + 5 and _cl_alive(ppid):
                time.sleep(0.25)
        W = spec["t_done"] - tw0
        if W < 2.0:
            raise RuntimeError(f"no time for the window ({W:.1f} s before the deadline)")
        info["window_s"] = round(W, 1)
        wts = spec["phases"]
        order = list(wts)
        def dl(name):
            now = time.time()
            rest = sum(wts[n] for n in order[order.index(name):])
            return now + max(0.0, spec["t_done"] - now) * wts[name] / rest
        def keep_after(name):
            return SPAN_LM_PHASE_MIN * W * sum(wts[n] for n in order[order.index(name) + 1:]) / sum(wts.values())
        win.mkdir(parents=True, exist_ok=True)
        row, R, k = spec["tap_row"], spec["tap_seg_rows"], spec["k"]
        workers = info["workers"]
        def phase(name, tasks, deadline):
            t0 = time.time()
            got = _sl_run(tasks, task_q, res_q, deadline, ppid, workers, phase_v) if tasks else {}
            ok = sorted(key for key, v in got.items() if v[0])
            errs = [v[1] for v in got.values() if not v[0]][:3]
            info["phases"][name] = dict(tasks=len(tasks), done=len(ok), errors=errs, seconds=round(time.time() - t0, 2),
                                        task_seconds=round(sum(v[2] for v in got.values()), 2), allowed_s=round(deadline - t0, 1))
            if time.time() > spec["t_done"]:
                raise RuntimeError(f"deadline passed in the {name} phase")
            return ok, got
        def local(name, t0):
            info["phases"][name] = dict(seconds=round(time.time() - t0, 2))
            if time.time() > spec["t_done"]:
                raise RuntimeError(f"deadline passed in the {name} phase")
        snap = {}
        tasks = []
        for tp in sorted(d.glob("tap_r*.u16")):
            rk = int(tp.stem[5:])
            rows = os.path.getsize(tp) // (2 * row)
            snap[rk] = rows
            for j in range((rows + R - 1) // R):
                nr = min(R, rows - j * R)
                if not (seg / f"t_{rk:03d}_{j:05d}_{nr:05d}.ok").exists():
                    tasks.append(("tap", (rk, j, nr)))
        info["tap_rows"] = int(sum(snap.values()))
        info["tap_ranks"] = len(snap)
        phase("tap", tasks, dl("tap"))
        gs, ts_ = [], []
        tr = _sl_trainer_shard(d)
        info["trainer_shard_at_window"] = tr
        info["g_dropped_near_trainer"] = []
        for f in seg.glob("*.ok"):
            nm = f.name[:-3]
            if nm.startswith("g_"):
                s = int(nm[2:])
                if tr >= 0 and s <= tr + spec["g_gap"] // 2:
                    info["g_dropped_near_trainer"].append(s)
                elif 0 <= s < TRAIN_SHARD_LIMIT and s != spec["reserved"] and s not in _prepare.PUBLIC_VAL_SHARDS:
                    gs.append((s, nm))
            elif nm.startswith("t_"):
                rk, j, nr = (int(v) for v in nm[2:].split("_"))
                if rk in snap and j * R + nr <= snap[rk] and (nr == R or j * R + nr == snap[rk]):
                    ts_.append(((rk, j), nm))
        offs, names, n_g, lost, mt = [], [], 0, [], []
        for grp_, lst in ((0, sorted(gs)), (1, sorted(ts_))):
            for _, nm in lst:
                try:
                    o_ = _np.fromfile(seg / (nm + ".off"), dtype=_np.int64)
                    if len(o_) != _SP_NPART + 1:
                        raise ValueError(f"{len(o_)} offsets")
                    m_ = (seg / (nm + ".ok")).stat().st_mtime_ns
                except (OSError, ValueError):
                    lost.append(nm)
                    continue
                offs.append(o_)
                names.append(nm)
                mt.append(m_)
                n_g += grp_ == 0
        if not names:
            raise RuntimeError("no committed segment")
        if len(names) >= 1 << 16:
            raise RuntimeError(f"{len(names)} segments (> 16-bit ids)")
        offs = _np.stack(offs)
        red_dl = dl("reduce")
        t_r0 = time.time()
        _np.save(win / "offsets.npy", offs)
        p_ok, p_got = phase("reduce_probe", [("reduce", 0, names, n_g)], red_dl)
        plan = dict(records=int(offs[:, -1].sum()), segments=len(names))
        drop = []
        if p_ok:
            rec0, sec0 = int(p_got[0][1]["records"]), max(float(p_got[0][2]), 1e-3)
            rate = rec0 / sec0
            alloc = max(0.0, red_dl - time.time())
            cap = rate * spec["n_proc"] * SPAN_LM_REDUCE_SAFE * alloc + rec0
            plan.update(probe_records=rec0, probe_s=round(sec0, 3), rate_per_worker=round(rate, 1), alloc_s=round(alloc, 1),
                        cap_records=int(cap))
            if plan["records"] > cap:
                tot = plan["records"]
                for i in sorted(range(len(names)), key=lambda i: (-mt[i], names[i])):
                    if tot <= cap or len(drop) == len(names) - 1:
                        break
                    drop.append(i)
                    tot -= int(offs[i, -1])
        if drop:
            dset = set(drop)
            plan.update(dropped=sorted(names[i] for i in drop), dropped_records=int(sum(int(offs[i, -1]) for i in drop)))
            keep_i = [i for i in range(len(names)) if i not in dset]
            n_g = sum(1 for i in keep_i if i < n_g)
            names = [names[i] for i in keep_i]
            offs = offs[keep_i]
            _np.save(win / "offsets.npy", offs)
        tap_from = n_g
        info["reduce_plan"] = plan
        info.update(g_shards_used=[int(nm[2:]) for nm in names[:n_g]], segments=len(names), tap_segments=len(names) - n_g,
                    segments_lost=lost, records=int(offs[:, -1].sum()))
        info["tokens"] = int(sum(json.loads((seg / (nm + ".ok")).read_text()).get("ntok", 0) for nm in names
                                 if (seg / (nm + ".ok")).exists()))
        todo = list(range(_SP_NPART)) if (drop or not p_ok) else list(range(1, _SP_NPART))
        parts, got = phase("reduce", [("reduce", p, names, tap_from) for p in todo],
                           max(red_dl, spec["t_done"] - keep_after("reduce")))
        if p_ok and not drop:
            parts = sorted(parts + [0])
            got[0] = p_got[0]
        if not parts:
            raise RuntimeError("no partition reduced in time")
        red_s = max(time.time() - t_r0, 1e-3)
        info.update(survivors=int(sum(got[p][1]["survivors"] for p in parts)), reduce_skipped=int(sum(got[p][1]["skipped"] for p in parts)),
                    partitions=len(parts), reduce_s=round(red_s, 2), reduce_over_share=bool(time.time() > red_dl),
                    reduce_records_per_s=round(sum(got[p][1]["records"] for p in parts) / red_s, 1))
        n_rng = min(len(names), max(1, 4 * spec["n_proc"]), 256)
        bounds = sorted(set(int(v) for v in _np.linspace(0, len(names), n_rng + 1)))
        rngs = list(zip(bounds[:-1], bounds[1:]))
        subs, got = phase("sub", [("sub", j, lo, hi, parts) for j, (lo, hi) in enumerate(rngs)], dl("sub"))
        if not subs:
            raise RuntimeError("no sub-run range done in time")
        if spec.get("zc"):
            _slz_after_sub(spec, d, win, out, info, subs, names, phase, local, dl, fx, fy, seq)
            raise _SlzWindowDone()
        t0 = time.time()
        cols = dict(score=[], mean=[], pos0=[], ntok=[], nanch=[], rid=[], idx=[])
        for j in subs:
            z = _np.load(win / f"sub_{j:03d}.npz")
            cols["score"].append(span_rank_score(z, spec))
            cols["mean"].append(z["mean"])
            for c in ("pos0", "ntok", "nanch"):
                cols[c].append(z[c])
            cols["rid"].append(_np.full(len(z["pos0"]), j, dtype=_np.int64))
            cols["idx"].append(_np.arange(len(z["pos0"]), dtype=_np.int64))
        cols = {c: _np.concatenate(v) for c, v in cols.items()}
        sel = span_select(cols["score"], cols["pos0"], cols["ntok"], cols["nanch"], spec["budget"], spec["load"])
        toff, nT = span_layout_offsets(cols["ntok"][sel])
        if nT == 0:
            raise RuntimeError("nothing selected")
        if nT > _SP_POSMASK + 1:
            raise RuntimeError(f"T of {nT:,} tokens exceeds 29-bit positions")
        info.update(subruns=int(len(cols["pos0"])), selected=int(len(sel)), T_tokens=int(nT),
                    select_bytes=int(span_bytes(cols["ntok"][sel], cols["nanch"][sel], spec["load"]).sum()),
                    min_score_kept=round(float(cols["score"][sel].min()), 3))
        T = _np.memmap(win / "T.i16", dtype=_np.int16, mode="w+", shape=(nT,))
        T[:] = _SP_SEP
        T.flush()
        del T
        lay = []
        for j in subs:
            m = cols["rid"][sel] == j
            if m.any():
                tmp = win / f"sel_{j:03d}.tmp.npz"
                _np.savez(tmp, idx=cols["idx"][sel][m], toff=toff[m])
                os.replace(tmp, win / f"sel_{j:03d}.npz")
                lay.append(("layout", j, nT, names))
        del cols
        local("select", t0)
        lays, got = phase("layout", lay, dl("layout"))
        aps, acs = [], []
        for j in lays:
            z = _np.load(win / f"anc_{j:03d}.npz")
            aps.append(z["apos"])
            acs.append(z["acode"])
        if not aps:
            raise RuntimeError("no layout done in time")
        t0 = time.time()
        T = _np.fromfile(win / "T.i16", dtype=_np.int16)
        slots, n_slots, iinfo = span_build_index(T, _np.concatenate(aps), _np.concatenate(acs), k, spec["load"], spec["dmax"])
        del aps, acs
        info["index"] = iinfo
        local("index", t0)
        t0 = time.time()
        fdl = dl("fit")
        keep, F, scanned = [], dict(tstar=[], L=[], code=[], last=[]), 0
        for i in range(len(fx)):
            if len(keep) >= spec["fit_rows"] or time.time() > fdl:
                break
            scanned += 1
            t_, L_, c_ = span_lookup_row(fx[i], T, slots, n_slots, k, spec["S"], spec["bos"], spec["dmax"])
            hit = _np.flatnonzero(t_ >= 0)
            if len(hit):
                keep.append(i)
                F["tstar"].append(t_)
                F["L"].append(L_)
                F["code"].append(c_)
                F["last"].append(int(hit[-1]))
        xs = _np.stack([fx[i] for i in keep]) if keep else _np.zeros((0, seq), dtype=_np.int32)
        ys = _np.stack([fy[i] for i in keep]) if keep else _np.zeros((0, seq), dtype=_np.int64)
        fit = dict(x=xs, y=ys, last=_np.asarray(F["last"], dtype=_np.int64),
                   **{c: _np.stack(F[c]) if keep else _np.zeros((0, seq), dtype=_np.int64) for c in ("tstar", "L", "code")})
        info.update(fit_rows_scanned=scanned, fit_rows=len(keep), fit_matched=int(sum((v >= 0).sum() for v in F["tstar"])),
                    fit_correct=int(sum(((F["tstar"][n] == ys[n]) & (F["tstar"][n] >= 0)).sum() for n in range(len(keep)))))
        local("fit", t0)
        t0 = time.time()
        _np.save(out / "tokens.npy", T)
        _np.save(out / "slots.npy", slots)
        _np.savez(out / "fit.npz", **fit)
        info.update(n_slots=int(n_slots), store_bytes_est=int(2 * nT + 4 * len(slots)))
        local("write", t0)
    except _SlzWindowDone:
        pass
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for _ in range(spec["n_proc"]):
            try:
                task_q.put(None)
            except Exception:
                pass
    info["manager_seconds"] = round(time.time() - t_start, 1)
    info["window_end_s"] = round(time.time() - spec["wall0"], 1)
    try:
        while True:
            k_, key, ok, o, _, _ = res_q.get(timeout=0.2)
            if k_ == "worker":
                info["workers"][key] = o
    except Exception:
        pass
    info["workers"] = {str(kk): v for kk, v in info["workers"].items()}
    try:
        info["calibration"] = json.loads((d / "calib.json").read_text())
    except (OSError, ValueError):
        pass
    tmp = out / "done.json.tmp"
    tmp.write_text(json.dumps(info, default=str))
    os.replace(tmp, out / "done.json")
    t0 = time.time()
    for sub_ in (seg, win):
        _sl_rmtree(sub_)
    for tp in d.glob("tap_r*.u16"):
        try:
            tp.unlink()
        except OSError:
            pass
    try:
        (out / "cleanup.json").write_text(json.dumps(dict(seconds=round(time.time() - t0, 2))))
    except OSError:
        pass
def span_lm_spec(span_dir: Path, a, reserved: int, g_shards: list, wall0: float, t_stop: float, t_done: float, budget: int) -> dict:
    zc = _SPZ_CODECS.get(str(getattr(a, "span_lm_compress", "off")), 0)
    ph = dict(SPAN_LM_PHASES_Z if zc else SPAN_LM_PHASES)
    return dict(dir=str(span_dir), k=a.span_lm_anchor, S=a.span_lm_sample, r=a.span_lm_repeat, gap_max=a.span_lm_gap_max,
                max_run=a.span_lm_max_run, rank=a.span_lm_rank,
                bos=int(_prepare.ensure_tokenizer(build_if_missing=False).get_bos_token_id()), tap_row=a.pack_horizon,
                tap_seg_rows=SPAN_LM_TAP_SEG_ROWS, g=a.span_lm_workers > 0, g_shards=list(g_shards),
                shm_cap=int(a.span_lm_shm_gb * 2 ** 30), n_proc=max(1, a.span_lm_workers), wall0=wall0, t_stop=t_stop, t_done=t_done,
                reserved=reserved, fit_scan=a.span_lm_fit_scan, fit_rows=a.span_lm_fit_rows, fit_seq=min(FIT_TEMP_SEQ, a.seq_len),
                load=float(a.span_lm_load), dmax=int(a.span_lm_dmax),
                **(dict(zc=zc, zblock=int(a.span_lm_zblock), zratio=float(a.span_lm_zratio) or _SPZ_ZRATIO[zc],
                        zthreads=int(a.span_lm_zthreads)) if zc else {}),
                budget=int(budget), fault=a.span_lm_fault, phases=ph, g_gap=int(getattr(a, "span_lm_g_gap", 64)),
                reduce_alloc=max(0.0, t_done - t_stop) * ph["reduce"] / sum(ph.values()))
class SpanRun:
    def __init__(self, args, span_dir: Path, reserved: int):
        assert Path(span_dir).name.startswith("span_")
        self.args = args
        self.dir = Path(span_dir)
        self.reserved = reserved
        self.procs = []
        self.pids = []
        self.thread = None
        self.stop_ev = None
        self.valve = None
        self.paused = False
        self.launched = None
        self.t_stop_m = self.t_done_m = None
        self.rep = None
        self.dev_fit = None
        self.rm_thread = None
        self.rm_t0 = 0.0
        self.info = dict(reserved_shard=reserved, dir=str(self.dir))
    def on_step(self, k: int, cycle: float, budget_started: float, horizon: float, budget: int) -> None:
        a = self.args
        if self.launched is None:
            if k >= a.span_lm_launch_step:
                self.launched = k
                post = min(a.span_lm_post, 0.3 * horizon)
                self.t_stop_m = budget_started + horizon - post
                self.t_done_m = budget_started + horizon - a.span_lm_done_margin
                if a.span_lm_probe_every > 0:
                    self.valve = SpanValve(time.monotonic() + a.span_lm_probe_start, a.span_lm_probe_every,
                                           slow=a.span_lm_max_slowdown)
                self.info.update(launch_step=k, post_s=round(post, 1), window_from_s=round(horizon - post, 1),
                                 done_by_s=round(horizon - a.span_lm_done_margin, 1))
                self.launch(budget_started, horizon, budget)
            return
        if self.pids and k % 50 == 0:
            try:
                tmp = self.dir / "trainer_shard.tmp"
                tmp.write_text(str(int(_SHARD_READ[0])))
                os.replace(tmp, self.dir / "trainer_shard.txt")
            except OSError:
                pass
        if self.valve is None or self.stop_ev is None or not self.pids:
            return
        now = time.monotonic()
        act = self.valve.on_step(now, cycle, now < self.t_stop_m and not self.stop_ev.is_set())
        if act == "pause":
            self._signal(True)
        elif act in ("resume", "stop"):
            self._signal(False)
        if act in ("resume", "stop") and self.valve.phase is None and self.valve.history and self.valve.history[-1].get("step") is None:
            self.valve.history[-1]["step"] = k
            print(f"span-lm: valve probe at step {k}: run / paused step time {self.valve.history[-1]['ratio']:.4f} "
                  f"(run {self.valve.history[-1]['run_s']} s, paused {self.valve.history[-1]['pause_s']} s)", flush=True)
        if act == "stop":
            self.stop_ev.set()
            self.info["valve_stop"] = dict(step=k, probe=self.valve.history[-1])
            print(f"span-lm: valve stop at step {k} (probe {self.valve.history[-1]}): the window starts now", flush=True)
    def _signal(self, pause: bool) -> None:
        import signal
        for pid in self.pids:
            try:
                os.kill(pid, signal.SIGSTOP if pause else signal.SIGCONT)
            except OSError:
                pass
        self.paused = pause
    def launch(self, budget_started: float, horizon: float, budget: int) -> None:
        self.thread = threading.Thread(target=self._launch, args=(budget_started, horizon, budget), name="span-lm-launch",
                                       daemon=True)
        self.thread.start()
    def _launch(self, budget_started: float, horizon: float, budget: int) -> None:
        try:
            import multiprocessing as mp
            a = self.args
            ctx = mp.get_context("spawn")
            reserved = self.reserved
            g_min = a.span_lm_g_min_shard if a.span_lm_g_min_shard >= 0 else (reserved + 1) // 2
            allowed = [i for i in _prepare.PUBLIC_TRAIN_SHARDS if i < TRAIN_SHARD_LIMIT and i not in _prepare.PUBLIC_VAL_SHARDS]
            g = sorted((_shard_index(p) for p in _prepare.list_shard_paths(allowed, require_all=False)), reverse=True)
            g = [s for s in g if g_min <= s < reserved]
            if getattr(a, "span_lm_shards", 0) > 0:
                g = g[:int(a.span_lm_shards)]
            wall0 = time.time() - (time.monotonic() - budget_started)
            spec = span_lm_spec(self.dir, a, reserved, g, wall0, wall0 + (self.t_stop_m - budget_started),
                                wall0 + (self.t_done_m - budget_started), budget)
            n_proc = spec["n_proc"]
            (self.dir / "seg").mkdir(parents=True, exist_ok=True)
            if (spec["load"], spec["dmax"], span_lm_lbins(a)) != (_SP_LOAD, _SP_DMAX, _SP_LBINS):
                self.info.update(load=spec["load"], dmax=spec["dmax"], lbins=list(span_lm_lbins(a)))
            self.info.update(workers=n_proc, g_enabled=spec["g"], g_listed=len(g), g_range=[g[-1], g[0]] if g else None,
                             budget_bytes=int(budget), k=spec["k"], S=spec["S"], r=spec["r"], gap_max=spec["gap_max"],
                             max_run=spec["max_run"], rank=spec["rank"])
            ppid = os.getpid()
            self.task_q, self.res_q = ctx.Queue(), ctx.Queue()
            self.stop_ev = ctx.Event()
            self.counter = ctx.Value("q", 0)
            self.phase_v = ctx.Value("q", 0)
            procs = [ctx.Process(target=_sl_manager, args=(spec, self.task_q, self.res_q, self.stop_ev, ppid, self.phase_v),
                                 daemon=True, name="span-lm-manager")]
            procs += [ctx.Process(target=_sl_worker, args=(w, spec, self.task_q, self.res_q, self.stop_ev, self.counter, ppid,
                                                           self.phase_v), daemon=True, name=f"span-lm-worker-{w}") for w in range(n_proc)]
            for p in procs:
                p.start()
                self.procs.append(p)
            self.pids = [p.pid for p in self.procs[1:]]
            print(f"span-lm: {n_proc} workers (G {'on' if spec['g'] else 'off'}: {len(g)} shards listed"
                  + (f" {g[0]}..{g[-1]}" if g else "") + f", reserved {reserved}), k {spec['k']} S {spec['S']} r {spec['r']}, "
                  f"budget {budget:,} B, window at {spec['t_stop'] - wall0:.0f} s, done by {spec['t_done'] - wall0:.0f} s of the "
                  f"budget clock, dir {self.dir}", flush=True)
        except Exception as exc:
            self.info["launch_error"] = f"{type(exc).__name__}: {exc}"
            print(f"span-lm: launch failed ({self.info['launch_error']}); no store", flush=True)
    def _await_done(self, wait: float):
        if self.rep is not None:
            return self.rep
        if self.thread is not None:
            self.thread.join(timeout=max(1.0, wait))
        if self.stop_ev is not None:
            self.stop_ev.set()
        if self.paused:
            self._signal(False)
        done = self.dir / "out" / "done.json"
        t_end = time.monotonic() + max(0.0, wait)
        while not done.exists() and time.monotonic() < t_end and self.procs and self.procs[0].is_alive():
            time.sleep(0.2)
        if done.exists():
            try:
                self.rep = json.loads(done.read_text())
            except (OSError, ValueError) as exc:
                self.rep = dict(error=f"done.json unreadable: {type(exc).__name__}: {exc}")
        return self.rep
    def fit_rows(self, wait: float):
        rep = self._await_done(wait)
        if rep is None or rep.get("error"):
            return None
        fz = _np.load(self.dir / "out" / "fit.npz")
        return {c: fz[c] for c in fz.files}
    def collect(self, wait: float, t_end: float | None = None):
        res = None
        try:
            rep = self._await_done(wait)
            if rep is not None:
                self.info["manager"] = rep
                if not rep.get("error"):
                    o = self.dir / "out"
                    fz = _np.load(o / "fit.npz")
                    if rep.get("z"):
                        res = dict(z=True, blob=_np.load(o / "zblob.npy"), zoff=_np.load(o / "zoff.npy"), slots=_np.load(o / "zslots.npy"),
                                   inv=_np.load(o / "zinv.npy"), n_slots=int(rep["n_slots"]), nT=int(rep["nT"]), B=int(rep["zblock"]),
                                   codec=int(rep["zc"]), fit={c: fz[c] for c in fz.files})
                    else:
                        res = (_np.load(o / "tokens.npy"), _np.load(o / "slots.npy"), int(rep["n_slots"]), {c: fz[c] for c in fz.files})
            else:
                self.info["manager"] = dict(error="not ready")
        except Exception as exc:
            self.info["collect_error"] = f"{type(exc).__name__}: {exc}"
            res = None
        finally:
            try:
                self._signal(False)
            except Exception:
                pass
            ts0 = time.monotonic()
            term_end = ts0 + 5.0 if t_end is None else min(ts0 + 5.0, t_end - 2.0)
            for p in self.procs:
                try:
                    if p.is_alive():
                        p.terminate()
                except Exception:
                    pass
            for p in self.procs:
                try:
                    p.join(timeout=max(0.0, term_end - time.monotonic()))
                except Exception:
                    pass
            for p in self.procs:
                try:
                    if p.is_alive():
                        p.kill()
                except Exception:
                    pass
            kill_end = time.monotonic() + (2.0 if t_end is None else max(0.2, min(2.0, t_end - time.monotonic())))
            for p in self.procs:
                try:
                    if p.is_alive():
                        p.join(timeout=max(0.0, kill_end - time.monotonic()))
                except Exception:
                    pass
            self.info["children_stop_s"] = round(time.monotonic() - ts0, 3)
            self.info["children_alive_after_collect"] = int(sum(1 for p in self.procs if p.is_alive()))
            if self.valve is not None:
                self.info["valve"] = list(self.valve.history)
            self.rm_t0 = time.monotonic()
            self.rm_thread = threading.Thread(target=_sl_rmtree, args=(self.dir,), name="span-lm-rmtree", daemon=True)
            self.rm_thread.start()
            self.info["dir_removal"] = "background (joined after the save)"
        return res
    def join_cleanup(self, timeout: float) -> None:
        if self.rm_thread is None:
            return
        self.rm_thread.join(timeout=max(0.0, timeout))
        self.info["dir_removed"] = not self.dir.exists()
        self.info["dir_removal_s"] = round(time.monotonic() - self.rm_t0, 2)
def _sl_agree(bad: bool, world: int) -> bool:
    f = torch.tensor([1 if bad else 0], dtype=torch.int32)
    if world > 1:
        _sl_cc(dist.all_reduce, f, op=dist.ReduceOp.MAX, group=_SL_GLOO[0])
    return not bool(f.item())
def _sl_fit_rows_of(rank: int, world: int, n: int, n_upd: int, per_upd: int, mq, cap: int) -> list:
    rows = list(range(rank, n, world))[:n_upd * per_upd]
    out, tot = [], 0
    for i in rows:
        c = int((mq[i] > 0).sum())
        if tot + c > cap:
            break
        out.append(i)
        tot += c
    return out
def _sl_gloo_timeout(args) -> float:
    if not args.span_lm_gloo_bound:
        return args.span_lm_gloo_timeout
    return min(args.span_lm_gloo_timeout, max(SPAN_LM_GLOO_MIN, args.span_lm_reserve - SPAN_LM_HARD_MARGIN - 3.0))
_SL_DEADLINE = [None]
def _sl_cc(fn, *a, **kw):
    if _SL_DEADLINE[0] is None:
        return fn(*a, **kw)
    from datetime import timedelta
    dl, cap, floor = _SL_DEADLINE[0]
    work = fn(*a, async_op=True, **kw)
    if work is not None:
        work.wait(timeout=timedelta(seconds=min(cap, max(floor, dl - time.monotonic()))))
    return None
def _sl_set_deadline(t_end: float, args, run) -> None:
    left = t_end - time.monotonic()
    _SL_DEADLINE[0] = (t_end - 3.0, float(args.span_lm_gloo_timeout), SPAN_LM_GLOO_MIN)
    to = min(args.span_lm_gloo_timeout, max(SPAN_LM_GLOO_MIN, left - 3.0))
    if run is not None:
        run.info["gloo_timeout_s"], run.info["left_at_fit_s"] = round(to, 1), round(left, 1)
    print0(f"span-lm: device-fit gloo timeout {to:.1f} s ({left:.1f} s before the hard end; per collective: min("
           f"{args.span_lm_gloo_timeout:g}, max({SPAN_LM_GLOO_MIN:g}, left - 3)), Work.wait; group created with "
           f"{args.span_lm_gloo_timeout:g} s)", flush=True)
def span_lm_device_fit(run, model, gpt, feeder, sink, optimizer, args, t_end: float) -> None:
    global COMPUTE_DTYPE
    import types
    t0 = time.monotonic()
    world = dist.get_world_size() if is_distributed() else 1
    rank = dist.get_rank() if is_distributed() else 0
    grp = _SL_GLOO[0]
    info = dict(mode="device", ok=False, world=world)
    stages = info["stage_s"] = {}
    tl = [time.monotonic()]
    def lap(name):
        now = time.monotonic()
        stages[name] = round(now - tl[0], 3)
        tl[0] = now
    def dyn_count():
        try:
            from torch._dynamo.utils import counters as c_
            return int(c_["stats"].get("unique_graphs", 0)), int(c_["frames"].get("ok", 0))
        except Exception:
            return None
    dc0 = dyn_count()
    def done(lam=None):
        info["seconds"] = round(time.monotonic() - t0, 3)
        dc1 = dyn_count()
        if dc0 is not None and dc1 is not None:
            info["dynamo_new_graphs"], info["dynamo_frames_compiled"] = dc1[0] - dc0[0], dc1[1] - dc0[1]
        if args.span_lm_fault:
            print(f"span-lm: device fit exit rank {rank}: after {info['seconds']} s, wall {time.time():.3f}, "
                  f"{t_end - time.monotonic():.1f} s before the hard end", flush=True)
        if rank == 0 and run is not None:
            run.dev_fit = dict(ok=lam is not None, lam=lam, info=info)
            print("span-lm: device fit " + ("done" if lam is not None else "failed") + ": "
                  + ", ".join(f"{k} {v}" for k, v in info.items() if k not in ("levels", "stage_s")) + f" | stages {stages}",
                  flush=True)
    try:
        idx0 = max(0, feeder.consumed - 1)
        shape = tuple(feeder.shape) if feeder.schedule is None else tuple(feeder.schedule.shape_for(idx0, feeder.shape[0]))
        A_, B_, T_ = shape
        per_upd = A_ * B_
        n_upd = max(1, int(args.span_lm_fit_updates))
        hdr = torch.zeros(3, dtype=torch.int64)
        fit = tb = X = Y = MQ = None
        if rank == 0:
            reason = ""
            try:
                if run is None:
                    reason = "no span run"
                elif args.compile and args.compile_scope == "model":
                    reason = "--compile-scope model: the tail cannot be captured"
                else:
                    fit = run.fit_rows(args.span_lm_wait)
                    if fit is None:
                        reason = "no store from the span processes"
                    elif not len(fit["x"]):
                        reason = "no matched held-out rows"
                if not reason:
                    if args.span_lm_fault == "devfit0":
                        raise RuntimeError("injected device-fit fault (--span-lm-fault devfit0)")
                    n0, seq0 = min(len(fit["x"]), world * n_upd * per_upd), min(fit["x"].shape[1], T_)
                    tb = get_token_bytes("cpu").numpy()
                    y_ = fit["y"][:n0, :seq0]
                    t_ = fit["tstar"][:n0, :seq0]
                    yb = (y_ >= 0) & (tb[_np.maximum(y_, 0)] > 0)
                    X = torch.from_numpy(_np.ascontiguousarray(fit["x"][:n0, :seq0], dtype=_np.int32))
                    Y = torch.from_numpy(_np.ascontiguousarray(y_, dtype=_np.int32))
                    MQ = torch.from_numpy(_np.ascontiguousarray((t_ >= 0) & (t_ == y_) & yb, dtype=_np.int32))
                    if tuple(X.shape) != (n0, seq0) or X.shape != Y.shape or X.shape != MQ.shape:
                        raise RuntimeError(f"shapes {tuple(X.shape)} {tuple(Y.shape)} {tuple(MQ.shape)}, expected {(n0, seq0)}")
            except Exception as exc:
                reason = f"fit rows: {type(exc).__name__}: {exc}"
            if reason:
                info["reason"] = reason
            else:
                hdr = torch.tensor([1, n0, seq0], dtype=torch.int64)
        if world > 1:
            _sl_cc(dist.broadcast, hdr, 0, group=grp)
        ok, n, seq = (int(v) for v in hdr.tolist())
        if not ok:
            return done()
        if rank != 0:
            X = torch.zeros((n, seq), dtype=torch.int32)
            Y = torch.zeros((n, seq), dtype=torch.int32)
            MQ = torch.zeros((n, seq), dtype=torch.int32)
        if world > 1:
            for t_b in (X, Y, MQ):
                _sl_cc(dist.broadcast, t_b, 0, group=grp)
        bad = False
        try:
            mqn = MQ.numpy()
            mine = _sl_fit_rows_of(rank, world, n, n_upd, per_upd, mqn, args.span_lm_fit_positions)
            info.update(rows_broadcast=n, seq=seq, update_shape=list(shape))
            lap("rows")
            sharded = isinstance(sink, ShardedTable)
            bos = int(gpt.config.bos_id)
        except Exception as exc:
            bad = True
            info["error"] = f"rows: {type(exc).__name__}: {exc}"[:500]
        caps = []
        alive = _sl_agree(bad or time.monotonic() + 3.0 > t_end, world)
        if not alive:
            info.setdefault("reason", "a rank failed with the rows or no time before the build")
        dyn = getattr(torch, "_dynamo", None)
        for u in range(n_upd if alive else 0):
            rows_u = mine[u * per_upd:(u + 1) * per_upd]
            xs = ys = st = None
            try:
                if u == 0:
                    _PIPE_ON[0] = False
                    _PIPE_KEEP.clear()
                    optimizer.zero_grad(set_to_none=True)
                Xu = torch.full((per_upd, T_), bos, dtype=torch.int32)
                Yu = torch.full((per_upd, T_), -1, dtype=torch.long)
                for q, i in enumerate(rows_u):
                    Xu[q, :seq] = X[i]
                    Yu[q, :seq] = Y[i].long()
                saved = (feeder.chunks, getattr(feeder, "tap", None))
                feeder.tap = None
                feeder.chunks = iter([(Xu, Yu, 0)])
                try:
                    built = feeder._build(idx0)
                finally:
                    feeder.chunks, feeder.tap = saved
                while True:
                    try:
                        feeder.q.get_nowait()
                    except queue.Empty:
                        break
                feeder.q.put(("ok", built))
                xs, ys, st = feeder.next_update()
                if MLP_PK:
                    mlp_pack(gpt)
                if ATTN_PRO:
                    attn_pack(gpt)
            except Exception as exc:
                bad = True
                info["error"] = f"build: {type(exc).__name__}: {exc}"
            if not _sl_agree(bad or time.monotonic() + 2.0 > t_end, world):
                info.setdefault("reason", "a rank failed to build or no time")
                alive = False
                break
            lap(f"build_{u}")
            cap = {}
            def cap_tail(x, targets=None, hrows=None, xb=None):
                cap["x"], cap["hr"], cap["xb"] = x.detach(), None if hrows is None else hrows.detach(), None if xb is None else xb.detach()
                return None
            prev_tail = gpt.__dict__.get("_tail")
            eor = getattr(dyn.config, "error_on_recompile", None) if dyn is not None else None
            try:
                if sharded:
                    sink.fetch(st["route"])
                if eor is not None:
                    dyn.config.error_on_recompile = True
                gpt._tail = cap_tail
                if args.span_lm_fault == "devfit" and rank == world - 1:
                    raise RuntimeError("injected device-fit fault (--span-lm-fault devfit)")
                for m in range(A_):
                    qs = [q for q in range(m * B_, (m + 1) * B_) if q < len(rows_u)]
                    if not qs:
                        continue
                    for i_ in range(len(_KACC_LEAVES)):
                        _KACC_LEAVES[i_] = None
                    bsink = sink.new(xs[m].shape) if sink is not None else None
                    model(xs[m], ys[m], doc_start=st["doc_start"][m],
                          emb=st["emb"][m] if st["emb"] is not None else None,
                          bigram=st["bigram"][m] if st["bigram"] is not None else None,
                          bemb=st["bemb"][m] if (st["bemb"] is not None and sink is None) else None,
                          bsink=bsink, brows=sink.micro_rows(m, xs[m].shape) if sharded else None,
                          **({"kacc": _kacc_inputs()} if _KACC_PARAMS is not None else {}),
                          **({"esink": _EMB_ACC[0].new(xs[m].numel(), xs[m].device)}
                             if (_EMB_ACC[0] is not None and st["emb"] is not None) else {}))
                    if getattr(gpt, "_shsum", None) is not None:
                        gpt._shsum = None
                    xh = cap["x"].to("cpu")
                    xbh = None if cap["xb"] is None else cap["xb"].to("cpu")
                    hrh = None if cap["hr"] is None else cap["hr"].to("cpu")
                    cap.clear()
                    del bsink
                    for q in qs:
                        i, b = rows_u[q], q - m * B_
                        pos = torch.from_numpy(_np.flatnonzero(mqn[i]))
                        caps.append((i, xh[b, pos].float(), None if xbh is None else xbh[b, pos].float(),
                                     None if hrh is None else hrh[b, pos].float()))
            except Exception as exc:
                bad = True
                info["error"] = f"forward: {type(exc).__name__}: {exc}"[:500]
            finally:
                if prev_tail is None:
                    gpt.__dict__.pop("_tail", None)
                else:
                    gpt._tail = prev_tail
                if eor is not None:
                    dyn.config.error_on_recompile = eor
                for i_ in range(len(_KACC_LEAVES)):
                    _KACC_LEAVES[i_] = None
                if getattr(gpt, "_shsum", None) is not None:
                    gpt._shsum = None
                cap.clear()
            del xs, ys, st
            if not _sl_agree(bad or time.monotonic() + 1.0 > t_end, world):
                info.setdefault("reason", "a rank's forward failed or no time")
                alive = False
                break
            lap(f"forward_{u}")
        qcat = torch.zeros(0, dtype=torch.float64)
        if alive:
            dtype0, threads0 = COMPUTE_DTYPE, torch.get_num_threads()
            try:
                lw = int(os.environ.get("LOCAL_WORLD_SIZE", str(world)) or world)
                torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) // max(1, lw))))
                COMPUTE_DTYPE = torch.float32
                head = gpt.lm_head
                wsrc = head.wc if (_M1_ON and getattr(head, "wc", None) is not None) else head.weight
                Wh = wsrc.detach().to("cpu").float()
                shim = types.SimpleNamespace(config=gpt.config, training=False, lm_head=lambda h: F.linear(h, Wh))
                for nm in ("backout_lambda", "final_norm_gain", "head_lambda"):
                    p_ = getattr(gpt, nm, None)
                    if isinstance(p_, torch.Tensor):
                        setattr(shim, nm, p_.detach().to("cpu").float())
                if not bool(torch.isfinite(Wh).all()):
                    raise RuntimeError("the head's values are not finite (a placeholder?)")
                qs_ = []
                with torch.no_grad():
                    for i, h, hb, hr in caps:
                        if not len(h):
                            continue
                        yv = Y[i][MQ[i] > 0].long()
                        z = GPT._tail(shim, h[None], None, None if hr is None else hr[None], None if hb is None else hb[None])[0]
                        lp = z.gather(1, yv[:, None])[:, 0].double() - torch.logsumexp(z.double(), -1)
                        qs_.append(torch.exp(lp))
                if qs_:
                    qcat = torch.cat(qs_)
                if not bool(torch.isfinite(qcat).all()):
                    raise RuntimeError("non-finite probabilities")
            except Exception as exc:
                bad = True
                info["error"] = f"tail: {type(exc).__name__}: {exc}"[:500]
            finally:
                COMPUTE_DTYPE = dtype0
                torch.set_num_threads(threads0)
            lap("tail")
        if not alive:
            return done()
        st_ = torch.tensor([0 if bad else 1, len(caps), int(qcat.numel())], dtype=torch.int64)
        allst = [torch.zeros(3, dtype=torch.int64) for _ in range(world)] if world > 1 else [st_]
        if world > 1:
            _sl_cc(dist.all_gather, allst, st_, group=grp)
        if not all(int(s_[0]) for s_ in allst):
            info.setdefault("reason", f"a rank failed in the tail ({[int(s_[0]) for s_ in allst].count(0)} of {world})")
            return done()
        buf = torch.zeros(max(1, max(int(s_[2]) for s_ in allst)), dtype=torch.float64)
        buf[:qcat.numel()] = qcat
        gl = [torch.zeros_like(buf) for _ in range(world)] if (rank == 0 and world > 1) else None
        if world > 1:
            _sl_cc(dist.gather, buf, gl, dst=0, group=grp)
        else:
            gl = [buf]
        lap("gather")
        if rank != 0:
            return done()
        rec = []
        for r in range(world):
            off = 0
            rows_r = _sl_fit_rows_of(r, world, n, n_upd, per_upd, mqn, args.span_lm_fit_positions)
            if len(rows_r) != int(allst[r][1]):
                raise RuntimeError(f"rank {r} scored {int(allst[r][1])} rows, {len(rows_r)} expected")
            for i in rows_r:
                mq = mqn[i] > 0
                nq = int(mq.sum())
                qv = gl[r][off:off + nq].numpy().astype(_np.float64)
                off += nq
                y_, t_ = fit["y"][i, :seq], fit["tstar"][i, :seq]
                yb = (y_ >= 0) & (tb[_np.maximum(y_, 0)] > 0)
                b = span_lbin(fit["L"][i, :seq], span_lm_lbins(args)) * _SP_NCODES + fit["code"][i, :seq]
                rec.append((b[mq], qv, b[(t_ >= 0) & (t_ != y_) & yb]))
            if off != int(allst[r][2]):
                raise RuntimeError(f"rank {r} sent {int(allst[r][2])} probabilities, {off} expected")
        info.update(rows=len(rec), matched=int(sum(len(a) + len(c) for a, _, c in rec)), correct=int(sum(len(a) for a, _, _ in rec)))
        if args.span_lm_fit_dump:
            rows_all = [i for r in range(world) for i in _sl_fit_rows_of(r, world, n, n_upd, per_upd, mqn, args.span_lm_fit_positions)]
            _np.savez(args.span_lm_fit_dump, rows=_np.asarray(rows_all, dtype=_np.int64), x=X.numpy(), y=Y.numpy(), mq=mqn,
                      q=_np.concatenate([q_ for _, q_, _ in rec]) if rec else _np.zeros(0))
        if len(rec) < 2:
            info["reason"] = "fewer than 2 rows"
            return done()
        ts_ = time.monotonic()
        lam, hinfo = span_fit_lam(rec, len(span_lm_lbins(args)) + 1, _SP_NCODES, args.span_lm_fit_min_n, SPAN_LM_FIT_MIN_T)
        info.update(hinfo)
        info["solve_seconds"] = round(time.monotonic() - ts_, 3)
        gain = 0.0
        for a, qq, c in rec:
            for bk in set(a.tolist()) | set(c.tolist()):
                gain += count_lm_gain(qq[a == bk], float((c == bk).sum()), float(lam.flat[bk]))
        info["in_sample_gain_nats_per_matched"] = gain / max(1, info["matched"])
        info["ok"] = True
        lap("solve")
        return done(lam)
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"[:500]
        return done()
@torch.no_grad()
def span_lm_fit_cpu(config: GPTConfig, state: dict, fit: dict, args, t_end: float) -> tuple:
    global COMPUTE_DTYPE
    t0 = time.monotonic()
    end = min(t_end, t0 + args.span_lm_fit_budget)
    lbins = span_lm_lbins(args)
    lam = _np.zeros((len(lbins) + 1, _SP_NCODES), dtype=_np.float32)
    info = dict(mode="cpu", applied_cells=0)
    dtype0, threads0 = COMPUTE_DTYPE, torch.get_num_threads()
    try:
        xs, ys, tss, Ls, cds, last = fit["x"], fit["y"], fit["tstar"], fit["L"], fit["code"], fit["last"]
        if not len(xs):
            info["reason"] = "no matched held-out rows"
            return lam, info
        if time.monotonic() + 5.0 > end:
            info["reason"] = f"no time for the host fallback ({end - time.monotonic():.1f} s left)"
            return lam, info
        try:
            ncpu = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            ncpu = os.cpu_count() or 2
        threads = args.span_lm_fit_threads if args.span_lm_fit_threads > 0 else max(1, min(32, ncpu // 2))
        torch.set_num_threads(threads)
        COMPUTE_DTYPE = torch.bfloat16 if args.span_lm_fit_bf16 else torch.float32
        model = cpu_eval_model(config, state)
        token_bytes = get_token_bytes("cpu").numpy()
        if time.monotonic() + 3.0 > end:
            info["reason"] = "no time for the probe"
            return lam, info
        n0 = max(1, min(SPAN_LM_CPU_PROBE, int(last[0]) + 1))
        tp = time.monotonic()
        model(torch.from_numpy(xs[0][:n0].astype(_np.int64)).to(torch.int32)[None])
        rate = (time.monotonic() - tp) / n0
        def est(n):
            return rate * n * (1.5 + 0.5 * n / 1024)
        lens = [int(last[r]) + 1 for r in range(len(xs))]
        need = sum(sorted(est(n) for n in lens)[:SPAN_LM_FIT_MIN_ROWS])
        info.update(threads=threads, probe_tokens=n0, probe_s=round(time.monotonic() - tp, 3), rate_s_per_token=rate,
                    est_full_row_s=round(est(xs.shape[1]), 3), dtype=str(COMPUTE_DTYPE))
        if time.monotonic() + need > end:
            info["reason"] = f"CPU too slow: {need:.1f} s for the {SPAN_LM_FIT_MIN_ROWS} shortest rows, {end - time.monotonic():.1f} s left"
            return lam, info
        t1 = time.monotonic()
        rec = []
        for r in range(len(xs)):
            n = lens[r]
            if time.monotonic() + est(n) > end:
                continue
            y = ys[r][:n]
            m = (tss[r][:n] >= 0) & (y >= 0) & (token_bytes[_np.maximum(y, 0)] > 0)
            if not m.any():
                rec.append((_np.zeros(0, _np.int64), _np.zeros(0), _np.zeros(0, _np.int64)))
                continue
            z = model(torch.from_numpy(xs[r][:n].astype(_np.int64)).to(torch.int32)[None])[0].float()
            pos = _np.flatnonzero(m)
            zp = z[torch.from_numpy(pos)]
            lp = (zp.gather(1, torch.from_numpy(y[pos].astype(_np.int64))[:, None])[:, 0] - torch.logsumexp(zp, dim=-1)).double().numpy()
            b = span_lbin(Ls[r][pos], lbins) * _SP_NCODES + cds[r][pos]
            ok = tss[r][pos] == y[pos]
            rec.append((b[ok], _np.exp(lp[ok]), b[~ok]))
        del model
        info.update(rows=len(rec), forward_seconds=round(time.monotonic() - t1, 3),
                    matched=int(sum(len(a) + len(c) for a, _, c in rec)), correct=int(sum(len(a) for a, _, _ in rec)))
        if len(rec) < max(2, SPAN_LM_FIT_MIN_ROWS):
            info["reason"] = f"{len(rec)} rows in the time (fewer than {max(2, SPAN_LM_FIT_MIN_ROWS)})"
            return lam, info
        ts_ = time.monotonic()
        lam, hinfo = span_fit_lam(rec, len(lbins) + 1, _SP_NCODES, args.span_lm_fit_min_n, SPAN_LM_FIT_MIN_T)
        info.update(hinfo)
        info["solve_seconds"] = round(time.monotonic() - ts_, 3)
        gain = 0.0
        for a, qq, c in rec:
            for bk in set(a.tolist()) | set(c.tolist()):
                gain += count_lm_gain(qq[a == bk], float((c == bk).sum()), float(lam.flat[bk]))
        info["in_sample_gain_nats_per_matched"] = gain / max(1, info["matched"])
    except Exception as exc:
        lam[:] = 0.0
        info.update(applied_cells=0, error=f"{type(exc).__name__}: {exc}")
    finally:
        COMPUTE_DTYPE = dtype0
        torch.set_num_threads(threads0)
        info["seconds"] = round(time.monotonic() - t0, 3)
    return lam, info
_SL_KEYS = ("span_lm.tokens", "span_lm.slots", "span_lm.lam", "span_lm.cfg", "span_lm.lbins")
def span_lm_state(T, slots, lam, n_slots: int, k: int, S: int, bos: int, dmax: int = _SP_DMAX, lbins: tuple = _SP_LBINS) -> dict:
    if len(slots) != n_slots + dmax + 1 or tuple(_np.shape(lam)) != (len(lbins) + 1, _SP_NCODES):
        raise RuntimeError(f"span_lm_state: {len(slots)} slots for n_slots {n_slots} + dmax {dmax} + 1, lam {_np.shape(lam)} for "
                           f"{len(lbins)} length-bin edges")
    return {
        "span_lm.tokens": torch.from_numpy(_np.ascontiguousarray(T, dtype=_np.int16)),
        "span_lm.slots": torch.from_numpy(_np.ascontiguousarray(slots, dtype=_np.int32)),
        "span_lm.lam": torch.from_numpy(_np.ascontiguousarray(lam, dtype=_np.float32)),
        "span_lm.cfg": torch.tensor([1, k, S, n_slots, dmax, _SP_POSBITS, bos, len(T)], dtype=torch.int64),
        "span_lm.lbins": torch.tensor(lbins, dtype=torch.int64),
    }
class SpanLM(nn.Module):
    def __init__(self, tokens, slots, lam, cfg, lbins):
        super().__init__()
        self.register_buffer("tokens", tokens)
        self.register_buffer("slots", slots)
        self.register_buffer("lam", lam)
        self.register_buffer("cfg", cfg)
        self.register_buffer("lbins", lbins)
        c = [int(v) for v in cfg.tolist()]
        lb = tuple(int(v) for v in lbins.tolist())
        if (len(c) != 8 or c[0] != 1 or not 0 <= c[4] <= 1023 or c[5] != _SP_POSBITS or tokens.dtype != torch.int16
                or slots.dtype != torch.int32 or lam.dtype != torch.float32 or tokens.numel() != c[7]
                or slots.numel() != c[3] + c[4] + 1 or lb not in (_SP_LBINS, (16,) + _SP_LBINS, (12, 16) + _SP_LBINS)
                or tuple(lam.shape) != (len(lb) + 1, _SP_NCODES) or not 1 <= c[1] <= 1024 or c[2] < 1):
            raise RuntimeError(f"span_lm: unexpected layout cfg {c}, tokens {tokens.dtype} {tokens.numel()}, slots "
                               f"{slots.dtype} {slots.numel()}, lam {lam.dtype} {tuple(lam.shape)}, lbins {lbins.tolist()}")
        self._k, self._S, self.n_slots, self.bos = c[1], c[2], c[3], c[6]
        self.dmax, self._lbins = c[4], lb
        self._T = tokens.numpy()
        self._slots = slots.numpy()
        self._lam = lam.numpy().astype(_np.float64)
    def _apply(self, fn, recurse=True):
        return self
    def lookup(self, idx):
        x = idx.detach().to("cpu").numpy()
        b, t = x.shape
        ts = _np.zeros((b, t), dtype=_np.int64)
        lam = _np.zeros((b, t), dtype=_np.float64)
        for i in range(b):
            tok, L, cd = span_lookup_row(x[i], self._T, self._slots, self.n_slots, self._k, self._S, self.bos, self.dmax)
            m = tok >= 0
            ts[i, m] = tok[m]
            lam[i, m] = self._lam[span_lbin(L[m], self._lbins), cd[m]]
        return ts, lam
    def hook(self, module, args, out):
        if not (isinstance(out, torch.Tensor) and out.dim() == 3 and args):
            return out
        ts, lam = self.lookup(args[0])
        rows = _np.flatnonzero((lam > 0).any(axis=1))
        if not len(rows):
            return out
        if out.shape[0] == 1 or (out.requires_grad and torch.is_grad_enabled()):
            return count_lm_mix(out, ts, lam)
        for b in rows.tolist():
            out[b:b + 1] = count_lm_mix(out[b:b + 1], ts[b:b + 1], lam[b:b + 1])
        return out
class SpanLMZ(SpanLM):
    def __init__(self, zblob, zoff, zslots, zinv, lam, cfg, lbins):
        nn.Module.__init__(self)
        for nm, t_ in (("zblob", zblob), ("zoff", zoff), ("zslots", zslots), ("zinv", zinv), ("lam", lam), ("cfg", cfg), ("lbins", lbins)):
            self.register_buffer(nm, t_)
        c = [int(v) for v in cfg.tolist()]
        lb = tuple(int(v) for v in lbins.tolist())
        nb = c[9] if len(c) == 12 else -1
        if (len(c) != 12 or c[0] != _SPZ_VERSION or c[6] not in (1, 2) or not 0 <= c[4] <= 1023 or not 1 <= c[1] <= 1024 or c[2] < 1
                or c[5] < 64 or nb != -(-c[8] // max(1, c[5])) or zblob.dtype != torch.uint8 or zoff.dtype != torch.int64
                or zoff.numel() != nb + 1 or zslots.dtype != torch.int32 or zslots.numel() != c[3] + c[4] + 1
                or zinv.dtype != torch.int16 or zinv.numel() != 65536 or lam.dtype != torch.float32
                or lb not in (_SP_LBINS, (16,) + _SP_LBINS, (12, 16) + _SP_LBINS) or tuple(lam.shape) != (len(lb) + 1, _SP_NCODES)
                or int(zoff[0].item()) != 0 or int(zoff[-1].item()) != zblob.numel()):
            raise RuntimeError(f"span_lm (compressed): unexpected layout cfg {c}, zblob {zblob.dtype} {zblob.numel()}, zoff "
                               f"{zoff.dtype} {zoff.numel()}, zslots {zslots.dtype} {zslots.numel()}, zinv {zinv.numel()}, lam "
                               f"{tuple(lam.shape)}, lbins {list(lb)}")
        self._k, self._S, self.n_slots, self.dmax, self._B, self._codec, self.bos, self._nT = c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8]
        self._lbins = lb
        self._blob = zblob.numpy()
        self._zoff = zoff.numpy()
        self._slots = zslots.numpy()
        self._inv = zinv.numpy()
        self._lam = lam.numpy().astype(_np.float64)
    def lookup(self, idx):
        x = idx.detach().to("cpu").numpy()
        b, t = x.shape
        ts = _np.zeros((b, t), dtype=_np.int64)
        lam = _np.zeros((b, t), dtype=_np.float64)
        acc = SpanZT(self._nT, self._B, blob=self._blob, zoff=self._zoff, inv=self._inv, codec=self._codec)
        for i in range(b):
            tok, L, cd = spanz_lookup_row(x[i], acc, self._slots, self.n_slots, self._k, self._S, self.bos, self.dmax)
            m = tok >= 0
            ts[i, m] = tok[m]
            lam[i, m] = self._lam[span_lbin(L[m], self._lbins), cd[m]]
        return ts, lam
def span_lm_attach(model, sl_state: dict):
    if not sl_state:
        return model
    if sorted(sl_state) == sorted(_SLZ_KEYS):
        slz = SpanLMZ(*(sl_state[k] for k in _SLZ_KEYS))
        model.span_lm = slz
        model.register_forward_hook(slz.hook)
        return model
    if sorted(sl_state) != sorted(_SL_KEYS):
        raise RuntimeError(f"checkpoint mismatch: span_lm entries {sorted(sl_state)}, expected {sorted(_SL_KEYS)}")
    sl = SpanLM(*(sl_state[k] for k in _SL_KEYS))
    model.span_lm = sl
    model.register_forward_hook(sl.hook)
    return model
def save_prefault_threshold(horizon: float, lead: float) -> float:
    return min(SAVE_PREFAULT_AT, max(0.0, 1.0 - float(lead) / max(1.0, float(horizon))))
def _sl_table_placeholder(config):
    return torch.empty((ngram_rows(config), config.bigram_dim), dtype=COMPUTE_DTYPE, device="meta")
def span_lm_finish(run: SpanRun, model, state: dict, args, shard_read: int, meta: dict, tap: dict | None, t_end: float) -> None:
    import pickle
    t0 = time.monotonic()
    info = run.info
    info["stored"] = False
    info["tap"] = tap
    try:
        res = run.collect(args.span_lm_wait, t_end)
        info["trainer_shard_read_max"] = int(shard_read)
        g = list(info.get("manager", {}).get("g_shards_used", []) or [])
        info["g_min_vs_trainer"] = (min(g) > shard_read) if g else None
        if res is None:
            info["reason"] = "no store from the span processes"
        elif shard_read >= run.reserved:
            info["reason"] = f"the trainer read shard {shard_read} >= the reserved shard {run.reserved}"
        elif g and (max(g) >= min(run.reserved, TRAIN_SHARD_LIMIT) or any(s in _prepare.PUBLIC_VAL_SHARDS for s in g)):
            info["reason"] = f"a G shard outside the permitted, unreserved range: {max(g)}"
        else:
            if isinstance(res, dict):
                fit = res["fit"]
            else:
                T, slots, n_slots, fit = res
            dv = run.dev_fit or dict(ok=False, info=dict(reason="the device fit did not run"))
            if dv.get("ok"):
                lam, finfo = dv["lam"], dv["info"]
            else:
                info["device_fit"] = dv.get("info")
                if args.span_lm_fit_cpu_fallback or args.span_lm_fit == "cpu":
                    lam, finfo = span_lm_fit_cpu(model.config, state, fit, args, t_end)
                else:
                    lam = _np.zeros((len(span_lm_lbins(args)) + 1, _SP_NCODES), dtype=_np.float32)
                    finfo = dict(mode="none", reason="the device fit failed and the host fallback is off")
            info["fit"] = finfo
            if not (lam > 0).any():
                info["reason"] = (f"no lam: {finfo.get('reason') or finfo.get('error')}" if finfo.get("mode") == "none"
                                  or finfo.get("reason") or finfo.get("error")
                                  else "no level of the lam hierarchy passed (lam = 0 everywhere): no store")
            else:
                if isinstance(res, dict):
                    sl = spanz_state(res, lam, args.span_lm_anchor, args.span_lm_sample, int(model.config.bos_id), args.span_lm_dmax,
                                     span_lm_lbins(args))
                else:
                    sl = span_lm_state(T, slots, lam, n_slots, args.span_lm_anchor, args.span_lm_sample, int(model.config.bos_id),
                                       args.span_lm_dmax, span_lm_lbins(args))
                trained = {n for n, p in model.named_parameters() if p.requires_grad}
                info["lam"] = [[round(float(v), 4) for v in row] for row in lam.tolist()]
                info["store_bytes"] = int(sum(v.numel() * v.element_size() for v in sl.values()))
                extra = len(pickle.dumps(json.loads(json.dumps(info, default=str)))) + len(pickle.dumps(meta)) + \
                    len(pickle.dumps(asdict(model.config))) + (64 << 10)
                total = count_lm_nontrained_bytes({**state, **sl}, trained, extra)
                info["nontrained_bytes"] = int(total)
                info["trained_bytes"] = int(sum(v.numel() * v.element_size() for k, v in state.items() if k in trained))
                if total > args.span_lm_bytes:
                    info["reason"] = f"non-trained bytes {total:,} > --span-lm-bytes {args.span_lm_bytes:,}: no store"
                else:
                    state.update(sl)
                    info["stored"] = True
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        for k in [k for k in state if k.startswith("span_lm.")]:
            del state[k]
        info["stored"] = False
    info["finish_seconds"] = round(time.monotonic() - t0, 3)
    info["finish_end_before_hard_end_s"] = round(t_end - time.monotonic(), 1)
    meta["span_lm"] = json.loads(json.dumps(info, default=str))
    fi = info.get("fit", {})
    man = info.get("manager", {})
    print("span-lm: " + ("STORED" if info["stored"] else f"no store ({info.get('reason', info.get('error', ''))})")
          + f" | trainer read up to shard {shard_read}, reserved {run.reserved}"
          + (f" | window {man.get('window_start_s')}..{man.get('window_end_s')} s: {man.get('segments')} segments, "
             f"{man.get('records')} records ({man.get('reduce_records_per_s')} / s), {man.get('survivors')} survivors, "
             f"{man.get('selected')} sub-runs, T {man.get('T_tokens')}"
             if "segments" in man else (f" | manager: {man.get('error')}" if man.get("error") else ""))
          + (f" | non-trained bytes {info['nontrained_bytes']:,} of {args.span_lm_bytes:,}" if "nontrained_bytes" in info else "")
          + (f" | fit ({fi.get('mode')}): {fi.get('rows')} rows, {fi.get('matched')} matched, {fi.get('applied_cells')} cells, "
             f"{fi.get('seconds')} s" if fi else "")
          + f" | {info['finish_seconds']} s, {info['finish_end_before_hard_end_s']} s before the hard end", flush=True)
def _s2_saved(cfg: dict) -> dict:
    cfg = dict(cfg)
    for k, d in (("backout", False), ("rmsnorm_gain", False), ("logit_temp", 1.0)):
        if k in cfg and cfg[k] == d:
            del cfg[k]
    return cfg
def save_checkpoint(path: Path, model: GPT, meta: dict, full_table: torch.Tensor | None = None, state: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if state is None:
        state = {}
        for k, v in model.state_dict().items():
            state[k] = full_table if (full_table is not None and k == "bigram_embed.weight") else v.detach().cpu()
    config = asdict(model.config)
    if not config.get("bigram_last"):
        config.pop("bigram_last", None)
    for k in ("ngram_orders", "ngram_buckets"):
        if not config.get(k):
            config.pop(k, None)
    if config.get("engram_ctx_gate", "off") == "off":
        config.pop("engram_ctx_gate", None)
    if not config.get("fp8_mlp"):
        config.pop("fp8_mlp", None)
    if config.get("cache3_fresh_from", -1) < 0:
        config.pop("cache3_fresh_from", None)
    if not config.get("attn_window"):
        config.pop("attn_window", None)
        config.pop("attn_full_every", None)
    tq = state.get("bigram_embed.weight")
    if TABLE_Q8_STORE and tq is not None and tq.dtype != torch.int8:
        t_q = time.monotonic()
        state = dict(state)
        state["bigram_embed.weight"] = table_q8_pack(tq)
        meta = dict(meta, table_q8_store=dict(rows=int(tq.shape[0]), dim=int(tq.shape[1]), seconds=round(time.monotonic() - t_q, 1)))
        print(f"table-q8-store: n-gram table {tuple(tq.shape)} {tq.dtype} -> int8 {tuple(state['bigram_embed.weight'].shape)} "
              f"({state['bigram_embed.weight'].numel() / 2**30:.1f} GiB) in {time.monotonic() - t_q:.1f} s", flush=True)
    payload = {
        "model_state": state,
        "model_config": _s2_saved(config),
        "meta": meta,
    }
    torch.save(payload, path)
def attn_gate_banner(config) -> str:
    if not config.attn_gate:
        return "attn-gate: off"
    return (f"attn-gate: on (B1 per-head output gate g = 2 sigmoid(xn W_g), W_g [{config.n_embd}, {config.n_head}] x {config.n_layer} layers, "
            f"zero-init (g = 1), AdamW lr {ATTN_GATE_LR:g} betas (0.8, 0.95) wd 0, resid {'on' if config.attn_gate_resid else 'off'}; "
            + ("fused: E4M3 logits in _k_attn_pro_fwd_f8n, g in _ac2_fwd's 1 / rowsum, D / g and dl in _ac2_bwd, dW_g from the VE "
               "pad-block rows, dl W_g^T in _k_mm_nn_f8an; mk_gate1)" if ATTN_GATE_FUSED else "unfused; mk_gate1)"))
def load_eval_model(checkpoint_path: str, device: torch.device) -> GPT:
    global COMPUTE_DTYPE
    COMPUTE_DTYPE = compute_dtype_for(device)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    config = GPTConfig(**payload["model_config"])
    state = dict(payload["model_state"])
    sl_state = {k: state.pop(k) for k in [k for k in state if k.startswith("span_lm.")]}
    table = state.get("bigram_embed.weight")
    q8 = table is not None and table.dtype == torch.int8
    host_table = table is not None and table.numel() * table.element_size() > HOST_TABLE_BYTES
    if q8 and not host_table:
        state["bigram_embed.weight"] = table = table_q8_unpack(table, torch.float32)
        q8 = False
    model = GPT(config, table_device="meta" if host_table else None)
    model.init_weights()
    if host_table:
        if tuple(table.shape) != (ngram_rows(config), config.bigram_dim + (4 if q8 else 0)):
            raise RuntimeError(f"checkpoint mismatch: n-gram table {tuple(table.shape)}, model_config implies "
                               f"({ngram_rows(config)}, {config.bigram_dim}) (orders {ngram_orders(config)}, buckets "
                               f"{ngram_buckets(config)})")
        if int(os.environ.get("LOCAL_RANK", "0")) == 0:
            with open(checkpoint_path, "rb", buffering=0) as f:
                buf = bytearray(1 << 26)
                while f.readinto(buf):
                    pass
        model.bigram_embed = HostEmbedding(table.shape[0], table.shape[1], _weight=state.pop("bigram_embed.weight"),
                                           _freeze=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing != ["bigram_embed.weight"] or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    else:
        model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return span_lm_attach(model, sl_state)
def cpu_eval_model(config: GPTConfig, state: dict) -> GPT:
    with torch.device("meta"):
        model = GPT(config, table_device="meta")
    table = state.get("bigram_embed.weight")
    if table is not None:
        model.bigram_embed = HostEmbedding(table.shape[0], table.shape[1], _weight=table, _freeze=True)
    missing, unexpected = model.load_state_dict({k: v for k, v in state.items() if k != "bigram_embed.weight"},
                                                strict=False, assign=True)
    if unexpected or [k for k in missing if k != "bigram_embed.weight"]:
        raise RuntimeError(f"fit-temp model: missing {missing}, unexpected {unexpected}")
    model.cos, model.sin = model._rotary(config.sequence_len, config.n_embd // config.n_head)
    if config.smear or config.key_offset:
        model.shift_mat = torch.diag(torch.ones(config.sequence_len - 1), -1).to(torch.bfloat16)
    model.eval()
    return model
def fit_temp_shard(requested: int, read_max: int) -> tuple:
    allowed = [i for i in _prepare.PUBLIC_TRAIN_SHARDS if i < TRAIN_SHARD_LIMIT and i not in _prepare.PUBLIC_VAL_SHARDS]
    if requested >= 0:
        if requested not in allowed:
            return None, f"shard {requested} is not a permitted training shard (< {TRAIN_SHARD_LIMIT})"
        if not (_prepare.DATA_DIR / _prepare.shard_filename(requested)).exists():
            return None, f"shard {requested} is not on disk"
        cand = requested
    else:
        paths = _prepare.list_shard_paths(allowed, require_all=False)
        if not paths:
            return None, "no training shard on disk"
        cand = max(_shard_index(p) for p in paths)
    if cand <= read_max:
        return None, f"shard {cand} is not above the highest shard the run read ({read_max})"
    return cand, ""
def fit_temp_rows(tokenizer, shard: int, n_rows: int, seq: int) -> list:
    pf = pq.ParquetFile(_prepare.DATA_DIR / _prepare.shard_filename(shard))
    bos = tokenizer.get_bos_token_id()
    need = n_rows * seq + 1
    stream: list = []
    for rg in range(pf.num_row_groups):
        texts = pf.read_row_group(rg).column("text").to_pylist()
        for i in range(0, len(texts), 128):
            for doc in tokenizer.encode(texts[i:i + 128], prepend=bos, num_threads=4):
                stream.extend(doc)
            if len(stream) >= need:
                break
        if len(stream) >= need:
            break
    rows = []
    for r in range(min(n_rows, (len(stream) - 1) // seq)):
        part = torch.tensor(stream[r * seq:r * seq + seq + 1], dtype=torch.long)
        rows.append((part[:-1].to(torch.int32).view(1, seq), part[1:]))
    return rows
@torch.no_grad()
def fit_temp_nll(zs, ys, beta: float):
    g = h = 0.0
    rows = []
    for zc, zyc in zip(zs, ys):
        e = torch.exp_(zc * beta)
        s0 = e.sum(-1)
        s1 = e.mul_(zc).sum(-1)
        s2 = e.mul_(zc).sum(-1)
        mu = s1 / s0
        rows.append(float((s0.log() - beta * zyc).double().sum()))
        g += float((mu - zyc).double().sum())
        h += float((s2 / s0 - mu * mu).double().sum())
    return sum(rows), g, h, rows
def fit_temp_solve(zs, ys, deadline: float) -> tuple:
    lo, hi = 1.0 / FIT_TEMP_RANGE[1], 1.0 / FIT_TEMP_RANGE[0]
    beta = 1.0
    f, g, h, rows = fit_temp_nll(zs, ys, 1.0)
    f1, rows1, it = f, rows, 0
    if not (math.isfinite(f) and math.isfinite(g) and math.isfinite(h)):
        return beta, f1, f, rows1, rows, it
    while it < 8 and h > 0 and time.monotonic() < deadline:
        it += 1
        nb = min(hi, max(lo, beta - g / h))
        if abs(nb - beta) < 1e-7:
            break
        for _ in range(8):
            fn, gn, hn, rn = fit_temp_nll(zs, ys, nb)
            if fn <= f:
                break
            nb = 0.5 * (nb + beta)
        if fn > f:
            break
        beta, f, g, h, rows = nb, fn, gn, hn, rn
    return beta, f1, f, rows1, rows, it
@torch.no_grad()
def fit_temperature(config: GPTConfig, state: dict, tokenizer, args, read_max: int) -> dict:
    global COMPUTE_DTYPE
    t0 = time.monotonic()
    info = dict(temp=1.0, applied=False, read_max=read_max)
    dtype0, threads0 = COMPUTE_DTYPE, torch.get_num_threads()
    try:
        shard, why = fit_temp_shard(args.fit_temp_shard, read_max)
        info["shard"] = shard
        if shard is None:
            info["reason"] = why
            return info
        torch.set_num_threads(args.fit_temp_threads if args.fit_temp_threads > 0 else max(1, (os.cpu_count() or 2) // 2))
        info["threads"] = torch.get_num_threads()
        COMPUTE_DTYPE = torch.float32
        model = cpu_eval_model(config, state)
        seq = min(FIT_TEMP_SEQ, config.sequence_len)
        rows = fit_temp_rows(tokenizer, shard, args.fit_temp_rows, seq)
        token_bytes = get_token_bytes("cpu")
        if rows:
            model(rows[0][0][:, :16])
            tp = time.monotonic()
            model(rows[0][0][:, :min(seq, 128)])
            est = (time.monotonic() - tp) * seq / min(seq, 128)
            info["est_row_seconds"] = round(est, 3)
            if est * FIT_TEMP_MIN_ROWS > args.fit_temp_budget:
                info["reason"] = (f"CPU too slow for the budget: ~{est:.2f} s per {seq}-token row (probe), "
                                  f"{FIT_TEMP_MIN_ROWS} rows would not fit in {args.fit_temp_budget} s")
                return info
        t1 = time.monotonic()
        info["setup_seconds"] = round(t1 - t0, 3)
        zs, ys = [], []
        for x, y in rows:
            if zs and time.monotonic() - t1 > args.fit_temp_budget:
                break
            z = model(x)[0].float()
            keep = (y >= 0) & (token_bytes[y.clamp_min(0)] > 0)
            z = z[keep]
            z = z - z.max(-1, keepdim=True).values
            zs.append(z)
            ys.append(z.gather(1, y[keep][:, None])[:, 0])
        t2 = time.monotonic()
        del model
        info.update(forward_seconds=round(t2 - t1, 3), rows=len(zs), rows_available=len(rows), seq=seq,
                    tokens=sum(len(y) for y in ys))
        if not zs:
            info["reason"] = "no held-out rows"
            return info
        beta, f1, fb, r1, rb, it = fit_temp_solve(zs, ys, t2 + FIT_TEMP_SOLVE)
        n, k = info["tokens"], len(zs)
        d = [a - b for a, b in zip(r1, rb)]
        mean = sum(d) / k
        se = (sum((v - mean) ** 2 for v in d) / max(1, k - 1) / k) ** 0.5 if k > 1 else float("inf")
        in_range = FIT_TEMP_RANGE[0] <= 1.0 / beta <= FIT_TEMP_RANGE[1]
        apply_ = k >= 2 and in_range and fb < f1 and mean > FIT_TEMP_MIN_T * se
        info.update(temp=(1.0 / beta) if apply_ else 1.0, fitted_temp=1.0 / beta, applied=apply_, newton_iterations=it,
                    at_bound=min(abs(1.0 / beta - FIT_TEMP_RANGE[0]), abs(1.0 / beta - FIT_TEMP_RANGE[1])) < 1e-9,
                    nll_t1=f1 / n, nll_fit=fb / n, gain_nats_per_token=(f1 - fb) / n,
                    gain_t=(mean / se) if se > 0 else float("inf"), solve_seconds=round(time.monotonic() - t2, 3))
        if not apply_:
            info["reason"] = ("fewer than 2 rows" if k < 2 else "outside the range" if not in_range else
                              f"gain below {FIT_TEMP_MIN_T} standard errors")
    except Exception as exc:
        info.update(temp=1.0, applied=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        COMPUTE_DTYPE = dtype0
        torch.set_num_threads(threads0)
        info["seconds"] = round(time.monotonic() - t0, 3)
    return info
def load_for_eval(checkpoint_path: str, device: torch.device) -> nn.Module:
    model = load_eval_model(checkpoint_path, device)
    if device.type == "neuron":
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 4 * len(model.transformer.h))
        for i, block in enumerate(model.transformer.h):
            model.transformer.h[i] = torch.compile(block, backend="neuron", dynamic=False)
    return model
def lr_multiplier(step: int, progress: float, cooldown_fraction: float, min_lr: float) -> float:
    if step < WARMUP_STEPS:
        return (step + 1) / max(1, WARMUP_STEPS)
    if cooldown_fraction <= 0.0:
        return 1.0
    decay = min(1.0, max(0.0, (progress - (1.0 - cooldown_fraction)) / cooldown_fraction))
    return 1.0 - decay * (1.0 - min_lr)
def muon_momentum(step: int, progress: float = 0.0, cooldown_fraction: float = 0.0, final: float = MOMENTUM_FINAL,
                  ramp: int = MOMENTUM_RAMP, end: float = -1.0) -> float:
    frac = min(step / ramp, 1.0)
    m = (1 - frac) * MOMENTUM_START + frac * final
    if end >= 0.0 and cooldown_fraction > 0.0 and step >= ramp:
        d = min(1.0, max(0.0, (progress - (1.0 - cooldown_fraction)) / cooldown_fraction))
        m = final + d * (end - final)
    return m
def _accumulate(acc, fresh):
    torch._foreach_add_(acc, fresh)
_ACCUMULATE = neuron_compile(_accumulate)
SMALL_ACC = True
SMALL_ACC_MAX = 1 << 20
_SMALL_ACC_PARAMS: list = [None]
def _small_acc_params(train_params):
    if _SMALL_ACC_PARAMS[0] is None:
        kacc = set()
        for ws in (_KACC_PARAMS or []):
            for p in ws[:3]:
                kacc.add(id(p))
            for p in ws[3][:4] + ws[3][5:]:
                if p is not None:
                    kacc.add(id(p))
        _SMALL_ACC_PARAMS[0] = [p for p in train_params if p.numel() <= SMALL_ACC_MAX and id(p) not in kacc]
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"small-acc: {len(_SMALL_ACC_PARAMS[0])} small parameters' gradients summed by one compiled add per micro-step", flush=True)
    return _SMALL_ACC_PARAMS[0]
S1_DEFER = os.environ.get("R2_S1_DEFER", "1") == "1"
S1_DEFER_K = 3
S1_DEFER_MAX = 1 << 16
def _s1_chain(acc, *fs):
    for f in fs:
        torch._foreach_add_(acc, f)
def _s1_keep(acc, fresh):
    torch._foreach_add_(acc, fresh)
_S1_CHAIN = neuron_compile(_s1_chain)
_S1_KEEP = neuron_compile(_s1_keep)
_S1_STATE: list = [None]
class _S1Defer:
    def __init__(self, ps):
        self.ps = ps
        self.d = [i for i, p in enumerate(ps) if p.dtype == torch.float32 and p.numel() <= S1_DEFER_MAX]
        dset = set(self.d)
        self.k = [i for i in range(len(ps)) if i not in dset]
        self.rank0 = int(os.environ.get("RANK", "0")) == 0
        self.warm = False
        self.n_upd = 0
        self.left_seen = False
        self.n_warn = 0
        self.pend = []
        self.st = [0] * 6
        if self.rank0:
            nel = sum(ps[i].numel() for i in self.d)
            print(f"s1-defer: on (R2_S1_DEFER=1): {len(self.d)} of {len(ps)} small-acc parameters (FP32, <= {S1_DEFER_MAX:,} "
                  f"elements; {nel:,} elements = {nel * 4 / 2**10:.1f} KiB per gradient set) summed by one chained compiled add "
                  f"per {S1_DEFER_K} micro-steps; {len(self.k)} kept on the per-micro-step add", flush=True)
    def begin(self):
        self.pend = []
        self.st = [0] * 6
        return self
    def _drain(self, sacc):
        if not self.pend:
            return
        _S1_CHAIN([sacc[i] for i in self.d], *self.pend)
        self.st[1 + S1_DEFER_K - len(self.pend)] += 1
        self.pend = []
    def _fallback(self, sacc):
        self._drain(sacc)
        self.st[5] += 1
        pa, pf = [], []
        for i, p in enumerate(self.ps):
            g = p.grad
            if g is None:
                continue
            if sacc[i] is None:
                sacc[i] = g
            else:
                pa.append(sacc[i])
                pf.append(g)
            p.grad = None
        if pa:
            _ACCUMULATE(pa, pf)
    def step(self, sacc):
        ps, d = self.ps, self.d
        init = sacc[d[0]] is None
        for i in d:
            g = ps[i].grad
            if g is None or g.dtype != torch.float32 or (sacc[i] is None) != init:
                self._fallback(sacc)
                return
        pa, pf = [], []
        for i in self.k:
            p = ps[i]
            g = p.grad
            if g is None:
                continue
            if sacc[i] is None:
                sacc[i] = g
            else:
                pa.append(sacc[i])
                pf.append(g)
            p.grad = None
        if pa:
            _S1_KEEP(pa, pf)
            self.st[4] += 1
        if init:
            for i in d:
                sacc[i] = ps[i].grad
                ps[i].grad = None
            if not self.warm:
                self.warm = True
                z = [[torch.zeros_like(sacc[i]) for i in d] for _ in range(S1_DEFER_K + 1)]
                for k in range(S1_DEFER_K, 0, -1):
                    _S1_CHAIN(z[0], *z[1:k + 1])
                del z
            return
        self.pend.append([ps[i].grad for i in d])
        for i in d:
            ps[i].grad = None
        self.st[0] += 1
        if len(self.pend) == S1_DEFER_K:
            self._drain(sacc)
    def finish(self, sacc):
        left = len(self.pend)
        self._drain(sacc)
        if self.rank0:
            if self.n_upd == 0:
                print(f"s1-defer: first update: {self.st[0]} deferred set(s); chained adds of 3/2/1 sets {self.st[1]}/{self.st[2]}/"
                      f"{self.st[3]}; {self.st[4]} kept per-micro-step add(s); {self.st[5]} fallback micro-step(s)", flush=True)
            elif left and not self.left_seen:
                print(f"s1-defer: first leftover drain ({left} set(s), one chained add) at update {self.n_upd}", flush=True)
            if self.st[5] and self.n_warn < 3:
                self.n_warn += 1
                print(f"s1-defer: WARNING: {self.st[5]} micro-step(s) of update {self.n_upd} fell back to the base add "
                      f"(a deferred gradient was missing or not FP32)", flush=True)
        if left:
            self.left_seen = True
        self.n_upd += 1
def _s1_begin(ps):
    s = _S1_STATE[0]
    if s is None or s.ps is not ps:
        s = _S1_STATE[0] = _S1Defer(ps)
    return s.begin() if s.d else None
class TableSink:
    def __init__(self, table: torch.Tensor, n_ch: int):
        self.table = table
        self.acc = torch.zeros(table.shape[0] + 128, table.shape[1], dtype=torch.float32, device=table.device)
        self.n_ch = n_ch
    def new(self, micro_shape):
        return torch.zeros((self.n_ch,) + tuple(micro_shape) + (self.table.shape[1],), dtype=COMPUTE_DTYPE,
                           device=self.table.device, requires_grad=True)
    def add(self, sink, m, state):
        g_tok = sink.grad.reshape(-1, self.table.shape[1]).to(torch.bfloat16).contiguous()
        _KW_ACC[(2,)](g_tok, *state["bemb"][m], self.acc)
    def finish(self):
        self.table.grad = self.acc[:self.table.shape[0]]
    def reset(self):
        _zero_rows_(self.acc)
class SharedBufferError(RuntimeError):
    pass
_SHARED_KIND = ["memfd"]
def _shared_tensor(shape, dtype, group, spill_dir=None, keep_fd=None):
    if group is None:
        return torch.zeros(shape, dtype=dtype)
    numel = math.prod(shape)
    nbytes = numel * torch.empty(0, dtype=dtype).element_size()
    rank = dist.get_rank()
    for kind in ("memfd", "file") if spill_dir is not None else ("memfd",):
        fd, path, t = -1, [None], None
        if rank == 0:
            try:
                if kind == "memfd":
                    fd = os.memfd_create("r2_table")
                    path[0] = f"/proc/{os.getpid()}/fd/{fd}"
                else:
                    os.makedirs(spill_dir, exist_ok=True)
                    path[0] = os.path.join(spill_dir, f".r2_shared_{os.getpid()}_{nbytes}")
                    fd = os.open(path[0], os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
                os.ftruncate(fd, nbytes)
            except OSError as e:
                print(f"shared buffer: {kind} failed on rank 0: {e!r}", flush=True)
                path[0] = None
        dist.broadcast_object_list(path, src=0, group=group)
        if path[0] is not None:
            try:
                t = torch.from_file(path[0], shared=True, size=numel, dtype=dtype).view(shape)
            except Exception as e:
                print(f"shared buffer: rank {rank} cannot map the {kind} buffer: {e!r}", flush=True)
        ok = torch.tensor([1.0 if t is not None else 0.0])
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        if fd >= 0:
            if keep_fd is not None and kind == "memfd" and ok.item() == 1.0:
                keep_fd.append((fd, nbytes))
            else:
                os.close(fd)
        if kind == "file" and rank == 0 and path[0] is not None:
            os.unlink(path[0])
        if ok.item() == 1.0:
            _SHARED_KIND[0] = kind
            return t
        del t
    raise SharedBufferError(f"no shared host buffer of {nbytes} bytes")
class ShardedTable:
    def __init__(self, table: torch.Tensor, n_ch: int, world: int, rank: int, n_tok: int, chunk: int,
                 host_rows: int = 0, group: dict | None = None, shared: bool = False,
                 lowmem: bool = False, store: torch.Tensor | None = None, beta2: float = 1.0, a2a_cap: int = 0,
                 xchunk: int = 0, a2a_max: int = 0):
        self.table, self.n_ch, self.world, self.rank = table, n_ch, world, rank
        self.n_tok, self.chunk = n_tok, chunk
        self.host = host_rows > 0
        self.shared = shared and self.host
        self.lowmem = lowmem
        if lowmem and self.host:
            raise ValueError("lowmem is the device shard's mode (the host table has its own lazy AdamW)")
        dim = table.shape[1]
        self.n_rows = host_rows if self.host else table.shape[0]
        dev = table.device
        self.rows = torch.empty(n_tok, dim, dtype=COMPUTE_DTYPE, device=dev)
        self.grads = torch.empty(n_tok, dim, dtype=COMPUTE_DTYPE, device=dev)
        self.bar = None
        if self.shared:
            self.bar = dist.new_group(backend="gloo") if world > 1 else None
            self.wall = _shared_tensor((world, self.n_rows, dim), torch.float32, self.bar)
            self.stage = _shared_tensor((world * n_tok, dim), COMPUTE_DTYPE, self.bar)
        self.xchunk = xchunk if (xchunk > 1 and world > 1 and host_rows <= 0 and not self.shared and n_tok % xchunk == 0) else 0
        if self.shared:
            pass
        elif self.xchunk:
            self.exch = self.gathered = None
            self.xbuf = torch.empty(world * (n_tok // self.xchunk) + 128, dim, dtype=COMPUTE_DTYPE, device=dev)
            self.xj = [torch.tensor(j, dtype=torch.int32, device=dev) for j in range(self.xchunk)]
        else:
            self.exch = torch.empty(world * n_tok + 128, dim, dtype=COMPUTE_DTYPE, device=dev)
            self.gathered = (self.exch[:world * n_tok] if TABLE_XALIAS else
                             torch.empty(world * n_tok, dim, dtype=COMPUTE_DTYPE, device=dev))
        self.a2a_cap = a2a_cap if (a2a_cap > 0 and world > 1 and host_rows <= 0 and not shared) else 0
        self.n_a2a, self.n_rs = 0, 0
        self.a2a_max = max(a2a_max, self.a2a_cap) if self.a2a_cap else 0
        if self.a2a_cap:
            self.xs = torch.empty(world * self.a2a_max + 128, dim, dtype=COMPUTE_DTYPE, device=dev)
            self.xr = torch.empty(world * self.a2a_max + 128, dim, dtype=COMPUTE_DTYPE, device=dev)
            _zero_rows_(self.xs)
            _zero_rows_(self.xr)
        if self.host:
            self.w = self.wall[rank] if self.shared else torch.zeros(self.n_rows, dim)
            self.m = torch.zeros(self.n_rows, dim)
            self.v = torch.zeros(self.n_rows, dim)
            self.last = torch.zeros(self.n_rows, dtype=torch.int32)
            self.group, self.t, self.pending = group, 0, None
            self.lrs, self.logd, self.hist = [0.0], [0.0], None
            b1, b2 = group["betas"]
            r = b1 / math.sqrt(b2)
            self.gap_terms = min(256, math.ceil(math.log(1e-7) / math.log(r))) if r < 1 else 256
        elif self.lowmem:
            if store is None or tuple(store.shape) != (self.n_rows + TABLE_SCRATCH_ROWS, dim) or store.device != dev:
                raise ValueError("lowmem needs the store [n_rows + TABLE_SCRATCH_ROWS, D] on the table's device, the table "
                                 "a view of its first rows (lowmem_store)")
            if store.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(f"lowmem rows must be FP32 or BF16, not {store.dtype}")
            if group is None or group.get("weight_decay", 0.0) != 0.0:
                raise ValueError("lowmem needs the table's optimizer group with weight_decay 0: a lazy update cannot decay "
                                 "the rows it does not touch")
            if not 0.0 < beta2 <= 1.0:
                raise ValueError(f"lowmem needs 0 < beta2 <= 1 (got {beta2})")
            self.store, self.group, self.beta2, self.t = store, group, beta2, 0
            self.vrow = torch.empty(self.n_rows + TABLE_SCRATCH_ROWS, TABLE_V_WIDTH, dtype=torch.float32, device=dev)
            _zero_rows_(self.vrow)
            self.scal_f = torch.zeros(5, dtype=torch.float32, device=dev)
            self.scal_i = torch.zeros(1, dtype=torch.int32, device=dev)
        else:
            self.acc = torch.empty(self.n_rows + 128, dim, dtype=torch.float32, device=dev)
            _zero_rows_(self.acc)
        self.nki = KERNELS.table and dev.type == "neuron" and not self.shared
        if self.nki or self.lowmem:
            self.sums = torch.empty(SHARD_MAX_CHUNKS * chunk + 128, dim, dtype=torch.float32, device=dev)
        self.route = None
        self.ms, self.ms_n = dict(fetch=0.0, finish=0.0, reset=0.0), 0
    def _timed(self, name, fn, *args):
        t = time.perf_counter()
        out = fn(*args)
        self.ms[name] += 1000 * (time.perf_counter() - t)
        if _TT[0] is not None:
            _tt("tab." + name)
        return out
    def fetch(self, route) -> None:
        self._timed("fetch", self._fetch, route)
    def finish(self):
        self._timed("finish", self._finish)
    def reset(self):
        self.ms_n += 1
        self._timed("reset", self._reset)
    def _lap(self, key, t):
        now = time.perf_counter()
        self.ms[key] = self.ms.get(key, 0.0) + 1000 * (now - t)
        return now
    def timing(self) -> str:
        n = max(1, self.ms_n)
        out = " | table ms " + "/".join(f"{self.ms[k] / n:.0f}" for k in ("fetch", "finish", "reset"))
        parts = [f"{k} {v / n:.0f}" for k, v in self.ms.items() if k not in ("fetch", "finish", "reset")]
        if parts:
            out += " (" + ", ".join(parts) + ")"
        self.ms, self.ms_n = dict.fromkeys(self.ms, 0.0), 0
        return out
    @torch.no_grad()
    def _fetch(self, route) -> None:
        n_chunks, r, rc = route
        self.route = route
        t = time.perf_counter()
        if self.host and self.t > 0:
            self._catch_up(rc["uniq"][:int((rc["uniq"] < self.n_rows).sum())].long(), self.t)
            t = self._lap("fetch catch-up", t)
        if self.shared:
            self._barrier()
            t = self._lap("fetch barrier", t)
            got = self.wall.view(-1, self.wall.shape[-1]).index_select(0, rc["mine"].long()).to(COMPUTE_DTYPE)
            t = self._lap("fetch read", t)
            self.rows.copy_(got)
            self._lap("fetch to device", t)
            return
        if self._a2a_on(rc):
            w = self.store if self.lowmem else self.table.detach()
            for c in range(n_chunks):
                sl = slice(c * self.chunk, (c + 1) * self.chunk)
                if self.nki:
                    _KW_SCAT[(1,)](_KW_GAT[(1,)](w, r["fwd_row"][sl]).to(COMPUTE_DTYPE), r["fwd_pos"][sl], self.xs)
                else:
                    self.xs.index_copy_(0, r["fwd_pos"][sl].long(), w.index_select(0, r["fwd_row"][sl].long()).to(COMPUTE_DTYPE))
            n = self.world * _tf_slots(self, rc, warm=True)
            dist.all_to_all_single(self.xr[:n], self.xs[:n])
            if TAIL_UPD and self.nki:
                self.rows = _KW_GAT[(1,)](self.xr, r["a2a_gat"])
            else:
                self.rows.copy_(_KW_GAT[(1,)](self.xr, r["a2a_gat"]) if self.nki else self.xr.index_select(0, r["a2a_gat"].long()))
            return
        if self.xchunk:
            self._fetch_chunked(n_chunks, r)
            return
        _zero_rows_(self.exch)
        w = self.store if self.lowmem else self.table.detach()
        for c in range(n_chunks):
            sl = slice(c * self.chunk, (c + 1) * self.chunk)
            if self.host:
                got = self.w.index_select(0, rc["fwd_row"][sl].long()).to(device=self.exch.device, dtype=COMPUTE_DTYPE)
                if self.nki:
                    _KW_SCAT[(1,)](got, r["fwd_pos"][sl], self.exch)
                else:
                    self.exch.index_copy_(0, r["fwd_pos"][sl].long(), got)
            elif self.nki:
                got = _KW_GAT[(1,)](w, r["fwd_row"][sl]).to(COMPUTE_DTYPE)
                _KW_SCAT[(1,)](got, r["fwd_pos"][sl], self.exch)
            else:
                self.exch.index_copy_(0, r["fwd_pos"][sl].long(), w.index_select(0, r["fwd_row"][sl].long()).to(COMPUTE_DTYPE))
        if self.world > 1:
            dist.reduce_scatter_tensor(self.rows, self.exch[:self.world * self.n_tok], op=dist.ReduceOp.SUM)
        else:
            self.rows.copy_(self.exch[:self.n_tok])
    def _fetch_chunked(self, n_chunks, r) -> None:
        W, N, R = self.world, self.n_tok, self.xchunk
        P = N // R
        w = self.store if self.lowmem else self.table.detach()
        gots, poss = [], []
        for c in range(n_chunks):
            sl = slice(c * self.chunk, (c + 1) * self.chunk)
            ri = r["fwd_row"][sl]
            if getattr(self, "qtab", False):
                got = (_DEQUANT_Q12(_KW_GAT[(1,)](w, ri), _KW_GAT[(1,)](self.vrow, ri)) if self.nki
                       else _DEQUANT_Q12(w.index_select(0, ri.long()), self.vrow.index_select(0, ri.long())))
            elif self.nki:
                got = _KW_GAT[(1,)](w, ri).to(COMPUTE_DTYPE)
            else:
                got = w.index_select(0, ri.long()).to(COMPUTE_DTYPE)
            gots.append(got)
            poss.append(r["fwd_pos"][sl])
        for j in range(R):
            _zero_rows_(self.xbuf)
            for got, pos in zip(gots, poss):
                tgt = _XCHUNK_POS(pos, self.xj[j], N, P, W)
                if self.nki:
                    _KW_SCAT[(1,)](got, tgt, self.xbuf)
                else:
                    self.xbuf.index_copy_(0, tgt.long(), got)
            dist.reduce_scatter_tensor(self.rows[j * P:(j + 1) * P], self.xbuf[:W * P], op=dist.ReduceOp.SUM)
    @torch.no_grad()
    def _fb_rehearse(self, n_chunks, r) -> None:
        t = time.perf_counter()
        keep = self.rows
        try:
            self.rows = torch.empty_like(keep)
            self._fetch_chunked(n_chunks, r)
            synchronize(self.rows.device)
        finally:
            self.rows = keep
        g = self._xgathered()
        dist.all_gather_into_tensor(g, self.grads)
        sl = slice(0, self.chunk)
        _KW_ACC[(2,)](g, r["perm"][sl], r["slot"][sl], r["tgt"][sl], r["tmeta"][0], self.sums)
        if self.rank == 0:
            print(f"fb-warm: table-exchange fallback built at update 0 ({time.perf_counter() - t:.1f} s host)", flush=True)
    def xchunk_off(self) -> None:
        dev, dim = self.rows.device, self.rows.shape[1]
        self.xchunk, self.xbuf = 0, None
        self.exch = torch.empty(self.world * self.n_tok + 128, dim, dtype=COMPUTE_DTYPE, device=dev)
        self.gathered = (self.exch[:self.world * self.n_tok] if TABLE_XALIAS else
                         torch.empty(self.world * self.n_tok, dim, dtype=COMPUTE_DTYPE, device=dev))
    def _xgathered(self):
        W, N, D = self.world, self.n_tok, self.rows.shape[1]
        b = _M1_REF[0]
        if b is not None and b.dtype == COMPUTE_DTYPE and b.device == self.rows.device and b.numel() >= W * N * D:
            return b[:W * N * D].view(W * N, D)
        return torch.empty(W * N, D, dtype=COMPUTE_DTYPE, device=self.rows.device)
    def _a2a_on(self, rc) -> bool:
        if not self.a2a_cap:
            return False
        on = bool(rc["a2a"][0])
        self.n_a2a += on
        if "a2a_gmax" in rc:
            _tf_a2a_log(self, rc, on)
        if not on:
            self.n_rs += 1
            if self.rank == 0 and self.n_rs <= 20:
                print(f"table-a2a: update {self.n_a2a + self.n_rs}: a (rank, owner) pair over {self.a2a_cap} slots or dropped "
                      f"entries: reduce-scatter / all-gather ({self.n_rs} so far)", flush=True)
        return on
    def micro_rows(self, m, micro_shape):
        per = self.n_ch * math.prod(micro_shape)
        return self.rows[m * per:(m + 1) * per].view((self.n_ch,) + tuple(micro_shape) + (self.rows.shape[1],))
    def new(self, micro_shape):
        return torch.zeros((self.n_ch,) + tuple(micro_shape) + (self.table.shape[1],), dtype=COMPUTE_DTYPE,
                           device=self.table.device, requires_grad=True)
    def add(self, sink, m, state):
        per = sink.grad.numel() // sink.shape[-1]
        self.grads[m * per:(m + 1) * per].copy_(sink.grad.reshape(per, -1))
    def skip(self, m, micro_shape):
        per = self.n_ch * math.prod(micro_shape)
        self.grads[m * per:(m + 1) * per].zero_()
    def add_half(self, sink, m, micro_shape):
        per = self.n_ch * math.prod(micro_shape)
        slot = self.grads[m * per:(m + 1) * per].view((self.n_ch,) + tuple(micro_shape) + (-1,))
        slot.zero_()
        slot[:, :, :sink.shape[-2]].copy_(sink.grad)
    @torch.no_grad()
    def _finish(self):
        n_chunks, r, rc = self.route
        _tail_scale_(self.grads, self.world)
        if (FB_WARM and not getattr(self, "fb_warmed", False) and self.xchunk and self.a2a_cap and self.nki
                and self.world > 1 and _M1_REF[0] is not None):
            self.fb_warmed = True
            self._fb_rehearse(n_chunks, r)
        if self.shared:
            t = time.perf_counter()
            self.stage[self.rank * self.n_tok:(self.rank + 1) * self.n_tok].copy_(self.grads)
            t = self._lap("finish from device", t)
            self._barrier()
            t = self._lap("finish barrier", t)
            lrow = rc["rows"]
            k = int((lrow < self.n_rows).sum())
            lrow, pos = lrow[:k].long(), rc["perm"][:k].long()
            newrun = torch.ones(k, dtype=torch.bool)
            newrun[1:] = lrow[1:] != lrow[:-1]
            g = torch.zeros(int(newrun.sum()), self.rows.shape[1])
            g.index_add_(0, torch.cumsum(newrun, 0) - 1, self.stage.index_select(0, pos).float())
            self.pending = (lrow[newrun], g)
            self._lap("finish sums", t)
            return
        gathered = self.gathered
        if self.a2a_cap and bool(rc["a2a"][0]):
            if self.nki:
                _KW_SCAT[(1,)](self.grads, r["a2a_gat"], self.xs)
            else:
                self.xs.index_copy_(0, r["a2a_gat"].long(), self.grads)
            n = self.world * _tf_slots(self, rc)
            dist.all_to_all_single(self.xr[:n], self.xs[:n])
            gathered = self.xr
        elif self.world > 1:
            if self.xchunk:
                gathered = self._xgathered()
            dist.all_gather_into_tensor(gathered, self.grads)
        else:
            self.gathered.copy_(self.grads)
        if self.nki:
            _tw_zero_sums(self, n_chunks)
            for c in range(n_chunks):
                sl = slice(c * self.chunk, (c + 1) * self.chunk)
                _KW_ACC[(2,)](gathered, r["perm"][sl], r["slot"][sl], r["tgt"][sl], r["tmeta"][c], self.sums)
        elif self.lowmem:
            _tw_zero_sums(self, n_chunks)
            rows = r["rows"].long()
            cap = rows.shape[0]
            newrun = torch.cat([torch.ones(1, dtype=torch.bool, device=rows.device), rows[1:] != rows[:-1]])
            run = torch.where(rows < self.n_rows, torch.cumsum(newrun, 0) - 1, cap)
            for c in range(n_chunks):
                sl = slice(c * self.chunk, (c + 1) * self.chunk)
                self.sums.index_add_(0, run[sl], gathered.index_select(0, r["perm"][sl].long()).float())
        if self.lowmem:
            return
        if self.host:
            n_runs = int((rc["uniq"] < self.n_rows).sum())
            idx = rc["uniq"][:n_runs].long()
            if self.nki:
                g = self.sums[:n_runs].cpu()
            else:
                used = n_chunks * self.chunk
                acc = torch.zeros(self.n_rows + 1, self.rows.shape[1])
                acc.index_add_(0, rc["rows"][:used].long(), self.gathered.index_select(0, rc["perm"][:used].long()).float())
                g = acc.index_select(0, idx)
            self.pending = (idx, g)
            return
        if self.nki:
            _KW_SCAT[(1,)](self.sums[:-128], r["uniq"], self.acc)
        else:
            for c in range(n_chunks):
                sl = slice(c * self.chunk, (c + 1) * self.chunk)
                self.acc.index_add_(0, r["rows"][sl].long(), gathered.index_select(0, r["perm"][sl].long()).float())
        self.table.grad = self.acc[:self.table.shape[0]]
    @torch.no_grad()
    def _reset(self):
        if self.lowmem:
            self._update_rows()
            return
        if not self.host:
            _zero_rows_(self.acc)
            return
        if self.pending is None:
            return
        idx, g = self.pending
        self.pending = None
        grp = self.group
        b1, b2 = grp["betas"]
        lr, wd = grp["lr"], grp["weight_decay"]
        self.t += 1
        self.lrs.append(lr)
        self.logd.append(self.logd[-1] + math.log1p(-lr * wd))
        self.hist = None
        t = time.perf_counter()
        if self.t > 1:
            self._catch_up(idx, self.t - 1)
            t = self._lap("reset catch-up", t)
        m = self.m.index_select(0, idx).lerp_(g, 1 - b1)
        v = self.v.index_select(0, idx).lerp_(g * g, 1 - b2)
        w = self.w.index_select(0, idx)
        w.mul_(1 - lr * wd).sub_(lr * (m / (1 - b1 ** self.t)) / ((v / (1 - b2 ** self.t)).sqrt() + 1e-10))
        self.w.index_copy_(0, idx, w)
        self.m.index_copy_(0, idx, m)
        self.v.index_copy_(0, idx, v)
        self.last.index_fill_(0, idx, self.t)
        self._lap("reset adamw", t)
    def stage_jobs(self):
        if not self.lowmem:
            return []
        b2 = self.beta2
        return [("table_f", self.scal_f, [self.group["lr"], b2, 1.0 if b2 >= 1.0 else 1.0 - b2, TABLE_EPS, 1.0 + TABLE_V0K]),
                ("table_i", self.scal_i, [self.t + 1])]
    @torch.no_grad()
    def _update_rows(self):
        _n_chunks, r, _rc = self.route
        self.t += 1
        b2 = self.beta2
        _scalars_to(self.scal_f, [self.group["lr"], b2, 1.0 if b2 >= 1.0 else 1.0 - b2, TABLE_EPS, 1.0 + TABLE_V0K], "table_f")
        _scalars_to(self.scal_i, [self.t], "table_i")
        idx = r["uniq"]
        cap = idx.shape[0]
        if E1_TABLE_USED and self.chunk > 0:
            if not getattr(self, "e1_warm", False):
                self.e1_warm = True
                self._e1_warm_buckets(cap)
            u = int((_rc["uniq"] < self.n_rows).sum())
            b = next(x for x in _upd_buckets(self.chunk, cap) if x >= max(1, u))
            idx, cap = idx[:b], b
        t = time.perf_counter()
        if self.nki:
            w = _KW_GAT[(1,)](self.store, idx)
            v = _KW_GAT[(1,)](self.vrow, idx)
        else:
            w = self.store.index_select(0, idx.long())
            v = self.vrow.index_select(0, idx.long())
        t = self._lap("update gather", t)
        w, v = _TABLE_UPDATE(w, v, self.sums[:cap], idx, self.scal_f, self.scal_i)
        t = self._lap("update graph", t)
        if self.nki:
            _KW_SCAT[(1,)](w, idx, self.store)
            _KW_SCAT[(1,)](v, idx, self.vrow)
        else:
            self.store.index_copy_(0, idx.long(), w)
            self.vrow.index_copy_(0, idx.long(), v)
        self._lap("update scatter", t)
    @torch.no_grad()
    def _e1_warm_buckets(self, cap):
        dev = self.store.device
        for b in _upd_buckets(self.chunk, cap):
            idx = (self.n_rows + torch.arange(b, dtype=torch.int32) % TABLE_SCRATCH_ROWS).to(dev)
            g = torch.zeros(b, self.store.shape[1], dtype=torch.float32, device=dev)
            if self.nki:
                w, v = _KW_GAT[(1,)](self.store, idx), _KW_GAT[(1,)](self.vrow, idx)
            else:
                w, v = self.store.index_select(0, idx.long()), self.vrow.index_select(0, idx.long())
            w, v = _TABLE_UPDATE(w, v, g, idx, self.scal_f, self.scal_i)
            if self.nki:
                _KW_SCAT[(1,)](w, idx, self.store)
                _KW_SCAT[(1,)](v, idx, self.vrow)
            else:
                self.store.index_copy_(0, idx.long(), w)
                self.vrow.index_copy_(0, idx.long(), v)
        print(f"table-used-cap: rank {self.rank}: row-update buckets {_upd_buckets(self.chunk, cap)} entries compiled (mk_k1a) "
              f"(capacity {cap})", flush=True) if self.rank == 0 else None
    @staticmethod
    def lowmem_store(n_rows: int, dim: int, bf16: bool, device) -> torch.Tensor:
        store = torch.empty(n_rows + TABLE_SCRATCH_ROWS, dim, dtype=torch.bfloat16 if bf16 else torch.float32, device=device)
        _zero_rows_(store)
        return store
    def nbytes(self) -> dict:
        def nb(*ts):
            return sum(t.numel() * t.element_size() for t in ts)
        if getattr(self, "xchunk", 0):
            xb = nb(self.rows, self.grads, self.xbuf)
        else:
            shared = self.gathered.data_ptr() == self.exch.data_ptr()
            xb = nb(self.rows, self.grads, self.exch) + (0 if shared else nb(self.gathered))
        out = dict(exchange=xb + (nb(self.xs, self.xr) if self.a2a_cap else 0),
                   sums=nb(self.sums) if hasattr(self, "sums") else 0)
        if self.lowmem:
            out["table"], out["state"] = nb(self.store), nb(self.vrow)
        else:
            out["table"], out["state"] = nb(self.table), nb(self.acc)
        out["total"] = sum(out.values())
        return out
    def _catch_up(self, idx, upto):
        b1, b2 = self.group["betas"]
        last = self.last.index_select(0, idx).long()
        if not bool((last < upto).any()):
            return
        if self.hist is None:
            self.hist = (torch.tensor(self.lrs, dtype=torch.float64), torch.tensor(self.logd, dtype=torch.float64))
        lrs, logd = self.hist
        gaps, inv = torch.unique(last, return_inverse=True)
        j = torch.arange(1, self.gap_terms + 1)
        s = (gaps[:, None] + j).clamp(max=upto)
        sf = s.to(torch.float64)
        coef = torch.exp(logd[upto] - logd[s]) * lrs[s] * (b1 / math.sqrt(b2)) ** j.to(torch.float64) \
            * (1 - b2 ** sf).sqrt() / (1 - b1 ** sf)
        coef = torch.where(gaps[:, None] + j <= upto, coef, 0.0).sum(1)
        decay = torch.exp(logd[upto] - logd[gaps])
        m0, v0, w0 = self.m.index_select(0, idx), self.v.index_select(0, idx), self.w.index_select(0, idx)
        k = (upto - last).to(torch.float32)[:, None]
        self.w.index_copy_(0, idx, decay.float()[inv, None] * w0 - coef.float()[inv, None] * (m0 / (v0.sqrt() + 1e-10)))
        self.m.index_copy_(0, idx, m0 * torch.pow(b1, k))
        self.v.index_copy_(0, idx, v0 * torch.pow(b2, k))
        self.last.index_fill_(0, idx, upto)
    def _barrier(self):
        if self.bar is not None:
            dist.barrier(group=self.bar)
    @torch.no_grad()
    def finalize(self, rows_per_call: int = 1 << 18):
        if not self.host or self.t == 0:
            return
        for s in range(0, self.n_rows, rows_per_call):
            self._catch_up(torch.arange(s, min(self.n_rows, s + rows_per_call)), self.t)
    def prestage_save(self, spill_dir=None):
        if self.bar is None and self.world > 1:
            self.bar = dist.new_group(backend="gloo")
        src = self.w if self.host else self.table
        rows, dim = src.shape
        fds: list = []
        sdt, sdim = (torch.int8, dim + 4) if TABLE_Q8_STORE else (COMPUTE_DTYPE, dim)
        with torch.no_grad():
            shards = _shared_tensor((self.world, rows, sdim), sdt, self.bar, spill_dir, keep_fd=fds)
            full = _shared_tensor((self.world * rows, sdim), sdt, self.bar, spill_dir, keep_fd=fds)
        info = {"bytes": sum(n for _, n in fds)}
        def run():
            t0 = time.monotonic()
            try:
                for fd, nbytes in fds:
                    for off in range(0, nbytes, 1 << 28):
                        os.posix_fallocate(fd, off, min(1 << 28, nbytes - off))
                info["how"] = "fallocate"
            except OSError as e:
                info["how"] = f"fallocate failed: {e!r}"
            finally:
                for fd, _ in fds:
                    os.close(fd)
            info["s"] = time.monotonic() - t0
        th = threading.Thread(target=run, name="save-prealloc", daemon=True) if fds else None
        if th is not None:
            th.start()
        self._pre = (shards, full, th, info)
    @torch.no_grad()
    def gather_full_shared(self, rows_per_call: int = 1 << 18, spill_dir=None):
        self.finalize()
        if self.bar is None and self.world > 1:
            self.bar = dist.new_group(backend="gloo")
        src = self.w if self.host else self.table
        rows, dim = src.shape
        pre = getattr(self, "_pre", None)
        if pre is not None:
            shards, full, th, info = pre
            tj = time.monotonic()
            if th is not None:
                th.join()
                print(f"fast-save v3b: {info.get('how')} of {info.get('bytes', 0) / 2**30:.0f} GiB in "
                      f"{info.get('s', 0.0):.1f} s, waited {time.monotonic() - tj:.1f} s at the save", flush=True)
            self._pre = None
        sdt, sdim = (torch.int8, dim + 4) if TABLE_Q8_STORE else (COMPUTE_DTYPE, dim)
        if pre is None:
            shards = _shared_tensor((self.world, rows, sdim), sdt, self.bar, spill_dir)
        for s in range(0, rows, rows_per_call):
            e = min(rows, s + rows_per_call)
            if TABLE_Q8_STORE:
                r8 = src[s:e].float()
                s8 = r8.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
                shards[self.rank, s:e, :dim] = torch.round(r8 / s8).clamp(-127, 127).to(torch.int8).cpu()
                shards[self.rank, s:e, dim:] = s8.cpu().contiguous().view(torch.int8)
            else:
                shards[self.rank, s:e] = src[s:e].to(dtype=COMPUTE_DTYPE).cpu()
        self._barrier()
        if pre is None:
            full = _shared_tensor((self.world * rows, sdim), sdt, self.bar, spill_dir)
        per = (rows + self.world - 1) // self.world
        lo, hi = self.rank * per, min(rows, (self.rank + 1) * per)
        if lo < hi:
            full.view(rows, self.world, sdim)[lo:hi] = shards[:, lo:hi].transpose(0, 1)
        self._barrier()
        del shards
        return full if self.rank == 0 else None
    @torch.no_grad()
    def gather_full(self, rows_per_call: int = 1 << 16):
        self.finalize()
        if self.shared:
            self._barrier()
            full = None
            if self.rank == 0:
                rows, dim = self.n_rows, self.wall.shape[-1]
                full = torch.empty(self.world * rows, dim, dtype=COMPUTE_DTYPE)
                for s in range(0, rows, rows_per_call):
                    e = min(rows, s + rows_per_call)
                    full.view(rows, self.world, dim)[s:e] = self.wall[:, s:e].transpose(0, 1)
            self._barrier()
            return full
        src = self.w if self.host else self.table
        rows, dim = src.shape
        dev = self.rows.device
        full = torch.empty(self.world * rows, dim, dtype=COMPUTE_DTYPE) if self.rank == 0 else None
        for s in range(0, rows, rows_per_call):
            e = min(rows, s + rows_per_call)
            part = src[s:e].to(device=dev, dtype=COMPUTE_DTYPE).contiguous()
            if self.world > 1:
                out = torch.empty(self.world * (e - s), dim, dtype=COMPUTE_DTYPE, device=dev)
                dist.all_gather_into_tensor(out, part)
            else:
                out = part
            if full is not None:
                full.view(rows, self.world, dim)[s:e] = out.view(self.world, e - s, dim).transpose(0, 1).cpu()
        return full
def table_bytes(rows_local: int, dim: int, mode: str, n_tok: int, world: int, chunk: int,
                v_width: int = TABLE_V_WIDTH, compute_bytes: int = 2, nki: bool = True, xalias: bool = False) -> dict:
    R, D, S = rows_local, dim, TABLE_SCRATCH_ROWS
    cap = SHARD_MAX_CHUNKS * chunk
    sums = 4 * (cap + S) * D
    if mode == "adamw":
        table, state = 4 * R * D, 8 * R * D + 4 * (R + S) * D
        sums = sums if nki else 0
    elif mode in ("lowmem-fp32", "lowmem-bf16"):
        elem = 4 if mode == "lowmem-fp32" else 2
        table, state = elem * (R + S) * D, 4 * (R + S) * v_width
    else:
        raise ValueError(f"unknown table mode {mode!r}")
    exchange = compute_bytes * D * (2 * n_tok + (world * n_tok + S) + (0 if xalias else world * n_tok))
    route = 7 * cap * 4 + 4 * SHARD_MAX_CHUNKS * 2 * (chunk // 128)
    return dict(table=table, state=state, exchange=exchange, sums=sums, route=route,
                total=table + state + exchange + sums + route)
class BlockGradAccum:
    def __init__(self, groups):
        self.groups = [list(g) for g in groups if g]
        self.acc = [None] * len(self.groups)
        self.seen = [0] * len(self.groups)
        for gi, ps in enumerate(self.groups):
            for p in ps:
                p.register_post_accumulate_grad_hook(lambda p, gi=gi: self._hook(gi))
    def _hook(self, gi):
        self.seen[gi] += 1
        ps = self.groups[gi]
        if self.seen[gi] < len(ps):
            return
        self.seen[gi] = 0
        fresh = [q.grad for q in ps]
        if self.acc[gi] is None:
            self.acc[gi] = fresh
        else:
            _ACCUMULATE(self.acc[gi], fresh)
        for q in ps:
            q.grad = None
    def finish(self):
        bad = [gi for gi, s in enumerate(self.seen) if s]
        if bad:
            raise RuntimeError(f"block-accum: groups {bad[:4]} missed a gradient in a micro-step")
        for ps, acc in zip(self.groups, self.acc):
            if acc is not None:
                for p, g in zip(ps, acc):
                    p.grad = g
        self.acc = [None] * len(self.groups)
def _kacc_inputs():
    out = []
    for ws in _KACC_PARAMS:
        accs = []
        for w in ws[:3]:
            if w.grad is None:
                key = (tuple(w.shape), w.device)
                if key not in _KACC_ZEROS:
                    _KACC_ZEROS[key] = torch.zeros(w.shape, dtype=torch.float32, device=w.device)
                accs.append(_KACC_ZEROS[key])
            else:
                accs.append(w.grad)
                w.grad = None
        wq, wk, wv, wg, rows = ws[3][:5]
        shape = (rows, wq.shape[1])
        while len(_KACC_LEAVES) < len(_KACC_PARAMS):
            _KACC_LEAVES.append(None)
        i = len(out)
        if _KACC_LEAVES[i] is None:
            key = (shape, wq.device)
            if key not in _KACC_ZEROS:
                _KACC_ZEROS[key] = torch.zeros(shape, dtype=torch.float32, device=wq.device)
            leaf = _KACC_ZEROS[key].detach().requires_grad_(True)
        else:
            leaf = _KACC_LEAVES[i].grad.detach().requires_grad_(True)
        _KACC_LEAVES[i] = leaf
        accs.append(leaf)
        out.append(tuple(accs))
    return out
def _sum_list(xs):
    acc = xs[0].float()
    for t in xs[1:]:
        acc = acc + t.float()
    return acc.to(xs[0].dtype)
_SUM_LIST = neuron_compile(_sum_list)
def _sum_pairs(xs):
    return [(xs[2 * i].float() + xs[2 * i + 1].float()).to(xs[2 * i].dtype) for i in range(len(xs) // 2)]
_SUM_PAIRS = neuron_compile(_sum_pairs)
_SCALE_T: dict = {}
def _seed(v, like):
    k = (float(v), like.dtype, str(like.device))
    t = _SCALE_T.get(k)
    if t is None:
        t = _SCALE_T[k] = torch.tensor(v, dtype=like.dtype, device=like.device)
    return t
TAIL_SCAL = True
_TAIL_SC: dict = {}
def _tail_s(v, like):
    if not TAIL_SCAL or like.device.type != "neuron":
        return v
    k = (float(v), str(like.device))
    t = _TAIL_SC.get(k)
    if t is None:
        t = _TAIL_SC[k] = torch.tensor(float(v), dtype=torch.float32).to(like.device)
    return t
def _shsum_backward(loss, sh, seed=None):
    loss.backward(seed)
    n_late = sh.get("nl", len(sh["c"]))
    px0 = pw = None
    w_late = [l for l, late in zip(sh["w"], sh["w_late"]) if late]
    w_early = [l for l, late in zip(sh["w"], sh["w_late"]) if not late]
    if sh["cache"] is not None:
        bo = [sh["bo"].grad] if sh.get("bo") is not None else []
        gc = _SUM_LIST([sh["cin"].grad] + [c.grad for c in sh["c"]] + bo)
        late_x0 = [l.grad for l in sh["x0"][-n_late:]] if n_late else []
        late_w = [l.grad for l in w_late]
        px0 = _SUM_LIST(late_x0) if late_x0 else None
        pw = _SUM_LIST(late_w) if late_w else None
        for l in sh["c"] + sh["x0"][-n_late:] + w_late:
            l.grad = None
        sh["cin"].grad = None
        if bo:
            sh["bo"].grad = None
        sh["cache"].backward(gc)
    early = slice(0, len(sh["x0"]) - n_late)
    gx = _SUM_LIST([sh["xin"].grad] + ([px0] if px0 is not None else []) + [l.grad for l in sh["x0"][early]])
    roots, grads = [sh["T"]], [gx]
    if sh["w"]:
        roots.append(sh["wide"])
        grads.append(_SUM_LIST(([pw] if pw is not None else []) + [l.grad for l in w_early]))
    if "ve_uses" in sh:
        by = {}
        for k, leaf in sh["ve_uses"]:
            if leaf.grad is not None:
                by.setdefault(k, []).append(leaf.grad)
                leaf.grad = None
        pairs = [k for k in sh["ve_leaves"] if len(by.get(k, ())) == 2]
        summed = dict(zip(pairs, _SUM_PAIRS([g for k in pairs for g in by[k]]))) if pairs else {}
        for k in sh["ve_leaves"]:
            if k in summed:
                roots.append(sh["ves"][k])
                grads.append(summed[k])
            elif len(by.get(k, ())) == 1:
                roots.append(sh["ves"][k])
                grads.append(by[k][0])
            elif by.get(k):
                roots.append(sh["ves"][k])
                grads.append(_SUM_LIST(by[k]))
    else:
        for k, leaf in sh["ve_leaves"].items():
            if leaf.grad is not None:
                roots.append(sh["ves"][k])
                grads.append(leaf.grad)
    torch.autograd.backward(roots, grads)
TAIL_KACC = True
_TAIL_KACC_FN: dict = {}
def _tail_kacc_slices(bounds):
    def gate_slices(leaves):
        return [(leaf[bd[0]:bd[1], :bd[2]].t() if len(bd) > 3 else leaf[bd[0]:bd[1], :bd[2]]).contiguous() for leaf, bd in zip(leaves, bounds)]
    return gate_slices
def _tail_kacc_finish():
    gates = []
    for i, ws in enumerate(_KACC_PARAMS):
        wq, wk, wv, wg, _rows, ag = ws[3]
        leaf = _KACC_LEAVES[i]
        if leaf is None:
            continue
        s_ = leaf.grad
        qw, kw = wq.shape[0], wk.shape[0]
        wq.grad, wk.grad, wv.grad = s_[:qw], s_[qw:qw + kw], s_[qw + kw:qw + 2 * kw]
        if wg is not None:
            gates.append((wg, s_, (qw + 2 * kw, qw + 2 * kw + wg.shape[0], wg.shape[1])))
        if ag is not None:
            a0 = qw + 2 * kw + wg.shape[0]
            gates.append((ag, s_, (a0, a0 + ag.shape[1], ag.shape[0], 1)))
        _KACC_LEAVES[i] = None
    if gates:
        key = tuple(b for _w, _s, b in gates)
        fn = _TAIL_KACC_FN.get(key)
        if fn is None:
            fn = _TAIL_KACC_FN[key] = neuron_compile(_tail_kacc_slices(key))
        for (wg, _s, _b), g in zip(gates, fn([s_ for _w, s_, _b in gates])):
            wg.grad = g
def _kacc_finish():
    if TAIL_KACC:
        _tail_kacc_finish()
        return
    for i, ws in enumerate(_KACC_PARAMS):
        wq, wk, wv, wg, _rows, ag = ws[3]
        leaf = _KACC_LEAVES[i]
        if leaf is None:
            continue
        s_ = leaf.grad
        qw, kw = wq.shape[0], wk.shape[0]
        wq.grad, wk.grad, wv.grad = s_[:qw], s_[qw:qw + kw], s_[qw + kw:qw + 2 * kw]
        if wg is not None:
            wg.grad = s_[qw + 2 * kw:qw + 2 * kw + wg.shape[0], :wg.shape[1]].contiguous()
        if ag is not None:
            a0 = qw + 2 * kw + wg.shape[0]
            ag.grad = s_[a0:a0 + ag.shape[1], :ag.shape[0]].t().contiguous()
        _KACC_LEAVES[i] = None
class _BdSink:
    def __init__(self, table, off):
        self.table, self.off = table, off
    def __getattr__(self, name):
        return getattr(self.table, name)
    def micro_rows(self, m, micro_shape):
        return self.table.micro_rows(m - self.off, micro_shape)
    def add(self, sink, m, state):
        self.table.add(sink, m - self.off, state)
    def skip(self, m, micro_shape):
        self.table.skip(m - self.off, micro_shape)
    def add_half(self, sink, m, micro_shape):
        self.table.add_half(sink, m - self.off, micro_shape)
_BD_DROPPED = [0]
def _bd_due(progress: float, after: float) -> bool:
    return after > 0.0 and progress >= after
def _bd_pair_ok(st, sink) -> bool:
    if not (isinstance(sink, ShardedTable) and sink.xchunk):
        return True
    return bool(sink.a2a_cap) and bool(st["route"][2]["a2a"][0])
def _bg_schedule(spec: str, double_after: float = 0.0) -> list:
    if not spec:
        return [(float(double_after), 2)] if double_after else []
    out = []
    for part in spec.split(","):
        p, sep, m = part.strip().partition(":")
        try:
            pf, mi = float(p), int(m)
        except ValueError:
            raise ValueError(f"--batch-grow: {part!r} is not P:m (e.g. '0.5:2,0.8:4')") from None
        if not sep or not 0.0 < pf < 1.0 or not 1 <= mi <= BATCH_GROW_MAX or (out and pf <= out[-1][0]):
            raise ValueError(f"--batch-grow {spec!r}: stages P:m with 0 < P < 1 increasing and 1 <= m <= {BATCH_GROW_MAX}")
        out.append((pf, mi))
    return out
def _bg_peek_a2a(feeder, k: int) -> list:
    while True:
        with feeder.q.mutex:
            items = list(itertools.islice(feeder.q.queue, k))
        if len(items) >= k or any(kind != "ok" for kind, _cpu in items):
            flags = [kind == "ok" and bool(cpu["route"]["a2a"][0]) for kind, cpu in items]
            return (flags + [False] * k)[:k]
        time.sleep(0.0005)
def _bg_updates(mult: int, st, sink, feeder) -> int:
    if mult < 2:
        return 1
    if not (isinstance(sink, ShardedTable) and sink.xchunk):
        return mult
    ok = [_bd_pair_ok(st, sink)]
    if ok[0] and mult > 2:
        ok += _bg_peek_a2a(feeder, mult - 2)
    n = 1
    for f in ok:
        if not f:
            break
        n += 1
    return min(n, mult)
def _bd_boundary(feeder, xs, ys, state, sink, n_first):
    table = sink.table if isinstance(sink, _BdSink) else sink
    sharded = isinstance(table, ShardedTable)
    if sharded:
        table.finish()
        table.reset()
    xs2, ys2, st2 = feeder.next_update()
    if st2.get("route_dropped"):
        _BD_DROPPED[0] += st2["route_dropped"]
        print(f"rank {getattr(sink, 'rank', 0)}: sharded table capacity exceeded, {st2['route_dropped']} n-gram entries dropped "
              f"(a double step's second update)", flush=True)
    xs.extend(xs2)
    ys.extend(ys2)
    for key in ("doc_start", "bigram", "emb", "bemb"):
        if state.get(key) is not None:
            state[key] = list(state[key]) + list(st2[key])
    for key in ("emb_half", "route", "epoch"):
        if key in st2:
            state[key] = st2[key]
    if not sharded:
        return sink
    table.fetch(st2["route"])
    return _BdSink(table, n_first)
def train_update(model, xs, ys, state, train_params, sink, fast_accum):
    n_micro = len(xs)
    more = state.get("more")
    n_first = n_micro
    if more is not None:
        n_micro *= state.get("mult", 2)
    acc = None
    loss_sum = None
    sharded = isinstance(sink, ShardedTable)
    if sharded:
        sink.fetch(state["route"])
    if _LB_MEASURING[0]:
        if _PIPE_ON[0]:
            lb_stamps = {}
            _lb_mark(lb_stamps, 0)
        else:
            synchronize(xs[0].device)
            lb_t0 = time.perf_counter()
    run = 0
    run_t = 0.0
    lb_r0 = (0, 0.0)
    eacc = _EMB_ACC[0] if state.get("emb") is not None else None
    sacc_ps = _small_acc_params(train_params) if (SMALL_ACC and not fast_accum and _BLOCK_ACC is None) else []
    sacc = [None] * len(sacc_ps)
    s1 = _s1_begin(sacc_ps) if (S1_DEFER and sacc_ps) else None
    for m in range(n_micro):
        if more is not None and m and m % n_first == 0:
            sink = _bd_boundary(more, xs, ys, state, sink, m)
            if _LB_MEASURING[0]:
                lb_r0 = (run, run_t)
                if _PIPE_ON[0]:
                    lb_stamps = {}
                    _lb_mark(lb_stamps, 0)
                else:
                    synchronize(xs[0].device)
                    lb_t0 = time.perf_counter()
        if (m % n_first if LB_PERSIST else m) >= (n_first if LB_PERSIST else n_micro) - _LB_NSKIP[0]:
            if sink is not None:
                sink.skip(m, xs[m].shape)
            continue
        half = _LB_HALF[0] and (m % n_first if LB_PERSIST else m) == (n_first if LB_PERSIST else n_micro) - _LB_NSKIP[0] - 1
        w = 0.5 if half else 1.0
        run += w
        run_t += LB_HALF_COST if half else 1.0
        if half:
            if state["bemb"] is not None and sink is None:
                raise RuntimeError("--lb half steps need the sharded table or no n-gram table")
            th = xs[m].shape[-1] // 2
            xm, ym = xs[m][:, :th].contiguous(), ys[m][:, :th].contiguous()
            loss = None
            bsink = sink.new(xm.shape) if sink is not None else None
            esink = eacc.new(xm.numel(), xm.device) if eacc is not None else None
            loss = model(xm, ym, doc_start=state["doc_start"][m][:, :th].contiguous(),
                         emb=state["emb_half"] if state["emb"] is not None else None,
                         bigram=tuple(t[:, :, :th].contiguous() for t in state["bigram"][m]) if state["bigram"] is not None else None,
                         bemb=None, bsink=bsink,
                         brows=sink.micro_rows(m, xs[m].shape)[:, :, :th].contiguous() if sharded else None,
                         **({"kacc": _kacc_inputs()} if _KACC_PARAMS is not None else {}),
                         **({"esink": esink} if esink is not None else {}))
        else:
            bsink = sink.new(xs[m].shape) if sink is not None else None
            esink = eacc.new(xs[m].numel(), xs[m].device) if eacc is not None else None
            loss = model(xs[m], ys[m], doc_start=state["doc_start"][m],
                         emb=state["emb"][m] if state["emb"] is not None else None,
                         bigram=state["bigram"][m] if state["bigram"] is not None else None,
                         bemb=state["bemb"][m] if (state["bemb"] is not None and sink is None) else None,
                         bsink=bsink, brows=sink.micro_rows(m, xs[m].shape) if sharded else None,
                         **({"kacc": _kacc_inputs()} if _KACC_PARAMS is not None else {}),
                         **({"esink": esink} if esink is not None else {}))
        _tt("fwd", m)
        ld = loss.detach() * w if half else loss.detach()
        loss_sum = ld if loss_sum is None else loss_sum + ld
        gpt = getattr(model, "module", model)
        sh = getattr(gpt, "_shsum", None)
        if sh is not None:
            gpt._shsum = None
            if SEED_SCALE:
                _shsum_backward(loss, sh, _seed(_LB_SCALE[0] * w / n_micro, loss))
            else:
                _shsum_backward(loss * (_LB_SCALE[0] * w / n_micro), sh)
        else:
            if SHSUM and xs[m].device.type in _SHSUM_DEVICES:
                raise RuntimeError("--shsum: the forward left no leaves (a wrapped model?)")
            if SEED_SCALE:
                loss.backward(_seed(_LB_SCALE[0] * w / n_micro, loss))
            else:
                (loss * (_LB_SCALE[0] * w / n_micro)).backward()
        _tt("bwd", m)
        if eacc is not None:
            eacc.add(esink.grad, state["emb_half"] if half else state["emb"][m])
            esink = None
        if sink is not None:
            if half:
                sink.add_half(bsink, m, xs[m].shape)
            else:
                sink.add(bsink, m, state)
        _tt("sink", m)
        if MICRO_FREE:
            loss = sh = bsink = None
        if s1 is not None:
            s1.step(sacc)
            _tt("sacc", m)
        elif sacc_ps:
            pa, pf = [], []
            for i, p in enumerate(sacc_ps):
                g = p.grad
                if g is None:
                    continue
                if sacc[i] is None:
                    sacc[i] = g
                else:
                    pa.append(sacc[i])
                    pf.append(g)
                p.grad = None
            if pa:
                _ACCUMULATE(pa, pf)
        if fast_accum:
            fresh = [p.grad for p in train_params]
            if acc is None:
                acc = fresh
            else:
                _ACCUMULATE(acc, fresh)
            for p in train_params:
                p.grad = None
    if s1 is not None:
        s1.finish(sacc)
    if _LB_MEASURING[0]:
        if _PIPE_ON[0]:
            _lb_mark(lb_stamps, 1)
            _LB_EVTS.append((lb_stamps, run_t - lb_r0[1] if LB_F3 else run - lb_r0[0]))
        else:
            synchronize(xs[0].device)
            _LB_TIMES.append((time.perf_counter() - lb_t0) / (run_t - lb_r0[1] if LB_F3 else run - lb_r0[0]))
    if _KACC_PARAMS is not None:
        _kacc_finish()
    if eacc is not None:
        eacc.finish()
    if _BLOCK_ACC is not None:
        _BLOCK_ACC.finish()
    if acc is not None:
        for p, g in zip(train_params, acc):
            p.grad = g
    for p, g in zip(sacc_ps, sacc):
        if g is not None:
            p.grad = g
    if sink is not None:
        sink.finish()
    return loss_sum / _tail_s(run, loss_sum)
def _lb_plan(times, n_micro, cycle, cur):
    W, M = len(times), n_micro
    G = LB_CHIP if W % LB_CHIP == 0 else 1
    chips = W // G
    t = [sum(times[c * G:(c + 1) * G]) / G for c in range(chips)]
    smax = 2 * max(1, M // 4)
    def ct(c, s_):
        return (M - s_ // 2 - (s_ % 2) * (1 - LB_HALF_COST)) * t[c] if LB_F3 else (M - s_ / 2) * t[c]
    rest = max(0.0, cycle - max(ct(c, cur[c]) for c in range(chips)))
    def rate(sk):
        return (W * M - G * sum(sk) / 2) / (max(ct(c, sk[c]) for c in range(chips)) + rest)
    sk = [0] * chips
    best, best_rate = list(sk), rate(sk)
    for _ in range(chips * smax):
        c = max(range(chips), key=lambda c: ct(c, sk[c]))
        if sk[c] >= smax:
            break
        sk[c] += 1
        r_ = rate(sk)
        if r_ > best_rate:
            best, best_rate = list(sk), r_
    return best, best_rate, rate(cur), t
def _lb_move(plan, cur) -> str:
    if any(cur) and not any(plan):
        return "to {}"
    lo = any(p < c for p, c in zip(plan, cur))
    hi = any(p > c for p, c in zip(plan, cur))
    return "swap" if lo and hi else ("add" if hi else "removal")
def _lb_guard_decide(plan, cur, plan_rate, cur_rate, k, last_add, add_k):
    if plan == cur or not plan_rate > cur_rate * (1 + LB_HYST):
        return False, ""
    if any(cur) and not any(plan):
        if plan_rate < cur_rate * (1 + LB_HYST_EMPTY):
            return False, f"{plan_rate / cur_rate - 1:+.1%} < +{LB_HYST_EMPTY:.0%}"
        if k - last_add < LB_DWELL:
            return False, f"{k - last_add} steps since the last add < {LB_DWELL}"
        return True, ""
    lowered = [c for c in range(len(plan)) if plan[c] < cur[c]]
    if lowered and any(plan[c] > cur[c] for c in range(len(plan))):
        young = [c for c in lowered if k - add_k[c] < LB_DWELL]
        if young:
            return False, f"lowers chips {young} {min(k - add_k[c] for c in young)} steps after their add < {LB_DWELL}"
    return True, ""
def _lb_plan_sig(skips, n_chips):
    full = tuple(int(v) for v in skips) if skips else (0,) * n_chips
    h = zlib.crc32(repr((full, _LB_SCALE[0], _LB_FRAC[0]) + _lbt_sig()).encode()) & 0x3FFFFFFF
    return h, int(round(_LB_SCALE[0] * 1e9))
def build_config(args, bos_id: int, n_special: int, vocab_size: int) -> GPTConfig:
    ve_layers = tuple(range(1, args.n_layer, 2)) if args.ve_layers == "odd" else tuple(int(s) for s in args.ve_layers.split(",") if s)
    trigram, orders, buckets = ngram_table_args(args)
    return GPTConfig(
        sequence_len=args.seq_len, vocab_size=vocab_size, n_layer=args.n_layer, n_head=args.n_head,
        n_kv_head=args.n_kv_head, n_embd=args.n_embd, ffn_hidden=args.ffn_hidden, bos_id=bos_id,
        n_special=n_special if args.mask_special else 0, softcap=args.softcap, key_offset=args.key_offset,
        smear=not args.no_smear, ve_layers=ve_layers, ve_tables=args.ve_tables,
        cache_layer=-1 if args.no_cache3 else (args.n_layer // 2 if args.cache_layer < 0 else args.cache_layer),
        cache3_fresh_from=args.cache3_fresh_from,
        bigram_buckets=args.bigram_buckets, bigram_dim=args.bigram_dim, trigram=trigram,
        ngram_orders=orders, ngram_buckets=buckets,
        bigram_layers=tuple(int(s) for s in args.bigram_layers.split(",") if s) if args.bigram_layers else ((1, 5) if args.engram else ()),
        engram=args.engram,
        engram_ctx_gate=getattr(args, "engram_ctx_gate", "off"),
        fp8_mlp=bool(getattr(args, "fp8_mlp", False)),
        bigram_last=args.bigram_last,
        ngram_head=args.ngram_head or args.ngram_head_only,
        ngram_head_only=args.ngram_head_only,
        ngram_canon=args.ngram_canon,
        doc_mask=args.doc_mask,
        attn_gate=args.attn_gate,
        attn_gate_resid=args.attn_gate and args.attn_gate_resid,
        value_residual=args.value_residual,
        attn_window=max(0, args.attn_window), attn_full_every=args.attn_full_every if args.attn_window > 0 else 0,
        backout=S2["backout"], rmsnorm_gain=S2["rmsgain"],
    )
def special_token_count(vocab_size: int) -> int:
    zero = (get_token_bytes("cpu") == 0).nonzero().flatten().tolist()
    n = len(zero)
    if zero != list(range(vocab_size - n, vocab_size)):
        raise RuntimeError(f"zero-byte tokens are not the trailing ids: {zero[:12]}")
    return n
def main() -> None:
    global COMPUTE_DTYPE, MATRIX_LR, EMBEDDING_LR, UNEMBEDDING_LR, WEIGHT_DECAY, WARMUP_STEPS, BIGRAM_WD, BIGRAM_LR_MULT
    global ATTN_GATE_LR, ATTN_GATE_FUSED, VALUE_RESIDUAL_LR, TRAIN_SHARDS, SEED_SCALE, _BLOCK_ACC, COALESCE_OPT, MLP_PK, ATTN_PRO, _AP_HEADS, _AP_KEY_OFFSET, KACC, _KACC_PARAMS, STAGE_SC, PIPE, FAST_SAVE, LB, LB_EVERY, LB_MEASURE, SHSUM, E1_FEED_ARENA, E1_SCALAR_ARENA, E1_SMALL_AR, E1_TABLE_USED
    global LB_GUARD, LB_F3, EMB_ACC
    global _M1_ON, M1_COALESCE_ADAMW, M1_RS_BF16
    global MICRO_FREE, F8_OWN, TABLE_XCHUNK
    global _KW_NKL_B, ATTN_CORE2, ATTN_CORE2_FV, ATTN_CORE2_BV
    global TABLE_XALIAS, ENGRAM_MUON_REPLICATED, ENGRAM_LOWMEM, ENGRAM_CTX_GATE_LR
    global SPAN_LM
    global P1_LONGFIX
    global FP8_ATTN, FP8_ATTN_FWD, FP8_ATTN_OUT
    global FP8_MLP
    global HEAD_HX, HEAD_FP8, LMCE, LMCE_FWD8, LMCE_DW, LMCE_KACC
    global TABLE_Q8_STORE
    global M2_SIDE_PROC
    global M2_ANS_W, M2_ANS_RENORM
    global M2_ANS_TOKSPLIT
    global TAIL_NICE
    global TAIL_UPD
    global TAIL_SCAL
    global TAIL_PADS
    global TAIL_KACC
    global FP8_DW
    global NORM_FUSE_ATTN
    global NORM_FUSE_MLP
    global ADAMW_RS_BF16, SMALL_FLAT, MUON_FLAT_CAT, TABLE_SUMS_USED, TABLE_SR_FAST
    parser = argparse.ArgumentParser(description="Neuron Competition Round 2 training")
    parser.add_argument("--device-type", type=str, default="")
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--n-layer", type=int, default=N_LAYER)
    parser.add_argument("--n-embd", type=int, default=N_EMBD)
    parser.add_argument("--n-head", type=int, default=N_HEAD)
    parser.add_argument("--n-kv-head", type=int, default=N_KV_HEAD)
    parser.add_argument("--ffn-hidden", type=int, default=FFN_HIDDEN)
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--device-batch-size", type=int, default=DEVICE_BATCH_SIZE)
    parser.add_argument("--total-batch-size", type=int, default=TOTAL_BATCH_SIZE)
    parser.add_argument("--data-mode", choices=("p1", "bestfit"), default="p1")
    parser.add_argument("--tilt-qa-mix", type=float, default=S4C_MIX,
                        help="")
    parser.add_argument("--tilt-edu-mix", type=float, default=S4E_MIX,
                        help="")
    parser.add_argument("--tilt-pqa-mix", type=float, default=S4P_MIX,
                        help="")
    parser.add_argument("--m2-mix", type=float, default=M2_MIX,
                        help="")
    parser.add_argument("--m2-from", type=float, default=M2_FROM,
                        help="")
    parser.add_argument("--m2-kinds", type=str, default=M2_KINDS,
                        help="")
    parser.add_argument("--m2-ip-keep-ex", action=argparse.BooleanOptionalAction, default=M2_IP_KEEPEX,
                        help="")
    parser.add_argument("--m2-hard", type=float, default=M2_HARD,
                        help="")
    parser.add_argument("--m2-hard-from", type=float, default=M2_HARD_FROM,
                        help="")
    parser.add_argument("--m2-inplace", type=float, default=M2_INPLACE,
                        help="")
    parser.add_argument("--m2-k10", type=float, default=M2_K10,
                        help="")
    parser.add_argument("--m2-mask", action=argparse.BooleanOptionalAction, default=M2_MASK,
                        help="")
    parser.add_argument("--m2-ans-w", type=float, default=M2_ANS_W,
                        help="")
    parser.add_argument("--m2-ans-renorm", action=argparse.BooleanOptionalAction, default=M2_ANS_RENORM,
                        help="")
    parser.add_argument("--m2-ans-toksplit", action=argparse.BooleanOptionalAction, default=M2_ANS_TOKSPLIT,
                        help="")
    parser.add_argument("--tilt-scorer", choices=("none", "ngram", "qa", "edu", "pqa", "selfloss"), default=S4_TILT["scorer"],
                        help="")
    parser.add_argument("--tilt-band", choices=tuple(S4_BANDS), default=S4_TILT["band"],
                        help="")
    parser.add_argument("--tilt-fit-end", type=float, default=S4_TILT["fit_end"],
                        help="")
    parser.add_argument("--tilt-from", type=float, default=None,
                        help="")
    parser.add_argument("--tilt-calib-min", type=int, default=S4_CALIB_MIN,
                        help="")
    parser.add_argument("--pack-horizon", type=int, default=PACK_HORIZON)
    parser.add_argument("--p1-longfix", action=argparse.BooleanOptionalAction, default=P1_LONGFIX,
                        help="")
    parser.add_argument("--softcap", type=float, default=LOGIT_SOFTCAP)
    parser.add_argument("--key-offset", type=int, default=32)
    parser.add_argument("--no-smear", action="store_true")
    parser.add_argument("--ve-layers", type=str, default=VE_LAYERS, help="")
    parser.add_argument("--ve-tables", type=int, default=12)
    parser.add_argument("--no-cache3", action="store_true")
    parser.add_argument("--cache-layer", type=int, default=-1, help="")
    parser.add_argument("--cache3-fresh-from", type=int, default=CACHE3_FRESH_FROM,
                        help="")
    parser.add_argument("--bigram-buckets", type=int, default=BIGRAM_BUCKETS, help="")
    parser.add_argument("--bigram-dim", type=int, default=BIGRAM_DIM)
    parser.add_argument("--no-trigram", action="store_true")
    parser.add_argument("--ngram-orders", type=str, default=NGRAM_ORDERS,
                        help="")
    parser.add_argument("--ngram-buckets", type=str, default=NGRAM_BUCKETS,
                        help="")
    parser.add_argument("--bigram-layers", type=str, default=BIGRAM_LAYERS, help="")
    parser.add_argument("--bigram-last", action=argparse.BooleanOptionalAction, default=BIGRAM_LAST,
                        help="")
    parser.add_argument("--engram-muon-replicated", action=argparse.BooleanOptionalAction, default=ENGRAM_MUON_REPLICATED,
                        help="")
    parser.add_argument("--engram-lowmem", action=argparse.BooleanOptionalAction, default=ENGRAM_LOWMEM,
                        help="")
    parser.add_argument("--table-a2a", action=argparse.BooleanOptionalAction, default=TABLE_A2A,
                        help="")
    parser.add_argument("--table-a2a-factor", type=float, default=TABLE_A2A_FACTOR,
                        help="")
    global ROUTE_A2A
    parser.add_argument("--table-a2a-max", type=float, default=TABLE_A2A_MAX,
                        help="")
    parser.add_argument("--route-a2a", action=argparse.BooleanOptionalAction, default=ROUTE_A2A,
                        help="")
    parser.add_argument("--engram-ctx-gate", choices=("off", "ctx", "static"), default=ENGRAM_CTX_GATE,
                        help="")
    parser.add_argument("--engram-ctx-gate-lr", type=float, default=ENGRAM_CTX_GATE_LR,
                        help="")
    parser.add_argument("--table-xalias", action=argparse.BooleanOptionalAction, default=TABLE_XALIAS,
                        help="")
    parser.add_argument("--engram", action=argparse.BooleanOptionalAction, default=ENGRAM,
                        help="")
    parser.add_argument("--ngram-head", action=argparse.BooleanOptionalAction, default=NGRAM_HEAD,
                        help="")
    parser.add_argument("--ngram-head-only", action=argparse.BooleanOptionalAction, default=NGRAM_HEAD_ONLY,
                        help="")
    parser.add_argument("--ngram-canon", action=argparse.BooleanOptionalAction, default=NGRAM_CANON,
                        help="")
    parser.add_argument("--bigram-wd", type=float, default=BIGRAM_WD)
    parser.add_argument("--bigram-lr-mult", type=float, default=BIGRAM_LR_MULT)
    parser.add_argument("--shard-table", action=argparse.BooleanOptionalAction, default=SHARD_TABLE,
                        help="")
    parser.add_argument("--host-table", action=argparse.BooleanOptionalAction, default=HOST_TABLE,
                        help="")
    parser.add_argument("--shared-table", action=argparse.BooleanOptionalAction, default=SHARED_TABLE,
                        help="")
    parser.add_argument("--host-threads", type=int, default=0, help="")
    parser.add_argument("--table-lowmem", action=argparse.BooleanOptionalAction, default=TABLE_LOWMEM,
                        help="")
    parser.add_argument("--table-bf16", action="store_true", default=TABLE_BF16,
                        help="")
    parser.add_argument("--table-lr", type=float, default=TABLE_LR,
                        help="")
    parser.add_argument("--table-beta2", type=float, default=TABLE_BETA2,
                        help="")
    parser.add_argument("--anneal-to-stop", action=argparse.BooleanOptionalAction, default=ANNEAL_TO_STOP,
                        help="")
    parser.add_argument("--train-shards", type=int, default=TRAIN_SHARDS,
                        help="")
    parser.add_argument("--seq-len-schedule", type=str, default=SEQ_LEN_SCHEDULE,
                        help="")
    parser.add_argument("--doc-mask", action=argparse.BooleanOptionalAction, default=DOC_MASK,
                        help="")
    parser.add_argument("--attn-gate", action=argparse.BooleanOptionalAction, default=ATTN_GATE,
                        help="")
    parser.add_argument("--attn-gate-resid", action=argparse.BooleanOptionalAction, default=ATTN_GATE_RESID,
                        help="")
    parser.add_argument("--attn-gate-lr", type=float, default=ATTN_GATE_LR,
                        help="")
    parser.add_argument("--attn-gate-fused", action=argparse.BooleanOptionalAction, default=ATTN_GATE_FUSED, help="")
    parser.add_argument("--value-residual", action=argparse.BooleanOptionalAction, default=VALUE_RESIDUAL,
                        help="")
    parser.add_argument("--value-residual-lr", type=float, default=VALUE_RESIDUAL_LR, help="")
    parser.add_argument("--attn-window", type=int, default=ATTN_WINDOW,
                        help="")
    parser.add_argument("--attn-full-every", type=int, default=ATTN_FULL_EVERY,
                        help="")
    parser.add_argument("--mask-special", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--matrix-lr", type=float, default=MATRIX_LR)
    parser.add_argument("--embedding-lr", type=float, default=EMBEDDING_LR)
    parser.add_argument("--unembedding-lr", type=float, default=UNEMBEDDING_LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument("--momentum-final", type=float, default=MOMENTUM_FINAL, help="")
    parser.add_argument("--momentum-ramp", type=int, default=MOMENTUM_RAMP, help="")
    parser.add_argument("--momentum-end", type=float, default=-1.0,
                        help="")
    parser.add_argument("--ema-decay", type=float, default=EMA_DECAY,
                        help="")
    parser.add_argument("--ema-start", type=float, default=EMA_START, help="")
    parser.add_argument("--ema-every", type=int, default=EMA_EVERY, help="")
    parser.add_argument("--cooldown-fraction", type=float, default=COOLDOWN_FRACTION)
    parser.add_argument("--min-lr-multiplier", type=float, default=MIN_LR_MULTIPLIER)
    parser.add_argument("--batch-half-until", type=float, default=0.0, help="")
    parser.add_argument("--batch-double-after", type=float, default=BATCH_DOUBLE_AFTER,
                        help="")
    parser.add_argument("--batch-grow", type=str, default=BATCH_GROW,
                        help="")
    parser.add_argument("--no-kernels", action="store_true", help="")
    parser.add_argument("--fast-accum", action=argparse.BooleanOptionalAction, default=FAST_ACCUM,
                        help="")
    parser.add_argument("--seed-scale", action=argparse.BooleanOptionalAction, default=SEED_SCALE,
                        help="")
    parser.add_argument("--block-accum", action=argparse.BooleanOptionalAction, default=BLOCK_ACCUM,
                        help="")
    parser.add_argument("--coalesce-opt", action=argparse.BooleanOptionalAction, default=COALESCE_OPT,
                        help="")
    parser.add_argument("--attn-bwd-a18", action=argparse.BooleanOptionalAction, default=ATTN_BWD_A18,
                        help="")
    parser.add_argument("--attn-core2", action=argparse.BooleanOptionalAction, default=ATTN_CORE2,
                        help="")
    parser.add_argument("--attn-core2-fv", type=int, default=ATTN_CORE2_FV, help="")
    parser.add_argument("--attn-core2-bv", type=int, default=ATTN_CORE2_BV, help="")
    parser.add_argument("--attn-pro", action=argparse.BooleanOptionalAction, default=ATTN_PRO,
                        help="")
    parser.add_argument("--shsum", action=argparse.BooleanOptionalAction, default=SHSUM,
                        help="")
    parser.add_argument("--lb", action=argparse.BooleanOptionalAction, default=LB,
                        help="")
    parser.add_argument("--lb-every", type=int, default=LB_EVERY, help="")
    parser.add_argument("--lb-measure", type=int, default=LB_MEASURE, help="")
    parser.add_argument("--lb-guard", action=argparse.BooleanOptionalAction, default=LB_GUARD,
                        help="")
    parser.add_argument("--lb-f3", action=argparse.BooleanOptionalAction, default=LB_F3,
                        help="")
    parser.add_argument("--zero1-masters", action=argparse.BooleanOptionalAction, default=ZERO1_MASTERS,
                        help="")
    parser.add_argument("--m1-coalesce-adamw", action=argparse.BooleanOptionalAction, default=M1_COALESCE_ADAMW,
                        help="")
    parser.add_argument("--m1-rs-bf16", action=argparse.BooleanOptionalAction, default=M1_RS_BF16,
                        help="")
    parser.add_argument("--save-prefault", action=argparse.BooleanOptionalAction, default=True,
                        help="")
    parser.add_argument("--save-prefault-lead", type=float, default=SAVE_PREFAULT_LEAD,
                        help="")
    parser.add_argument("--fast-save", action=argparse.BooleanOptionalAction, default=FAST_SAVE,
                        help="")
    parser.add_argument("--save-crc", action=argparse.BooleanOptionalAction, default=False,
                        help="")
    parser.add_argument("--pipe", action=argparse.BooleanOptionalAction, default=PIPE,
                        help="")
    parser.add_argument("--tail-trace", type=int, default=TAIL_TRACE,
                        help="")
    parser.add_argument("--tail-trace-from", type=int, default=TAIL_TRACE_FROM, help="")
    parser.add_argument("--feed-arena", action=argparse.BooleanOptionalAction, default=E1_FEED_ARENA,
                        help="")
    parser.add_argument("--scalar-arena", action=argparse.BooleanOptionalAction, default=E1_SCALAR_ARENA,
                        help="")
    parser.add_argument("--small-ar-merge", action=argparse.BooleanOptionalAction, default=E1_SMALL_AR,
                        help="")
    parser.add_argument("--emb-acc", action=argparse.BooleanOptionalAction, default=EMB_ACC,
                        help="")
    parser.add_argument("--adamw-rs-bf16", action=argparse.BooleanOptionalAction, default=ADAMW_RS_BF16,
                        help="")
    parser.add_argument("--small-flat", action=argparse.BooleanOptionalAction, default=SMALL_FLAT,
                        help="")
    parser.add_argument("--muon-flat-cat", action=argparse.BooleanOptionalAction, default=MUON_FLAT_CAT,
                        help="")
    parser.add_argument("--table-sums-used", action=argparse.BooleanOptionalAction, default=TABLE_SUMS_USED,
                        help="")
    parser.add_argument("--table-sr-fast", action=argparse.BooleanOptionalAction, default=TABLE_SR_FAST,
                        help="")
    parser.add_argument("--table-used-cap", action=argparse.BooleanOptionalAction, default=E1_TABLE_USED,
                        help="")
    parser.add_argument("--stage-scalars", action=argparse.BooleanOptionalAction, default=STAGE_SC,
                        help="")
    parser.add_argument("--micro-free", action=argparse.BooleanOptionalAction, default=MICRO_FREE,
                        help="")
    parser.add_argument("--f8-own", action=argparse.BooleanOptionalAction, default=F8_OWN,
                        help="")
    parser.add_argument("--table-xchunk", type=int, default=TABLE_XCHUNK,
                        help="")
    parser.add_argument("--no-table-xchunk", dest="table_xchunk", action="store_const", const=0,
                        help="")
    parser.add_argument("--kacc", action=argparse.BooleanOptionalAction, default=KACC,
                        help="")
    parser.add_argument("--mlp-pk", action=argparse.BooleanOptionalAction, default=MLP_PK,
                        help="")
    parser.add_argument("--fp8-attn", action=argparse.BooleanOptionalAction, default=FP8_ATTN,
                        help="")
    parser.add_argument("--fp8-attn-fwd", action=argparse.BooleanOptionalAction, default=FP8_ATTN_FWD,
                        help="")
    parser.add_argument("--fp8-attn-out", action=argparse.BooleanOptionalAction, default=FP8_ATTN_OUT,
                        help="")
    parser.add_argument("--head-hx", action=argparse.BooleanOptionalAction, default=HEAD_HX,
                        help="")
    parser.add_argument("--head-fp8", action=argparse.BooleanOptionalAction, default=HEAD_FP8,
                        help="")
    parser.add_argument("--lmce", action=argparse.BooleanOptionalAction, default=LMCE, help="")
    parser.add_argument("--lmce-parts", type=str, default=LMCE_PARTS, help="")
    parser.add_argument("--fp8-mlp", action=argparse.BooleanOptionalAction, default=FP8_MLP,
                        help="")
    parser.add_argument("--fp8-dw", action=argparse.BooleanOptionalAction, default=FP8_DW,
                        help="")
    parser.add_argument("--m2-side-proc", action=argparse.BooleanOptionalAction, default=M2_SIDE_PROC,
                        help="")
    parser.add_argument("--tail-nice", action=argparse.BooleanOptionalAction, default=TAIL_NICE, help="")
    parser.add_argument("--tail-upd", action=argparse.BooleanOptionalAction, default=TAIL_UPD, help="")
    parser.add_argument("--tail-scal", action=argparse.BooleanOptionalAction, default=TAIL_SCAL, help="")
    parser.add_argument("--tail-pads", action=argparse.BooleanOptionalAction, default=TAIL_PADS, help="")
    parser.add_argument("--tail-kacc", action=argparse.BooleanOptionalAction, default=TAIL_KACC, help="")
    parser.add_argument("--table-q8-store", action=argparse.BooleanOptionalAction, default=TABLE_Q8_STORE,
                        help="")
    parser.add_argument("--norm-fuse-attn", action=argparse.BooleanOptionalAction, default=NORM_FUSE_ATTN,
                        help="")
    parser.add_argument("--norm-fuse-mlp", action=argparse.BooleanOptionalAction, default=NORM_FUSE_MLP,
                        help="")
    parser.add_argument("--cc-flags", type=str, default="--distribution-strategy=llm-training", help="")
    parser.add_argument("--fwd-cc-flags", type=str, default="",
                        help="")
    parser.add_argument("--big-graph-opt", type=str, default="", help="")
    parser.add_argument("--min-cut", action="store_true", help="")
    parser.add_argument("--num-steps", type=int, default=0, help="")
    parser.add_argument("--max-train-seconds", type=float, default=float(os.environ.get("NEURON_COMPETITION_R2_MAX_TRAIN_SECONDS", TRAIN_TIME_BUDGET_SECONDS)))
    parser.add_argument("--checkpoint-reserve", type=float, default=CHECKPOINT_RESERVE_SECONDS)
    parser.add_argument("--out-dir", type=str, default=os.environ.get("NEURON_COMPETITION_R2_OUT_DIR", "out"))
    parser.add_argument("--eval-public", action=argparse.BooleanOptionalAction, default=os.environ.get("NEURON_COMPETITION_R2_EVAL_PUBLIC", "0") != "0")
    parser.add_argument("--eval-tokens", type=int, default=4 * 524288)
    parser.add_argument("--compile", action="store_true", default=os.environ.get("NEURON_COMPETITION_R2_COMPILE", "0") != "0")
    parser.add_argument("--compile-scope", choices=("blocks", "model"), default="blocks",
                        help="")
    parser.add_argument("--compile-only", action="store_true", help="")
    parser.add_argument("--s2", action="store_true", help="")
    parser.add_argument("--backout", action=argparse.BooleanOptionalAction, default=None,
                        help="")
    parser.add_argument("--muoneq", action=argparse.BooleanOptionalAction, default=None,
                        help="")
    parser.add_argument("--rmsnorm-gain", action=argparse.BooleanOptionalAction, default=None,
                        help="")
    parser.add_argument("--fit-temp", action=argparse.BooleanOptionalAction, default=None,
                        help="")
    parser.add_argument("--fit-temp-rows", type=int, default=FIT_TEMP_ROWS, help="")
    parser.add_argument("--fit-temp-budget", type=float, default=FIT_TEMP_BUDGET, help="")
    parser.add_argument("--fit-temp-reserve", type=float, default=FIT_TEMP_RESERVE, help="")
    parser.add_argument("--fit-temp-shard", type=int, default=-1,
                        help="")
    parser.add_argument("--fit-temp-threads", type=int, default=0, help="")
    parser.add_argument("--span-lm", action=argparse.BooleanOptionalAction, default=SPAN_LM,
                        help="")
    parser.add_argument("--span-lm-anchor", type=int, default=SPAN_LM_ANCHOR, help="")
    parser.add_argument("--span-lm-lbin16", action=argparse.BooleanOptionalAction, default=SPAN_LM_LBIN16,
                        help="")
    parser.add_argument("--span-lm-lbin12", action=argparse.BooleanOptionalAction, default=SPAN_LM_LBIN12,
                        help="")
    parser.add_argument("--span-lm-load", type=float, default=SPAN_LM_LOAD,
                        help="")
    parser.add_argument("--span-lm-compress", choices=("off", "lzma", "zlib"), default=SPAN_LM_COMPRESS,
                        help="")
    parser.add_argument("--span-lm-zblock", type=int, default=SPAN_LM_ZBLOCK, help="")
    parser.add_argument("--span-lm-zratio", type=float, default=SPAN_LM_ZRATIO,
                        help="")
    parser.add_argument("--span-lm-zthreads", type=int, default=SPAN_LM_ZTHREADS, help="")
    parser.add_argument("--span-lm-shards", type=int, default=SPAN_LM_SHARDS,
                        help="")
    parser.add_argument("--span-lm-dmax", type=int, default=SPAN_LM_DMAX,
                        help="")
    parser.add_argument("--span-lm-sample", type=int, default=SPAN_LM_SAMPLE, help="")
    parser.add_argument("--span-lm-repeat", type=int, default=SPAN_LM_REPEAT, help="")
    parser.add_argument("--span-lm-max-run", type=int, default=SPAN_LM_MAX_RUN, help="")
    parser.add_argument("--span-lm-gap-max", type=int, default=SPAN_LM_GAP_MAX, help="")
    parser.add_argument("--span-lm-rank", choices=("count", "fresh"), default=SPAN_LM_RANK,
                        help="")
    parser.add_argument("--span-lm-tap", action=argparse.BooleanOptionalAction, default=SPAN_LM_TAP,
                        help="")
    parser.add_argument("--span-lm-workers", type=int, default=SPAN_LM_WORKERS,
                        help="")
    parser.add_argument("--span-lm-g-min-shard", type=int, default=-1,
                        help="")
    parser.add_argument("--span-lm-g-gap", type=int, default=64,
                        help="")
    parser.add_argument("--span-lm-shm-gb", type=float, default=SPAN_LM_SHM_GB, help="")
    parser.add_argument("--span-lm-bytes", type=lambda v: int(float(v)), default=SPAN_LM_BYTES,
                        help="")
    parser.add_argument("--span-lm-post", type=float, default=SPAN_LM_POST,
                        help="")
    parser.add_argument("--span-lm-done-margin", type=float, default=SPAN_LM_DONE_MARGIN,
                        help="")
    parser.add_argument("--span-lm-fit-scan", type=int, default=SPAN_LM_FIT_SCAN, help="")
    parser.add_argument("--span-lm-fit-rows", type=int, default=SPAN_LM_FIT_ROWS, help="")
    parser.add_argument("--span-lm-fit", choices=("device", "cpu"), default=SPAN_LM_FIT,
                        help="")
    parser.add_argument("--span-lm-fit-updates", type=int, default=SPAN_LM_FIT_UPDATES,
                        help="")
    parser.add_argument("--span-lm-fit-positions", type=int, default=SPAN_LM_FIT_POSITIONS,
                        help="")
    parser.add_argument("--span-lm-fit-cpu-fallback", action=argparse.BooleanOptionalAction, default=True,
                        help="")
    parser.add_argument("--span-lm-fit-budget", type=float, default=SPAN_LM_FIT_BUDGET,
                        help="")
    parser.add_argument("--span-lm-fit-threads", type=int, default=0, help="")
    parser.add_argument("--span-lm-fit-bf16", action=argparse.BooleanOptionalAction, default=False,
                        help="")
    parser.add_argument("--span-lm-gloo-timeout", type=float, default=SPAN_LM_GLOO_TIMEOUT,
                        help="")
    parser.add_argument("--span-lm-gloo-bound", action=argparse.BooleanOptionalAction, default=SPAN_LM_GLOO_BOUND,
                        help="")
    parser.add_argument("--span-lm-fit-dump", default="",
                        help="")
    parser.add_argument("--span-lm-fit-min-n", type=int, default=SPAN_LM_FIT_MIN_N,
                        help="")
    parser.add_argument("--span-lm-gloo-wait", action=argparse.BooleanOptionalAction, default=True,
                        help="")
    parser.add_argument("--span-lm-wait", type=float, default=2.0,
                        help="")
    parser.add_argument("--span-lm-reserve", type=float, default=SPAN_LM_RESERVE,
                        help="")
    parser.add_argument("--span-lm-early-finish", action=argparse.BooleanOptionalAction, default=SPAN_LM_EARLY_FINISH,
                        help="")
    parser.add_argument("--span-lm-launch-step", type=int, default=SPAN_LM_LAUNCH_STEP,
                        help="")
    parser.add_argument("--span-lm-probe-start", type=float, default=SPAN_LM_PROBE_START,
                        help="")
    parser.add_argument("--span-lm-probe-every", type=float, default=SPAN_LM_PROBE_EVERY,
                        help="")
    parser.add_argument("--span-lm-max-slowdown", type=float, default=SPAN_LM_MAX_SLOW,
                        help="")
    parser.add_argument("--span-lm-fault", choices=("", "worker", "manager", "slow", "tap", "slowreduce", "devfit", "devfit0"),
                        default="", help="")
    args = parser.parse_args()
    if args.save_prefault_lead < 0:
        parser.error("--save-prefault-lead must be >= 0 (mk_storez_timing)")
    for key, name in (("backout", "backout"), ("muoneq", "muoneq"), ("rmsgain", "rmsnorm_gain"), ("fittemp", "fit_temp")):
        flag = getattr(args, name)
        S2[key] = bool(flag) if flag is not None else (S2[key] or args.s2)
        setattr(args, name, S2[key])
    MATRIX_LR, EMBEDDING_LR, UNEMBEDDING_LR = args.matrix_lr, args.embedding_lr, args.unembedding_lr
    WEIGHT_DECAY, WARMUP_STEPS = args.weight_decay, args.warmup_steps
    BIGRAM_WD, BIGRAM_LR_MULT = args.bigram_wd, args.bigram_lr_mult
    ATTN_GATE_LR = args.attn_gate_lr
    ATTN_GATE_FUSED = args.attn_gate_fused
    VALUE_RESIDUAL_LR = args.value_residual_lr
    TRAIN_SHARDS = args.train_shards
    P1_LONGFIX = args.p1_longfix
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"p1-longfix: {'on' if P1_LONGFIX else 'off'}", flush=True)
    SPAN_LM = args.span_lm
    MLP_PK = args.mlp_pk
    ATTN_PRO = args.attn_pro
    if args.attn_bwd_a18 and _KW_NKL_B_A18 is not None:
        _KW_NKL_B = _KW_NKL_B_A18
    if int(os.environ.get("RANK", "0")) == 0:
        print("attn-bwd-a18: " + ("on (attention backward: _a18_attention_bwd, the vendored A18 kernel in train.py)"
                                  if _KW_NKL_B_A18 is not None and _KW_NKL_B is _KW_NKL_B_A18 else
                                  "off (attention backward: nkilib's attention_bwd)" if HAS_NKI else "off (no NKI on this host)"),
              flush=True)
    ATTN_CORE2 = bool(args.attn_core2) and _KW_AC2F is not None
    ATTN_CORE2_FV, ATTN_CORE2_BV = int(args.attn_core2_fv), int(args.attn_core2_bv)
    if int(os.environ.get("RANK", "0")) == 0:
        print("attn-core2: " + (f"on (attention core: _ac2_fwd v{ATTN_CORE2_FV} / _ac2_bwd v{ATTN_CORE2_BV}, mk_attncore)"
                                if ATTN_CORE2 else "off"), flush=True)
    KACC = args.kacc
    MICRO_FREE = args.micro_free
    F8_OWN = args.f8_own
    TABLE_XCHUNK = args.table_xchunk
    ROUTE_A2A = args.route_a2a
    STAGE_SC = args.stage_scalars
    PIPE = args.pipe
    if args.tail_trace < 0 or (args.tail_trace and args.tail_trace_from < TRAIN_STARTUP_STEPS_EXCLUDED):
        parser.error(f"--tail-trace needs N >= 0 and --tail-trace-from >= {TRAIN_STARTUP_STEPS_EXCLUDED} (the pipelined steps)")
    E1_FEED_ARENA, E1_SCALAR_ARENA, E1_SMALL_AR = args.feed_arena, args.scalar_arena, args.small_ar_merge
    E1_TABLE_USED = args.table_used_cap
    ADAMW_RS_BF16, SMALL_FLAT, MUON_FLAT_CAT = args.adamw_rs_bf16, args.small_flat, args.muon_flat_cat
    TABLE_SUMS_USED, TABLE_SR_FAST = args.table_sums_used, args.table_sr_fast
    if int(os.environ.get("RANK", "0")) == 0 and (ADAMW_RS_BF16 or SMALL_FLAT or MUON_FLAT_CAT or TABLE_SUMS_USED or TABLE_SR_FAST):
        print(f"tail-wins: adamw-rs-bf16 {'on' if ADAMW_RS_BF16 else 'off'} | small-flat {'on' if SMALL_FLAT else 'off'} | "
              f"muon-flat-cat {'on' if MUON_FLAT_CAT else 'off'} | table-sums-used {'on' if TABLE_SUMS_USED else 'off'} | "
              f"table-sr-fast {'on' if TABLE_SR_FAST else 'off'} (the levers need --zero1-masters (B1: and "
              f"--m1-coalesce-adamw; B3 cat), the lowmem table (sums: and --table-used-cap; sr-fast: --table-bf16))", flush=True)
    EMB_ACC = args.emb_acc
    if E1_SCALAR_ARENA:
        STAGE_SC = True
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"idle-levers: feed-arena {'on' if E1_FEED_ARENA else 'off'} | scalar-arena {'on (stage-scalars on)' if E1_SCALAR_ARENA else 'off'} | "
              f"small-ar-merge {'on' if E1_SMALL_AR else 'off'} | table-used-cap {'on' if E1_TABLE_USED else 'off'} | "
              f"count {'on' if E1_COUNT else 'off'}", flush=True)
    FAST_SAVE = args.fast_save
    LB, LB_EVERY, LB_MEASURE = args.lb, args.lb_every, args.lb_measure
    if LB_EVERY < 2 * LB_MEASURE:
        raise ValueError("--lb-every must be at least twice --lb-measure")
    LB_GUARD, LB_F3 = args.lb_guard, args.lb_f3
    if LB_THERM:
        _lbt_bad = [n_ for n_, bad in (("--lb", not LB), ("--lb-guard", not LB_GUARD), ("no --lb-f3", LB_F3),
                                       ("LB_PERSIST off", bool(globals().get("LB_PERSIST", False)))) if bad]
        if _lbt_bad:
            _LBT["dead"], _LBT["why"], _LBT["told"] = True, "needs " + ", ".join(_lbt_bad), True
        print0(f"lb-therm: {'ON' if not _LBT['dead'] else 'OFF (' + _LBT['why'] + ')'} v2 (arm after {LBT_ARM_WIN} LB windows "
               f"with the slowest chip >= +{LBT_ON:.0%} over the median; integral control toward median x{1 + LBT_TOL:.3f}, KI "
               f"{LBT_KI} (x{LBT_UNW} below), <= {LBT_FMAX:.0%} per chip, <= {LBT_CAP:.1%} of all; checks every {LBT_VERIFY} "
               f"steps over {LBT_VWIN} (ratio of sums); per-chip efficacy after {LBT_EFF_WIN} windows; off for good on a "
               f"failed check or an lb-guard self-check revert)" + (f" TEST {LBT_TEST_FORCE}" if LBT_TEST_FORCE else ""))
    print0(f"lb-guard: {'on' if LB_GUARD else 'off'}" + (f" (non-empty -> {{}} >= +{LB_HYST_EMPTY:.0%} and {LB_DWELL} steps after "
           f"the last add, swaps a {LB_DWELL}-step dwell per lowered chip, cyc = median MAX-reduced cycle since the plan, "
           f"plan / scale self-check)" if LB_GUARD else "") + f" | lb-f3: {'on' if LB_F3 else 'off'}"
           + (f" (half micro-step {LB_HALF_COST})" if LB_F3 else "") + _lbp_banner(), flush=True)
    SHSUM = args.shsum
    TABLE_XALIAS, ENGRAM_MUON_REPLICATED = args.table_xalias, args.engram_muon_replicated
    ENGRAM_LOWMEM = args.engram_lowmem
    ENGRAM_CTX_GATE_LR = args.engram_ctx_gate_lr
    layers = [int(s) for s in args.bigram_layers.split(",") if s]
    if any(not 0 <= l < args.n_layer for l in layers) or len(set(layers)) != len(layers):
        parser.error(f"--bigram-layers needs distinct blocks in 0..{args.n_layer - 1} (got {args.bigram_layers!r})")
    if args.bigram_last and (args.engram or args.ngram_head_only):
        parser.error("--bigram-last places the scaled adds of narrow rows: not with --engram / --ngram-head-only")
    _AP_HEADS, _AP_KEY_OFFSET = (args.n_head, args.n_kv_head), args.key_offset
    if args.cc_flags:
        os.environ["NEURON_CC_FLAGS"] = " ".join(f for f in args.cc_flags.split(",") if f)
    if args.ema_decay and (not 0.0 < args.ema_decay < 1.0 or args.ema_every < 1 or not 0.0 <= args.ema_start <= 1.0):
        parser.error("--ema-decay needs 0 < decay < 1, --ema-every >= 1 and 0 <= --ema-start <= 1")
    if args.ngram_head_only:
        args.ngram_head = True
    if args.ngram_head and not args.bigram_buckets:
        parser.error("--ngram-head needs the n-gram table (--bigram-buckets > 0)")
    if args.ngram_head_only and args.engram:
        parser.error("--ngram-head-only keeps the rows out of the residual: no --engram")
    if args.engram_ctx_gate != "off" and not (args.engram and args.bigram_buckets):
        parser.error("--engram-ctx-gate gates the EngramMix rows: needs --engram and the n-gram table (--bigram-buckets > 0)")
    try:
        ngram_table_args(args)
    except ValueError as e:
        parser.error(str(e))
    if args.tilt_from is None:
        args.tilt_from = S4E_FROM if args.tilt_scorer == "edu" else S4P_FROM if args.tilt_scorer == "pqa" else S4_TILT["tilt_from"]
    if args.tilt_scorer == "selfloss":
        parser.error("--tilt-scorer selfloss (D3: documents chosen by the training model's own loss) requires the user's "
                     "approval and is not implemented in this build (round2/devtools/s4/NOTES)")
    if args.tilt_scorer == "ngram" and (args.data_mode != "p1" or args.tilt_calib_min < 1
                                        or not 0.0 < args.tilt_fit_end < args.tilt_from < 1.0):
        parser.error("--tilt-scorer ngram needs --data-mode p1, --tilt-calib-min >= 1 and 0 < --tilt-fit-end < --tilt-from < 1")
    if args.tilt_scorer == "qa" and (args.data_mode != "p1" or not 0.0 < args.tilt_from < 1.0
                                     or not 0.0 < args.tilt_qa_mix < 1.0):
        parser.error("--tilt-scorer qa needs --data-mode p1, 0 < --tilt-from < 1 and 0 < --tilt-qa-mix < 1")
    if args.tilt_scorer == "edu" and (args.data_mode != "p1" or not 0.0 < args.tilt_from < 1.0
                                      or not 0.0 < args.tilt_edu_mix < 1.0):
        parser.error("--tilt-scorer edu needs --data-mode p1, 0 < --tilt-from < 1 and 0 < --tilt-edu-mix < 1")
    if (args.m2_mix > 0.0 or args.m2_inplace > 0.0) and (
            args.data_mode != "p1" or not 0.0 <= args.m2_mix < 1.0 or not 0.0 <= args.m2_from < 1.0
            or not 0.0 <= args.m2_hard <= 1.0 or not 0.0 <= args.m2_hard_from < 1.0 or not 0.0 <= args.m2_inplace <= 1.0
            or not 0.0 <= args.m2_k10 <= 1.0 or len(args.m2_kinds.split(",")) not in (10, 11, 12)
            or min(float(x) for x in args.m2_kinds.split(",")) < 0.0 or sum(float(x) for x in args.m2_kinds.split(",")) <= 0.0
            or (args.m2_inplace > 0.0 and args.tilt_scorer != "pqa")):
        parser.error("M2 needs --data-mode p1, 0 <= --m2-mix < 1, --m2-from / --m2-hard-from in [0, 1), --m2-hard / "
                     "--m2-inplace / --m2-k10 in [0, 1], ten to twelve (rp, en) --m2-kinds shares, and --tilt-scorer pqa for --m2-inplace")
    if args.tilt_scorer == "pqa" and (args.data_mode != "p1" or not 0.0 < args.tilt_from < 1.0
                                      or not 0.0 < args.tilt_pqa_mix < 1.0):
        parser.error("--tilt-scorer pqa needs --data-mode p1, 0 < --tilt-from < 1 and 0 < --tilt-pqa-mix < 1")
    if args.batch_double_after and (not 0.0 < args.batch_double_after < 1.0 or args.batch_half_until > 0):
        parser.error("--batch-double-after needs 0 < P < 1 and no --batch-half-until")
    if args.batch_double_after and args.shard_table and not (args.table_lowmem or args.host_table or args.shared_table):
        parser.error("--batch-double-after with --shard-table needs --table-lowmem or a host table: a double step updates the "
                     "first update's rows between its two updates (the dense device shard's AdamW runs in the optimizer step)")
    try:
        bg_sched = _bg_schedule(args.batch_grow, args.batch_double_after)
    except ValueError as e:
        parser.error(str(e))
    if args.batch_grow and (args.batch_half_until > 0 or (args.shard_table and not (args.table_lowmem or args.host_table
                                                                                       or args.shared_table))):
        parser.error("--batch-grow needs no --batch-half-until, and with --shard-table --table-lowmem or a host table (an "
                     "update's rows are updated between a step's updates)")
    if args.batch_grow and args.batch_double_after:
        print0(f"batch-grow: --batch-grow {args.batch_grow!r} replaces --batch-double-after {args.batch_double_after}")
    checkpoint_path = Path(args.out_dir) / "final.pt"
    if not args.compile_only and checkpoint_path.exists():
        parser.error(f"refusing to overwrite {checkpoint_path}; use a new --out-dir")
    device_type = detect_device_type(args.device_type)
    ddp, rank, world_size, device = init_runtime(device_type, args.seed)
    if device.type == "neuron":
        if args.min_cut:
            install_min_cut_partition()
        if args.fwd_cc_flags or args.big_graph_opt:
            install_graph_cc_flags(os.environ.get("NEURON_CC_FLAGS", ""), " ".join(f for f in args.fwd_cc_flags.split(",") if f),
                                   args.big_graph_opt)
    COMPUTE_DTYPE = compute_dtype_for(device)
    use_kernels = device.type == "neuron" and HAS_NKI and not args.no_kernels
    if not use_kernels:
        for f in KERNELS.__dataclass_fields__:
            setattr(KERNELS, f, False)
    print0(f"device={device} dtype={COMPUTE_DTYPE} world_size={world_size} kernels={asdict(KERNELS)}")
    FP8_ATTN = bool(args.fp8_attn)
    FP8_ATTN_FWD = bool(args.fp8_attn_fwd)
    FP8_ATTN_OUT = bool(args.fp8_attn_out)
    if FP8_ATTN and not (ATTN_PRO and use_kernels):
        parser.error("--fp8-attn needs the Neuron attention-prologue kernel path (--attn-pro with the kernels on)")
    if FP8_ATTN:
        _kw8 = _AP_HEADS[1] * (args.n_embd // _AP_HEADS[0])
        _fw8 = (f"q / k / v projections x [Wq; Wk; Wv]^T (_k_attn_pro_fwd_f8, K / V width {_kw8} in {_kw8 // 512} chunk(s) of 512 "
                "columns) and its ") if FP8_ATTN_FWD else "(--no-fp8-attn-fwd: the forward projections stay BF16) "
        print0(f"fp8-attn: on: the attention prologue's {_fw8}input gradient dqkv [Wq; Wk; Wv] (_k_mm_nn_f8a) in FP8 (E4M3 x "
               "E4M3, double_row, FP32 accumulation; weights: one scale per matrix, packed before each update; x (an RMSNorm "
               "output): the static scale 224 / (1.02 sqrt(C)); dqkv: one scale per group of up to 1024 tokens, computed in the "
               "kernel); " + ("the output projection y = o Wp^T and (dy Wp)^T in FP8 too (_k_attn_epi_fwd_f8a / _k_attn_epi_bwd_f8a, "
               "o / dy one scale per block of up to 1024 / 512 tokens); " if FP8_ATTN_OUT else "the output projection BF16 "
               "(--no-fp8-attn-out); ") + "the VE gate, the elementwise "
               "backward, the weight gradients (BF16 matmuls, FP32 sums) and the attention core unchanged; "
               "evaluation runs the BF16 path")
    FP8_MLP = bool(args.fp8_mlp)
    HEAD_HX = bool(args.head_hx)
    HEAD_FP8 = bool(args.head_fp8) and HEAD_HX
    LMCE = bool(args.lmce) and HEAD_HX
    LMCE_FWD8 = LMCE and "fwd8" in args.lmce_parts.split(",")
    LMCE_DW = LMCE and "dw" in args.lmce_parts.split(",")
    LMCE_KACC = LMCE and "kacc" in args.lmce_parts.split(",")
    print0(f"lmce: {'on' if LMCE else 'off'}" + (f" (head forward logits in E4M3: {LMCE_FWD8}; dW kernel th^2 on the "
           f"Scalar Engine: {LMCE_DW}; lm_head gradient sum in the dW kernel: {LMCE_KACC}; training only, the eval head is unchanged)" if LMCE else ""))
    print0(f"head-hx: {'on: the CE gradient pass in the backward kernels (_k_hx_fwd / _k_hx_dw / _k_hx_dx)' if HEAD_HX else 'off'}"
           f"{'; head-fp8: on: dx = G W in E4M3 (_k_hx_dx8)' if HEAD_FP8 else ''}")
    if FP8_MLP and not (MLP_PK and KERNELS.mlp):
        parser.error("--fp8-mlp needs the Neuron MLP kernel path (--mlp-pk with the kernels on)")
    FP8_DW = bool(args.fp8_dw)
    M2_SIDE_PROC = bool(args.m2_side_proc)
    TAIL_NICE = bool(args.tail_nice)
    print0("tail-nice: " + ("on (M2 side process at nice 19; the pipelined step wait blocks on Event.synchronize)" if TAIL_NICE
                            else "off"))
    TAIL_UPD = bool(args.tail_upd)
    print0("tail-upd: " + ("on (table fetch rows rebound to the gather output; sums zeroed in one graph)" if TAIL_UPD else "off"))
    TAIL_SCAL = bool(args.tail_scal)
    print0("tail-scal: " + ("on (the tail's scalar operands are cached device tensors: no per-op host->device upload)" if TAIL_SCAL
                            else "off"))
    TAIL_PADS = bool(args.tail_pads)
    print0("tail-pads: " + ("on (Muon pad zeroing in one kernel; BF16 -> FP32 cast + exact 1 / W scale in one graph)" if TAIL_PADS
                            else "off"))
    TAIL_KACC = bool(args.tail_kacc)
    print0("tail-kacc: " + ("on (the 24 value-embedding gate gradient slices in one compiled graph per update)" if TAIL_KACC
                            else "off"))
    print0("m2-side-proc: " + ("on: M2's side reading and extraction run in one spawned process per rank" if M2_SIDE_PROC else "off"))
    M2_ANS_W, M2_ANS_RENORM = float(args.m2_ans_w), bool(args.m2_ans_renorm)
    if not 0.0 < M2_ANS_W < float("inf") or (M2_ANS_W != 1.0 and args.m2_mask):
        parser.error("--m2-ans-w needs a finite weight > 0 and cannot be combined with --m2-mask")
    print0(f"answ: w={M2_ANS_W}, renorm={M2_ANS_RENORM} (" + ((f"loss weight {M2_ANS_W} on the answer tokens of M2 rows (the M2_MASK "
           f"answer spans, TM15's own tokens), 1 on every other counted token; " + ("per micro-batch sum(w l) / sum(w): mean weight 1"
           if M2_ANS_RENORM else "sum(w l) / count: not renormalized")) if M2_ANS_W != 1.0 else "off: every counted token weighs 1")
           + ")")
    M2_ANS_TOKSPLIT = bool(args.m2_ans_toksplit)
    print0("atok: " + ("on: M2 rows are tokenized in segments cut at every answer-span end, so an answer's last token never merges "
                       "with the newline / next item after it (text unchanged, non-M2 documents untouched)" if M2_ANS_TOKSPLIT and
                       not args.m2_mask else "off" + (" (the mask's segment encoding already cuts there)" if args.m2_mask else "")))
    TABLE_Q8_STORE = bool(args.table_q8_store)
    print0("table-q8-store: " + ("on: final.pt keeps the n-gram table as int8 rows (row absmax / 127) + each row's FP32 scale in the "
                                 "row's last 4 bytes; the eval decodes the gathered rows" if TABLE_Q8_STORE else "off"))
    NORM_FUSE_ATTN = bool(args.norm_fuse_attn)
    if NORM_FUSE_ATTN:
        print0("norm-fuse-attn: the attention input's RMSNorm in the FP8 prologue kernel (_k_attn_pro_fwd_f8n: rstd and x rstd per "
               "token before the static-scale E4M3 quantization) and its backward in the FP8 input-gradient kernel's epilogue "
               "(_k_mm_nn_f8an); F.rms_norm's math (FP32, eps 2^-23, one rounding to BF16): "
               + ("on" if (FP8_ATTN and FP8_ATTN_FWD) else "inactive (needs --fp8-attn --fp8-attn-fwd)")
               + "; v2, device-checked 10-27")
    NORM_FUSE_MLP = bool(args.norm_fuse_mlp)
    if NORM_FUSE_MLP:
        print0("norm-fuse-mlp: the MLP input's RMSNorm (with --rmsnorm-gain's gain) in the FP8 MLP kernels (_k_mlp_fwd_f8n / "
               "_k_mlp_bwd_in_f8n, dL/dg from the kernel's column sums); _RmsGainFn / F.rms_norm's math (FP32, eps 2^-23, one "
               "rounding to BF16): " + ("on" if FP8_MLP else "inactive (needs --fp8-mlp)"))
    if args.attn_window < 0 or args.attn_full_every < 0:
        parser.error("--attn-window and --attn-full-every must be >= 0")
    if args.attn_window > 0 and ATTN_PRO and use_kernels and not (FP8_ATTN and FP8_ATTN_OUT):
        parser.error("--attn-window on the --attn-pro kernel path needs --fp8-attn --fp8-attn-out (the window runs through the "
                     "FP8 attention cores; _KAttnCore / _KAttnCoreM1 take none)")
    tokenizer = ensure_tokenizer(build_if_missing=False)
    vocab_size = tokenizer.get_vocab_size()
    config = build_config(args, tokenizer.get_bos_token_id(), special_token_count(vocab_size), vocab_size)
    if config.attn_gate and device.type == "neuron" and ATTN_PRO and use_kernels and not (
            ATTN_GATE_FUSED and FP8_ATTN and FP8_ATTN_FWD and FP8_ATTN_OUT and NORM_FUSE_ATTN and ATTN_CORE2
            and not config.attn_gate_resid and len(tuple(config.ve_layers)) == config.n_layer):
        parser.error("--attn-gate on the kernel path needs --attn-gate-fused, --fp8-attn(-fwd/-out), --norm-fuse-attn, --attn-core2, "
                     "VE in every layer and no --attn-gate-resid")
    print0(attn_gate_banner(config))
    if config.cache3_fresh_from >= 0:
        if not (0 <= config.cache_layer < config.cache3_fresh_from < config.n_layer):
            raise ValueError(f"--cache3-fresh-from {config.cache3_fresh_from} needs CACHE3 on and cache_layer < N < n_layer")
        print0(f"e1: cache3 fresh from block {config.cache3_fresh_from}: blocks {config.cache3_fresh_from}..{config.n_layer - 1} attend "
               f"from their own residual; blocks {config.cache_layer + 1}..{config.cache3_fresh_from - 1} read block {config.cache_layer}'s output")
    if config.attn_window:
        _wl = [attn_window_of(config, i) for i in range(config.n_layer)]
        print0(f"attn-window: {config.attn_window} keys (query i sees its document's keys j with i - W < j <= i) on layers "
               f"{[i for i, w in enumerate(_wl) if w]}, full attention on {[i for i, w in enumerate(_wl) if not w]} (a window >= "
               f"the row length is the full mask; FP8 cores: nkilib / A18 sliding_window, plain and eval paths: doc_mask)")
    print0(f"model_config={json.dumps({k: v for k, v in _swa_cfg(asdict(config)).items() if k != 'fp8_mlp' or v})}")
    if config.fp8_mlp:
        print0("fp8-mlp: on: the MLP's forward and input-gradient matmuls in FP8 (E4M3 x E4M3, double_row, FP32 accumulation; "
               "weights: one scale per matrix, packed before each update; x / a / dy / dh: one scale per block of up to 1024 "
               "tokens x 1536 or 1024 features, computed in the kernels); weight gradients BF16 matmuls with FP32 sums, FP32 "
               "masters and the optimizer unchanged; evaluation runs the BF16 path")
    if FP8_DW:
        nf_miss = "_KFusedReluSqMLPf8N" in globals() and "_KFusedReluSqMLPf8N" not in _F8DW_SITES
        print0(("fp8-dw: on: the MLP's weight gradients dW2 = dy^T a and dW1 = dh^T x in FP8 too (E4M3 x E4M3, double_row, FP32 "
                "PSUM sums, --kacc sums added in the kernel; one scale per 512 / 384-column block over all tokens, 224 / max |v| "
                "computed in the kernel; _k_mm_tn_f8 / _k_mm_tn_f8a where N <= %d tokens, else BF16)" % (128 * _F8DW_NT)
                + ("; NOT on the --norm-fuse-mlp path (mk_normfuse.py was applied after mk_f8dw.py)" if nf_miss else ""))
               if FP8_MLP else "fp8-dw: inactive (needs --fp8-mlp: the weight gradients stay BF16 matmuls)")
    if DW8_UPMAX:
        print0("dw8up: R2_DW8_UPMAX on: on the --norm-fuse-mlp path (_KFusedReluSqMLPf8N) the FP8 dW kernels take each block's "
               "max |v| from the kernels that wrote v (x, a: _k_mlp_fwd_f8n; dy, dh: _k_mlp_bwd_in_f8n), no amax pass of their "
               "own (bitwise the same scales)" + ("" if (FP8_MLP and FP8_DW) else "; inactive (needs --fp8-mlp --fp8-dw)")
               + (f"; DEBUG {DW8_UPMAX_DEBUG}: the old amax pass runs too, blocks whose max differs are counted (scale from the "
                  f"{'old amax' if DW8_UPMAX_DEBUG == 1 else 'exported max'}), rank 0 prints every {DW8_UPMAX_DEBUG_EVERY} steps"
                  if DW8_UPMAX_DEBUG else ""))
        if DW8_UPMAX_DEBUG and device.type == "neuron" and not _DW8UP_SINK:
            _DW8UP_SINK.append(torch.zeros(4, dtype=torch.float32, device=device, requires_grad=True))
    if config.bigram_buckets:
        at = ",".join(map(str, config.bigram_layers)) if config.bigram_layers else "every block"
        n_ch_ = len(ngram_orders(config))
        layout = (f"{n_ch_} x {config.bigram_buckets:,} rows" if not (config.ngram_orders or config.ngram_buckets) else
                  f"orders:buckets {' '.join(f'{n}:{b:,}' for n, b in zip(ngram_orders(config), ngram_buckets(config)))} "
                  f"= {ngram_rows(config):,} rows")
        print0(f"ngram table: {layout} x {config.bigram_dim} "
               + (f"| EngramMix at blocks {at} (d_mem {config.bigram_dim * n_ch_})" if config.engram else
                  f"| scaled adds at {at} into the {'last' if config.bigram_last else 'first'} {config.bigram_dim} channels")
               + f" | row update {'Adagrad' if args.table_beta2 >= 1.0 else f'RMSprop-style beta2 {args.table_beta2}'}"
               + f", lr {EMBEDDING_LR * (config.n_embd / 768) ** -0.5 * BIGRAM_LR_MULT:.4g} (x{BIGRAM_LR_MULT} mult)"
               + f" | exchange/all-gather aliased {TABLE_XALIAS}"
               + (f" | EngramMix lowmem backward {ENGRAM_LOWMEM}" if config.engram else ""))
    if config.engram_ctx_gate != "off":
        n_ch_ = len(ngram_orders(config))
        eg_lr_ = (ENGRAM_CTX_GATE_LR if ENGRAM_CTX_GATE_LR >= 0 else
                  0.04 if config.engram_ctx_gate == "static" else 0.04 * math.sqrt(VE_GATE_CHANNELS / config.n_embd))
        print0(f"eg4: engram ctx gate {config.engram_ctx_gate} at blocks {','.join(map(str, config.bigram_layers))}: each of the "
               f"{n_ch_} order components ({config.bigram_dim} dims) times "
               + ("1 + tanh(w_j . RMSNorm(x))" if config.engram_ctx_gate == "ctx" else "1 + tanh(s_j)")
               + f", zero init; {(len(config.bigram_layers) or config.n_layer) * n_ch_ * (config.n_embd if config.engram_ctx_gate == 'ctx' else 1):,} "
               f"parameters, AdamW lr {eg_lr_:.4g} betas (0.8, 0.95) wd 0, replicated")
    n_ch = len(ngram_orders(config))
    table_rows = None
    if args.host_threads > 0:
        torch.set_num_threads(args.host_threads)
    if args.shared_table:
        if int(os.environ.get("LOCAL_WORLD_SIZE", world_size)) != world_size:
            raise ValueError("--shared-table needs every rank on this machine")
        args.shard_table = args.host_table = True
    if args.shard_table:
        total_rows = ngram_rows(config)
        if not config.bigram_buckets or total_rows % world_size:
            raise ValueError(f"--shard-table needs n-gram table rows ({total_rows}) divisible by the world size {world_size}")
        if args.batch_half_until > 0 or args.eval_public:
            raise ValueError("--shard-table does not support --batch-half-until or --eval-public")
    elif args.host_table:
        raise ValueError("--host-table needs --shard-table")
    if args.shard_table:
        table_rows = total_rows // world_size
        args.checkpoint_reserve += total_rows * config.bigram_dim * 2 / (SAVE_RATE_FAST if args.fast_save else 250e6)
    if args.table_lowmem:
        if not args.shard_table or args.host_table or args.shared_table:
            parser.error("--table-lowmem needs --shard-table without --host-table / --shared-table (the host table has its own lazy AdamW)")
        if not 0.0 < args.table_beta2 <= 1.0:
            parser.error(f"--table-beta2 needs 0 < b2 <= 1 (got {args.table_beta2})")
        if BIGRAM_WD != 0.0:
            print0(f"--table-lowmem: n-gram table weight decay {BIGRAM_WD} set to 0 (a lazy row-wise update cannot decay the rows it does not touch)")
            BIGRAM_WD = args.bigram_wd = 0.0
    elif args.table_bf16 or args.table_lr >= 0 or args.table_beta2 != TABLE_BETA2:
        parser.error("--table-bf16, --table-lr and --table-beta2 need --table-lowmem")
    if S2["fittemp"]:
        args.checkpoint_reserve += args.fit_temp_reserve
    span_run = None
    if SPAN_LM:
        if args.data_mode != "p1":
            parser.error("--span-lm needs --data-mode p1 (its loader skips the reserved shard; the tap writes pack-horizon rows)")
        if not (2 <= args.span_lm_anchor <= 512 and args.span_lm_sample >= 1 and args.span_lm_repeat >= 2
                and 1 <= args.span_lm_gap_max <= 1023 and 0 <= args.span_lm_workers <= 64 and args.span_lm_max_run >= 0
                and args.span_lm_fit_updates >= 1 and args.span_lm_fit_positions >= 1
                and args.span_lm_gloo_timeout >= args.span_lm_wait + 60):
            parser.error("--span-lm: anchor 2..512, sample >= 1, repeat >= 2, gap-max 1..1023, workers 0..64, max-run >= 0, "
                         "fit-updates >= 1, fit-positions >= 1, gloo-timeout >= wait + 60 (ranks 1.. wait in a broadcast while "
                         "rank 0 waits for the store)")
        if args.span_lm_gloo_bound and _sl_gloo_timeout(args) < args.span_lm_wait + 3:
            parser.error(f"--span-lm-gloo-bound: the nominal device-fit gloo bound {_sl_gloo_timeout(args):.1f} s (--span-lm-reserve "
                         f"- {SPAN_LM_HARD_MARGIN:g} - 3) must be >= --span-lm-wait + 3 (ranks 1.. wait in the header broadcast while "
                         f"rank 0 waits for the store)")
        if not (0.25 <= args.span_lm_load <= 0.99 and 1 <= args.span_lm_dmax <= 1023):
            parser.error("--span-lm-load must be in [0.25, 0.99] and --span-lm-dmax in [1, 1023] (mk_store)")
        if (args.span_lm_load, args.span_lm_dmax, args.span_lm_anchor, args.span_lm_lbin16) != (0.8, 15, 16, False):
            print0(f"span-lm store levers (mk_store): anchor k {args.span_lm_anchor}, index load {args.span_lm_load} / dmax "
                   f"{args.span_lm_dmax} (selection {4 / args.span_lm_load:.3f} index bytes per anchor), length bins "
                   f"{list(span_lm_lbins(args))}; workers {args.span_lm_workers}, byte cap {args.span_lm_bytes:,} (unchanged)")
        print0(f"span-lm (mk_store123): tap {'on' if args.span_lm_tap else 'off'}, density ranking {SPAN_LM_DENSITY} "
               f"(c {span_density_c(args.span_lm_anchor, args.span_lm_sample, args.span_lm_load):.2f} gap tokens), phases_z "
               f"{SPAN_LM_PHASES_Z}, phase_min {SPAN_LM_PHASE_MIN}, reduce_safe {SPAN_LM_REDUCE_SAFE}")
        if args.span_lm_compress != "off" and not (4096 <= args.span_lm_zblock <= 1 << 20 and args.span_lm_zblock & (args.span_lm_zblock - 1) == 0
                                                     and args.span_lm_zratio >= 0 and args.span_lm_zthreads >= 1):
            parser.error("--span-lm-compress: --span-lm-zblock a power of two in [4096, 2^20], --span-lm-zratio >= 0, "
                         "--span-lm-zthreads >= 1 (mk_storez)")
        if args.span_lm_shards < 0:
            parser.error("--span-lm-shards must be >= 0 (mk_storez)")
        if args.span_lm_compress != "off" or args.span_lm_shards:
            print0(f"span-lm (mk_storez): store {args.span_lm_compress} (blocks of {args.span_lm_zblock} tokens, decoded on demand "
                   f"inside each lookup, index [block | tag | code] at load {args.span_lm_load} / dmax {args.span_lm_dmax}, select ratio "
                   f"{args.span_lm_zratio or _SPZ_ZRATIO.get(_SPZ_CODECS.get(args.span_lm_compress, 0), 0)}); G shards "
                   f"{'at most ' + str(args.span_lm_shards) if args.span_lm_shards else 'uncapped'}; workers {args.span_lm_workers}; "
                   f"byte cap {args.span_lm_bytes:,} on the compressed bytes")
        reserve0 = args.checkpoint_reserve
        args.checkpoint_reserve += args.span_lm_reserve
        _SL_RESERVE0[0] = reserve0
        if is_distributed():
            from datetime import timedelta
            _SL_GLOO[0] = dist.new_group(backend="gloo", timeout=timedelta(seconds=args.span_lm_gloo_timeout))
        _SL_RESERVED[0] = count_lm_reserved_shard()
        if _SL_RESERVED[0] < 0:
            raise RuntimeError("--span-lm: no training shard on disk to reserve")
        _SL_DIR[0] = span_lm_dir(args.out_dir, args.span_lm_shm_gb)
        if args.span_lm_tap:
            _SL_TAP[0] = SpanTap(_SL_DIR[0] / f"tap_r{rank:03d}.u16", args.pack_horizon, args.span_lm_fault == "tap")
        if rank == 0:
            stale = span_lm_clean_stale(_SL_DIR[0])
            span_run = SpanRun(args, _SL_DIR[0], _SL_RESERVED[0])
            span_run.info.update(stale_dirs_removed=stale, checkpoint_reserve=[round(reserve0, 2), args.span_lm_reserve])
        print0(f"span-lm: checkpoint reserve {args.checkpoint_reserve:.2f} s = {reserve0:.2f} + {args.span_lm_reserve:.0f} (span-lm), "
               f"reserved held-out shard {_SL_RESERVED[0]}, span dir {_SL_DIR[0]}, tap {'on' if args.span_lm_tap else 'off'}")
    model = GPT(config, table_rows=0 if (args.host_table or args.table_lowmem) else table_rows)
    model.init_weights()
    if config.ngram_canon:
        model.ngram_canon.copy_(ngram_canon_ids(tokenizer))
        print0(f"ngram_canon: {len(set(model.ngram_canon.tolist())):,} canonical ids of {config.vocab_size:,}")
    model.to(device)
    table_store = None
    if args.table_lowmem:
        table_store = ShardedTable.lowmem_store(table_rows, config.bigram_dim, args.table_bf16, device)
        model.bigram_embed.weight = nn.Parameter(table_store[:table_rows])
        model.table_sparse = True
    num_params = sum(p.numel() for n, p in model.named_parameters() if n != "bigram_embed.weight")
    num_params += ngram_rows(config) * config.bigram_dim if config.bigram_buckets else 0
    print0(f"num_params={num_params:,} flops_per_token={model.estimate_flops():e}")
    if model.d_mem:
        c_head = config.n_embd + model.d_mem
        print0(f"ngram head: lm_head reads {config.n_embd} + {model.d_mem} features (the {n_ch} channel row(s) of each "
               f"token{', head only: no residual injection' if config.ngram_head_only else ' and the residual as before'}), "
               f"head_lambda 1.0, the n-gram columns {'normal(0.001)' if config.ngram_head_only else 'zero'} at init"
               + (f"; fused head kernel at C={c_head}, its backward: NKI for the first {c_head // 512 * 512} columns, "
                  f"XLA matmuls for the last {c_head - c_head // 512 * 512}" if KERNELS.head and c_head % 512 else ""))
    orig_model = model
    curriculum = None
    if args.seq_len_schedule:
        curriculum = SeqLenSchedule(args.seq_len_schedule, args.seq_len, args.device_batch_size, args.pack_horizon,
                                    multiple=128 if use_kernels else 1)
    if args.compile:
        backend = "neuron" if device.type == "neuron" else "inductor"
        if args.compile_scope == "model":
            model = torch.compile(model, backend=backend, dynamic=False)
        else:
            orig_model.compile_parts(backend, n_shapes=1 if curriculum is None else len(curriculum.phases))
    micro_tokens = args.device_batch_size * args.seq_len * world_size
    if args.total_batch_size % micro_tokens:
        raise ValueError(f"total batch {args.total_batch_size} must be a multiple of micro tokens {micro_tokens}")
    accum = args.total_batch_size // micro_tokens
    if args.batch_half_until > 0 and accum % 2:
        raise ValueError("--batch-half-until needs an even number of micro-steps per update")
    print0(f"micro_tokens={micro_tokens:,} grad_accum_steps={accum}")
    if any(S2.values()):
        print0(f"s2: {', '.join(k for k, v in S2.items() if v)}"
               + (f" | backout: lambda {BACKOUT_INIT}, AdamW lr {BACKOUT_LR}, reads block {config.cache_layer}'s output"
                  + ("" if config.cache_layer == config.n_layer // 2 else f" (nanochat: n_layer // 2 = {config.n_layer // 2})")
                  if S2["backout"] else "")
               + (f" | rmsnorm-gain: {config.n_layer + 1} gains of {config.n_embd} in the resid lambdas' group" if S2["rmsgain"] else "")
               + (" | muoneq: row equilibration + Frobenius snap in every Muon update" if S2["muoneq"] else "")
               + (f" | fit-temp: <= {args.fit_temp_rows} rows of {FIT_TEMP_SEQ}, {args.fit_temp_budget:.0f} s of forwards, "
                  f"reserve +{args.fit_temp_reserve:.0f} s (checkpoint reserve {args.checkpoint_reserve:.0f} s)" if S2["fittemp"] else ""))
    optimizer = orig_model.setup_optimizer()
    table_shard = None
    if args.shard_table:
        n_tok = accum * n_ch * args.device_batch_size * args.seq_len
        chunk = -(-int(SHARD_CHUNK_FACTOR * n_tok) // 128) * 128
        table_group = next(g for g in optimizer.param_groups if any(p is orig_model.bigram_embed.weight for p in g["params"]))
        if args.table_lowmem and args.table_lr >= 0:
            table_group["lr"] = table_group["initial_lr"] = args.table_lr
        sink = ShardedTable(orig_model.bigram_embed.weight, n_ch, world_size, rank, n_tok, chunk,
                            host_rows=table_rows if args.host_table else 0, group=table_group, shared=args.shared_table,
                            lowmem=args.table_lowmem, store=table_store, beta2=args.table_beta2,
                            a2a_cap=-(-int(args.table_a2a_factor * n_tok / world_size) // 128) * 128 if args.table_a2a else 0,
                            a2a_max=_tf_cap_max(args.table_a2a_max, n_tok, world_size, chunk) if args.table_a2a else 0,
                            xchunk=args.table_xchunk if (args.zero1_masters and world_size > 1) else 0)
        print0(f"table-xchunk: " + (f"on ({sink.xchunk} pieces: no [{world_size * n_tok + 128:,}, {config.bigram_dim}] exchange buffer, "
                                    f"{(world_size * n_tok + 128) * config.bigram_dim * 2 / 2**30:.3f} GiB per rank; a piece buffer of "
                                    f"{sink.xbuf.numel() * 2 / 2**30:.3f} GiB, the all-gather into the M1 buffer)" if sink.xchunk else "off"))
        table_shard = dict(world=world_size, rank=rank, rows_local=table_rows, chunk=chunk, a2a_cap=sink.a2a_cap, a2a_max=getattr(sink, "a2a_max", 0), n_tok=n_tok,
                           group=dist.new_group(backend="gloo") if world_size > 1 else None)
        print0(f"sharded n-gram table: {table_rows:,} rows per rank, {n_tok:,} ids per rank per update, chunks of {chunk:,}")
        print0(f"table-a2a: " + (f"on, {sink.a2a_cap:,} slots per (rank, owner) pair, all_to_all of "
                                 f"{world_size * sink.a2a_cap * config.bigram_dim * 2 / 2**20:.0f} MiB per rank" if sink.a2a_cap else "off"))
        if getattr(sink, "a2a_max", 0) > sink.a2a_cap or ROUTE_A2A:
            print0(f"table-a2a-max: " + (f"slots per pair per update {_tf_levels(sink.a2a_cap, sink.a2a_max)} (the smallest holding "
                                         f"the update's fullest pair; above: the fallback), slot buffers +"
                                         f"{2 * world_size * (sink.a2a_max - sink.a2a_cap) * config.bigram_dim * 2 / 2**20:.0f} MiB "
                                         f"per rank" if sink.a2a_max > sink.a2a_cap else "off")
                   + f" | route-a2a: {'on (the feeders exchange each owner its entries, one gloo all-reduce for the fullest pair)' if ROUTE_A2A else 'off'}")
        if args.table_lowmem:
            tb = table_bytes(table_rows, config.bigram_dim, "lowmem-bf16" if args.table_bf16 else "lowmem-fp32", n_tok, world_size,
                             chunk, compute_bytes=torch.empty(0, dtype=COMPUTE_DTYPE).element_size(), nki=sink.nki,
                             xalias=TABLE_XALIAS)
            print0(f"table lowmem: {'bf16 rows, stochastic rounding' if args.table_bf16 else 'fp32 rows'}, "
                   f"beta2 {args.table_beta2} ({'row-wise Adagrad' if args.table_beta2 >= 1.0 else 'RMSprop-style EMA'}), "
                   f"lr {table_group['lr']:.4g}, weight decay 0 | per rank GiB: "
                   + ", ".join(f"{k} {v / 2**30:.3f}" for k, v in tb.items()))
    else:
        sink = TableSink(orig_model.bigram_embed.weight, n_ch) if (config.bigram_buckets and KERNELS.table) else None
    train_params = [p for p in orig_model.parameters() if p.requires_grad and (sink is None or p is not sink.table)]
    SEED_SCALE = args.seed_scale
    fast_accum = device.type == "neuron" and args.fast_accum
    COALESCE_OPT = args.coalesce_opt
    M1_COALESCE_ADAMW = args.m1_coalesce_adamw
    M1_RS_BF16 = args.m1_rs_bf16
    if args.block_accum and device.type == "neuron" and not fast_accum:
        groups = []
        lambdas = getattr(orig_model, "bigram_lambdas", None)
        for i, block in enumerate(orig_model.transformer.h):
            g = [p for p in block.parameters() if p.requires_grad]
            if lambdas is not None and len(lambdas) and i in orig_model.bigram_at:
                g.append(lambdas[orig_model.bigram_at.index(i)])
            groups.append(g)
        _BLOCK_ACC = BlockGradAccum(groups)
        print0(f"block-accum: {len(_BLOCK_ACC.groups)} groups, {sum(len(g) for g in _BLOCK_ACC.groups)} of {len(train_params)} parameters")
    if LB and not isinstance(sink, ShardedTable) and sink is not None:
        raise ValueError("--lb needs the sharded n-gram table path (or no table)")
    if KACC and device.type == "neuron":
        if not (MLP_PK and ATTN_PRO and KERNELS.mlp) or _BLOCK_ACC is not None or fast_accum:
            print0("kacc: off (needs --mlp-pk, --attn-pro and the MLP kernel, without --block-accum / --fast-accum)")
            KACC = False
    if KACC and device.type == "neuron":
        _KACC_PARAMS = [(blk.mlp.c_fc.weight, blk.mlp.c_proj.weight, blk.attn.c_proj.weight,
                         (blk.attn.c_q.weight, blk.attn.c_k.weight, blk.attn.c_v.weight,
                          None if blk.attn.ve_gate is None else blk.attn.ve_gate.weight, blk.attn.wqkvp.shape[1],
                          blk.attn.attn_gate))
                        for blk in orig_model.transformer.h]
        print0(f"kacc: W1 / W2 / Wp gradient sums in the backward kernels, {len(_KACC_PARAMS)} blocks")
    print0(f"micro-free: {'on' if MICRO_FREE else 'off'}")
    if EMB_ACC and device.type == "neuron" and HAS_NKI and KERNELS.embed and _BLOCK_ACC is None and not fast_accum:
        ve_keys = sorted(orig_model.value_embeds.keys(), key=int)
        tabs = [orig_model.transformer.wte.weight, *[orig_model.value_embeds[k].weight for k in ve_keys]]
        _EMB_ACC[0] = EmbGradAcc(tabs, orig_model.transformer.wte.weight.shape[0])
        print0(f"emb-acc: on ({len(tabs)} tables, {sum(t.shape[1] for t in tabs):,} columns: one [{tabs[0].shape[0] + 128:,}, "
               f"{sum(t.shape[1] for t in tabs):,}] FP32 accumulator, allocated once, zero-filled per update, _KW_ACC per micro-step)")
    else:
        print0("emb-acc: off")
    m1 = None
    if args.zero1_masters and world_size < 2:
        print0("zero1-masters: off (one rank: nothing to shard)")
    elif args.zero1_masters:
        if args.ema_decay > 0:
            parser.error("--zero1-masters does not support --ema-decay (WeightEMA reads and writes the FP32 parameters)")
        m1 = Zero1Masters(optimizer, orig_model)
        _M1_ON = True
        if F8_OWN and device.type == "neuron" and KERNELS.mlp:
            print0(m1.f8_setup(orig_model))
        else:
            print0("f8-own: off")
        if isinstance(sink, ShardedTable) and getattr(sink, "xchunk", 0) and sink.world * sink.n_tok * sink.rows.shape[1] > m1.buf.numel():
            print0(f"table-xchunk: off after all (the [W N, D] all-gather, {sink.world * sink.n_tok * sink.rows.shape[1]:,} "
                   f"elements, exceeds the M1 buffer's {m1.buf.numel():,}): the base's exchange buffer")
            sink.xchunk_off()
        nb = m1.nbytes()
        print0(f"zero1-masters: FP32 masters {nb['masters'] / 2**30:.3f} GiB per rank (the sharded network in FP32: "
               f"{nb['network_fp32'] / 2**30:.3f} GiB); working copies ({COMPUTE_DTYPE}) and the Muon gradient flat share "
               f"{nb['buffer'] / 2**30:.3f} GiB; the parameters' placeholder (NaN) {nb['ghost'] / 2**30:.3f} GiB")
        print0(m1.rs16_info())
        print0(m1.coalesce_info() if m1.coalesce else "m1-coalesce-adamw: off (one reduce-scatter and one all-gather per "
               f"sharded AdamW tensor: {len(m1.adamw_params)} of each per step)")
    if F8_OWN and m1 is None:
        print0("f8-own: inactive (needs --zero1-masters on more than one rank)")
    if args.m1_coalesce_adamw and m1 is None:
        print0("m1-coalesce-adamw: inactive (needs --zero1-masters on more than one rank)")
    ema = None
    if args.ema_decay > 0:
        ema = WeightEMA(optimizer, [orig_model.bigram_embed.weight] if config.bigram_buckets else [], args.ema_decay,
                        args.ema_start, args.ema_every)
        print0(f"ema: decay {args.ema_decay} from progress {args.ema_start} every {args.ema_every} step(s), "
               f"{ema.nbytes() / 2**20:.1f} MiB FP32 per rank")
    if m1 is not None and ZEMA_DECAY > 0.0:
        ema = ShardEMA(optimizer, m1, [orig_model.bigram_embed.weight] if config.bigram_buckets else [], ZEMA_DECAY, ZEMA_START)
        print0(f"shard-ema: decay {ZEMA_DECAY} from progress {ZEMA_START}, {ema.nbytes() / 2**20:.1f} MiB FP32 per rank; network lr floor {LR_TAIL_FLOOR}")
    if args.compile_only:
        shape = (args.device_batch_size, args.seq_len)
        xs = [torch.zeros(shape, dtype=torch.int32, device=device) for _ in range(accum)]
        ys = [torch.zeros(shape, dtype=torch.long, device=device) for _ in range(accum)]
        st = {"doc_start": [doc_starts(x, config.bos_id) for x in xs], "emb": None, "bigram": None, "bemb": None}
        if config.bigram_buckets:
            st["bigram"] = [ngram_ids_for(x, config, orig_model.ngram_canon if config.ngram_canon else None) for x in xs]
        if KERNELS.embed:
            vocab = padded_vocab(config.vocab_size)
            st["emb"] = [tuple(torch.from_numpy(a).to(device) for a in _k_embed_meta(x.cpu().reshape(-1).numpy(), vocab)) for x in xs]
            if config.bigram_buckets and not args.shard_table:
                n_rows = ngram_rows(config)
                st["bemb"] = [tuple(torch.from_numpy(a).to(device) for a in _k_embed_meta(b[0].cpu().reshape(-1).numpy(), n_rows)) for b in st["bigram"]]
        if args.shard_table:
            route, n_chunks, _ = shard_route(_np.full((world_size, sink.n_tok), -1), rank, table_rows, sink.chunk, sink.a2a_cap)
            rc = {k: torch.from_numpy(a) for k, a in route.items()}
            st["route"] = (n_chunks, {k: a.to(device) for k, a in rc.items()}, rc)
        if MLP_PK:
            mlp_pack(orig_model)
        if ATTN_PRO:
            attn_pack(orig_model)
        train_update(model, xs, ys, st, train_params, sink, fast_accum)
        optimizer.step()
        if args.table_lowmem:
            sink.reset()
        synchronize(device)
        print0("compile-only synthetic update completed")
        cleanup_runtime()
        return
    horizon = max(1.0, args.max_train_seconds - args.checkpoint_reserve) if args.anneal_to_stop else args.max_train_seconds
    span_budget = 0
    if span_run is not None:
        trained = {n for n, p in orig_model.named_parameters() if p.requires_grad}
        other = count_lm_nontrained_bytes(orig_model.state_dict(), trained, 1 << 20)
        span_budget = max(0, args.span_lm_bytes - other - (64 << 10))
        span_run.info.update(other_nontrained_bytes=other, trained_tensors=len(trained))
        print0(f"span-lm: non-trained bytes besides the store {other:,} (incl. 1 MiB for config / meta); store budget "
               f"{span_budget:,} B of {args.span_lm_bytes:,}")
    print0(f"cooldown horizon {horizon:.0f} s of {args.max_train_seconds:.0f} s (checkpoint reserve {args.checkpoint_reserve:.0f} s)")
    print0(f"timing (mk_storez_timing): span-lm finish before the table to host {'on' if args.span_lm_early_finish else 'off'}; "
           f"save prefault at progress {save_prefault_threshold(horizon, args.save_prefault_lead):.3f} (lead "
           f"{args.save_prefault_lead:.0f} s before the {horizon:.0f} s horizon; SAVE_PREFAULT_AT {SAVE_PREFAULT_AT})")
    tilt = None
    if args.tilt_scorer == "ngram":
        tilt = S4Tilt(args.tilt_band, args.tilt_fit_end, args.tilt_from, vocab_size, rank, args.tilt_calib_min)
        print0(f"s4: n-gram tilt, band {args.tilt_band} (perplexity percentiles {S4_BANDS[args.tilt_band]}): count until "
               f"progress {args.tilt_fit_end}, calibrate until {args.tilt_from}, then keep the band; "
               f"{tilt.stats['table_mib']} MiB host tables per rank")
    if args.tilt_scorer == "qa":
        tilt = S4QAMix(args.tilt_from, args.tilt_qa_mix, rank)
        print0(f"s4: QA / FAQ tilt, mix {args.tilt_qa_mix} of the characters from progress {args.tilt_from} "
               f"(>= {S4C_MIN_PAIRS} pairs, answers >= {S4C_ANS_MIN_CHARS} chars, cover >= {S4C_COVER_MIN}; MC / exam, "
               f"clue lists and question dumps excluded); no host tables")
    if args.tilt_scorer == "edu":
        tilt = S4EduMix(args.tilt_from, args.tilt_edu_mix, rank)
        print0(f"s4: explanatory / instructional tilt, mix {args.tilt_edu_mix} of the characters from progress "
               f"{args.tilt_from} (how-to steps >= {S4E_STEP_RUN} or sectioned / definitional prose with >= "
               f"{S4E_MIN_MARKS} explanation markers per 1,000 words; each document judged by its own text; exam / "
               f"quiz formats, answer keys, exercise layouts, question and clue lists excluded); no host tables")
    if args.tilt_scorer == "pqa":
        tilt = S4PQAMix(args.tilt_from, args.tilt_pqa_mix, rank)
        print0(f"s4: pqa tilt (passage + question / answer pairs), mix {args.tilt_pqa_mix} of the characters from progress "
               f"{args.tilt_from} (>= {S4P_MIN_PAIRS} one-line pairs ending the document after a >= {S4P_MIN_PASSAGE}-character "
               f"passage; each document judged by its own text; lettered multiple-choice pairs or option runs and quiz / "
               f"clue-list / promotional pages excluded; answers never read for selection beyond the lettered format); "
               f"no host tables")
    m2 = None
    if args.m2_mix > 0.0 or args.m2_inplace > 0.0:
        m2 = M2Mix(args.m2_mix, args.m2_from, args.m2_kinds.split(","), rank, hard=args.m2_hard,
                   hard_from=args.m2_hard_from, inplace=args.m2_inplace, k10=args.m2_k10, ip_keepex=args.m2_ip_keep_ex, mask=args.m2_mask)
        print0(f"m2: format practice from progress {args.m2_from}: rows {args.m2_mix} of the characters fed to the packer "
               f"(kinds mc,mcp,qa,yn,ex,cq,sq,dy,lt,ltp{',rp' if len(args.m2_kinds.split(',')) >= 11 else ''}{',en' if len(args.m2_kinds.split(',')) == 12 else ''} at character shares {args.m2_kinds}; k 1..{M2_KMAX} items, P(k = {M2_KMAX}) += "
               f"{args.m2_k10}); in place {args.m2_inplace} of the S4-selected documents' pairs (extractive pairs kept as "
               f"written: {args.m2_ip_keep_ex}; loss only on answer spans: {args.m2_mask}); hard distractors "
               f"{args.m2_hard} from progress {args.m2_hard_from}; gold letters uniform over A-D, yes / no balanced, bare "
               f"labels; pairs harvested from every text this rank reads; host pools only")
    print0(f"until: s4p={S4P_UNTIL}, m2={M2_UNTIL} (from charged-time progress >= UNTIL the pqa tilt / the M2 rows stop and their "
           f"batch slots go back to natural documents; 1.0 = never; tilt {args.tilt_scorer}, m2 {'on' if m2 is not None else 'off'})")
    feeder = UpdateFeeder(tokenizer, config, accum, args.device_batch_size, args.seq_len, device, args.data_mode,
                          args.pack_horizon, sorted_meta=KERNELS.embed, depth=8 if table_shard else 64, table_shard=table_shard,
                          schedule=curriculum, tilt=tilt, m2=m2)
    row_shape, seq_len_switches = None, []
    if curriculum is not None:
        print0(f"seq_len schedule: {curriculum.describe()}; a phase change takes effect {feeder.q.maxsize + 1} updates after "
               f"the step whose progress reaches it (the feeder's prefetch)")
    route_dropped = 0
    bg = dict(stage=-1, switches=[], steps={}, short=0)
    lb_m, lb_hold = accum, 0
    if bg_sched and isinstance(sink, ShardedTable) and sink.xchunk and not sink.a2a_cap:
        raise ValueError("--batch-grow / --batch-double-after under --table-xchunk needs --table-a2a (between a step's updates an "
                         "update's finish must not all-gather into M1's buffer)")
    loop_started = time.monotonic()
    budget_started = loop_started
    step, total_tokens, smooth_loss = 0, 0, 0.0
    lb_skips = None
    lb_ema = None
    lb_guard = LB and LB_GUARD and world_size > 1
    lb_G = LB_CHIP if world_size % LB_CHIP == 0 else 1
    lb_cyc: list[float] = []
    lb_cyc_any: list[float] = []
    lb_plan_k = LB_START - 1
    lb_last_add = -(1 << 40)
    lb_add_k = [-(1 << 40)] * (world_size // lb_G)
    lb_stat = dict(adopted={}, blocked={}, selfcheck_reverts=0, n_from=0, empty_from=0, sizes={},
                   first_add=-1, n_after_add=0, empty_after_add=0, to_empty_at=[])
    lb_test_mm = int(os.environ.get("LB_GUARD_TEST_MISMATCH", "-1")) if lb_guard else -1
    steady_frac: list[float] = []
    recent_cycles: list[float] = []
    steady_cycles: list[float] = []
    previous_boundary = loop_started
    startup_allowance_est = 0.0
    progress = 0.0
    pending_half = None
    stop_code = 0
    save_prestaged = False
    pipe_pend: list = []
    ctl_group = dist.new_group(backend="gloo") if (PIPE and is_distributed()) else None
    tail = None
    if args.tail_trace:
        if device.type not in TAIL_TRACE_DEVICES:
            raise ValueError("--tail-trace needs the Neuron device (its events)")
        tail = TailTrace(args.tail_trace, args.tail_trace_from, rank, world_size,
                         dist.new_group(backend="gloo") if is_distributed() else None,
                         same_clock=int(os.environ.get("LOCAL_WORLD_SIZE", world_size)) == world_size)
        print0(f"tail-trace: steps {args.tail_trace_from}..{args.tail_trace_from + args.tail_trace - 1}: a device event at "
               f"every phase boundary (feed, stage, pack, table, micro-steps, optimizer; every collective bracketed), "
               f"completions stamped by a host thread; rank 0 prints the table at step "
               f"{args.tail_trace_from + args.tail_trace}'s retire (a gloo gather)")
    if PIPE and device.type != "neuron":
        raise ValueError("--pipe needs the Neuron device (its events and non_blocking transfers)")
    while args.num_steps == 0 or step < args.num_steps:
        pipe_on = PIPE and step >= TRAIN_STARTUP_STEPS_EXCLUDED
        _PIPE_ON[0] = pipe_on
        if not pipe_on:
            synchronize(device)
        t0 = time.monotonic()
        if tail is not None:
            tail.begin(step)
        if pending_half is not None:
            xs, ys, st = pending_half
            pending_half = None
        else:
            xs, ys, st = feeder.next_update()
            if st.get("route_dropped"):
                route_dropped += st["route_dropped"]
                print(f"rank {rank}: sharded table capacity exceeded, {st['route_dropped']} n-gram entries dropped (step {step})", flush=True)
            if args.batch_half_until > 0 and progress < args.batch_half_until:
                h = accum // 2
                halves = [(xs[sl], ys[sl], {k: (v[sl] if isinstance(v, list) else v) for k, v in st.items()})
                          for sl in (slice(0, h), slice(h, accum))]
                (xs, ys, st), pending_half = halves
        if bg_sched:
            while bg["stage"] + 1 < len(bg_sched) and _bd_due(progress, bg_sched[bg["stage"] + 1][0]):
                bg["stage"] += 1
                mult = bg_sched[bg["stage"]][1]
                bg["switches"].append(dict(step=step, progress=round(progress, 4), mult=mult))
                lb_m, lb_hold, lb_plan_k = mult * accum, step + BATCH_DOUBLE_LB_HOLD, step; lb_skips = _lbp_stage(lb_skips)
                lb_cyc.clear()
                print0(f"batch-grow: stage {bg['stage'] + 1} of {len(bg_sched)} from step {step} (progress {progress:.4f} >= "
                       f"{bg_sched[bg['stage']][0]}): {mult} update(s) per optimizer step ({mult * accum} micro-steps, "
                       f"{mult * args.total_batch_size:,} tokens, loss scale 1 / {mult * accum}); the LR / momentum / warmup "
                       f"schedules unchanged, nothing else scaled; the sharded table's row update stays per update; --lb plans "
                       f"for {mult * accum} micro-steps from retire step {lb_hold}")
            if bg["stage"] >= 0:
                mult = bg_sched[bg["stage"]][1]
                n_upd = _bg_updates(mult, st, sink, feeder)
                if n_upd > 1:
                    st["more"], st["mult"] = feeder, n_upd
                bg["steps"][n_upd] = bg["steps"].get(n_upd, 0) + 1
                if n_upd < mult:
                    bg["short"] += 1
                    if bg["short"] <= 20:
                        print0(f"batch-grow: step {step} takes {n_upd} of {mult} updates (an update's table exchange is not the "
                               f"all_to_all, under --table-xchunk: {bg['short']} so far)")
                if LB and lb_skips is not None:
                    total = 2 * world_size * accum * n_upd
                    run_all = total - lb_G * sum(lb_skips)
                    _LB_SCALE[0] = total / run_all
                    _LB_FRAC[0] = run_all / total
        if curriculum is not None and tuple(xs[0].shape) != row_shape:
            row_shape = tuple(xs[0].shape)
            seq_len_switches.append(dict(step=step, update=feeder.consumed - 1, rows=list(row_shape), progress=round(progress, 4)))
            print0(f"seq_len schedule: rows {list(row_shape)} from step {step} (update {feeder.consumed - 1}, progress {progress:.3f})")
        _LB_MEASURING[0] = bool(LB and world_size > 1 and step >= LB_START and (step - LB_START) % LB_MEASURE == 0)
        if STAGE_SC:
            lrm = lr_multiplier(step, progress, args.cooldown_fraction, args.min_lr_multiplier)
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * (lrm if group.get("sparse") or group.get("local") else lr_net(lrm, step))
                if group["kind"] == "muon":
                    group["momentum"] = muon_momentum(step, progress, args.cooldown_fraction, args.momentum_final,
                                                      args.momentum_ramp, args.momentum_end)
            optimizer.stage_scalars(sink.stage_jobs() if isinstance(sink, ShardedTable) else ())
            _tt("stage")
        optimizer.zero_grad(set_to_none=True)
        if MLP_PK:
            mlp_pack(orig_model)
        if ATTN_PRO:
            if os.environ.get("AP_DEBUG") and rank == 0 and step in (1, 2, 5, 20, 100):
                synchronize(device)
                _t = time.perf_counter()
                attn_pack(orig_model)
                synchronize(device)
                print(f"AP_DEBUG attn_pack {1e3 * (time.perf_counter() - _t):.1f} ms", flush=True)
                attn_pack_check(orig_model, step)
            else:
                attn_pack(orig_model)
        _tt("pack")
        if LB and (step == 2 or (step > 2 and os.environ.get("LB_HALF_FORCE") == "1")):
            _LB_HALF[0], _LB_NSKIP[0] = True, 0
            _LB_SCALE[0] = (2 * world_size * accum) / (2 * world_size * accum - world_size)
            _LB_FRAC[0] = 1.0 / _LB_SCALE[0]
        elif LB and step == 3 and lb_skips is None:
            _LB_HALF[0], _LB_NSKIP[0], _LB_SCALE[0], _LB_FRAC[0] = False, 0, 1.0, 1.0
        if LB_THERM:
            _lbw_restore()
            _lbt_apply(rank // lb_G, world_size // lb_G, lb_G,
                       len(xs) * (st.get("mult", 2) if st.get("more") is not None else 1), len(xs),
                       lb_stat["selfcheck_reverts"])
            _lbw_M = len(xs) * (st.get("mult", 2) if st.get("more") is not None else 1)
            _lbw_n = _lbw_apply(step, _lbw_M, len(xs))
            if _lbw_n is not None:
                print0(f"lbt-warm: step {step}: {_lbw_M} micro-steps, every rank skips its last {_lbw_n} once "
                       f"(all LB-T skip graphs built up front, gradient x {_LB_SCALE[0]:.4f})")
        update_loss = train_update(model, xs, ys, st, train_params, sink, fast_accum)
        lrm = lr_multiplier(step, progress, args.cooldown_fraction, args.min_lr_multiplier)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * (lrm if group.get("sparse") or group.get("local") else lr_net(lrm, step))
            if group["kind"] == "muon":
                group["momentum"] = muon_momentum(step, progress, args.cooldown_fraction, args.momentum_final,
                                                  args.momentum_ramp, args.momentum_end)
        optimizer.step()
        _tt("opt")
        if sink is not None:
            sink.reset()
        if ema is not None:
            ema.update(step, progress)
        _tt("end")
        rec = dict(step=step, n_x=len(xs), epoch=st["epoch"], lrm=lrm, frac=_LB_FRAC[0], t0=t0, timed=_LB_MEASURING[0],
                   lbt=_LB_EVTS.pop() if _LB_EVTS else None)
        if LB_THERM:
            rec["lbtm"] = _LBT_LAST[0]
        if pipe_on:
            rec["loss"] = update_loss.detach().float().reshape(1).to("cpu", non_blocking=True)
            rec["ev"] = torch.neuron.Event()
            rec["ev"].record()
            rec["keep"] = list(_PIPE_KEEP)
            _PIPE_KEEP.clear()
            pipe_pend.append(rec)
            rec = None
            if len(pipe_pend) > 1:
                rec = pipe_pend.pop(0)
                if TAIL_NICE:
                    rec["ev"].synchronize()
                else:
                    while not rec["ev"].query():
                        time.sleep(0.0002)
                del rec["keep"]
        else:
            synchronize(device)
            rec["loss"] = update_loss
        if rec is not None:
            k = rec["step"]
            record_step_boundary(k)
            boundary = time.monotonic()
            cycle = boundary - previous_boundary
            previous_boundary = boundary
            if tail is not None:
                tail.retire(k, cycle)
            if k > 0:
                recent_cycles.append(cycle)
            if k >= WARMUP_STEPS:
                steady_cycles.append(cycle)
                steady_frac.append(rec["frac"] * (rec["n_x"] // accum) if rec["n_x"] > accum else rec["frac"])
            train_loss = float(rec["loss"].item())
            if k + 1 == TRAIN_STARTUP_STEPS_EXCLUDED:
                feeder.release()
                observed_startup = boundary - _PROCESS_STARTED
                startup_allowance_est = min(observed_startup, TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS)
                excess = max(0.0, observed_startup + STARTUP_LAUNCH_MARGIN_SECONDS - TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS)
                budget_started = boundary - excess
            elapsed = time.monotonic() - budget_started
            reached_min_steps = k + 1 >= TRAIN_STARTUP_STEPS_EXCLUDED
            stop_code = 1 if args.num_steps and step + 1 >= args.num_steps else 0
            if reached_min_steps:
                if elapsed >= args.max_train_seconds:
                    stop_code = 3
                elif elapsed + (2 if pipe_on else 1) * max(recent_cycles[-20:]) + args.checkpoint_reserve >= args.max_train_seconds:
                    stop_code = 2
            lb_slots = [0] * (world_size if rec["timed"] else 0)
            if lb_slots:
                if rec["lbt"] is not None:
                    lb_stamps, lb_run = rec["lbt"]
                    lb_wait = time.monotonic()
                    while len(lb_stamps) < 2 and time.monotonic() - lb_wait < 1.0:
                        time.sleep(0.0002)
                    lb_t = (lb_stamps[1] - lb_stamps[0]) / lb_run if len(lb_stamps) == 2 else 0.0
                else:
                    lb_t = _LB_TIMES.pop()
                    _LB_TIMES.clear()
                lb_slots[rank] = max(1, int(lb_t * 1e6 * _lbp_test_mul(rank)))
            g_slots = [min(int(cycle * 1e6), (1 << 31) - 1)] if (lb_guard and k >= LB_START) else []
            ctl_vals = [0 if math.isfinite(train_loss) and train_loss < 100 else 1, stop_code,
                        int(elapsed * 1000) if reached_min_steps else 0] + g_slots + lb_slots
            if pipe_on:
                control = torch.tensor(ctl_vals, dtype=torch.int64)
                if ctl_group is not None:
                    dist.all_reduce(control, op=dist.ReduceOp.MAX, group=ctl_group)
            else:
                control = torch.tensor(ctl_vals, dtype=torch.int32, device=device)
                if is_distributed():
                    dist.all_reduce(control, op=dist.ReduceOp.MAX)
            ctl = control.tolist()
            if ctl[0]:
                raise RuntimeError(f"bad loss detected: {train_loss} (step {k})")
            stop_code = ctl[1]
            progress = min(1.0, ctl[2] / (1000 * horizon))
            if (args.save_prefault and args.shard_table and FAST_SAVE and isinstance(sink, ShardedTable)
                    and progress >= save_prefault_threshold(horizon, args.save_prefault_lead) and not save_prestaged):
                save_prestaged = True
                try:
                    sink.prestage_save(spill_dir=str(checkpoint_path.parent))
                    print0(f"fast-save v3b: save buffers made at step {k} (progress {progress:.3f}), preallocating in the background")
                except SharedBufferError as e:
                    print0(f"fast-save v3b: {e}; the save makes its buffers")
            if g_slots:
                lb_cyc_any.append(ctl[3] / 1e6)
                del lb_cyc_any[:-20]
                if k > lb_plan_k + 2:
                    lb_cyc.append(ctl[3] / 1e6)
                    del lb_cyc[:-LB_CYC_CAP]
            if LB_THERM and g_slots:
                _lbt_hist(k, ctl[3] / 1e6, rec["frac"], rec.get("lbtm"))
            if lb_guard and k >= LB_STAT_FROM:
                sz = int(round((1.0 - rec["frac"]) * 2 * world_size * max(accum, rec["n_x"]) / lb_G))
                lb_stat["n_from"] += 1
                lb_stat["empty_from"] += int(sz == 0)
                lb_stat["sizes"][sz] = lb_stat["sizes"].get(sz, 0) + 1
                if 0 <= lb_stat["first_add"] <= k - 2:
                    lb_stat["n_after_add"] += 1
                    lb_stat["empty_after_add"] += int(sz == 0)
            if lb_slots:
                got = [v / 1e6 for v in ctl[3 + len(g_slots):]]
                lb_ema = got if lb_ema is None else [(1 - LB_EMA) * e + LB_EMA * g for e, g in zip(lb_ema, got)]
            if tilt is not None:
                s4o = tilt.order(progress, feeder.consumed + feeder.q.maxsize + 1)
                if s4o is not None:
                    print0(f"s4: phase {tilt.NAMES[s4o[1]]} from update {s4o[0]} (step {k}, progress {progress:.3f})")
                if rank == 0 and k % 100 == 0:
                    print(f"s4: step {k} rank 0 phase {tilt.NAMES[tilt.phase]} | feeder queue {feeder.q.qsize()}/"
                          f"{feeder.q.maxsize} | {tilt.describe()}", flush=True)
            if m2 is not None:
                m2o = m2.order(progress, feeder.consumed + feeder.q.maxsize + 1)
                if m2o is not None:
                    print0(f"m2: {', '.join(m2o[1])} from update {m2o[0]} (step {k}, progress {progress:.3f})")
                if rank == 0 and k % 100 == 0:
                    print(f"m2: step {k} rank 0 | feeder queue {feeder.q.qsize()}/{feeder.q.maxsize} | {m2.describe()}",
                          flush=True)
            if curriculum is not None:
                order = curriculum.order(progress, feeder.consumed + feeder.q.maxsize + 1)
                if order is not None:
                    print0(f"seq_len schedule: T {order[1]} x batch {order[2]} ordered at step {k} (progress {progress:.3f}) "
                           f"from update {order[0]}")
            n_tokens = int(args.total_batch_size * rec["n_x"] // accum * rec["frac"])
            total_tokens += n_tokens
            smooth_loss = 0.9 * smooth_loss + 0.1 * train_loss
            if span_run is not None and k + 1 >= TRAIN_STARTUP_STEPS_EXCLUDED:
                span_run.on_step(k, cycle, budget_started, horizon, span_budget)
            if rank == 0 and k == 10 and _KACC_PARAMS is not None:
                print(f"kacc: packed attention sums rebuilt by concatenation {_KACC_CAT[0]} times in 10 steps", flush=True)
            if rank == 0 and k < int(os.environ.get("LOSS_DEBUG_STEPS", "6")) and os.environ.get("LOSS_DEBUG") == "1":
                print(f"lossdbg {k} {train_loss:.9f} lrm {rec['lrm']:.9f}", flush=True)
            if rank == 0 and (k < 5 or k % 10 == 0):
                print(f"step {k:05d} | loss {smooth_loss / (1 - 0.9 ** (k + 1)):.4f} | lrm {rec['lrm']:.3f} | cycle {cycle:.3f}s | "
                      f"tok/s {n_tokens / max(cycle if pipe_on else boundary - rec['t0'], 1e-6):,.0f} | progress {progress:.3f} | "
                      f"epoch {rec['epoch']}" + (sink.timing() if isinstance(sink, ShardedTable) else ""), flush=True)
            if (LB_THERM and lb_ema is not None and k >= LB_START + 4 * LB_MEASURE
                    and (k - LB_START) % LB_EVERY == LB_EVERY - 1 and k >= lb_hold):
                _lbt_msg = _lbt_window(lb_ema, lb_G, k, lb_stat["selfcheck_reverts"])
                if rank == 0 and _lbt_msg:
                    print(_lbt_msg, flush=True)
            if (LB and lb_ema is not None and k >= LB_START + 4 * LB_MEASURE
                    and (k - LB_START) % LB_EVERY == LB_EVERY - 1 and k >= lb_hold):
                G = LB_CHIP if world_size % LB_CHIP == 0 else 1
                current = lb_skips or [0] * (world_size // G)
                if lb_guard:
                    cw = lb_cyc or lb_cyc_any
                    cyc, cyc_n, cyc_fb, cyc_from = sorted(cw)[len(cw) // 2], len(cw), not lb_cyc, lb_plan_k + 3
                else:
                    cyc = sorted(recent_cycles[-20:])[len(recent_cycles[-20:]) // 2]
                plan, plan_rate, cur_rate, chip_t = _lbp_plan(lb_ema, accum, lb_m // accum, cyc, current) if LB_PERSIST else _lb_plan(lb_ema, lb_m, cyc, current)
                if lb_guard:
                    (changed, blocked), plan = _lbp_decide(plan, current, plan_rate, cur_rate, k, cyc, _LB_FRAC[0], lb_m // accum) if LB_PERSIST else (_lb_guard_decide(plan, current, plan_rate, cur_rate, k, lb_last_add, lb_add_k), plan)
                    move = _lb_move(plan, current) if plan != current else ""
                    if changed:
                        lb_stat["adopted"][move] = lb_stat["adopted"].get(move, 0) + 1
                        raised = [c for c in range(len(plan)) if plan[c] > current[c]]
                        for c in raised:
                            lb_add_k[c] = k
                        if raised:
                            lb_last_add = k
                            if lb_stat["first_add"] < 0:
                                lb_stat["first_add"] = k
                        if move == "to {}":
                            lb_stat["to_empty_at"].append(k)
                        lb_plan_k = k
                        lb_cyc.clear()
                    elif blocked:
                        lb_stat["blocked"][move] = lb_stat["blocked"].get(move, 0) + 1
                else:
                    changed = plan != current and plan_rate > cur_rate * (1 + LB_HYST)
                if changed:
                    lb_skips = plan
                    _LB_NSKIP[0], _LB_HALF[0] = plan[rank // G] // 2, bool(plan[rank // G] % 2)
                    total = 2 * world_size * lb_m
                    run_all = total - G * sum(plan) * (lb_m // accum if LB_PERSIST else 1)
                    _LB_SCALE[0] = total / run_all
                    _LB_FRAC[0] = run_all / total
                gtxt = ""
                if lb_guard:
                    if 0 <= lb_test_mm <= k:
                        lb_test_mm = -1
                        if rank == world_size - 1:
                            bad = list(lb_skips or [0] * len(current))
                            bad[0] = bad[0] + 1 if bad[0] < 2 * max(1, lb_m // 4) else bad[0] - 1
                            lb_skips = bad
                            _LB_NSKIP[0], _LB_HALF[0] = bad[rank // G] // 2, bool(bad[rank // G] % 2)
                            total = 2 * world_size * lb_m
                            _LB_SCALE[0] = total / (total - G * sum(bad))
                            _LB_FRAC[0] = (total - G * sum(bad)) / total
                            print(f"lb-guard: TEST step {k}: rank {rank}'s plan forced to "
                                  f"{dict((c, n) for c, n in enumerate(bad) if n)} (LB_GUARD_TEST_MISMATCH)", flush=True)
                    h_, s_ = _lb_plan_sig(lb_skips, len(current))
                    if pipe_on:
                        chk = torch.tensor([h_, -h_, s_, -s_], dtype=torch.int64)
                        dist.all_reduce(chk, op=dist.ReduceOp.MAX, group=ctl_group)
                    else:
                        chk = torch.tensor([h_, -h_, s_, -s_], dtype=torch.int32, device=device)
                        dist.all_reduce(chk, op=dist.ReduceOp.MAX)
                    chk = chk.tolist()
                    if chk[0] != -chk[1] or chk[2] != -chk[3]:
                        lb_stat["selfcheck_reverts"] += 1
                        print(f"lb-guard: SELF-CHECK step {k} rank {rank}: plan {dict((c, n) for c, n in enumerate(lb_skips or []) if n)}, "
                              f"_LB_SCALE {_LB_SCALE[0]!r}, hash {h_}", flush=True)
                        if rank == 0:
                            print(f"lb-guard: !!!!! SELF-CHECK FAILED at step {k}: plan hash max {chk[0]} min {-chk[1]}, _LB_SCALE x 1e9 "
                                  f"max {chk[2]} min {-chk[3]}: the ranks' plans differ; EVERY RANK REVERTS TO {{}} !!!!!", flush=True)
                        lb_skips = None
                        _LB_NSKIP[0], _LB_HALF[0], _LB_SCALE[0], _LB_FRAC[0] = 0, False, 1.0, 1.0
                        lb_plan_k = k
                        lb_cyc.clear()
                        changed, move = True, "self-check revert"
                    if rank == 0:
                        pd = dict((c, n) for c, n in enumerate(plan) if n)
                        slow3 = sorted(range(len(chip_t)), key=lambda c: -chip_t[c])[:3]
                        dec = ("SELF-CHECK REVERT to {}" if move == "self-check revert" else f"adopted {move}" if changed
                               else f"BLOCKED {move} ({blocked})" if blocked else "kept" if plan == current else "kept (< +1%)")
                        gtxt = (f" | guard: {dec} | proposed {pd} | cyc of {cyc_n} MAX " + ("(last 20)" if cyc_fb else f"from step {cyc_from}")
                                + f" | chips ms [{', '.join(f'{1e3 * x:.1f}' for x in chip_t)}] | slowest 3 chips' ranks ms {{"
                                + ", ".join(f"{c}: [{', '.join(f'{1e3 * lb_ema[c * G + i]:.1f}' for i in range(G))}]" for c in slow3) + "}")
                if rank == 0 and (changed or lb_guard or (k - LB_START) % (10 * LB_EVERY) == LB_EVERY - 1):
                    srt = sorted(chip_t)
                    print(f"lb: step {k} chip ms per micro-step min {1e3 * srt[0]:.1f} median {1e3 * srt[len(srt) // 2]:.1f} "
                          f"max {1e3 * srt[-1]:.1f} (slowest chips {sorted(range(len(chip_t)), key=lambda c: -chip_t[c])[:5]}); "
                          f"{'NEW ' if changed else ''}plan {dict((c, n) for c, n in enumerate(lb_skips or []) if n)} (half micro-steps), "
                          f"trained {_LB_FRAC[0]:.4f}, predicted {plan_rate / cur_rate - 1:+.1%} vs the current plan "
                          f"(cycle {cyc:.3f} s)" + gtxt, flush=True)
        if step == 0:
            gc.collect()
            gc.freeze()
            gc.disable()
        if E1_COUNT and rank == 0 and step in (20, 21, 22):
            print(f"idle-count: dispatched step {step}: _h2d calls so far {_E1_CNT[0]}", flush=True)
        if _DW8UP_SINK and (step < 3 or (step + 1) % DW8_UPMAX_DEBUG_EVERY == 0):
            _dw8up_report(step, rank, world_size, ctl_group)
        step += 1
        if stop_code:
            break
    if tail is not None:
        tail.close()
    if pipe_pend:
        synchronize(device)
        bad = 0
        for rec in pipe_pend:
            record_step_boundary(rec["step"])
            boundary = time.monotonic()
            cycle = boundary - previous_boundary
            previous_boundary = boundary
            if rec["step"] >= WARMUP_STEPS:
                steady_cycles.append(cycle)
                steady_frac.append(rec["frac"] * (rec["n_x"] // accum) if rec["n_x"] > accum else rec["frac"])
            total_tokens += int(args.total_batch_size * rec["n_x"] // accum * rec["frac"])
            last_loss = float(rec["loss"].item())
            bad |= 0 if math.isfinite(last_loss) and last_loss < 100 else 1
        pipe_pend.clear()
        control = torch.tensor([bad], dtype=torch.int64)
        if ctl_group is not None:
            dist.all_reduce(control, op=dist.ReduceOp.MAX, group=ctl_group)
        if control.item():
            raise RuntimeError(f"bad loss detected in the last step(s): {last_loss}")
    if LB_THERM and rank == 0:
        print(_lbt_summary(), flush=True)
    if lb_guard:
        lb_stat["plan_hash"], _ = _lb_plan_sig(lb_skips, world_size // lb_G)
        lb_stat["lb_scale"] = _LB_SCALE[0]
        if rank == 0:
            nf = lb_stat["n_from"]
            print(f"lb-guard: summary: adopted {lb_stat['adopted']}, blocked {lb_stat['blocked']}, self-check reverts "
                  f"{lb_stat['selfcheck_reverts']}; steps from {LB_STAT_FROM}: {nf}, under {{}} {lb_stat['empty_from']} "
                  f"({lb_stat['empty_from'] / max(1, nf):.1%}), plan sizes (half micro-steps: steps) {dict(sorted(lb_stat['sizes'].items()))}; "
                  f"first add at step {lb_stat['first_add']}, steps from it (and from {LB_STAT_FROM}) {lb_stat['n_after_add']}, under {{}} "
                  f"{lb_stat['empty_after_add']} ({lb_stat['empty_after_add'] / max(1, lb_stat['n_after_add']):.1%}); adopted to {{}} at "
                  f"{lb_stat['to_empty_at']}; rank 0 plan hash {lb_stat['plan_hash']}, _LB_SCALE {_LB_SCALE[0]!r}", flush=True)
        if rank == world_size - 1:
            print(f"lb-guard: rank {rank} plan hash {lb_stat['plan_hash']}, _LB_SCALE {_LB_SCALE[0]!r}", flush=True)
    if bg_sched and rank in (0, world_size - 1):
        print(f"batch-grow: rank {rank} switches (step, updates) {[(d['step'], d['mult']) for d in bg['switches']]}; steps by "
              f"updates taken {dict(sorted(bg['steps'].items()))} ({bg['short']} fewer than their stage's, under --table-xchunk); "
              f"{_BD_DROPPED[0]} n-gram entries dropped in later updates", flush=True)
    feeder.close()
    if tilt is not None:
        print(f"s4: rank {rank} {tilt.close_line()}", flush=True)
    if m2 is not None:
        print(f"m2: rank {rank} {m2.close_line()}", flush=True)
    shard_read, fit_info = _SHARD_READ[0], None
    span_tap = None
    if SPAN_LM:
        tp = _SL_TAP[0]
        tv = [tp.tokens // args.pack_horizon if tp else 0, int(bool(tp and tp.error)), int(tp is not None)]
        if is_distributed():
            grp = table_shard["group"] if table_shard is not None else None
            t_ = torch.tensor(tv, dtype=torch.int32, device="cpu" if grp is not None else device)
            dist.all_reduce(t_, group=grp)
            tv = [int(v) for v in t_.tolist()]
        span_tap = dict(tokens=tv[0] * args.pack_horizon, ranks_failed=tv[1], ranks_tapping=tv[2],
                        rank_error=tp.error if tp else "")
    span_tend = None
    if SPAN_LM:
        span_tend = budget_started + args.max_train_seconds - _SL_RESERVE0[0] - SPAN_LM_HARD_MARGIN
        if args.span_lm_fit == "device":
            if args.span_lm_gloo_bound and _SL_GLOO[0] is not None:
                _sl_set_deadline(span_tend, args, span_run)
            span_lm_device_fit(span_run, model, orig_model, feeder, sink, optimizer, args, span_tend)
            _SL_DEADLINE[0] = None
    if (S2["fittemp"] or SPAN_LM) and is_distributed():
        grp = table_shard["group"] if table_shard is not None else None
        t_ = torch.tensor([shard_read], dtype=torch.int32, device="cpu" if grp is not None else device)
        dist.all_reduce(t_, op=dist.ReduceOp.MAX, group=grp)
        shard_read = int(t_.item())
    if m1 is not None:
        if isinstance(ema, ShardEMA):
            ema.to_masters()
        m1.unshard()
        m1 = None
        _M1_ON = False
    stop_reason = {1: "step_limit", 2: "time_reserve", 3: "time_budget"}.get(stop_code, "unknown")
    budget_elapsed_before_save = time.monotonic() - budget_started
    ema_info = ema.finalize() if ema is not None else None
    ckpt_meta, state, sl_early, sl_ph_bytes = None, None, False, 0
    if rank == 0:
        ckpt_meta = {
            "step": step, "total_train_tokens": total_tokens, "budget_elapsed_before_save": budget_elapsed_before_save,
            "world_size": world_size, "run_args": vars(args), "stop_reason": stop_reason,
        }
        if ema is not None:
            ckpt_meta["ema"] = ema_info
        sl_early = bool(args.span_lm_early_finish and span_run is not None and not S2["fittemp"]
                        and (span_run.dev_fit or {}).get("ok"))
        if sl_early:
            state = {}
            for k, v in orig_model.state_dict().items():
                if args.shard_table and k == "bigram_embed.weight":
                    state[k] = _sl_table_placeholder(orig_model.config)
                    sl_ph_bytes = state[k].numel() * state[k].element_size()
                else:
                    state[k] = v.detach().cpu()
            span_lm_finish(span_run, orig_model, state, args, shard_read, ckpt_meta, span_tap, span_tend)
            print("span-lm: finished before the table to host (mk_storez_timing)", flush=True)
    save_t0 = time.monotonic()
    save_path = "all-gathers"
    if args.shard_table and FAST_SAVE:
        try:
            full_table = sink.gather_full_shared(spill_dir=str(checkpoint_path.parent))
            save_path = f"fast-save ({_SHARED_KIND[0]})"
        except SharedBufferError as e:
            if rank == 0:
                print(f"fast-save: {e}; using the all-gather path", flush=True)
            full_table = sink.gather_full()
    else:
        full_table = sink.gather_full() if args.shard_table else None
    save_t1 = time.monotonic()
    if rank == 0:
        if not args.save_crc:
            torch.serialization.set_crc32_options(False)
        if sl_early and args.shard_table:
            state["bigram_embed.weight"] = full_table
            sm = ckpt_meta.get("span_lm") or {}
            if "trained_bytes" in sm and full_table is not None:
                sm["trained_bytes"] = int(sm["trained_bytes"] - sl_ph_bytes + full_table.numel() * full_table.element_size())
        if S2["fittemp"]:
            state = {k: full_table if (full_table is not None and k == "bigram_embed.weight") else v.detach().cpu()
                     for k, v in orig_model.state_dict().items()}
            fit_info = fit_temperature(orig_model.config, state, tokenizer, args, shard_read)
            orig_model.config.logit_temp = float(fit_info["temp"])
            ckpt_meta["fit_temp"] = fit_info
            print("fit-temp: " + ", ".join(f"{k} {v:.6g}" if isinstance(v, float) else f"{k} {v}" for k, v in fit_info.items()),
                  flush=True)
        if span_run is not None and not sl_early:
            if state is None:
                state = {k: full_table if (full_table is not None and k == "bigram_embed.weight") else v.detach().cpu()
                         for k, v in orig_model.state_dict().items()}
            span_lm_finish(span_run, orig_model, state, args, shard_read, ckpt_meta, span_tap, span_tend)
        save_checkpoint(checkpoint_path, orig_model, ckpt_meta, full_table, state)
        if span_run is not None:
            span_run.join_cleanup(min(SPAN_LM_CLEANUP_JOIN, budget_started + args.max_train_seconds - time.monotonic() - 15.0))
        print(f"checkpoint: table to host {save_t1 - save_t0:.1f} s, torch.save {time.monotonic() - save_t1:.1f} s "
              f"({save_path})", flush=True)
    del full_table
    if SPAN_LM and args.span_lm_gloo_wait and table_shard is not None and table_shard["group"] is not None:
        dist.barrier(group=table_shard["group"])
    if is_distributed():
        dist.barrier()
    charged = time.monotonic() - budget_started
    public_eval = causal = None
    if args.eval_public:
        orig_model.eval()
        causal = causality_check(orig_model, tokenizer, 1, 1024, device)
        public_eval = evaluate_bpb(orig_model, tokenizer, 1, 1024, device, split="public_val",
                                   max_tokens=args.eval_tokens, timeout_seconds=EVAL_TIMEOUT_SECONDS)
    if rank == 0:
        cycles = sorted(steady_cycles)
        summary = {
            "args": vars(args), "model_config": _swa_cfg(asdict(config)), "num_params": num_params, "num_steps": step,
            "total_train_tokens": total_tokens, "world_size": world_size, "stop_reason": stop_reason,
            "startup_allowance_est": startup_allowance_est, "charged_seconds_est": charged,
            "checkpoint_seconds": charged - budget_elapsed_before_save,
            "steady_cycle_median_s": cycles[len(cycles) // 2] if cycles else None,
            "steady_tokens_per_second": args.total_batch_size * sum(steady_frac) / sum(cycles) if cycles else None,
            "public_eval": public_eval, "causality": causal, "kernels": asdict(KERNELS), "table_entries_dropped": route_dropped + _BD_DROPPED[0],
        }
        if ema is not None:
            summary["ema"] = ema_info
        if bg_sched:
            summary["batch_grow"] = dict(schedule=[list(x) for x in bg_sched], **bg)
        if curriculum is not None:
            summary["seq_len_switches"] = seq_len_switches
        if tilt is not None:
            summary["s4"] = tilt.summary()
        if m2 is not None:
            summary["m2"] = m2.summary()
        if any(S2.values()):
            summary["s2"] = dict(S2)
        if fit_info is not None:
            summary["fit_temp"] = fit_info
        if span_run is not None:
            summary["span_lm"] = span_run.info
        if lb_guard:
            summary["lb_guard"] = {k_: (dict((str(a), b) for a, b in v.items()) if isinstance(v, dict) else v) for k_, v in lb_stat.items()}
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.out_dir) / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("---")
        for key in ("stop_reason", "num_steps", "total_train_tokens", "charged_seconds_est", "startup_allowance_est",
                    "steady_cycle_median_s", "steady_tokens_per_second", "checkpoint_seconds"):
            print(f"{key}: {summary[key]}")
        print(f"over_budget: {charged > TRAIN_TIME_BUDGET_SECONDS}")
        if public_eval is not None:
            print(f"public_val_bpb: {public_eval['val_bpb']:.6f}")
            print(f"causality_passed: {causal['passed']}")
    cleanup_runtime()
_LBP_ENV = os.environ.get("LB_PERSIST")
LB_PERSIST = False if _LBP_ENV is None else _LBP_ENV == "1"
LB_P_WIN = int(os.environ.get("LB_P_WIN", "5"))
LB_P_GAIN = float(os.environ.get("LB_P_GAIN", "0.04"))
LB_P_VERIFY = int(os.environ.get("LB_P_VERIFY", "100"))
LB_P_HOLD = int(os.environ.get("LB_P_HOLD", "500"))
_LBP = dict(cand=None, n=0, hold=-1, ver=None, mult=None)
def _lbp_banner():
    if not LB_PERSIST:
        return " | lb-persist: off"
    return (f" | lb-persist: ON (adopt after {LB_P_WIN} windows proposing the same plan at >= +{LB_P_GAIN:.0%}, measured check "
            f"{LB_P_VERIFY} steps later, revert + {LB_P_HOLD}-step hold below half the prediction; skips per update; "
            f"LB_CHIP {LB_CHIP}" + (f"; TEST slow {os.environ.get('LB_P_TEST_SLOW')}" if os.environ.get("LB_P_TEST_SLOW") else "") + ")")
def _lbp_test_mul(rank):
    t = os.environ.get("LB_P_TEST_SLOW")
    if not t:
        return 1.0
    r, f = t.split(":")
    return float(f) if int(r) == rank else 1.0
def _lbp_plan(times, A, mult, cycle, cur):
    W = len(times)
    G = LB_CHIP if W % LB_CHIP == 0 else 1
    chips = W // G
    t = [sum(times[c * G:(c + 1) * G]) / G for c in range(chips)]
    smax = 2 * max(1, A // 4)
    def ct(c, s_):
        return (A - s_ / 2) * t[c]
    rest = max(0.0, cycle - mult * max(ct(c, cur[c]) for c in range(chips)))
    def rate(sk):
        return (W * A * mult - G * mult * sum(sk) / 2) / (mult * max(ct(c, sk[c]) for c in range(chips)) + rest)
    sk = [0] * chips
    best, best_rate = list(sk), rate(sk)
    for _ in range(chips * smax):
        c = max(range(chips), key=lambda c: ct(c, sk[c]))
        if sk[c] >= smax:
            break
        sk[c] += 1
        r_ = rate(sk)
        if r_ > best_rate:
            best, best_rate = list(sk), r_
    return best, best_rate, rate(cur), t
def _lbp_decide(plan, cur, plan_rate, cur_rate, k, cyc, frac, mult):
    st = _LBP
    if st["mult"] != mult:
        st.update(mult=mult, cand=None, n=0, ver=None)
    v = st["ver"]
    if v is not None and k >= v["k"]:
        st["ver"] = None
        got = frac / cyc
        need = v["base"] * (1 + 0.5 * v["gain"])
        if os.environ.get("RANK", "0") == "0":
            print(f"lb-persist: step {k} check of the step-{v['k0']} plan: measured rate x{got / v['base']:.4f} vs predicted "
                  f"x{1 + v['gain']:.4f} (need x{need / v['base']:.4f}) -> {'kept' if got >= need else 'REVERT to ' + str(v['prev'])}",
                  flush=True)
        if got < need:
            st["hold"], st["cand"], st["n"] = k + LB_P_HOLD, None, 0
            return (True, ""), list(v["prev"])
    if k >= st["hold"] and st["ver"] is None and plan != cur and plan_rate >= cur_rate * (1 + LB_P_GAIN):
        st["n"] = st["n"] + 1 if plan == st["cand"] else 1
        st["cand"] = list(plan)
        if st["n"] >= LB_P_WIN:
            st["cand"], st["n"] = None, 0
            st["ver"] = dict(k=k + LB_P_VERIFY, k0=k, base=frac / cyc, gain=plan_rate / cur_rate - 1, prev=list(cur))
            return (True, ""), plan
        return (False, f"persist {st['n']}/{LB_P_WIN}"), plan
    st["cand"], st["n"] = None, 0
    why = (f"hold to step {st['hold']}" if k < st["hold"] else f"check at step {st['ver']['k']}" if st["ver"] is not None else "")
    return (False, why if plan != cur else ""), plan
def _lbp_stage(lb_skips):
    if not LB_PERSIST:
        return lb_skips
    _LBP.update(cand=None, n=0, ver=None)
    _LB_NSKIP[0], _LB_HALF[0], _LB_SCALE[0], _LB_FRAC[0] = 0, False, 1.0, 1.0
    return None
if __name__ == "__main__":
    main()

