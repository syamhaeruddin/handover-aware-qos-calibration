"""Unit tests of the v3 pipeline: event labels, splits, LTT bounds, delayed ACI, and a small synthetic pipeline."""
import numpy as np
import pandas as pd
import pytest
import yaml

from src.calibration import aci as ACI
from src.calibration.ltt import pval_betting, pval_hb
from src.data.events import find_events, onset_labels, violation
from src.data.splits import make_blocks, transfer_splits, trip_folds
from src.data.trips import build_trips, summarize
from src.eval.events import lead_times, miss_rates


def test_events_merge_and_min_duration():
    v = np.array([0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1], bool)
    # run 1 (len1) is merged with run 4-5 because gap 2 <= 3; run 13-15 stays separate (gap 4)
    assert find_events(v, min_duration=2, merge_gap=3) == [(1, 9), (13, 16)]
    assert find_events(v, min_duration=4, merge_gap=0) == []


def test_onset_labels():
    lab = onset_labels(12, [(5, 7)], [1, 3])
    assert lab[4, 0] == 1 and lab[3, 0] == 0          # onset 5 lies in (t, t+1] only for t=4
    assert list(lab[2:5, 1]) == [1, 1, 1] and lab[1, 1] == 0
    assert np.isnan(lab[5:7]).all()                    # inside an event -> NaN
    assert np.isnan(lab[11, 0]) and np.isnan(lab[9:, 1]).all()  # not enough future


def test_lead_times_and_miss_rate():
    a = np.zeros(100, bool); a[40] = True
    lt = lead_times(a, [(50, 55), (90, 95)], window=60)
    assert lt[0] == 10 and lt[1] == 50
    a2 = np.zeros(100, bool)
    assert np.isneginf(lead_times(a2, [(50, 55)], 60)[0])
    assert list(miss_rates(np.array([10, 50, -np.inf]), [5, 30])) == [pytest.approx(1 / 3), pytest.approx(2 / 3)]


def test_violation_direction():
    y = np.array([1.0, 5.0, np.nan])
    assert list(violation(y, 3, "above")) == [False, True, False]
    assert list(violation(y, 3, "below")) == [True, False, False]


def _info(n_per_dev=6):
    rows = []
    for dev, op in [("pc1", 1), ("pc4", 1), ("pc2", 2), ("pc3", 2)]:
        rows += [{"operator": op, "device": dev} for _ in range(n_per_dev)]
    return pd.DataFrame(rows)


def test_trip_folds_disjoint_and_cover():
    info = _info()
    folds = trip_folds(info, 5, 0.33, 0.15)
    tests = np.concatenate([f["test"] for f in folds])
    assert sorted(tests) == list(info.index)          # every trip is tested exactly once
    for f in folds:
        sets = [set(f[k]) for k in ("train", "val", "cal", "test")]
        assert sum(map(len, sets)) == len(set().union(*sets)) == len(info)


def test_transfer_splits_scenarios():
    sp = transfer_splits(_info(), 0.15, 0.33)
    kinds = {(s["fold"], s["scenario"]) for s in sp}
    assert ("pc1->pc4", "within_operator") in kinds and ("pc1->pc2", "cross_operator") in kinds
    for s in sp:
        assert not set(s["test"]) & (set(s["train"]) | set(s["cal"]) | set(s["val"]))


def test_blocks_gap():
    b = make_blocks(1000, 180, 60)
    assert all(b2[0] - b1[1] == 60 for b1, b2 in zip(b, b[1:]))


@pytest.mark.parametrize("pfun", [pval_hb, pval_betting])
def test_pvalues_valid_under_null(pfun):
    """Under H0 (E[X] = alpha) the probability of p <= 0.1 must not exceed 0.1 (with Monte Carlo tolerance)."""
    rng = np.random.default_rng(0)
    alpha = 0.2
    ps = np.array([pfun((rng.random(80) < alpha).astype(float), alpha) for _ in range(400)])
    assert (ps <= 0.1).mean() <= 0.1 + 0.04
    # and it has power when the risk is far below alpha
    ps1 = np.array([pfun((rng.random(80) < 0.05).astype(float), alpha) for _ in range(100)])
    assert (ps1 <= 0.1).mean() > 0.5


def test_delayed_aci_long_run_bound():
    rng = np.random.default_rng(1)
    T, h, g, alpha = 4000, 10, 0.02, 0.1
    scale = np.r_[np.ones(T // 2), 3 * np.ones(T // 2)]   # distribution shift halfway through
    y = rng.normal(0, scale)
    cal = np.abs(rng.normal(0, 1, 500))
    lo, hi, err, _ = ACI.run_aci(np.zeros(T), np.zeros(T), y, cal, h, alpha, g, "delayed")
    assert abs(err.mean() - alpha) <= ACI.long_run_bound(T, h, g, alpha) + 1e-9
    _, _, err_s, _ = ACI.run_aci(np.zeros(T), np.zeros(T), y, cal, h, alpha, g, "static")
    assert err_s.mean() > 0.2                          # without adaptation coverage collapses


def test_aci_delayed_uses_no_future_labels():
    """The interval at origin t must not depend on y[t-h+1 .. ]: change y after t-h and the interval at t stays the same."""
    rng = np.random.default_rng(2)
    T, h = 300, 5
    y = rng.normal(size=T); cal = np.abs(rng.normal(size=200))
    lo1, *_ = ACI.run_aci(np.zeros(T), np.zeros(T), y, cal, h, 0.1, 0.05, "delayed")
    for variant in ("delayed", "regime_delayed"):
        y2 = y.copy(); y2[200 - h + 1:] += 100
        reg = np.arange(T) % 3
        a, *_ = ACI.run_aci(np.zeros(T), np.zeros(T), y, cal, h, 0.1, 0.05, variant, reg)
        b, *_ = ACI.run_aci(np.zeros(T), np.zeros(T), y2, cal, h, 0.1, 0.05, variant, reg)
        assert np.array_equal(a[:201], b[:201])


def test_quantile_tracking_finite_delayed_and_adaptive():
    rng = np.random.default_rng(5)
    T, h = 6000, 10
    y = rng.normal(size=T) * np.r_[np.ones(T // 2), 4 * np.ones(T // 2)]
    cal = np.abs(rng.normal(size=400)); reg = np.arange(T) % 2; z = np.zeros(T)
    lo, hi, err, _ = ACI.run_quantile_tracking(z, z, y, cal, h, 0.1, 0.05, reg)
    assert np.isfinite(hi - lo).all() and abs(err.mean() - 0.1) < 0.03
    y2 = y.copy(); y2[200 - h + 1:] += 1e6                # a label that has not arrived must have no influence
    lo2, *_ = ACI.run_quantile_tracking(z, z, y2, cal, h, 0.1, 0.05, reg)
    assert np.array_equal(lo[:201], lo2[:201])


def synthetic_raw(n_trips=12, n=900, seed=0):
    rng = np.random.default_rng(seed)
    cfg = yaml.safe_load(open("configs/berlin_v2x_v3.yaml", encoding="utf-8"))
    rows = []
    for i in range(n_trips):
        dev = ["pc1", "pc4", "pc2", "pc3"][i % 4]; op = 1 if dev in ("pc1", "pc4") else 2
        ts = pd.date_range("2021-06-01", periods=n, freq="1s", tz="Europe/Berlin") + pd.Timedelta(hours=i)
        snr = np.cumsum(rng.normal(0, 0.3, n)) + 15
        ping = np.exp(3.5 - 0.05 * np.roll(snr, -10) + rng.normal(0, 0.2, n))   # SNR leads delay by 10 s
        cell = np.cumsum(rng.random(n) < 0.02)
        d = {"operator": op, "device": dev, "measurement": i, "measured_qos": "delay", "direction": "downlink",
             "ping_ms": ping, "datarate": np.nan, "PCell_Cell_Identity": cell}
        for c in cfg["data"]["covariates"]:
            d[c] = rng.normal(size=n)
        d["PCell_SNR_1"] = snr
        rows.append(pd.DataFrame(d, index=ts))
    return pd.concat(rows), cfg


def test_pipeline_synthetic_end_to_end():
    from src.pipeline_v3 import run_fold
    raw, cfg = synthetic_raw()
    cfg["data"]["task"] = "delay"; cfg["data"]["min_trip_s"] = 300
    cfg["train"].update(epochs=2, batch_size=512)
    cfg["model"]["d_model"] = 16
    cfg["ltt"]["n_base"] = 10
    cfg["aci"]["gammas"] = [0.01]
    trips = build_trips(raw, cfg)
    info = summarize(trips)
    assert len(info) == 12 and trips.handover.sum() > 0
    fold = trip_folds(info, 4, 0.33, 0.2)[0]
    r = run_fold(trips, fold, cfg, seed=0)
    assert r["n_events"]["test"] > 0
    assert 0.0 <= r["bands"]["simultaneous"]["simultaneous_coverage"] <= 1.0
    assert set(r["policies"]) == {"joint_ltt", "joint_ltt_trip_units", "calm_style", "heuristic_p05"}


def test_batches_match_trip_windows():
    """Windows built from GPU indices must equal direct slices and must not cross trip boundaries."""
    from types import SimpleNamespace
    from src.pipeline_v3 import OriginTensors
    L, H, ns = 5, 2, [20, 30]
    xs = [np.arange(n, dtype=float)[:, None] + 1000 * i for i, n in enumerate(ns)]
    trips = []
    for i, n in enumerate(ns):
        y = np.tile(np.arange(n, dtype=float)[:, None] + 1000 * i, (1, H)); y[10] = np.nan
        trips.append(SimpleNamespace(y_future_n=y, onset=np.zeros((n, H)), last_n=y[:, 0] * 0 + np.arange(n) + 1000 * i))
    ds = OriginTensors(trips, xs, L, "cpu")
    assert len(ds) == sum(n - (L - 1) - 1 for n in ns)
    for x, la, y, _ in ds.batches(7, shuffle=True):
        assert (la[:, 0] == x[:, -1, 0]).all()               # the last value comes from the same origin
        assert (x[:, -1, 0] == y[:, 0, 0]).all()             # last step of the window = the origin
        assert (x[:, -1, 0] - x[:, 0, 0] == L - 1).all()     # one trip, in order


def test_irish_loader(tmp_path):
    from src.data.irish_5g import load_irish
    d = tmp_path / "Download" / "Driving"; d.mkdir(parents=True)
    head = "Timestamp,Speed,RAWCELLID,NetworkMode,RSRP,RSRQ,SNR,CQI,RSSI,DL_bitrate,State\n"
    rows = ["2020.01.01_00.00.00,1,7,5G,-90,-10,5,9,-80,100,D", "2020.01.01_00.00.00,1,7,5G,-90,-10,5,9,-,300,D",
            "2020.01.01_00.00.03,1,8,LTE,-90,-10,-,9,-80,0,I"]
    (d / "a.csv").write_text(head + "\n".join(rows))
    r = load_irish(str(tmp_path))
    assert len(r) == 4 and r.datarate.iloc[0] == 200_000      # mean of duplicated seconds, kbps -> bit/s
    assert r.datarate.iloc[1] == 200_000 and r.datarate.iloc[2:].isna().all()  # fill 1 s only; idle = NaN


def test_residual_starts_from_last_value():
    """With a zero regression head the residual prediction must equal persistence exactly."""
    import torch
    from src.models.multitask import SLAMultiTask
    m = SLAMultiTask(3, 1, [1, 10], [0.05, 0.5, 0.95], "lstm", 8, 1, 0.0, 6).eval()
    for p in m.reg_head.parameters():
        torch.nn.init.zeros_(p)
    q, _ = m(torch.randn(4, 6, 3), torch.arange(4.0)[:, None])
    assert torch.equal(q, torch.arange(4.0)[:, None, None, None].expand(4, 2, 1, 3))


@pytest.mark.parametrize("kind", ["normal", "drift", "adversarial_hi", "switch"])
def test_regime_delayed_bound(kind):
    """The bound per regime must hold for any sequence, including adversarial ones."""
    rng = np.random.default_rng(3)
    T, alpha = 3000, 0.1
    y = {"normal": rng.normal(size=T), "drift": rng.normal(size=T) * np.linspace(0.1, 20, T),
         "adversarial_hi": np.full(T, 1e9), "switch": np.where((np.arange(T) // 200) % 2, 1e9, 0.0)}[kind]
    reg = rng.choice(3, size=T, p=[0.8, 0.15, 0.05])
    cal = np.abs(rng.normal(size=300))
    for h in (1, 10, 60):
        for g in (0.005, 0.05):
            _, _, err, _ = ACI.run_aci(np.zeros(T), np.zeros(T), y, cal, h, alpha, g, "regime_delayed", reg)
            for r in range(3):
                e = err[reg == r]
                assert abs(e.mean() - alpha) <= ACI.regime_bound(len(e), h, g, alpha) + 1e-9


@pytest.mark.parametrize("kind", ["normal", "max", "min", "switch"])
def test_quantile_tracking_regime_bound(kind):
    rng = np.random.default_rng(7)
    T, alpha, B = 3000, 0.1, 5.0
    y = {"normal": np.clip(rng.normal(size=T), -B, B), "max": np.full(T, B), "min": np.zeros(T),
         "switch": np.where((np.arange(T) // 150) % 2, B, 0.0)}[kind]           # the scores |y| lie in [0, B]
    reg = rng.choice(3, size=T, p=[0.8, 0.15, 0.05])
    cal = np.abs(np.clip(rng.normal(size=300), -B, B))
    scale = np.quantile(cal, 0.99) - np.quantile(cal, 0.5)
    for h in (1, 10, 60):
        for eta in (0.02, 0.5):
            _, _, err, _ = ACI.run_quantile_tracking(np.zeros(T), np.zeros(T), y, cal, h, alpha, eta, reg)
            for r in range(3):
                e = err[reg == r]
                assert abs(e.mean() - alpha) <= ACI.qt_regime_bound(len(e), h, eta * scale, alpha, 0, B) + 1e-9


def test_v2i_loader_chronological(tmp_path):
    from src.data.v2i import COLS, load_v2i, v2i_folds
    n = 3000
    t = pd.date_range("2022-01-01 15:36:00", periods=n, freq="1s")
    d = pd.DataFrame({c: np.ones(n) for c in COLS}).assign(gps_time=t.strftime("%H%M%S").astype(int), ul_mbps=np.arange(n) / 100)
    (tmp_path / "d.csv").write_text("licence text\n" + d.to_csv(index=False))
    cfg = yaml.safe_load(open("configs/v2i_v3.yaml", encoding="utf-8"))
    trips = build_trips(load_v2i(tmp_path), cfg)
    assert trips.y.iloc[100] == pytest.approx(1e6) and trips.handover.sum() == 0
    folds = v2i_folds(summarize(trips))
    for f in folds:
        seg = [trips[trips.trip_id.isin(f[k])].timestamp for k in ("train", "val", "cal", "test")]
        assert all(b.min() - a.max() > pd.Timedelta("60s") for a, b in zip(seg, seg[1:]))       # gap >= horizon
    te = [set(trips[trips.trip_id.isin(f["test"])].timestamp) for f in folds]
    assert not te[0] & te[1]


def test_tabular_features_use_only_past():
    from src.models.baselines import tabular
    x = np.random.default_rng(0).normal(size=(200, 4))
    z = x.copy(); z[120:] = 99.0
    a, b = tabular(x, 60), tabular(z, 60)
    np.testing.assert_array_equal(np.nan_to_num(a[:120]), np.nan_to_num(b[:120]))


def test_handover_conditioned_scores():
    T = 400
    grp = np.r_[np.zeros(T // 2, int), np.ones(T // 2, int)]
    cal = {0: np.linspace(0, 1, 200), 1: np.linspace(0, 10, 200)}
    lo, hi, err, _ = ACI.run_aci(np.zeros(T), np.zeros(T), np.zeros(T), np.r_[cal[0], cal[1]], 5, 0.1, 0.01, "static",
                                 cal_groups=cal, group=grp)
    assert hi[0] == pytest.approx(0.9, abs=0.02) and hi[-1] == pytest.approx(9.0, abs=0.2)


@pytest.mark.parametrize("bb", ["dlinear", "itransformer"])
def test_new_backbones_shape(bb):
    import torch
    from src.models.multitask import DLinearMultiTask, SLAMultiTask
    H, Q = [1, 5, 10], [0.05, 0.5, 0.95]
    m = DLinearMultiTask(6, H, Q) if bb == "dlinear" else SLAMultiTask(6, 1, H, Q, bb, 16, 1, 0.0, 60)
    x, last = torch.randn(4, 60, 6), torch.randn(4, 1)
    q, v = m(x, last)
    assert q.shape == (4, 3, 1, 3) and v.shape == (4, 3, 1)
    if bb == "dlinear":
        assert torch.allclose(q, last[:, None, :, None].expand_as(q))          # starting point = persistence


def test_dm_size_and_power_under_autocorrelation():
    """Under strong autocorrelation HAC must control the false rejection rate; without HAC it is far above 5%."""
    from src.eval.stats import dm_test
    rng = np.random.default_rng(0)
    trip = np.repeat(np.arange(10), 600)
    rej = {0: 0, 60: 0}
    for _ in range(200):
        e = rng.normal(size=6000); d = np.empty(6000); d[0] = e[0]
        for i in range(1, 6000):
            d[i] = (0.9 * d[i - 1] if i % 600 else 0) + e[i]
        for bw in rej:
            rej[bw] += dm_test(d, trip, bw)["p"] < 0.05
    assert rej[60] / 200 < 0.12 and rej[0] / 200 > 0.4
    assert dm_test(d + 2, trip, 60)["p"] < 0.01


def test_holm_and_cluster_bootstrap():
    from src.eval.stats import bootstrap_weights, ci, cluster_ids, holm
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    trip, t = np.repeat([3, 7], 400), np.tile(np.arange(400), 2)
    assert cluster_ids(trip, t, 180).max() + 1 == 6 and cluster_ids(trip, t, None).max() + 1 == 2
    W = bootstrap_weights(50, 2000)
    x = np.random.default_rng(1).normal(size=50)
    lo, hi = ci(W @ x / 50)
    assert lo < x.mean() < hi and (hi - lo) == pytest.approx(3.92 * x.std() / 50 ** 0.5, rel=0.15)


def test_zeroshot_alignment_and_onset_direction(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from src.models.baselines import make_zeroshot
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/processed/zeroshot").mkdir(parents=True)
    n, y = 5, np.arange(5.0)
    q = np.stack([np.stack([y - 1, y, y + 1], -1)] * 2, 1)
    np.savez(tmp_path / "data/processed/zeroshot/m_d_k.npz", q=q, trip=np.full(n, 3), y=y)
    kw = dict(cfg={"data": {"dataset": "d", "task": "k"}}, tau_n=np.array([2.0]))
    for sign in (1.0, -1.0):
        pred, _ = make_zeroshot("m")(None, None, [0.05, 0.5, 0.95], 60, sign=sign, **kw)
        qq, p = pred(NS(trip_id=3, n=n, y=y), None)
        assert p[2, 0] == pytest.approx(0.5) and (np.diff(p[:, 0]) * sign > 0).all()     # moving towards a violation
    with pytest.raises(ValueError):
        pred(NS(trip_id=3, n=n, y=y + 1), None)


def test_qt_adaptive_matches_v1_and_is_causal():
    from src.calibration import qt_adaptive as QA
    rng = np.random.default_rng(3)
    T, h = 1500, 30
    y = rng.normal(size=T) * np.where(np.arange(T) > 700, 3, 1)
    reg = rng.integers(0, 3, T)
    cal = rng.normal(size=800)
    cl, ch, cg = -1 - cal, cal - 1, rng.integers(0, 3, 800)
    lo, hi, err = QA.run(np.full(T, -1.0), np.full(T, 1.0), y, cl, ch, cg, h, reg, reg, [QA.V1, *QA.GRID])
    l0, h0, e0, _ = ACI.run_quantile_tracking(np.full(T, -1.0), np.full(T, 1.0), y, np.maximum(cl, ch), h, 0.1, 0.02, reg)
    np.testing.assert_allclose(lo[:, 0], l0); np.testing.assert_allclose(hi[:, 0], h0); np.testing.assert_array_equal(err[:, 0], e0)
    y2 = y.copy(); y2[800:] = 50.0                              # the label of origin o becomes known at o + h
    lo2, _, _ = QA.run(np.full(T, -1.0), np.full(T, 1.0), y2, cl, ch, cg, h, reg, reg, [QA.V1, *QA.GRID])
    np.testing.assert_array_equal(lo2[: 800 + h], lo[: 800 + h])
    assert np.isfinite(hi - lo).all()


def test_qt_selection_rule():
    from src.calibration.qt_adaptive import select
    assert select(np.array([[0.8, 0.9, 1.0]]), np.array([[0.05, 0.02, 0.01]])) == 1
    assert select(np.array([[0.8, 0.9, 1.0]]), np.array([[0.09, 0.07, 0.05]])) == 2


def test_qt_v2_smaller_step_only_beyond_5s():
    from src.calibration import qt_adaptive as QA
    rng = np.random.default_rng(1)
    y, cal, g = rng.normal(size=900) * 2, rng.normal(size=500), np.zeros(900, int)
    for h in (1, 5, 60):
        lo, hi, _ = QA.run(np.full(900, -1.0), np.full(900, 1.0), y, -1 - cal, cal - 1, np.zeros(500, int), h, g, g, [QA.V1, QA.V2])
        same = np.allclose(hi[:, 0], hi[:, 1])
        assert same == (h <= 5)
    assert np.abs(np.diff(hi[:, 1])).max() < np.abs(np.diff(hi[:, 0])).max()


def test_conext26_segments_split_directions():
    from src.data.conext26 import segments
    dl = np.r_[np.full(120, 50.0), np.full(120, 0.2), np.zeros(40)]
    ul = np.r_[np.full(120, 0.3), np.full(120, 20.0), np.zeros(40)]
    dl[60:68] = 0.0                                    # a short disturbance in the middle stays within one segment
    s = [x for x in segments(dl, ul) if x[2] - x[1] >= 80]   # short spurious pieces are dropped by build_trips through min_trip_s
    assert [x[0] for x in s] == ["downlink", "uplink"] and all(105 <= b - a <= 125 for _, a, b in s)
    assert s[0][2] <= 120 + 8 and s[1][1] >= 120 - 8


def test_conext26_joins_contiguous_fragments_and_column_spelling(tmp_path):
    from src.data.conext26 import S, _runs
    def frag(i, op, t, col):
        pd.DataFrame({"Operator": op, "Timestamp": t, S.format("DL"): 1.0, S.format("UL"): 2.0, col: -90.0}).to_parquet(tmp_path / f"run_{i:05d}.parquet")
    frag(0, "T-Mobile", np.arange(0, 50, 0.5), "LTE KPI PCell Serving RSRP [dBm]")
    frag(1, "Verizon", np.arange(0, 50, 0.5), "LTE KPI PCell Serving RSRP[dBm]")
    frag(2, "T-Mobile", np.arange(50, 99, 0.5), "LTE KPI PCell Serving RSRP [dBm]")    # continuation
    frag(3, "T-Mobile", np.arange(130, 150, 0.5), "LTE KPI PCell Serving RSRP [dBm]")  # a 31 s gap: new run
    r = list(_runs(str(tmp_path)))
    assert [(x.Operator.iloc[0], len(x)) for x in r] == [("T-Mobile", 198), ("Verizon", 100), ("T-Mobile", 40)]
    assert all("LTE KPI PCell Serving RSRP[dBm]" in x for x in r)


def test_session_splits_disjoint():
    from src.data.splits import measurement_of, session_folds, session_transfer
    info = pd.DataFrame([dict(trip_key=f"op{1 + (d in (2, 3))}-pc{d}-m{m}-p0", operator=1 + (d in (2, 3)), device=f"pc{d}") for m in range(8) for d in (1, 2, 3, 4) if not (m > 4 and d in (2, 4))])
    ms = measurement_of(info)
    F, T = session_folds(info, 5, .33, .15), session_transfer(info, .15, .33)
    assert sorted(np.concatenate([f["test"] for f in F])) == list(info.index) and T
    for f in F + T:
        s = [set(ms[f[p]]) for p in ("train", "val", "cal", "test")]
        assert all(s) and not any(s[i] & s[j] for i in range(4) for j in range(i))


def test_lead_features_causal():
    from src.data.lead import LEAD, add_lead
    n, t0 = 400, pd.Timestamp("2021-06-22 10:00", tz="Europe/Berlin"); ts = pd.date_range(t0, periods=n, freq="1s"); rng = np.random.default_rng(0)
    def car(dev, tid, off):
        lat = 52.5 + (np.arange(n) + off) * 1e-4
        tr = pd.DataFrame(dict(trip_id=tid, trip_key=f"op1-{dev}-m0-p0", device=dev, timestamp=ts, y=rng.uniform(2e3, 1e6, n), cell_id=1, secs_since_ho=50.0, PCell_SNR_1=1.0, PCell_RSRP_max=-80.0))
        return tr, pd.DataFrame(dict(measurement=0, device=dev, Latitude=lat, Longitude=13.3), index=ts)
    (a, ra), (b, rb) = car("pc1", 0, 0), car("pc4", 1, 5); T, raw = pd.concat([a, b], ignore_index=True), pd.concat([ra, rb])
    cfg = {"data": {"y_floor": 1000}}; X = add_lead(T, raw, cfg)
    f = X[X.device == "pc1"]; assert f.l_present.iloc[10:].eq(1).all() and X[X.device == "pc4"].l_present.eq(0).all()
    assert f.l_lag.iloc[50:].between(5, 8).all() and np.allclose(f.l_y, np.log(b.y))
    T2, raw2 = T.copy(), raw.copy(); fut = T2.timestamp > ts[200]; T2.loc[fut & (T2.device == "pc4"), "y"] = 1.0; raw2.loc[raw2.index > ts[200], "Latitude"] = 0.0
    g = add_lead(T2, raw2, cfg); g = g[g.device == "pc1"]
    pd.testing.assert_frame_equal(f[LEAD].iloc[:201], g[LEAD].iloc[:201])
    h = add_lead(T, raw, cfg, 120); h = h[h.device == "pc1"]; assert np.allclose(h.l_y.iloc[120:], np.log(b.y.iloc[:-120]))
