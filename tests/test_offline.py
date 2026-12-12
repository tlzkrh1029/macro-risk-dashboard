"""Offline checks for weekly.py and aicredit.py: no network, no API key, nothing written to data/ or records/.

    python tests/test_offline.py

The series are synthetic random walks on real-looking calendars (stock and bond holidays, FRED's next-day
series stopping a business day early). The checks are about the logic, not about markets.
"""

import json
import math
import os
import random
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import aicredit as a  # noqa: E402
import weekly as w  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="dashboard-test-"))
w.SCORE_ROWS = TMP / "scorecard_rows.json"  # never the repository's file
BOND_ONLY = {"2025-10-13", "2025-11-11", "2026-10-12", "2026-11-11"}  # bond market closed, stocks open
BOTH = {"2025-11-27", "2025-12-25", "2026-01-01", "2026-04-03", "2026-07-03", "2026-09-07", "2026-11-26"}


def days(start, end, skip):
    return pd.DatetimeIndex([d for d in pd.bdate_range(start, end) if str(d.date()) not in skip])


def walk(rng, index, start, vol, lo, hi, pull=0.0):
    out, v = [], start
    for _ in index:
        v = min(hi, max(lo, v + rng.gauss(0, vol) + pull * (start - v)))
        out.append(v)
    return pd.Series(out, index=index)


def make(seed=1, end="2026-12-09", lag=True):
    """A series dict shaped like load_all()'s. With lag, FRED's next-day series stop one business day early."""
    rng = random.Random(seed)
    end = pd.Timestamp(end)
    start = end - timedelta(days=1150)
    stock, bond = days(start, end, BOTH), days(start, end, BOTH | BOND_ONLY)
    s = {"dgs10": walk(rng, bond, 4.4, 0.045, 3.2, 5.6).round(2), "dgs2": walk(rng, bond, 4.2, 0.05, 3.0, 5.4).round(2),
         "dfii10": walk(rng, bond, 2.0, 0.035, 1.2, 3.2).round(2), "acmtp10": walk(rng, bond, 0.4, 0.02, -0.4, 1.3),
         "move": walk(rng, bond, 95, 3.0, 60, 190, 0.03), "hy": (walk(rng, bond, 320, 5.0, 240, 620, 0.01) / 100).round(2),
         "vix": walk(rng, stock, 17, 1.0, 11, 60, 0.05), "dxy": walk(rng, stock, 102, 0.3, 92, 112)}
    s["t10yie"] = (s["dgs10"] - s["dfii10"]).round(2)
    s["spx"] = pd.Series([5000 * math.exp(x) for x in pd.Series([rng.gauss(0.0004, 0.009) for _ in stock]).cumsum()], index=stock)
    cal = pd.date_range(start, end)
    s["btc"] = pd.Series([60000 * math.exp(x) for x in pd.Series([rng.gauss(0.0005, 0.028) for _ in cal]).cumsum()], index=cal)
    full = {k: v.copy() for k, v in s.items()}
    if lag:
        cut = bond[bond < end][-1]
        for k in ("dgs10", "dgs2", "dfii10", "acmtp10", "hy"):
            s[k] = s[k].loc[:cut]
    return s, full


def flat(value_now, value_then, index):
    """A series that sat at value_then and steps to value_now for its last 10 days."""
    return pd.Series([value_then] * (len(index) - 10) + [value_now] * 10, index=index)


def test_rule_and_ties():
    idx = pd.bdate_range("2026-01-01", "2026-12-04")
    f = pd.Timestamp("2026-12-04")
    s = {"dgs10": flat(5.00, 4.90, idx), "dgs2": flat(4.80, 4.70, idx), "dfii10": flat(2.90, 2.80, idx),
         "t10yie": flat(2.10, 2.10, idx), "acmtp10": flat(0.60, 0.60, idx),
         "move": flat(121.0, 100.0, idx), "hy": flat(3.44, 3.00, idx), "vix": flat(25.9, 20.0, idx), "dxy": flat(103.1, 100.0, idx)}
    rec = w.compute(s, f)
    assert [r["over"] for r in rec["spread"]] == [True, False, False, True], rec["spread"]   # +21%, +14.7%, +29.5%, +3.1%
    assert rec["hits"] == 2 and rec["verdict"] == "경계" and not rec["caution"]
    assert rec["regime"]["name"] == "금리 외 요인"                                         # 10y +10bp: under the 15bp line
    assert w.hits_on(s, f) == rec["hits"]
    # the 2y and the real yield both moved +10bp: one shared first place, whatever the float noise says
    ranks = {r["key"]: (r["rank"], r["tie"]) for r in rec["rates"]}
    assert ranks["dgs2"] == (1, True) and ranks["dfii10"] == (1, True) and ranks["t10yie"][0] == 3, ranks
    assert rec["cause"] == ["2년물", "10년 실질"]
    assert abs(rec["slope"]["value"] - 20) < 1e-6 and abs(rec["slope"]["change_bp"]) < 1e-6
    # every indicator over: 스트레스, and the 12-week look agrees
    s["hy"], s["vix"] = flat(3.50, 3.00, idx), flat(27.0, 20.0, idx)
    s.pop("_hits", None)
    rec = w.compute(s, f)
    assert rec["hits"] == 4 and rec["verdict"] == "스트레스" and rec["hits12"] == 4


def test_caution_flags():
    idx = pd.bdate_range("2026-01-01", "2026-12-04")
    f = pd.Timestamp("2026-12-04")
    calm = {"dgs10": flat(5.0, 5.0, idx), "dgs2": flat(4.8, 4.8, idx), "dfii10": flat(2.9, 2.9, idx), "t10yie": flat(2.1, 2.1, idx),
            "acmtp10": flat(0.6, 0.6, idx), "move": flat(100, 100, idx), "hy": flat(3.0, 3.0, idx), "vix": flat(20, 20, idx),
            "dxy": flat(100, 100, idx)}
    rec = w.compute(dict(calm), f)
    assert rec["verdict"] == "안정" and rec["flags"] == [] and not rec["caution"]
    # a slow grind: +0.35% a day for 12 weeks is +7% over 4 weeks (under the +15% line) and +23% over 12
    grind = [3.0 * 1.0035 ** max(0, i - (len(idx) - 60)) for i in range(len(idx))]
    s = dict(calm, hy=pd.Series(grind, index=idx))
    s["dxy"] = pd.Series([100.0] * (len(idx) - 45) + [103.5] * 45, index=idx)   # stepped up 9 weeks ago: flat over 4 weeks
    rec = w.compute(s, f)
    assert rec["verdict"] == "안정" and rec["hits12"] == 2, (rec["hits"], rec["hits12"], [r["change12_pct"] for r in rec["spread"]])
    assert [x["key"] for x in rec["flags"]] == ["cum"] and rec["caution"] and len(rec["reasons"]) == 1
    assert any("신용(+23%)과 달러(+3.5%)가 기준 폭을 넘게" in line for line in rec["reading"]), rec["reading"]
    assert "안정(유의)" in w.render_text(rec) and "  유의: 12주 전과 비교하면" in w.render_text(rec)
    one = w.compute(dict(calm, hy=pd.Series(grind, index=idx)), f)             # one indicator is enough for the mark
    assert one["hits12"] == 1 and one["caution"] and any("신용(+23%)이 기준 폭을 넘게" in line for line in one["reading"]), one["reading"]
    # a 10y move of 15bp or more with nothing else over: scored as a candidate, marks nothing
    s = dict(calm, dgs10=flat(5.2, 5.0, idx), dfii10=flat(3.1, 2.9, idx))
    rec = w.compute(s, f)
    assert [x["key"] for x in rec["flags"]] == ["rate"] and rec["regime"]["name"] == "질서 있는 금리 상승"
    assert not rec["caution"] and rec["reasons"] == [] and "유의" not in w.render_text(rec)
    # over two weeks ago, back under now: the verdict returns to 안정; the candidate is scored, the mark stays off
    spike = pd.Series([20.0] * (len(idx) - 20) + [30.0] * 10 + [20.0] * 10, index=idx)
    s = dict(calm, vix=spike)
    rec = w.compute(s, f)
    assert rec["verdict"] == "안정" and [x["key"] for x in rec["flags"]] == ["recent"], rec["flags"]
    assert not rec["caution"] and not any("지나지 않았습니다" in line for line in rec["reading"])
    # a verdict other than 안정 never carries the mark or its lines, whatever the 12-week look says
    s = dict(calm, hy=pd.Series(grind, index=idx), vix=flat(27.0, 20.0, idx))
    rec = w.compute(s, f)
    assert rec["verdict"] == "경계" and rec["hits12"] == 2 and not rec["caution"] and "유의" not in w.render_text(rec)


def test_alignment_and_treasury():
    s, full = make(seed=3)
    day = pd.Timestamp("2026-12-09")
    rec = w.compute(dict(s), day, live=True)
    t, real, be = rec["total"], rec["rates"][1], rec["rates"][2]
    assert rec["rates_asof"] == "2026-12-08" and t["dates"] == real["dates"] == be["dates"] == rec["rates"][0]["dates"]
    assert abs(t["value"] - real["value"] - be["value"]) < 0.0051          # the three lines add up on one day
    assert rec["provisional"] and any("금리 네 줄" in n for n in rec["notes"])
    # a Treasury feed that agrees with FRED on the shared days supplies the missing day
    def feed(name, month, src=full):
        rows = {}
        for d in src["dgs10"].index:
            if d.strftime("%Y%m") == month:
                rows[d] = ({"BC_10YEAR": f"{src['dgs10'].loc[d]:.2f}", "BC_2YEAR": f"{src['dgs2'].loc[d]:.2f}"}
                           if name == "daily_treasury_yield_curve" else {"TC_10YEAR": f"{src['dfii10'].loc[d]:.2f}"})
        return rows
    w._treasury, ok, notes = feed, dict(s), []
    w.treasury_extend(ok, notes, today=day.date())
    assert ok["dgs10"].index.max() == day and len(notes) == 1 and "_treasury_failed" not in ok
    rec = w.compute(ok, day, live=True)
    assert rec["rates_asof"] == "2026-12-09" and abs(rec["total"]["value"] - full["dgs10"].loc[day]) < 1e-9
    # a feed that disagrees (a renamed field, a shifted column) is never mixed in
    wrong = {k: (v + 0.5 if k in ("dgs10",) else v) for k, v in full.items()}
    w._treasury, bad, notes = (lambda name, month: feed(name, month, wrong)), dict(s), []
    w.treasury_extend(bad, notes, today=day.date())
    assert bad["dgs10"].index.max() == pd.Timestamp("2026-12-08") and bad.get("_treasury_failed") and notes == []
    # no answer at all: same fallback
    def down(name, month):
        raise OSError("no route")
    w._treasury, off = down, dict(s)
    w.treasury_extend(off, [], today=day.date())
    assert off.get("_treasury_failed")


def test_scorecard_and_page():
    s, _ = make(seed=5, end="2026-12-04", lag=False)
    f = pd.Timestamp("2026-12-04")
    sc = w.scorecard(s, f, save=True)
    by = {(x["verdict"], x["label"]): x for x in sc["summary"]}
    assert by[("안정", "유의 없음")]["n"] + by[("안정", "유의")]["n"] == by[("안정", "안정")]["n"]
    assert sum(by[(v, v)]["n"] for v in ("안정", "경계", "스트레스")) == by[("전체", "전체")]["n"] > 100
    for field in ("fell", "credit"):
        m = sc["misses"][field]
        assert m["calm"] + m["caution"] + m["alert"] == m["n"] and sc["episodes"][field]["n"] <= m["n"]
    assert w.summarize([])["summary"][-1]["n"] == 0 and w.summarize([])["recent"] == []   # nothing scored yet: empty tables, no error
    # candidates are scored on the 안정 weeks only, each as "the weeks it singles out" beside the rest
    calm = by[("안정", "안정")]["n"]
    assert len(sc["variants"]) == 7 and all(v["n"] + v["rest_n"] == calm for v in sc["variants"])
    assert sum(v["label"].startswith("규칙 후보") for v in sc["variants"]) == 2
    assert sum("현재 유의 기준" in v["label"] for v in sc["variants"]) == 1 and sc["mark"] == ["cum"]
    # the mark is the 12-week reason alone: its table row, the summary's 유의 row and the first candidate agree
    used = [x for x in sc["by_flag"] if x["used"]]
    assert len(used) == 1 and used[0]["n"] == by[("안정", "유의")]["n"] == sc["variants"][0]["n"]
    # weeks that slid out of FRED's window come back from the stored file, and only under the same rule
    kept = json.loads(w.SCORE_ROWS.read_text())
    assert kept["rule"] == w.RULE_VERSION and len(kept["rows"]) == by[("전체", "전체")]["n"]
    # the 12-week low is never above the value 4 weeks back, so that candidate can only add hits, never drop one
    assert all(r["low"] >= r["hits"] for r in kept["rows"]) and any(r["low"] > r["hits"] for r in kept["rows"])
    assert all(r["prev"] is None or 0 <= r["prev"] <= 4 for r in kept["rows"])
    later = {k: (v.loc[v.index.min() + timedelta(weeks=30):] if isinstance(v, pd.Series) else v) for k, v in s.items()}
    later.pop("_hits", None)
    sc2 = w.scorecard(later, f)
    assert sc2["kept"] > 20 and sc2["from"] == sc["from"] and sc2["summary"][-1]["n"] == sc["summary"][-1]["n"]
    w.RULE_VERSION, rule = "another-rule", w.RULE_VERSION
    assert w.scorecard(later, f)["kept"] == 0
    w.RULE_VERSION = rule
    # the page builds for a Friday, for a mid-week day, and with each optional source missing
    w.fred = lambda sid, tries=1: (s["hy"] / 3).round(2)
    w.yahoo = lambda t, tries=1: s["spx"] / 50
    mid = pd.Timestamp("2026-12-02")
    for day, live, drop in ((f, False, None), (mid, True, None), (f, False, "acmtp10"), (mid, True, "spx"), (f, False, "btc")):
        cur = dict(s, **{drop: None}) if drop else dict(s)
        cur.pop("_hits", None)
        rec = w.compute(cur, day, live=True) if live else w.weekly_record(cur, day)
        text = w.render_text(rec)
        assert "→ 판정:" in text and "→ 가장 크게 움직인 지표:" in text
        html = w.build_page(cur, rec, day).read_text()
        data = json.loads(html[html.index("const DATA = ") + 13:html.index(";\n", html.index("const DATA = "))])
        assert data["verdict"] == rec["verdict"] and len(data["history"]) == w.HISTORY_WEEKS and len(data["spark"]["slope"]) == w.SPARK_WEEKS
        # the page is one complete document (the platform no longer has to wrap it), and it names the tasks its buttons start
        assert html.startswith("<!DOCTYPE html>\n<html lang=\"ko\">\n<head>\n<meta charset=\"utf-8\">") and html.endswith("</script>\n</body>\n</html>\n")
        assert all(html.count(tag) == 1 for tag in ("<head>", "</head>", "<body>", "</body>", "<title>")) and "/*__DATA__*/null" not in html
        assert data["refresh"] == w.REFRESH_TASKS and set(data["refresh"]) == {"weekly", "ai"} and all(v.startswith("trig_") for v in data["refresh"].values())
        assert (data["spark"]["acmtp10"] == []) == (drop == "acmtp10") and "error" not in data["ai"], data["ai"].get("error")
        assert all(len(r["reading"]) >= 2 for r in [rec])
        card = data["scorecard"]
        assert (card.get("error") == "spx") == (drop == "spx")                      # without the S&P 500 only the scorecard goes
        if drop != "spx":
            assert (card["summary"][-1]["btc_n"] == 0) == (drop == "btc")           # without bitcoin only its column goes


def test_sec_user_agent():
    """The SEC contact setting: unset, unusable, and set (the fetch itself is a stand-in: no network here)."""
    keep_env, keep_cache, keep_fetch = os.environ.get("SEC_USER_AGENT"), a.SEC_CACHE, a.sec_company
    calls = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            a.SEC_CACHE = Path(tmp) / "sec.json"
            a.SEC_CACHE.write_text(json.dumps({"updated": "2026-10-21", "companies": {}}))
            a.sec_company = lambda cik, ua: calls.append((cik, ua)) or {"shares": 1, "shares_date": "2026-08-31", "debt": None, "lease": None, "cash": None, "cashflow": None}
            os.environ.pop("SEC_USER_AGENT", None)
            _, msg = a.load_sec()
            assert "설정되지 않아" in msg and "2026-10-21" in msg and not calls
            for bad, word in (("홍길동 name@example.com", "영문"), ("Gildong Hong", "이메일"), ("Gildong\tHong name@example.com", "영문")):
                os.environ["SEC_USER_AGENT"] = bad
                _, msg = a.load_sec()
                assert word in msg and "2026-10-21" in msg and not calls, msg
                assert "example.com" not in msg and "Gildong" not in msg       # the value itself is never shown
            os.environ["SEC_USER_AGENT"] = "  Gildong Hong name@example.com  "
            cache, msg = a.load_sec()
            assert msg is None and len(calls) == len(a.COMPANIES) and all(ua == "Gildong Hong name@example.com" for _, ua in calls)
            assert set(cache["companies"]) == {k for k, _, _, _ in a.COMPANIES} and json.loads(a.SEC_CACHE.read_text())["companies"]
    finally:
        a.SEC_CACHE, a.sec_company = keep_cache, keep_fetch
        if keep_env is None:
            os.environ.pop("SEC_USER_AGENT", None)
        else:
            os.environ["SEC_USER_AGENT"] = keep_env


def test_aicredit():
    fact = lambda start, end, val, form="10-Q": dict({"end": end, "val": val, "form": form, "filed": end}, **({"start": start} if start else {}))  # noqa: E731
    gaap = lambda **tags: {t: {"units": {"USD": rows}} for t, rows in tags.items()}  # noqa: E731
    g = gaap(NetCashProvidedByUsedInOperatingActivities=[fact("2025-06-01", "2025-08-31", 8100), fact("2025-06-01", "2026-05-31", 30000, "10-K"),
                                                        fact("2026-06-01", "2026-08-31", 23100)],
             PaymentsToAcquirePropertyPlantAndEquipment=[fact("2025-06-01", "2025-08-31", 8500), fact("2025-06-01", "2026-05-31", 60000, "10-K"),
                                                         fact("2026-06-01", "2026-08-31", 28500)],
             LongTermNotesAndLoans=[fact(None, "2026-08-31", 117700)], NotesPayableCurrent=[fact(None, "2026-08-31", 7600)],
             OperatingLeaseLiabilityCurrent=[fact(None, "2026-08-31", 4027)], OperatingLeaseLiabilityNoncurrent=[fact(None, "2026-08-31", 30594)],
             FinanceLeaseLiabilityCurrent=[fact(None, "2026-08-31", 749)], FinanceLeaseLiabilityNoncurrent=[fact(None, "2026-08-31", 8436)])
    cf = a._capex_ocf(g)
    assert cf["ttm"] == {"capex": 28500 + 60000 - 8500, "ocf": 23100 + 30000 - 8100, "end": "2026-08-31"}, cf
    # a second quarter that is also tagged alone: the year-to-date figure is the one read, not the quarter's
    for tag, ytd, q2 in (("NetCashProvidedByUsedInOperatingActivities", 40000, 16900), ("PaymentsToAcquirePropertyPlantAndEquipment", 50000, 21500)):
        g[tag]["units"]["USD"] += [fact("2026-06-01", "2026-11-30", ytd), fact("2026-09-01", "2026-11-30", q2),
                                   fact("2025-06-01", "2025-11-30", ytd // 2)]
    cf = a._capex_ocf(g)
    assert (cf["start"], cf["end"], cf["ocf"]) == ("2026-06-01", "2026-11-30", 40000), cf
    assert cf["ttm"] == {"capex": 50000 + 60000 - 25000, "ocf": 40000 + 30000 - 20000, "end": "2026-11-30"}, cf
    for tag in list(g):  # back to the first quarter for the checks below
        g[tag]["units"]["USD"] = [x for x in g[tag]["units"]["USD"] if x["end"] not in ("2026-11-30", "2025-11-30")]
    assert a._leases(g, a._debt(g)["date"]) == {"value": 43806, "date": "2026-08-31"} and a._leases(g, "2026-05-31") is None
    g = gaap(NetCashProvidedByUsedInOperatingActivities=[fact("2026-06-01", "2026-08-31", 23100)],
             PaymentsToAcquirePropertyPlantAndEquipment=[fact("2026-06-01", "2026-08-31", 28500)])
    assert a._capex_ocf(g)["ttm"] is None                                   # no earlier year on file: never a guess
    assert a._bpnum(399.7) == "399.7" and a._bpnum(179) == "179"
    # a report that names its data provider leads; a newer one that does not rides along beside it
    a.NEWS = TMP / "news.json"
    item = lambda bp, date, ok: {"key": "orcl", "cds_bp": bp, "date": date, "record_high": False, "confirmed": ok,  # noqa: E731
                                 "source": "x", "url": "https://example.com/a"}
    a.NEWS.write_text(json.dumps({"as_of": "2026-12-09", "items": [item(377, "2026-12-01", True), item(399.7, "2026-12-07", False)], "events": []}))
    main = a.load_news(pd.Timestamp("2026-12-09"))["items"][0]
    assert main["cds_bp"] == 377 and main["newer"]["cds_bp"] == 399.7
    a.NEWS.write_text(json.dumps({"as_of": "2026-12-09", "items": [item(377, "2026-11-01", True), item(399.7, "2026-12-07", False)], "events": []}))
    main = a.load_news(pd.Timestamp("2026-12-09"))["items"][0]
    assert main["cds_bp"] == 399.7 and not main["confirmed"] and "newer" not in main   # the confirmed one is stale


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    print("all offline checks passed")
