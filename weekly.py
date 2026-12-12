"""Fill the weekly record defined in DASHBOARD.md, and optionally build the dashboard page.

Usage:
    FRED_API_KEY=... python weekly.py                    # latest completed Friday
    FRED_API_KEY=... python weekly.py 2026-10-09         # a specific Friday
    FRED_API_KEY=... python weekly.py --save             # also write records/<date>.md
    FRED_API_KEY=... python weekly.py --page             # also write page/dashboard.html
    FRED_API_KEY=... python weekly.py --latest --page    # page for the latest US close (the page's refresh button)

--latest picks the latest US trading day whose close is in. On a Friday that is the weekly page; on any other
day it is a mid-week provisional page, which compares that close with the same weekday 4 weeks earlier and is
never saved as a weekly record.

Requires: pandas, requests, xlrd

The verdict is the 4-week rule of DASHBOARD.md and nothing else. Around it the page also carries a slower look
(12-week changes), caution flags on a 안정 reading, a curve-slope line and a scorecard that keeps score of all of
them; none of those feed the verdict. Offline checks: python tests/test_offline.py
"""

import io
import json
import math
import os
import re
import sys
import time
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
UA = {"User-Agent": "Mozilla/5.0"}
ACM_URL = "https://www.newyorkfed.org/medialibrary/media/research/data_indicators/ACMTermPremium.xls"
TREASURY_XML = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
TREASURY_FIELDS = {  # the three FRED (H.15) series that arrive a business day late -> (Treasury feed, XML field)
    "dgs10": ("daily_treasury_yield_curve", "BC_10YEAR"),
    "dgs2": ("daily_treasury_yield_curve", "BC_2YEAR"),
    "dfii10": ("daily_treasury_real_yield_curve", "TC_10YEAR"),
}
ALIGNED = ("dgs10", "dgs2", "dfii10", "t10yie")  # one Treasury close: always read on a day all four have
SCORE_ROWS = ROOT / "data" / "scorecard_rows.json"
RULE_VERSION = "2026-12-11"  # verdict thresholds of 2026-10-15; caution mark as narrowed on 2026-12-11. Bump it when either changes
CLOSE_HOUR_ET = 17   # a weekday's close counts from 17:00 New York time; Yahoo serves the unfinished bar before that
HISTORY_WEEKS = 12   # verdict strip on the page
SPARK_WEEKS = 13     # weekly points per sparkline
LONG_WEEKS = 12      # the second, slower look at every indicator: change over 12 weeks (the sparkline's span)
RECENT_WEEKS = 4     # scored as a candidate only: a verdict other than 안정 this many Fridays back
CUM_MIN = 1          # this many indicators past their threshold width over LONG_WEEKS put the caution mark on a 안정
YAHOO_DAYS = 1300    # enough to recompute the rule back to when FRED's HY OAS history starts
REGIME_BP = 15       # 10y 4-week move that counts as a direction for the regime label
SCORE_WEEKS = 8      # scorecard: what happened in the 8 weeks after each verdict
SCORE_DD = -5        # S&P 500 max drawdown (%) that counts as a fall
SCORE_HY = 50        # HY OAS max widening (bp) that counts as credit stress
SCORE_BTC = -20      # bitcoin max drawdown (%) that counts as a fall; scorecard only, optional

RATES = [  # (key, label, what it shows, source, id)
    ("dgs2", "2년물", "연준 정책 기대", "fred", "DGS2"),
    ("dfii10", "10년 실질", "성장과 긴축이 반영된 실질 비용", "fred", "DFII10"),
    ("t10yie", "10년 BE", "인플레이션 기대", "fred", "T10YIE"),
    ("acmtp10", "기간프리미엄", "재정·공급·불확실성", "acm", "ACMTP10"),
]
TOTAL = ("dgs10", "10년물", "10년 실질과 10년 BE를 더한 값", "fred", "DGS10")  # reference line, not ranked
SPREAD = [  # (key, label, what it shows, source, id, unit, threshold % over 4 weeks)
    ("move", "MOVE", "금리 변동성", "yahoo", "^MOVE", "", 20),
    ("hy", "HY OAS", "신용", "fred", "BAMLH0A0HYM2", "bp", 15),
    ("vix", "VIX", "주식 변동성", "yahoo", "^VIX", "", 30),
    ("dxy", "DXY", "글로벌 유동성", "yahoo", "DX-Y.NYB", "", 3),
]
OUTCOME = ("spx", "S&P 500", "", "yahoo", "^GSPC")  # scorecard only, not an indicator
BTC = ("btc", "비트코인", "", "yahoo", "BTC-USD")    # scorecard only, optional: one more outcome column
SLOPE = ("slope", "10년 − 2년", "장단기 금리 차이(곡선 기울기)")  # derived reference line, not ranked
PLAIN = {"move": "채권 변동성", "hy": "신용", "vix": "주식 변동성", "dxy": "달러"}
FLAG_LABELS = {"cum": f"{LONG_WEEKS}주 변화 기준 초과 {CUM_MIN}개 이상", "recent": f"해제 후 {RECENT_WEEKS}주 이내",
               "rate": f"10년물 {REGIME_BP}bp 이상 변동"}  # the facts scored beside a 안정 verdict
# The page's refresh buttons start these scheduled tasks through the viewer's Claude Code Remote connector (the artifact
# declares that connector with fire_trigger alone). The ids change only if a task is deleted and made again.
REFRESH_TASKS = {"weekly": "trig_01SAhru9EB33fdc2QQw44Hmy", "ai": "trig_01ABHEceSd7PWQZesNgNh7hz"}
# Which of them put the mark on a 안정 verdict. The first real scorecard (144 weeks, 2026-12-11) showed no difference
# in what followed for "recent" and "rate", so they are still scored as candidates but mark nothing.
CAUTION_KEYS = ("cum",)
REGIMES = {  # (10y direction, any transmission indicator over?) -> (name, meaning)
    ("상승", True): ("금리발 전이", "10년 금리가 오르면서 그 충격이 위험자산으로 번지고 있습니다."),
    ("횡보", True): ("금리 외 요인", "10년 금리는 크게 움직이지 않았는데 위험자산 쪽 지표가 기준을 넘었습니다."),
    ("하락", True): ("금리 하락 속 전이", "10년 금리가 내리는 가운데 위험자산 쪽 지표가 기준을 넘었습니다. 금리 상승이 번진 것은 아닙니다."),
    ("상승", False): ("질서 있는 금리 상승", "10년 금리는 올랐지만 위험자산 쪽 지표는 모두 기준 아래입니다."),
    ("횡보", False): ("큰 변화 없음", "10년 금리는 크게 움직이지 않았고, 위험자산 쪽 지표도 모두 기준 아래입니다."),
    ("하락", False): ("질서 있는 금리 하락", "10년 금리는 내렸고, 위험자산 쪽 지표는 모두 기준 아래입니다."),
}


def retry(fetch, *args, tries=3, wait=20):
    """Retry a fetch; a FRED maintenance window answers with an HTML page, which fails to parse as JSON."""
    for i in range(tries):
        try:
            return fetch(*args)
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
            if i == tries - 1:
                raise
            time.sleep(wait * (i + 1))


def _fred(series_id):
    r = requests.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={"series_id": series_id, "api_key": os.environ["FRED_API_KEY"], "file_type": "json",
                "observation_start": "2015-01-01"},
        timeout=60,
    )
    r.raise_for_status()
    obs = pd.DataFrame(r.json()["observations"])
    s = pd.to_numeric(obs["value"], errors="coerce")
    s.index = pd.to_datetime(obs["date"])
    return s.dropna()


def _yahoo(ticker):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(ticker)}"
           f"?period1={int(time.time()) - YAHOO_DAYS * 86400}&period2={int(time.time())}&interval=1d")
    j = requests.get(url, headers=UA, timeout=60).json()["chart"]["result"][0]
    s = pd.Series(j["indicators"]["quote"][0]["close"],
                  index=pd.to_datetime(j["timestamp"], unit="s").normalize()).dropna()
    return s[~s.index.duplicated(keep="last")]


def fred(series_id, tries=3):
    """FRED series with retries; a failure is re-raised without the request URL, which carries the API key."""
    try:
        return retry(_fred, series_id, tries=tries)
    except requests.RequestException as e:
        status = getattr(e.response, "status_code", "") or ""
        raise RuntimeError(f"FRED {series_id}: {type(e).__name__} {status}".strip()) from None


def yahoo(ticker, tries=3):
    return retry(_yahoo, ticker, tries=tries)


def acm(column):
    raw = requests.get(ACM_URL, headers=UA, timeout=120).content
    df = pd.read_excel(io.BytesIO(raw), sheet_name="ACM Daily")
    df["DATE"] = pd.to_datetime(df["DATE"], format="%d-%b-%Y")
    return df.set_index("DATE")[column].dropna()


def _treasury(feed, month):
    """One month of a Treasury daily feed: {day: {XML field: value}}. The feed is Atom XML with one entry a day."""
    r = requests.get(TREASURY_XML, params={"data": feed, "field_tdr_date_value_month": month}, headers=UA, timeout=30)
    r.raise_for_status()
    rows = {}
    for block in re.findall(r"<m:properties>(.*?)</m:properties>", r.text, re.S):
        day = re.search(r"<d:NEW_DATE[^>]*>(\d{4}-\d{2}-\d{2})", block)
        if day:
            rows[pd.Timestamp(day.group(1))] = dict(re.findall(r"<d:([A-Z0-9_]+)[^>]*>(-?\d+(?:\.\d+)?)</d:", block))
    return rows


def treasury_extend(series, notes, today=None):
    """Add Treasury's own same-day closes to the three FRED series that come a business day late.

    FRED publishes these (H.15) the next business day, while the 10y breakeven, MOVE, VIX and DXY are in on the day.
    Days are added only past FRED's last one, only when the feed agrees with FRED on the days both have (so a
    renamed field or a changed format can never slip a wrong number in), and only days all three series get,
    which keeps the 10y, its real part and the 2y on one close. Any failure leaves the FRED values as they are:
    compute() then reads the four Treasury lines on their latest common day.
    """
    today = today or date.today()
    months = sorted({today.strftime("%Y%m"), (today.replace(day=1) - timedelta(days=1)).strftime("%Y%m")})
    try:
        feeds, staged = {}, {}
        for key, (feed, field) in TREASURY_FIELDS.items():
            if feed not in feeds:
                feeds[feed] = {}
                for month in months:
                    feeds[feed].update(_treasury(feed, month))
            got = pd.Series({d: float(v[field]) for d, v in feeds[feed].items() if field in v}, dtype=float).sort_index()
            base = series[key]
            both = got.index.intersection(base.index)
            if len(both) < 3 or float((got[both] - base[both]).abs().max()) > 0.011:
                raise ValueError(f"{field} does not match FRED")
            new = got[got.index > base.index.max()]
            staged[key] = new[(new > -5) & (new < 25)]
        days = None
        for new in staged.values():
            days = new.index if days is None else days.intersection(new.index)
        if days is None or days.empty:
            return
        for key, new in staged.items():
            series[key] = pd.concat([series[key], new[days]]).sort_index()
        shown = ", ".join(f"{d.month}/{d.day}" for d in days)
        notes.append(f"10년물·2년물·10년 실질: FRED에 아직 없는 {shown} 값은 재무부 일별 금리 자료를 썼습니다")
    except Exception as e:  # noqa: BLE001 - optional source: compute() notes it only on a page where a day is missing
        print(f"warning: Treasury daily rates not used ({type(e).__name__})", file=sys.stderr)
        series["_treasury_failed"] = True


def load_all():
    loaders = {"fred": fred, "yahoo": yahoo, "acm": acm}
    series, notes = {}, []
    for key, _label, _what, source, sid, *_rest in RATES + SPREAD + [TOTAL]:
        try:
            series[key] = loaders[source](sid)
        except Exception as e:  # noqa: BLE001
            if key == "acmtp10":  # a reference line the verdict never uses: the page goes on without it
                print(f"warning: {sid} not loaded ({type(e).__name__})", file=sys.stderr)
                series[key] = None
                notes.append("기간프리미엄: 뉴욕 연은 자료를 받지 못해 이번 화면에서는 비워 두었습니다")
            elif key == "vix":    # FRED carries the same Cboe close a day later
                print(f"warning: {sid} not loaded from Yahoo ({type(e).__name__}), using FRED VIXCLS", file=sys.stderr)
                series[key] = fred("VIXCLS")
                notes.append("VIX: Yahoo 자료를 받지 못해 FRED 값을 썼습니다(하루 늦게 나옵니다)")
            else:
                raise
    for key, _label, _what, source, sid in (OUTCOME, BTC):
        try:  # the scorecard is optional; a failed S&P or bitcoin fetch must not stop the weekly record
            series[key] = loaders[source](sid)
        except Exception as e:  # noqa: BLE001
            print(f"warning: {sid} not loaded, its scorecard column is skipped ({type(e).__name__})", file=sys.stderr)
            series[key] = None
    spx = series[OUTCOME[0]]
    if spx is not None:  # Cboe quotes VIX on Memorial Day and Labor Day; such a quote is no close to compare with
        v = series["vix"]
        series["vix"] = v[v.index.isin(spx.index) | (v.index > spx.index.max())]
    treasury_extend(series, notes)
    series["_notes"] = notes
    return series


def on_or_before(s, d):
    """Value on the Friday, or the week's last trading day if Friday had no value."""
    window = s.loc[d - timedelta(days=4):d]
    if window.empty:
        raise ValueError(f"no data in the week ending {d.date()}")
    return window.index[-1], float(window.iloc[-1])


def last_friday(today):
    """Most recent Friday whose US close is in; today's Friday counts only from Saturday."""
    return today - timedelta(days=(today.weekday() - 4) % 7 or 7)


def friday_of(day):
    """The Friday on or before a day: the weekly verdict that day belongs to."""
    return day - timedelta(days=(day.weekday() - 4) % 7)


def latest_close(series, now=None):
    """Latest US trading day whose close is in; today counts from 17:00 New York time.

    The calendar is the S&P 500's (VIX's only when the S&P 500 failed to load): Cboe quotes VIX on some stock market
    holidays. Once a week's Friday has passed without a close (a Friday holiday), the answer is that Friday, so the
    page is the weekly one the routine builds for it.
    """
    now = now or datetime.now(ZoneInfo("America/New_York"))
    cutoff = pd.Timestamp(now.date())
    if now.weekday() >= 5 or now.hour < CLOSE_HOUR_ET:
        cutoff -= timedelta(days=1)
    cal = series["spx"].index if series.get("spx") is not None else series["vix"].index
    days = cal[cal <= cutoff]
    if days.empty:
        raise ValueError(f"no closes on or before {cutoff.date()}")
    return max(days[-1], friday_of(cutoff))


def verdict_of(hits):
    return "안정" if hits == 0 else ("경계" if hits <= 2 else "스트레스")


def regime_of(total_bp, hits):
    bp = round(total_bp)
    direction = "상승" if bp >= REGIME_BP else ("하락" if bp <= -REGIME_BP else "횡보")
    name, meaning = REGIMES[(direction, hits > 0)]
    return {"name": name, "meaning": meaning, "dir": direction, "spreading": hits > 0}


# --- plain-language reading: fixed sentence templates filled from the numbers (no free text) ---

def _final(word):
    """Final consonant index of the last Hangul syllable (0 = none)."""
    ch = word[-1]
    return (ord(ch) - 0xAC00) % 28 if "가" <= ch <= "힣" else 0


def _topic(word):
    return word + ("은" if _final(word) else "는")


def _subj(word):
    return word + ("이" if _final(word) else "가")


def _and(words):
    if len(words) == 1:
        return words[0]
    if len(words) == 2:
        return words[0] + ("과" if _final(words[0]) else "와") + " " + words[1]
    return ", ".join(words)


def _bp(v):
    v = round(v)
    return ("+" if v >= 0 else "−") + f"{abs(v)}bp"


def _pct(v):
    """+34% or +4.4%: one decimal only where the number is small enough to need it."""
    return ("+" if v >= 0 else "−") + (f"{abs(v):.0f}%" if abs(v) >= 10 else f"{abs(v):.1f}%")


def _moved(v):
    return "올랐습니다" if v > 0 else "내렸습니다"


def explain(rec):
    """Two to eight plain sentences for a non-expert, built only from rec's numbers.

    Interpretation (is it a rate shock spreading?) is left to the regime line; these sentences only report:
    the 10y move and its parts, the 2y and the term premium when they lead, the curve slope when it moved,
    the transmission indicators against their thresholds, then the slower 12-week look.
    """
    rate = {r["key"]: r for r in rec["rates"]}
    t, real, be = round(rec["total"]["change_bp"]), round(rate["dfii10"]["change_bp"]), round(rate["t10yie"]["change_bp"])
    out = []
    if abs(t) < 5:
        if abs(real) >= 15 and abs(be) >= 15 and real * be < 0:
            out.append(f"10년 금리는 4주 동안 거의 그대로지만({_bp(t)}), 그 안에서 실질금리({_bp(real)})와 "
                       f"물가 기대(BE {_bp(be)})가 반대로 움직여 서로 상쇄되었습니다.")
        else:
            out.append(f"10년 금리는 4주 동안 거의 그대로입니다({_bp(t)}).")
    else:
        part = "상승분" if t > 0 else "하락분"
        out.append(f"10년 금리가 4주 동안 {abs(t) / 100:.2f}%p {_moved(t)}({_bp(t)}).")
        if real * t > 0 and be * t > 0:
            share = real / (real + be)
            if share >= 0.75:
                out.append(f"{_topic(part)} 대부분 실질금리에서 나왔습니다(실질 {_bp(real)}, BE {_bp(be)}).")
            elif share <= 0.25:
                out.append(f"{_topic(part)} 대부분 물가 기대(BE)에서 나왔습니다(BE {_bp(be)}, 실질 {_bp(real)}).")
            else:
                out.append(f"실질금리({_bp(real)})와 물가 기대(BE {_bp(be)})가 함께 {_moved(t)}.")
        elif real * t > 0:
            tail = "거의 그대로입니다." if abs(be) < 5 else f"오히려 {abs(be)}bp {_moved(be)}."
            out.append(f"{_topic(part)} 모두 실질금리({_bp(real)})에서 나왔고, 물가 기대(BE)는 {tail}")
        elif be * t > 0:
            tail = "거의 그대로입니다." if abs(real) < 5 else f"오히려 {abs(real)}bp {_moved(real)}."
            out.append(f"{_topic(part)} 모두 물가 기대(BE {_bp(be)})에서 나왔고, 실질금리는 {tail}")
        else:  # only on provisional runs, when the 10y and its two parts come from different days
            out.append(f"실질금리({_bp(real)})와 물가 기대(BE {_bp(be)})는 기준일이 달라, 이번에는 10년 금리 변화를 나눠 설명하지 않습니다.")
    desc = {"dgs2": "연준 정책 기대를 보여 주는 2년물", "acmtp10": "국채를 오래 보유하는 대가인 기간프리미엄"}
    size = lambda r: f"{abs(round(r['change_bp']))}bp"  # noqa: E731
    extra = [r for r in sorted((r for r in rec["rates"] if r["rank"]), key=lambda r: r["rank"])[:2]
             if r["key"] in desc and abs(round(r["change_bp"])) >= 10]
    if len(extra) == 1:
        r = extra[0]
        out.append(f"같은 기간 {_topic(desc[r['key']])} {size(r)} {_moved(r['change_bp'])}.")
    elif len(extra) == 2:
        a, b = extra
        if a["change_bp"] * b["change_bp"] > 0:
            out.append(f"같은 기간 {_topic(desc[a['key']])} {size(a)}, {_topic(desc[b['key']])} {size(b)} {_moved(a['change_bp'])}.")
        else:
            out.append(f"같은 기간 {_topic(desc[a['key']])} {size(a)} {_moved(a['change_bp'])[:-3]}고, "
                       f"{_topic(desc[b['key']])} {size(b)} {_moved(b['change_bp'])}.")
    gap, gap_chg = round(rec["slope"]["value"]), round(rec["slope"]["change_bp"])
    if abs(gap_chg) >= 10:
        state = f"{gap}bp" if gap >= 0 else f"−{abs(gap)}bp(2년물이 더 높은 역전)"
        out.append(f"10년물과 2년물의 금리 차이는 4주 동안 {abs(gap_chg)}bp {'넓어져' if gap_chg > 0 else '좁아져'} {state}입니다.")
    over = [PLAIN[r["key"]] for r in rec["spread"] if r["over"]]
    near = [r for r in rec["spread"] if not r["over"] and r["change_pct"] >= 0.9 * r["threshold"]]
    below = [PLAIN[r["key"]] for r in rec["spread"] if not r["over"] and r not in near]
    near_core = f"{_topic(_and([PLAIN[r['key']] for r in near]))} 기준에 거의 닿았" if near else ""
    if len(near) == 1:
        pct = round(near[0]["change_pct"], 1)
        if pct >= near[0]["threshold"]:  # a near miss must never print as the threshold itself
            pct = math.floor(near[0]["change_pct"] * 10) / 10
        near_num = f"(+{pct:.1f}%, 기준 +{near[0]['threshold']}%)"
    else:
        near_num = ""
    if not over:
        if near:
            out.append(f"위험자산 쪽 네 지표는 모두 기준 아래지만, {near_core}습니다{near_num}.")
        else:
            out.append("위험자산 쪽 네 지표는 모두 기준 아래입니다.")
    elif len(over) == 4:
        out.append("위험자산 쪽 네 지표가 모두 기준을 넘었습니다.")
    else:
        out.append(f"위험자산 쪽에서는 {_subj(_and(over))} 기준을 넘었습니다.")
        if near and below:
            out.append(f"{near_core}고{near_num}, {_topic(_and(below))} 아직 기준 아래입니다.")
        elif near:
            out.append(f"{near_core}습니다{near_num}.")
        else:
            out.append(f"{_topic(_and(below))} 아직 기준 아래입니다.")
    slow = [r for r in rec["spread"] if r["over12"] and not r["over"]]
    if slow:
        # each name carries its number in brackets, so the particles follow the name itself, not the bracket
        plain = [PLAIN[r["key"]] for r in slow]
        parts = [f"{n}({_pct(r['change12_pct'])})" for n, r in zip(plain, slow)]
        names = parts[0] + ("과" if _final(plain[0]) else "와") + " " + parts[1] if len(parts) == 2 else ", ".join(parts)
        if over:
            out.append(f"4주 변화로는 기준 아래인 {names}도 {LONG_WEEKS}주 전과 비교하면 기준 폭을 넘게 올라 있습니다.")
        else:
            out.append(f"다만 {LONG_WEEKS}주 전과 비교하면 {names}{'이' if _final(plain[-1]) else '가'} 기준 폭을 넘게 올라 있습니다.")
    if rec["provisional"] and rec["live"]:
        out.append("일부 지표는 기준일 값이 없어 그 전 거래일 값을 썼습니다. 아직 발표되지 않은 값이라면, 발표된 뒤 다시 갱신할 때 숫자와 판정이 바뀔 수 있습니다.")
    elif rec["provisional"]:
        out.append("일부 지표는 금요일 값이 없어 그 전 거래일 값을 썼으므로, 금요일 값이 나중에 나오면 다음 갱신 때 숫자와 판정이 바뀔 수 있습니다.")
    return out


def note(rec, label, d0, d1, prior, friday, why=""):
    """Flag values not taken on the day itself (holiday, or not yet published)."""
    used = [(d, want) for d, want in ((d0, prior), (d1, friday)) if d != want]
    if used and rec["live"]:  # the days compared are not Fridays, so name them
        rec["notes"].append(f"{label}: " + ", ".join(f"{w.month}/{w.day} 값이 없어 {d.month}/{d.day} 값 사용" for d, w in used) + why)
    elif used:
        rec["notes"].append(f"{label}: 금요일 값이 없어 {', '.join(f'{d.month}/{d.day}' for d, _ in used)} 값 사용{why}")
    if d1 != friday:
        rec["provisional"] = True


def common_day(series, keys, day):
    """The latest day, within the week ending `day`, on which every one of the series has a value.

    The 10y, its real part, its breakeven and the 2y are one Treasury close, so they are compared on one day:
    read apart, a run made before FRED's next-day series are in would set Thursday's 10y beside Friday's breakeven.
    """
    days = None
    for k in keys:
        idx = series[k].loc[day - timedelta(days=4):day].index
        days = idx if days is None else days.intersection(idx)
    if days is None or days.empty:
        raise ValueError(f"no common day in the week ending {day.date()}")
    return days[-1]


def spread_rows(series, friday, prior):
    """The four transmission rows of the rule. hits_on() counts the same rows, so both always agree."""
    rows, dates = [], []
    for key, label, what, _, sid, unit, th in SPREAD:
        d1, v1 = on_or_before(series[key], friday)
        d0, v0 = on_or_before(series[key], prior)
        pct = (v1 / v0 - 1) * 100
        rows.append({"key": key, "label": label, "what": what, "id": sid, "unit": unit,
                     "value": v1 * 100 if unit == "bp" else v1, "change_pct": pct,
                     "threshold": th, "over": pct >= th, "dates": [str(d0.date()), str(d1.date())]})
        dates.append((label, d0, d1))
    return rows, dates


def hits_on(series, friday):
    """How many transmission indicators were over their threshold on a Friday (the verdict's only input)."""
    cache = series.setdefault("_hits", {})
    if friday not in cache:
        rows, _ = spread_rows(series, friday, friday - timedelta(weeks=4))
        cache[friday] = sum(r["over"] for r in rows)
    return cache[friday]


def _long(series, key, day, v1, pct):
    """Change over LONG_WEEKS up to `day` (bp, or % with pct=True); None when the history does not reach back."""
    try:
        v0 = on_or_before(series[key], day - timedelta(weeks=LONG_WEEKS))[1]
    except (ValueError, KeyError):
        return None
    return (v1 / v0 - 1) * 100 if pct else (v1 - v0) * 100


def compute(series, friday, live=False):
    """The rule for one Friday; with live=True, for any trading day against the same weekday 4 weeks earlier.

    The day is stored under "friday" either way: the page and the records read the as-of day from there.
    Beside the rule it carries a slower second look (change over 12 weeks) and the caution flags built on it;
    neither changes the verdict.
    """
    prior = friday - timedelta(weeks=4)
    rec = {"friday": str(friday.date()), "prior": str(prior.date()), "rates": [], "spread": [], "notes": [],
           "provisional": False, "live": live}

    # the four Treasury lines, on one day
    try:
        d1, d0 = common_day(series, ALIGNED, friday), common_day(series, ALIGNED, prior)
        at = lambda key, day: (day, float(series[key].loc[day]))  # noqa: E731
    except ValueError:  # no day they all share (a gap in one series): read each on its own, as before
        d1 = d0 = None
        at = lambda key, day: on_or_before(series[key], day)  # noqa: E731
    got = {key: (at(key, d0 or prior), at(key, d1 or friday)) for key in ALIGNED}
    rows = {}
    for key, label, what, _, sid in [TOTAL] + RATES:
        if key in got:
            (a0, v0), (a1, v1) = got[key]
            rows[key] = {"key": key, "label": label, "what": what, "id": sid, "value": v1, "change_bp": (v1 - v0) * 100,
                         "change12_bp": _long(series, key, a1, v1, False), "dates": [str(a0.date()), str(a1.date())]}
            if d1 is None:
                note(rec, label, a0, a1, prior, friday)
        elif series.get(key) is None:  # the term premium did not load: an empty row, never ranked
            rows[key] = {"key": key, "label": label, "what": what, "id": sid, "value": None, "change_bp": None,
                         "change12_bp": None, "dates": None}
        else:
            (a0, v0), (a1, v1) = on_or_before(series[key], prior), on_or_before(series[key], friday)
            rows[key] = {"key": key, "label": label, "what": what, "id": sid, "value": v1, "change_bp": (v1 - v0) * 100,
                         "change12_bp": _long(series, key, a1, v1, False), "dates": [str(a0.date()), str(a1.date())]}
            note(rec, label, a0, a1, prior, friday)
    if d1 is not None:
        fresh = (date.today() - friday.date()).days <= 3  # only a page made before FRED's next-day values are in
        why = " (재무부 당일 자료도 받지 못함)" if series.get("_treasury_failed") and d1 != friday and fresh else ""
        note(rec, "금리 네 줄(10년물·2년물·10년 실질·10년 BE)", d0, d1, prior, friday, why)
    rec["total"] = rows[TOTAL[0]]
    rec["rates"] = [rows[row[0]] for row in RATES]
    rec["rates_asof"] = rec["total"]["dates"][1]

    # rank by the rounded move, so two lines that both read +10bp share a place instead of splitting on float noise
    size = lambda r: abs(round(r["change_bp"]))  # noqa: E731
    ranked = sorted((r for r in rec["rates"] if r["change_bp"] is not None), key=size, reverse=True)
    for r in ranked:
        r["rank"] = 1 + sum(size(x) > size(r) for x in ranked)
        r["tie"] = sum(size(x) == size(r) for x in ranked) > 1
    for r in rec["rates"]:
        r.setdefault("rank", None)
        r.setdefault("tie", False)
    top = [r for r in ranked if r["rank"] <= 2]
    rec["cause"] = [r["label"] for r in (top if len(top) >= 2 else ranked[:2])]

    # curve slope: derived from two lines already here, shown for reference only
    (_, t0), (_, t1) = got["dgs10"]
    (_, s0), (_, s1) = got["dgs2"]
    s12 = None
    if rec["total"]["change12_bp"] is not None and rows["dgs2"]["change12_bp"] is not None:
        s12 = rec["total"]["change12_bp"] - rows["dgs2"]["change12_bp"]
    rec["slope"] = {"key": SLOPE[0], "label": SLOPE[1], "what": SLOPE[2], "value": (t1 - s1) * 100,
                    "change_bp": ((t1 - s1) - (t0 - s0)) * 100, "change12_bp": s12, "dates": rec["total"]["dates"]}

    rec["spread"], dates = spread_rows(series, friday, prior)
    for r, (label, a0, a1) in zip(rec["spread"], dates):
        v1 = r["value"] / 100 if r["unit"] == "bp" else r["value"]
        r["change12_pct"] = _long(series, r["key"], a1, v1, True)
        r["over12"] = r["change12_pct"] is not None and r["change12_pct"] >= r["threshold"]
        note(rec, label, a0, a1, prior, friday)
    rec["hits"] = sum(r["over"] for r in rec["spread"])
    rec["hits12"] = sum(r["over12"] for r in rec["spread"])
    rec["verdict"] = verdict_of(rec["hits"])
    rec["regime"] = regime_of(rec["total"]["change_bp"], rec["hits"])
    rec["flags"] = caution_flags(series, rec, friday)
    reasons = [f["text"] for f in rec["flags"] if f["key"] in CAUTION_KEYS]
    rec["caution"] = rec["verdict"] == "안정" and bool(reasons)
    rec["reasons"] = reasons if rec["caution"] else []
    rec["reading"] = explain(rec)
    return rec


def caution_flags(series, rec, friday):
    """Facts scored beside a verdict, none of them part of it: a verdict other than 안정 in the last four Fridays
    (the 4-week change falls back under its threshold as soon as the base week itself is high), a 10y move of
    REGIME_BP or more, and CUM_MIN or more indicators whose 12-week change is past the threshold width.

    Only the keys in CAUTION_KEYS put the 유의 mark on a 안정 verdict; the scorecard keeps score of every one,
    so a reason can be added to the mark, or taken off it, on evidence.
    """
    flags = []
    last = friday_of(friday) if rec["live"] else friday - timedelta(weeks=1)
    for k in range(RECENT_WEEKS):
        f = last - timedelta(weeks=k)
        try:
            h = hits_on(series, f)
        except (ValueError, KeyError):
            continue
        if h:
            flags.append({"key": "recent", "d": str(f.date()),
                          "text": f"최근 {RECENT_WEEKS}주 안에 {verdict_of(h)} 판정이 있었습니다({f.month}/{f.day}, {h}/4)"})
            break
    if rec["regime"]["dir"] != "횡보":
        flags.append({"key": "rate", "text": f"10년물이 4주 동안 {REGIME_BP}bp 이상 움직였습니다({_bp(rec['total']['change_bp'])})"})
    slow = [r for r in rec["spread"] if r["over12"]]
    if len(slow) >= CUM_MIN:
        flags.append({"key": "cum", "labels": [r["label"] for r in slow],
                      "text": f"{LONG_WEEKS}주 전과 비교하면 " + ", ".join(f"{r['label']} {_pct(r['change12_pct'])}" for r in slow)
                              + "로 기준 폭을 넘습니다"})
    return flags


def outcome_end(series):
    """Last day both outcome series have data (Saturday runs: HY OAS stops at Thursday)."""
    return min(series["spx"].index.max(), series["hy"].index.max())


def outcome(series, friday):
    """What happened in the SCORE_WEEKS after a Friday: S&P 500 max drawdown (%, <= 0) and HY OAS max widening (bp, >= 0).

    Bitcoin's max drawdown rides along when its series loaded and covers the window; it never decides a row.
    """
    end = friday + timedelta(weeks=SCORE_WEEKS)
    if outcome_end(series) < end:
        raise ValueError(f"outcome window after {friday.date()} not complete yet")
    _, p0 = on_or_before(series["spx"], friday)
    _, h0 = on_or_before(series["hy"], friday)
    spx = series["spx"].loc[friday + timedelta(days=1):end]
    hy = series["hy"].loc[friday + timedelta(days=1):end]
    if spx.empty or hy.empty:
        raise ValueError(f"no outcome data after {friday.date()}")
    out = {"dd": min(0.0, round((float(spx.min()) / p0 - 1) * 100, 1)),
           "hy": max(0, round((float(hy.max()) - h0) * 100)), "btc": None}
    btc = series.get("btc")
    if btc is not None:
        try:
            _, b0 = on_or_before(btc, friday)
            after = btc.loc[friday + timedelta(days=1):end]
            if not after.empty and btc.index.max() >= end:
                out["btc"] = min(0.0, round((float(after.min()) / b0 - 1) * 100, 1))
        except (ValueError, KeyError, TypeError, ZeroDivisionError):  # an optional column: never the row's failure
            pass
    return out


def low_hits(series, friday):
    """A candidate rule, kept on the scorecard only: how many indicators stand at least their threshold width above
    their lowest close of the last LONG_WEEKS. (The rule compares with the one day 4 weeks back, so a level that
    stays high reads as no change; this candidate would keep counting it until the low itself leaves the window.)"""
    n = 0
    for key, _label, _what, _source, _sid, _unit, th in SPREAD:
        d1, v1 = on_or_before(series[key], friday)
        low = float(series[key].loc[friday - timedelta(weeks=LONG_WEEKS):d1].min())
        n += (v1 / low - 1) * 100 >= th
    return int(n)


def score_week(series, friday):
    rec = compute(series, friday)
    out = outcome(series, friday)
    try:  # the other candidate: release a verdict only after two calm weeks in a row
        prev = hits_on(series, friday - timedelta(weeks=1))
    except (ValueError, KeyError):
        prev = None
    return {"d": rec["friday"], "verdict": rec["verdict"], "hits": rec["hits"], "regime": rec["regime"]["name"],
            "dd": out["dd"], "hy": out["hy"], "fell": out["dd"] <= SCORE_DD, "credit": out["hy"] >= SCORE_HY,
            "flags": [f["key"] for f in rec["flags"]], "h12": rec["hits12"], "btc": out["btc"],
            "low": low_hits(series, friday), "prev": prev}


def stored_rows():
    """Scored weeks kept in the repository: FRED serves HY OAS for a rolling 3 years, so the oldest weeks could
    not be scored again once they slide out. Only results are kept (verdict, drawdown, widening), never the series."""
    try:
        raw = json.loads(SCORE_ROWS.read_text())
    except (OSError, ValueError):
        return []
    if not isinstance(raw, dict) or raw.get("rule") != RULE_VERSION or not isinstance(raw.get("rows"), list):
        return []  # scored under another rule: not comparable, so the page starts again from what FRED still serves
    need = {"d": str, "verdict": str, "hits": int, "regime": str, "dd": (int, float), "hy": (int, float),
            "fell": bool, "credit": bool, "flags": list}
    return [r for r in raw["rows"] if isinstance(r, dict) and all(isinstance(r.get(k), t) for k, t in need.items())]


def merge_rows(fresh, kept):
    """Fresh rows win wherever FRED still reaches; kept rows fill in only the weeks before that."""
    if not fresh:
        return list(kept)
    first = fresh[0]["d"]
    return [r for r in kept if r["d"] < first] + fresh


def save_rows(rows):
    """Write the scored weeks back when they changed. A failure only costs the history, never the page."""
    head = json.dumps({"rule": RULE_VERSION,
                       "note": "Scored weeks of the scorecard (results only). Written by weekly.py; see DASHBOARD.md section 5."},
                      ensure_ascii=False)
    text = head[:-1] + ', "rows": [\n' + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]}\n"
    try:
        if SCORE_ROWS.exists() and SCORE_ROWS.read_text() == text:
            return
        SCORE_ROWS.parent.mkdir(exist_ok=True)
        SCORE_ROWS.write_text(text)
    except OSError:
        pass


def _marked(row):
    """Does a scored week carry the caution mark (a 안정 verdict with a reason from CAUTION_KEYS)?"""
    return row["verdict"] == "안정" and any(k in CAUTION_KEYS for k in row["flags"])


def _share(rows, field):
    return sum(r[field] for r in rows) / len(rows) * 100 if rows else None


def _episodes(rows, field):
    """Weeks followed by the same fall overlap: runs of such weeks no more than SCORE_WEEKS apart count as one event.

    Returns how many events there were and how each one's first week had been read.
    """
    events, last = [], None
    for r in rows:
        if not r[field]:
            continue
        day = pd.Timestamp(r["d"])
        if last is None or (day - last).days > SCORE_WEEKS * 7:
            events.append(r)
        last = day
    return {"n": len(events),
            "calm": sum(r["verdict"] == "안정" and not _marked(r) for r in events),
            "caution": sum(_marked(r) for r in events),
            "alert": sum(r["verdict"] != "안정" for r in events)}


def scorecard(series, friday, save=False):
    """Every Friday whose 8 following weeks are complete, scored with the current rule.

    Starts where FRED's HY OAS history (a rolling 3 years) allows the full 4-indicator rule; weeks scored on
    earlier runs and since slid out of that window come from data/scorecard_rows.json.
    """
    base = {"weeks": SCORE_WEEKS, "dd_cut": SCORE_DD, "hy_cut": SCORE_HY, "btc_cut": SCORE_BTC, "mark": list(CAUTION_KEYS)}
    if series.get("spx") is None:
        return dict(base, error="spx", summary=[], recent=[], skipped=0, by_flag=[], variants=[], misses=None, episodes=None,
                    kept=0, **{"from": None, "to": None})
    first = series["hy"].index.min() + timedelta(weeks=4)
    f = first + timedelta(days=(4 - first.weekday()) % 7)
    last = min(friday, outcome_end(series)) - timedelta(weeks=SCORE_WEEKS)
    fresh, skipped = [], 0
    while f <= last:
        try:
            fresh.append(score_week(series, f))
        except ValueError:  # a data gap; complete windows only reach here
            skipped += 1
        f += timedelta(weeks=1)
    rows = merge_rows(fresh, stored_rows())
    if save and fresh:
        save_rows(rows)
    return dict(base, skipped=skipped, kept=len(rows) - len(fresh), **summarize(rows))


def summarize(rows):
    """The scorecard's tables from scored weeks alone: what followed each verdict, each reason, each candidate."""
    calm = [r for r in rows if r["verdict"] == "안정"]
    groups = [("안정", "안정", calm, False),
              ("안정", "유의 없음", [r for r in calm if not _marked(r)], True),
              ("안정", "유의", [r for r in calm if _marked(r)], True),
              ("경계", "경계", [r for r in rows if r["verdict"] == "경계"], False),
              ("스트레스", "스트레스", [r for r in rows if r["verdict"] == "스트레스"], False),
              ("전체", "전체", rows, False)]
    summary = []
    for verdict, label, sub, is_sub in groups:
        btc = [r["btc"] for r in sub if r.get("btc") is not None]
        summary.append({"verdict": verdict, "label": label, "sub": is_sub, "n": len(sub),
                        "fell": _share(sub, "fell"), "credit": _share(sub, "credit"),
                        "dd_median": float(pd.Series([r["dd"] for r in sub]).median()) if sub else None,
                        "btc_n": len(btc),
                        "btc_fell": sum(v <= SCORE_BTC for v in btc) / len(btc) * 100 if btc else None,
                        "btc_median": float(pd.Series(btc).median()) if btc else None})
    by_flag = []
    for key in FLAG_LABELS:
        sub = [r for r in calm if key in r["flags"]]
        by_flag.append({"key": key, "label": FLAG_LABELS[key], "used": key in CAUTION_KEYS, "n": len(sub),
                        "fell": _share(sub, "fell"), "credit": _share(sub, "credit")})
    # Candidates scored on the 안정 weeks: definitions of the caution mark, and two changes to the rule itself.
    # Each row sets the weeks a candidate would single out beside the rest, so one that tells nothing shows as such.
    variants = []
    h12 = lambda r: r.get("h12") or 0  # noqa: E731
    now = lambda n: "(현재 유의 기준)" if CAUTION_KEYS == ("cum",) and n == CUM_MIN else ""  # noqa: E731
    tests = [(f"{LONG_WEEKS}주 변화 기준 초과 1개 이상{now(1)}", lambda r: h12(r) >= 1),
             (f"{LONG_WEEKS}주 변화 기준 초과 2개 이상{now(2)}", lambda r: h12(r) >= 2),
             (f"해제 후 {RECENT_WEEKS}주 이내", lambda r: "recent" in r["flags"]),
             (f"10년물 {REGIME_BP}bp 이상 변동", lambda r: "rate" in r["flags"]),
             (f"{LONG_WEEKS}주 2개 이상, 해제 후 {RECENT_WEEKS}주 이내, 10년물 변동 중 하나라도(2026-12-10의 첫 기준)",
              lambda r: h12(r) >= 2 or "recent" in r["flags"] or "rate" in r["flags"]),
             ("규칙 후보: 직전 주가 경계 이상이면 유지", lambda r: (r.get("prev") or 0) >= 1),
             (f"규칙 후보: {LONG_WEEKS}주 저점 대비 기준 초과", lambda r: (r.get("low") or 0) >= 1)]
    for label, test in tests:
        yes, no = [r for r in calm if test(r)], [r for r in calm if not test(r)]
        variants.append({"label": label, "n": len(yes), "fell": _share(yes, "fell"), "credit": _share(yes, "credit"),
                         "rest_n": len(no), "rest_fell": _share(no, "fell"), "rest_credit": _share(no, "credit")})
    misses = {}
    for field in ("fell", "credit"):
        hit = [r for r in rows if r[field]]
        misses[field] = {"n": len(hit),
                         "calm": sum(r["verdict"] == "안정" and not _marked(r) for r in hit),
                         "caution": sum(_marked(r) for r in hit),
                         "alert": sum(r["verdict"] != "안정" for r in hit)}
    return dict(summary=summary, recent=rows[-6:], by_flag=by_flag, variants=variants, misses=misses,
                episodes={"fell": _episodes(rows, "fell"), "credit": _episodes(rows, "credit")},
                **{"from": rows[0]["d"] if rows else None, "to": rows[-1]["d"] if rows else None})


def pad(text, width):
    """Left-align text, counting Korean characters as two columns."""
    cols = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(width - cols, 0)


def render_text(rec):
    lines = [f"날짜: {rec['friday']} (4주 전: {rec['prior']}){' · 주중 잠정' if rec['live'] else ''}", "",
             f"[금리]          값        4주 변화   {LONG_WEEKS}주 변화"]
    t = rec["total"]
    long_bp = lambda r: "     –" if r["change12_bp"] is None else f"{r['change12_bp']:+5.0f}bp"  # noqa: E731
    lines.append(f"{pad(t['label'] + '(합계)', 14)}{t['value']:>6.2f}%   {t['change_bp']:+5.0f}bp   {long_bp(t)}   = 10년 실질 + 10년 BE")
    for r in rec["rates"]:
        if r["value"] is None:
            lines.append(f"{pad(r['label'], 14)}     –        –         –   (자료 없음)")
        else:
            lines.append(f"{pad(r['label'], 14)}{r['value']:>6.2f}%   {r['change_bp']:+5.0f}bp   {long_bp(r)}")
    g = rec["slope"]
    lines.append(f"{pad(g['label'], 14)}{g['value']:>5.0f}bp   {g['change_bp']:+5.0f}bp   {long_bp(g)}   (참고: 곡선 기울기)")
    top = sorted((r for r in rec["rates"] if r["rank"] and r["rank"] <= 2), key=lambda r: r["rank"])
    lines.append("→ 가장 크게 움직인 지표: " + "  ".join(
        f"{'공동 ' if r['tie'] else ''}{r['rank']}위 {r['label']} ({r['change_bp']:+.0f}bp)" for r in top))
    lines += ["", f"[전이]          값        4주 변화    기준 초과           {LONG_WEEKS}주 변화"]
    for r in rec["spread"]:
        shown = f"{r['value']:.0f}bp" if r["unit"] == "bp" else f"{r['value']:.2f}"
        slow = "      –" if r["change12_pct"] is None else f"{r['change12_pct']:+6.1f}%{' ▲' if r['over12'] else ''}"
        lines.append(f"{pad(r['label'], 14)}{shown:>7}   {r['change_pct']:+6.1f}%    "
                     f"{'■' if r['over'] else '□'} (기준 +{r['threshold']}%)     {slow}")
    lines.append(f"→ 판정: {rec['verdict']}{'(유의)' if rec['caution'] else ''} ({rec['hits']}/4)"
                 f" · {LONG_WEEKS}주 변화가 기준 폭을 넘은 지표 {rec['hits12']}/4 (▲)")
    for text in rec["reasons"]:
        lines.append(f"  유의: {text}")
    g = rec["regime"]
    lines.append(f"→ 국면: {g['name']} (10년물 {_bp(t['change_bp'])}, 기준을 넘은 전이 지표 {rec['hits']}개)")
    s = rec.get("score")
    if s and s.get("pending"):
        lines += ["", f"[점검] {SCORE_WEEKS}주 전 {s['d']} 판정: 결과 데이터가 아직 다 나오지 않아 다음 갱신 때 채점합니다"]
    elif s:
        dd = "0.0%" if s["dd"] == 0 else f"{s['dd']:.1f}%"
        lines += ["", f"[점검] {SCORE_WEEKS}주 전 {s['d']} 판정: {s['verdict']}{'(유의)' if _marked(s) else ''}"
                      f" ({s['hits']}/4), 국면: {s['regime']}",
                  f"이후 {SCORE_WEEKS}주 S&P 500 최대 낙폭 {dd}{' ■' if s['fell'] else ''}, "
                  f"HY OAS 최대 확대 {s['hy']}bp{' ■' if s['credit'] else ''} "
                  f"(■ = S&P {abs(SCORE_DD)}% 이상 하락 또는 HY {SCORE_HY}bp 이상 확대)"]
    if rec["notes"]:
        lines += ["", "데이터 메모: " + "; ".join(rec["notes"])]
    return "\n".join(lines)


def record_path(friday):
    return ROOT / "records" / f"{friday.date()}.md"


def read_memo(friday):
    path = record_path(friday)
    if not path.exists():
        return ""
    m = re.search(r"^메모 한 줄:[ \t]*(.*)$", path.read_text(), re.M)
    return m.group(1).strip() if m else ""


def save_record(rec, friday):
    path = record_path(friday)
    memo = read_memo(friday)  # keep a memo already written by hand
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"# 주간 기록 {rec['friday']}\n\n```\n{render_text(rec)}\n```\n\n"
                    f"자동 해설: {' '.join(rec['reading'])}\n\n메모 한 줄: {memo}\n")
    return path


def weekly_record(series, friday):
    """compute() plus the scorecard line for the verdict made SCORE_WEEKS earlier."""
    rec = compute(series, friday)
    scored = friday - timedelta(weeks=SCORE_WEEKS)
    rec["score"] = None
    if series.get("spx") is not None and scored - timedelta(weeks=4) >= series["hy"].index.min():
        try:
            rec["score"] = score_week(series, scored)
        except ValueError:  # Saturday run (HY OAS stops at Thursday) or a data gap
            rec["score"] = {"pending": True, "d": str(scored.date())}
    return rec


def point(series, key, day):
    """(actual day, value) of one line on the page for one point: the same reading compute() makes."""
    if key in ALIGNED or key == SLOPE[0]:
        try:
            d = common_day(series, ALIGNED, day)
        except ValueError:
            d = None
        if key == SLOPE[0]:
            if d is None:
                (d, ten), (_, two) = on_or_before(series["dgs10"], day), on_or_before(series["dgs2"], day)
                return d, (ten - two) * 100
            return d, (float(series["dgs10"].loc[d]) - float(series["dgs2"].loc[d])) * 100
        if d is not None:
            return d, float(series[key].loc[d])
    return on_or_before(series[key], day)


def build_page(series, rec, day):
    """The page for a Friday, or (rec["live"]) for a mid-week close: then the last point of every line and the
    last cell of the verdict strip are that day, and everything weekly (scorecard, memo) stays on its Friday."""
    live = rec["live"]
    friday = friday_of(day) if live else day
    n = SPARK_WEEKS - 1 if live else SPARK_WEEKS  # Fridays per line; a live page adds its day as the last point
    fridays = [friday - timedelta(weeks=k) for k in range(n - 1, -1, -1)]
    points = fridays + [day] if live else fridays
    spark = {}
    for key in [row[0] for row in RATES + SPREAD + [TOTAL]] + [SLOPE[0]]:
        if key != SLOPE[0] and series.get(key) is None:  # the term premium did not load
            spark[key] = []
            continue
        unit_bp = any(row[0] == key and row[5] == "bp" for row in SPREAD)
        line = []
        for f in points:
            d, v = point(series, key, f)
            p = {"d": str(f.date()), "v": v * (100 if unit_bp else 1)}
            if d != f:  # a holiday, or a value not published yet: the tooltip names the day the value is from
                p["ad"] = str(d.date())
            line.append(p)
        spark[key] = line

    def cell(h, is_live):
        return {"d": h["friday"], "hits": h["hits"], "verdict": h["verdict"], "regime": h["regime"]["name"],
                "over": [r["label"] for r in h["spread"] if r["over"]], "cause": h["cause"], "live": is_live,
                "caution": h["caution"], "flags": h["reasons"], "hits12": h["hits12"]}

    history = []
    for k in range(HISTORY_WEEKS - (2 if live else 1), -1, -1):  # likewise the strip: its last cell is the day
        history.append(cell(compute(series, friday - timedelta(weeks=k)), False))
    if live:
        history.append(cell(rec, True))
    try:  # the AI credit tab is reference only; its failure (even an import error) must not stop the weekly page
        import aicredit
        ai = aicredit.build(series, day, fred=lambda s: fred(s, tries=1), yahoo=lambda t: yahoo(t, tries=1),
                            points=points, live=live)
    except Exception as e:  # noqa: BLE001 - only the type name: messages can carry request URLs
        ai = {"error": type(e).__name__}
    data = dict(rec, spark=spark, history=history, memo=read_memo(friday),
                scorecard=scorecard(series, friday, save=True), ai=ai,
                regimes=[{"dir": d, "spreading": s, "name": n, "meaning": m} for (d, s), (n, m) in REGIMES.items()],
                regime_bp=REGIME_BP, long_weeks=LONG_WEEKS, recent_weeks=RECENT_WEEKS, cum_min=CUM_MIN,
                week_friday=str(friday.date()), refresh=REFRESH_TASKS,
                built_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    template = (ROOT / "page" / "template.html").read_text()
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")  # news text from the web must not end the script
    out = ROOT / "page" / "dashboard.html"
    out.write_text(template.replace("/*__DATA__*/null", payload))
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--latest" in sys.argv:
        if args or "--save" in sys.argv:
            sys.exit("--latest takes no date and is never saved as a weekly record")
        series = load_all()
        day = latest_close(series)
        rec = weekly_record(series, day) if day.weekday() == 4 else compute(series, day, live=True)
        rec["notes"] += series.get("_notes", [])  # which sources this run could not use
        print(render_text(rec))
        if "--page" in sys.argv:
            print(f"built {build_page(series, rec, day)}")
        return
    friday = pd.Timestamp(args[0]) if args else pd.Timestamp(last_friday(date.today()))
    if friday.weekday() != 4:
        sys.exit(f"{friday.date()} is not a Friday")
    series = load_all()
    rec = weekly_record(series, friday)
    rec["notes"] += series.get("_notes", [])  # which sources this run could not use
    print(render_text(rec))
    if "--save" in sys.argv:
        print(f"\nsaved {save_record(rec, friday)}")
        prev = friday - timedelta(weeks=1)
        if record_path(prev).exists():  # replace last week's provisional values with final ones
            print(f"refreshed {save_record(weekly_record(series, prev), prev)}")
    if "--page" in sys.argv:
        print(f"built {build_page(series, rec, friday)}")


if __name__ == "__main__":
    main()
