"""Checks run after every update and before anything is published.

    python cfb_selftest.py

Exits with an error (so the workflow publishes nothing and GitHub emails you) if:
  - the grading, line-handling or record-keeping rules give a wrong answer on known cases,
  - the published data files are missing or unreadable,
  - any page's JavaScript has a syntax error,
  - the Matchup page's formula drifts away from the weekly projections it should reproduce.
The checks only read; they never change the model, the bet rules or any saved data.
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import cfb_config as C
import cfb_lines as lines
import cfb_predict as predict
import cfb_report as report

FAIL = []


def check(ok, msg):
    print(("ok    " if ok else "FAIL  ") + msg)
    if not ok:
        FAIL.append(msg)


def test_grading():
    # Spread lines are from the home team's view: home -3 means home favored by 3.
    check(predict._ats(7, "home", -3) == "win", "home -3 wins by 7 -> home covers")
    check(predict._ats(3, "home", -3) == "push", "home -3 wins by 3 -> push")
    check(predict._ats(2, "away", -3) == "win", "away +3, home wins by 2 -> away covers")
    check(predict._ats(-1, "home", 0) == "loss", "pick'em, home loses -> home bet loses")
    check(predict._ou(55, "over", 52.5) == "win" and predict._ou(52, "under", 52.5) == "win", "totals graded both ways")
    check(predict._ou(52, "over", 52) == "push", "total on the number -> push")


def test_best_line():
    books = [dict(book="A", spread=-3.0, total=52.5, home_price=-110, away_price=-110, over_price=-110, under_price=-110),
             dict(book="B", spread=-2.5, total=53.0, home_price=-115, away_price=-105, over_price=-105, under_price=-115),
             dict(book="C", spread=-3.0, total=52.5, home_price=-105, away_price=-115, over_price=-120, under_price=100)]
    check(lines.best_line(books, "spread", "home")["book"] == "B", "best home line is the smallest favorite number (-2.5)")
    check(lines.best_line(books, "spread", "away")["book"] == "A", "best away line: +3, tie broken by price (-110 beats -115)")
    check(lines.best_line(books, "total", "over")["line"] == 52.5, "best over is the lowest total")
    b = lines.best_line(books, "total", "under")
    check(b["line"] == 53.0, "best under is the highest total")
    check(lines.best_line([], "spread", "home") is None, "no books -> no best line")
    # Every book is priced with the same key-number weights, whatever order the books arrive in
    # (until Dec 2026 the ranking reused the weights' variable name, so the first book's ranking
    # became the next book's "weights").
    import random
    kw = [0.0, 0.94, 0.78, 2.61, 0.98, 0.68, 0.91, 2.26, 0.82, 0.41, 1.36, 0.75, 0.47, 0.62, 1.4]
    bk = [dict(book="A", spread=0.5, home_price=-110, away_price=-110), dict(book="B", spread=-7.5, home_price=273, away_price=-400),
          dict(book="C", spread=-3.0, home_price=-105, away_price=-115), dict(book="D", spread=-3.0, home_price=-105, away_price=-115),
          dict(book="E", spread=-2.5, home_price=None, away_price=None)]
    seen = set()
    for _ in range(24):
        random.shuffle(bk)
        r = lines.best_line(bk, "spread", "home", model=0.6, sd=15.7, shrink=0.25, key=kw)
        seen.add(tuple(sorted(r.items())))
    one = dict(next(iter(seen)))
    ref = float(np.median([b["spread"] for b in bk]))
    exact = lines._cover_prob("spread", "home", one["line"], 0.6, 15.7, 0.25, ref, kw)[0]
    check(len(seen) == 1, "best book: the same answer whatever order the books arrive in")
    check(abs(exact - one["p"]) < 0.0006, "best book: every quote priced with the real key-number weights")
    check(all(dict(x)["book"] != "E" for x in seen), "best book: a quote with no price is never the best offer")


def test_prices_and_eligibility():
    # unusual prices: even money, plus money, missing price (treated as -110)
    check(abs(lines.ev(0.5, 0, 100) - 0.0) < 1e-9, "a coin flip at even money is worth nothing")
    check(abs(lines.ev(0.5, 0, None) - (0.5 * 100 / 110 - 0.5)) < 1e-9, "a missing price is treated as -110")
    check(lines.ev(0.55, 0, -110) > 0 > lines.ev(0.5, 0, -110), "55% at -110 is positive, 50% is negative")
    books = [dict(book="A", total=39.5, over_price=-110, under_price=-110),
             dict(book="B", total=40.5, over_price=-105, under_price=-115)]
    check(lines.best_line(books, "total", "over", model=47.7, sd=16.6, shrink=0.18)["book"] == "A",
          "a full point on the total is worth more than five cents of price")
    books = [dict(book="A", spread=4.5, home_price=-125, away_price=105), dict(book="B", spread=4.5, home_price=-110, away_price=-110)]
    check(lines.best_line(books, "spread", "home", model=-3, sd=16, shrink=0.25)["book"] == "B", "same line: the better price wins")
    # a bet needs a fresh sportsbook quote
    now = pd.Timestamp("2026-10-20 12:00", tz="UTC")
    fresh = dict(market=dict(spread=-3.0, spread_src="odds", books=[dict(book="A")], last_ts="2026-10-20T08:00:00+00:00"))
    backup = dict(market=dict(spread=-3.0, spread_src="cfbd", books=[], last_ts=None))
    stale = dict(market=dict(spread=-3.0, spread_src="odds", books=[dict(book="A")], last_ts="2026-10-17T08:00:00+00:00"))
    check(predict.bet_eligible(fresh, "spread", now), "a fresh sportsbook quote can become a bet")
    check(not predict.bet_eligible(backup, "spread", now), "a backup CollegeFootballData line can't become a bet")
    check(not predict.bet_eligible(stale, "spread", now), "a quote more than 36 hours old can't become a bet")
    # adverse cases: one market's quote must never make the other look current
    mixed = dict(market=dict(spread=-3.0, total=52.5, spread_src="odds", total_src="odds", books=[dict(book="A")],
                             last_ts="2026-10-20T08:00:00+00:00", spread_ts="2026-10-17T08:00:00+00:00",
                             total_ts="2026-10-20T08:00:00+00:00", spread_books=1, total_books=1))
    check(not predict.bet_eligible(mixed, "spread", now), "an expired spread can't ride on a fresh total's timestamp")
    check(predict.bet_eligible(mixed, "total", now), "the fresh total is still eligible")
    pulled = dict(market=dict(mixed["market"], spread_ts="2026-10-20T08:00:00+00:00", spread_books=0))
    check(not predict.bet_eligible(pulled, "spread", now), "a spread no book offers in the newest snapshot can't become a bet")
    games = pd.DataFrame([dict(game_id=9, start=pd.Timestamp("2026-10-21 16:00", tz="UTC"))])
    hist = pd.DataFrame([dict(ts=pd.Timestamp("2026-10-17 08:00", tz="UTC"), game_id=9, book="A", home_spread=-3.0, total=52.5),
                         dict(ts=pd.Timestamp("2026-10-20 08:00", tz="UTC"), game_id=9, book="A", home_spread=np.nan, total=53.5)])
    mv = lines.market_view(hist, games)[9]
    check(mv["spread_ts"].startswith("2026-10-17") and mv["total_ts"].startswith("2026-10-20"),
          "each market carries the time of its own last quote")
    check(mv["spread_books"] == 0 and mv["total_books"] == 1, "each market counts its own books in the newest snapshot")
    check(not predict.bet_eligible(dict(market=dict(mv, spread_src="odds", total_src="odds")), "spread", now)
          and predict.bet_eligible(dict(market=dict(mv, spread_src="odds", total_src="odds")), "total", now),
          "end to end: pulled spread ineligible, fresh total eligible")
    # the key-number margin distribution and the probabilities built on it
    key = [0.0, 0.94, 0.78, 2.61, 0.98, 0.68, 0.91, 2.26, 0.82, 0.41, 1.36,  # learned weights, margins 0-21
           0.75, 0.47, 0.62, 1.4, 0.58, 0.54, 1.33, 0.94, 0.67, 0.68, 1.57]
    j, pm = lines.margin_pmf(-2.0, 15.7, key)
    check(abs(pm.sum() - 1) < 1e-9 and pm[j == 0][0] == 0.0, "margin distribution sums to 1 and has no ties")
    check(pm[j == 3][0] > 2 * pm[j == 4][0] and pm[j == 7][0] > 2 * pm[j == 8][0], "3 and 7 are much likelier than 4 and 8")
    w3, u3 = lines._cover_prob("spread", "home", -3.0, -2.0, 15.7, 1.0, key=key)
    w25, u25 = lines._cover_prob("spread", "home", -2.5, -2.0, 15.7, 1.0, ref=-3.0, key=key)
    w35, _ = lines._cover_prob("spread", "home", -3.5, -2.0, 15.7, 1.0, ref=-3.0, key=key)
    check(u3 > 0.045 and u25 == 0, "a whole-number 3 carries a real push chance; a half point none")
    check(abs(w25 - (w3 + u3)) < 1e-9 and abs(w35 - w3) < 1e-9, "the hook turns pushes into wins, nothing else")
    for sh in (1.0, 0.24):  # no edge -> win and loss equally likely, so no positive value at -110
        pw, pp = lines._cover_prob("spread", "home", -7.0, -7.0, 15.7, sh, key=key)
        check(abs(pw - (1 - pw - pp)) < 1e-9 and lines.ev(pw, pp, -110) < 0,
              f"no edge on a key number is never a positive bet (calibration {sh})")
    pa, _ = lines._cover_prob("spread", "away", 7.0, -14.0, 15.7, 0.24, key=key)
    ph, _ = lines._cover_prob("spread", "home", -7.0, -14.0, 15.7, 0.24, key=key)
    check(ph > 0.5 > pa, "a 7-point edge favors the model's side, calibrated or not")
    # The probabilities fit together at every line a book could hang, on both sides, calibrated or not:
    # win + push + loss = 1, more points never lowers the chance of winning, half a point off a whole
    # number turns exactly that number's pushes into wins (3, 7, 10, 14, ...), and one side's win is the
    # other side's loss.
    bad = []
    for ms in (-24.0, -10.5, -3.0, 0.0, 2.5, 7.0, 17.0):           # model spread (home view)
        for R in (ms - 7.5, ms - 3.0, ms, ms + 3.5, ms + 9.0):      # consensus line (home view)
            for sh in (1.0, 0.25):
                for side, ref in (("home", R), ("away", -R)):
                    Ls = [ref + 0.5 * i for i in range(-14, 15)]
                    pr = {L: lines._cover_prob("spread", side, L, ms, 15.7, sh, ref=ref, key=key) for L in Ls}
                    for L in Ls:
                        w, u = pr[L]
                        if not (0 <= w and 0 <= u and w + u <= 1 + 1e-12):
                            bad.append(("range", ms, R, sh, side, L))
                        if L + 0.5 in pr and (pr[L + 0.5][0] < w - 1e-12 or sum(pr[L + 0.5]) < w + u - 1e-12):
                            bad.append(("monotone", ms, R, sh, side, L))
                        if float(L).is_integer() and L + 0.5 in pr and L - 0.5 in pr:
                            if abs(pr[L + 0.5][0] - (w + u)) > 1e-9 or abs(pr[L - 0.5][0] - w) > 1e-9 or pr[L + 0.5][1] or pr[L - 0.5][1]:
                                bad.append(("hook", ms, R, sh, side, L))
                    if side == "home":
                        for L in Ls:
                            wa, ua = lines._cover_prob("spread", "away", -L, ms, 15.7, sh, ref=-R, key=key)
                            if abs(pr[L][0] + pr[L][1] + wa - 1) > 1e-9 or abs(ua - pr[L][1]) > 1e-12:
                                bad.append(("sides", ms, R, sh, L))
    for mt in (41.0, 55.5, 68.0):  # totals: same checks (over gets more room as the line rises)
        for R in (mt - 8.0, mt, mt + 6.5):
            for sh in (1.0, 0.18):
                Ls = [R + 0.5 * i for i in range(-14, 15)]
                po = {L: lines._cover_prob("total", "over", L, mt, 16.0, sh, ref=R) for L in Ls}
                for L in Ls:
                    w, u = po[L]
                    wu, uu = lines._cover_prob("total", "under", L, mt, 16.0, sh, ref=R)
                    if not (0 <= w and w + u <= 1 + 1e-12) or abs(w + u + wu - 1) > 1e-9 or abs(uu - u) > 1e-12:
                        bad.append(("total", mt, R, sh, L))
                    if L + 0.5 in po and po[L + 0.5][0] > w + 1e-12:
                        bad.append(("total monotone", mt, R, sh, L))
    check(not bad, f"probabilities fit together at every line (sum to 1, monotone, hooks, both sides){': ' + str(bad[:3]) if bad else ''}")
    j, pm = lines.margin_pmf(0.0, 15.7, key)
    pu = {k: pm[j == k][0] + pm[j == -k][0] for k in range(1, 16)}
    check(pu[3] > pu[2] and pu[3] > pu[4] and pu[7] > pu[6] and pu[7] > pu[8] and pu[10] > pu[9] and pu[14] > pu[13] and pu[14] > pu[15],
          "games end on 3, 7, 10 and 14 more often than the margins next to them")
    # the 7-point edge is inclusive and exact on half-point lines
    check(abs(-6.5 - (-13.5)) >= C.SPREAD_EDGE and abs(44.5 - 51.5) >= C.TOTAL_EDGE, "an exact 7.0 gap qualifies")
    check(not (abs(44.5 - 51.4) >= C.TOTAL_EDGE), "a 6.9 gap doesn't")


def test_cfbd_spellings():
    """CFBD has used camelCase (v2) and snake_case (v1) names; both must give the same lines."""
    import cfb_data as Dt
    camel = [dict(id=1, lines=[dict(provider="consensus", spread=-3.5, spreadOpen=-2.5, overUnder=51.5, overUnderOpen=50.0)])]
    snake = [dict(id=1, lines=[dict(provider="consensus", spread=-3.5, spread_open=-2.5, over_under=51.5, over_under_open=50.0)])]
    a, b = Dt.lines_table(camel).iloc[0], Dt.lines_table(snake).iloc[0]
    check(a.cfbd_spread_open == b.cfbd_spread_open == -2.5, "opening spread read from either spelling")
    check(a.cfbd_total == b.cfbd_total == 51.5 and a.cfbd_total_open == b.cfbd_total_open == 50.0, "totals read from either spelling")


def test_odds_matching():
    games = pd.DataFrame([dict(game_id=1, home="Texas", away="Florida", start=pd.Timestamp("2026-10-17 16:00", tz="UTC"),
                               completed=False, neutral=False),
                          dict(game_id=2, home="Georgia", away="Florida", start=pd.Timestamp("2026-11-01 19:30", tz="UTC"),
                               completed=False, neutral=True)])
    ev = [dict(home_team="Texas Longhorns", away_team="Florida Gators", commence_time="2026-10-17T16:00:00Z",
               bookmakers=[dict(title="Book", markets=[
                   dict(key="spreads", outcomes=[dict(name="Texas Longhorns", point=-10.5, price=-112),
                                                 dict(name="Florida Gators", point=10.5, price=-108)]),
                   dict(key="totals", outcomes=[dict(name="Over", point=52.5, price=-110), dict(name="Under", point=52.5, price=-110)])])]),
          # neutral site listed the other way round by the odds feed
          dict(home_team="Florida Gators", away_team="Georgia Bulldogs", commence_time="2026-11-01T19:30:00Z",
               bookmakers=[dict(title="Book", markets=[
                   dict(key="spreads", outcomes=[dict(name="Florida Gators", point=13.5, price=-110),
                                                 dict(name="Georgia Bulldogs", point=-13.5, price=-110)])])])]
    rows, unmatched = lines.snapshot_rows(ev, games, pd.Timestamp("2026-10-14", tz="UTC"))
    r1 = rows[rows.game_id == 1].iloc[0]
    r2 = rows[rows.game_id == 2].iloc[0]
    check(not unmatched, "both odds events matched to a game")
    check(r1.home_spread == -10.5 and r1.home_price == -112 and r1.away_price == -108, "spread and prices kept from the home side")
    check(r1.total == 52.5 and r1.over_price == -110, "total and over price kept")
    check(r2.home_spread == -13.5, "neutral site listed in reverse: spread still from the schedule's home team")


def test_record_keeping():
    b = report._book(["win", "loss", "loss", "push", "win"])
    check(abs(b["units"] - (2 * 100 / 110 - 2)) < 0.01, "units at -110")
    check(b["losing_streak"] == 2 and abs(b["max_drawdown"] - 2.0) < 1e-9, "losing streak and drawdown")
    x = pd.DataFrame(dict(season=[2023] * 40 + [2024] * 10, edge=[8] * 50, res=["win"] * 30 + ["loss"] * 10 + ["win"] * 6 + ["loss"] * 4))
    n = report._nested(x, (5, 7, 9))
    check([s["season"] for s in n["seasons"]] == [2024], "threshold test never scores the season it chose the rule on")
    w = report._wilson(55, 45)
    check(w[0] < 0.55 < w[1], "95% range contains the observed rate")


def test_keep_rule():
    """The feature keep rule: a real improvement passes, noise doesn't, and bets are graded the right way."""
    import cfb_model as model
    rng = np.random.default_rng(1)
    n = 4 * 15 * 50  # 4 seasons, 15 weeks, 50 games
    act = rng.normal(0, 16, n)
    base = pd.DataFrame(dict(season=np.repeat([2021, 2022, 2023, 2024], n // 4), wk=np.tile(np.repeat(np.arange(1, 16), 50), 4),
                             game_id=np.arange(n), home_pts=30 + act / 2, away_pts=30 - act / 2,
                             home_tier="P4", away_tier="P4"))
    ref = base.assign(pred_h=30 + (act + rng.normal(0, 14, n)) / 2, pred_a=30 - (act + rng.normal(0, 14, n)) / 2)
    ref["pred_a"] = 60 - ref.pred_h  # totals identical in every version, so only the margin differs
    better = base.assign(pred_h=ref.pred_h + (act - (ref.pred_h - ref.pred_a)) * 0.1 / 2)
    better["pred_a"] = 60 - better.pred_h
    noise = base.assign(pred_h=ref.pred_h + rng.normal(0, 0.3, n))
    noise["pred_a"] = 60 - noise.pred_h
    seasons = [2021, 2022, 2023, 2024]
    check(model._better(better, ref, seasons)[0], "keep rule: a real accuracy gain is kept")
    check(not model._better(noise, ref, seasons)[0], "keep rule: random noise is not kept")
    g = pd.DataFrame(dict(season=[2024, 2024], wk=[5, 5], game_id=[1, 2], home_pts=[30, 20], away_pts=[20, 30],
                          pred_h=[35, 35], pred_a=[20, 20], home_tier="P4", away_tier="G5"))
    ln = pd.DataFrame(dict(game_id=[1, 2], cfbd_spread_open=[-5.0, -5.0], cfbd_total_open=[45.0, 45.0]))
    u = model.open_units(g, ln, [2024])
    # game 1: model home by 15 vs line home -5 -> home bet, wins by 10 -> covers; total 55 vs 45 -> over, 50 -> wins
    # game 2: same bets, home loses by 10 -> spread loss; total 50 -> over wins
    check(u["w"] == 3 and u["l"] == 1, "bet check grades spreads and totals against opening lines correctly")


def test_no_leakage():
    """The backtest never sees the future: changing one week's results must leave every earlier
    projection exactly as it was (the weekly points-conversion refit is where a leak could hide)."""
    import cfb_model as model
    rng = np.random.default_rng(3)
    n = 3 * 6 * 60  # 3 seasons, 6 weeks, 60 games
    P = rng.normal(70, 6, (n, 2)); Q = rng.normal(0, 0.1, (n, 2)); S_ = rng.normal(0.42, 0.04, (n, 2))
    bt = pd.DataFrame(dict(season=np.repeat([2022, 2023, 2024], n // 3), wk=np.tile(np.repeat(np.arange(1, 7), 60), 3),
                           game_id=np.arange(n), home=[f"H{i}" for i in range(n)], away=[f"A{i}" for i in range(n)],
                           home_tier="P4", away_tier="P4", h=1.0,
                           p_h=P[:, 0], p_a=P[:, 1], q_h=Q[:, 0], q_a=Q[:, 1], s_h=S_[:, 0], s_a=S_[:, 1]))
    bt["home_pts"] = (28 + 0.25 * (bt.p_h - 70) + 60 * bt.q_h + rng.normal(0, 10, n)).round()
    bt["away_pts"] = (25 + 0.25 * (bt.p_a - 70) + 60 * bt.q_a + rng.normal(0, 10, n)).round()
    a = model.walk_forward(bt, 2023)
    bt2 = bt.copy()
    hit = (bt2.season == 2024) & (bt2.wk == 4)
    bt2.loc[hit, "home_pts"] = bt2.loc[hit, "home_pts"] + 21  # rewrite week 4's results
    b = model.walk_forward(bt2, 2023)
    key = ["game_id"]
    m = a.merge(b, on=key, suffixes=("", "_2"))
    early = (m.season < 2024) | (m.wk <= 4)
    check(len(m) == len(a) and np.allclose(m.loc[early, "pred_h"], m.loc[early, "pred_h_2"])
          and np.allclose(m.loc[early, "pred_a"], m.loc[early, "pred_a_2"]),
          "backtest: changing week 4's results leaves every projection up to week 4 unchanged")
    check(not np.allclose(m.loc[~early, "pred_h"], m.loc[~early, "pred_h_2"]),
          "backtest: later weeks do learn from week 4 (the test can see a change)")
    # A game labeled week 2 but played after week 6 (2020's spring games): its result must not reach
    # the projections for weeks 3-6, which kicked off before it was played.
    bt["start"] = pd.Timestamp("2022-09-01", tz="UTC") + pd.to_timedelta((bt.season - 2022) * 365 + bt.wk * 7, unit="D")
    late = bt.index[(bt.season == 2024) & (bt.wk == 2)][:5]
    bt.loc[late, "start"] = pd.Timestamp("2025-03-01", tz="UTC")
    a = model.walk_forward(bt, 2023)
    bt3 = bt.copy()
    bt3.loc[late, "home_pts"] = bt3.loc[late, "home_pts"] + 35
    b = model.walk_forward(bt3, 2023)
    m = a.merge(b, on="game_id", suffixes=("", "_2"))
    before = (m.season == 2024) & (m.wk >= 3) & ~m.game_id.isin(bt.loc[late, "game_id"])
    check(np.allclose(m.loc[before, "pred_h"], m.loc[before, "pred_h_2"]),
          "backtest: a game played months after its week label never teaches the weeks before it was played")


def test_storage():
    """The bet store and line history survive a save and reload exactly, and finished weeks aren't rewritten."""
    import cfb_lines as L
    tmp = Path(tempfile.mkdtemp())
    old = (predict.STORE, predict.STORE_DIR, L.HIST, L.HIST_DIR)
    try:
        predict.STORE, predict.STORE_DIR = tmp / "predictions.json", tmp / "predictions"
        L.HIST, L.HIST_DIR = tmp / "line_history.csv", tmp / "lines"
        store = {"1": dict(start="2025-09-06T16:00:00+00:00", wk=2, home="A", away="B", first_spread_flag=dict(line=-3.5)),
                 "2": dict(start="2026-01-01T20:00:00+00:00", wk=21, home="C", away="D"),
                 "3": dict(start="2026-10-31T16:00:00+00:00", wk=10, home="E", away="F")}
        predict.save_store(store)
        check(predict.load_store() == store, "bet store: save and reload give back exactly the same records")
        check((predict.STORE_DIR / "2025" / "week-21.json").exists(), "bet store: a January bowl is filed under the season it belongs to")
        f = predict.STORE_DIR / "2025" / "week-02.json"
        before = f.stat().st_mtime_ns
        store["3"]["model_spread"] = -7.0
        predict.save_store(store)
        check(f.stat().st_mtime_ns == before, "bet store: a finished week's file isn't rewritten when another week changes")
        rows = pd.DataFrame(dict(ts=[pd.Timestamp("2026-10-27T14:00:00Z")] * 2, game_id=[1, 2], book=["X", "Y"],
                                 home_spread=[-3.5, 7.0], total=[50.5, 44.0]))
        for c in L.COLS:
            if c not in rows:
                rows[c] = np.nan
        h = L.append(rows)
        check(len(h) == 2 and set(h.game_id) == {1, 2}, "line history: a snapshot is saved and read back")
    finally:
        predict.STORE, predict.STORE_DIR, L.HIST, L.HIST_DIR = old
        shutil.rmtree(tmp, ignore_errors=True)


def test_entry_rules():
    """Nov 2026 rules: bets only near the open, never after the line moved away; the 2021-2022 opening
    lines are read; only a fresh QB change counts; the entry line is the first quote after the anchor."""
    import cfb_data as Dt
    import cfb_extra as extra
    now = pd.Timestamp("2026-10-20 18:00", tz="UTC")
    win = getattr(C, "BET_WINDOW_H", None)
    if win:
        m = dict(entry_spread=-3.0, entry_spread_ts=(now - pd.Timedelta(hours=win - 1)).isoformat())
        check(not predict.entry_cautions("spread", m, -10.5, -3.0, 7.0, now), "a gap within the entry window can become a bet")
        m["entry_spread_ts"] = (now - pd.Timedelta(hours=win + 1)).isoformat()
        check(any("entry window" in x for x in predict.entry_cautions("spread", m, -10.5, -3.0, 7.0, now)),
              "a gap first quoted before the entry window can't become a bet")
    if getattr(C, "BLOCK_MOVED_AWAY", True):
        m = dict(entry_total=50.0, entry_total_ts=now.isoformat())
        check(any("moved away" in x for x in predict.entry_cautions("total", m, 55.0, 47.5, 7.0, now)),
              "a gap created by the line moving away from the model can't become a bet")
        check(not predict.entry_cautions("total", m, 58.0, 51.0, 7.0, now), "a gap that was already there at the open still can")
    # Opening line: taken from any book when the preferred (consensus) row has none
    raw = [dict(id=1, lines=[dict(provider="consensus", spread=-4.0, overUnder=50.0),
                             dict(provider="Bovada", spread=-4.5, spreadOpen=-2.5, overUnder=50.5, overUnderOpen=48.0)])]
    a = Dt.lines_table(raw).iloc[0]
    check(a.cfbd_spread == -4.0 and a.cfbd_spread_open == -2.5 and a.cfbd_total_open == 48.0,
          "the opening line is read from another book when the consensus row has none")
    # Entry line = first quote at or after the anchor (a look-ahead number before it doesn't count)
    g = pd.DataFrame(dict(game_id=[9], start=[pd.Timestamp("2026-10-24 19:00", tz="UTC")]))
    h = pd.DataFrame(dict(ts=pd.to_datetime(["2026-10-15 12:00", "2026-10-18 17:00", "2026-10-20 17:00"], utc=True),
                          game_id=9, book="A", home_spread=[-1.0, -3.0, -4.0], total=[50.0, 51.0, 52.0],
                          home_price=-110, away_price=-110, over_price=-110, under_price=-110))
    mv = lines.market_view(h, g, {9: pd.Timestamp("2026-10-18 05:00", tz="UTC")})[9]
    check(mv["open_spread"] == -1.0 and mv["entry_spread"] == -3.0 and mv["entry_spread_ts"].startswith("2026-10-18"),
          "the entry line is the first quote after both teams' previous games, not an earlier look-ahead number")
    # QB change: only fresh. QB1 starts two games, then QB2 takes over.
    n = getattr(C, "QB_FRESH_STARTS", None)
    if n:
        k = n + 4
        ag = pd.DataFrame(dict(game_id=range(1, k + 1), season=2026, home="A", away=[f"O{i}" for i in range(k)],
                               start=pd.date_range("2026-09-05", periods=k, freq="7D", tz="UTC"), completed=True))
        rows = []
        for gid in range(1, k + 1):
            rows.append(dict(game_id=gid, team="A", qb="q1" if gid <= 2 else "q2", qb_name="One" if gid <= 2 else "Two",
                             att=30, adj=300.0 if gid <= 2 else 150.0))
        qd = extra.qb_deltas(ag, pd.DataFrame(rows)).set_index("game_id")
        check(qd.loc[4, "qbd_h"] != 0, "a quarterback change is flagged the week after it happens")
        check(qd.loc[3 + n, "qbd_h"] == 0, f"after {n} starts the new quarterback no longer counts as a change")


def test_published():
    site = C.SITE
    def load(name, var):
        p = site / name
        if not p.exists():
            check(False, f"{name} exists")
            return None
        t = p.read_text()
        try:
            return json.loads(t[len(f"window.{var} = "):-1])
        except Exception as e:
            check(False, f"{name} is valid ({e})")
            return None
    D, M, H = load("data.js", "DATA"), load("model.js", "MODEL"), load("history.js", "HIST")
    if D is None:
        return
    check(isinstance(D.get("games"), list) and isinstance(D.get("teams"), list), "data.js has games and teams")
    check(H is None or isinstance(H, list), "history.js is a list of graded games")
    live = (D.get("report") or {}).get("live") or {}
    if H is not None and live.get("graded"):
        n = sum(1 for p in H if (p.get("result") or {}).get("ats")) + sum(1 for p in H if (p.get("result") or {}).get("ou"))
        s = sum((live.get(k) or {}).get(x, 0) for k in ("spread", "total") for x in ("w", "l", "p"))
        check(n == s, f"every graded bet in the game list adds up to the season totals ({n} vs {s})")
    ids = [g["game_id"] for g in D["games"]]
    check(len(ids) == len(set(ids)), "every game appears once on the projections page")
    if H is not None:
        hid = [p["game_id"] for p in H]
        check(len(hid) == len(set(hid)), "every graded game appears once in the history")
    dec = site / "decisions.csv"
    if dec.exists():
        try:
            d = pd.read_csv(dec)
            check({"decision_id", "ts", "game_id", "market", "status", "policy", "supersedes"} <= set(d.columns),
                  "decision log has its columns (id, policy, supersedes)")
            check(not d.duplicated(["game_id", "market", "status", "policy"]).any(), "decision log has no repeated entries")
            check(d.decision_id.notna().all() and not d.decision_id.duplicated().any(), "every decision has its own id")
            sup = d.supersedes.dropna().astype(str)
            check(sup[sup != ""].isin(set(d.decision_id.astype(str))).all(), "every superseded decision is in the log")
        except Exception as e:
            check(False, f"decision log readable ({e})")
    for g in D["games"]:
        if g.get("model_spread") is not None:
            ok = np.isfinite(g["model_spread"]) and 10 <= g["model_total"] <= 130
            if not ok:
                check(False, f"sensible projection for {g['away']} @ {g['home']}")
    node = shutil.which("node")
    if not node:
        print("skip  JavaScript checks (node not installed)")
        return
    for page in ("index", "lines", "team", "matchup", "playoff", "ratings", "report", "method", "v2"):
        p = site / f"{page}.html"
        if page == "v2" and not p.exists():
            continue  # Model 2.0 is research-only; its absence never blocks publishing
        if not p.exists():
            check(False, f"{page}.html exists")
            continue
        scripts = re.findall(r"<script>(.*?)</script>", p.read_text(), re.S)
        for i, js in enumerate(scripts):
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
                f.write(js)
            r = subprocess.run([node, "--check", f.name], capture_output=True, text=True)
            check(r.returncode == 0, f"{page}.html script {i + 1} has valid JavaScript" + ("" if r.returncode == 0 else f": {r.stderr.strip()[:200]}"))
        # A page's scripts share one global scope: a name declared twice (one in the shared frame, one in the page)
        # stops the page cold in the browser even though each script is valid on its own.
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write("\n;\n".join(scripts))
        r = subprocess.run([node, "--check", f.name], capture_output=True, text=True)
        check(r.returncode == 0, f"{page}.html scripts declare no name twice" + ("" if r.returncode == 0 else f": {r.stderr.strip()[:200]}"))
    # The Matchup page's formula (run in node) must reproduce the weekly projections it shares ratings with.
    if M and M.get("conv"):
        js = re.findall(r"<script>(.*?)</script>", (site / "matchup.html").read_text(), re.S)[-1]
        fn = js[:js.index("\nconst MD=window.MODEL")]  # the shared model functions at the top of the page script
        games = [dict(home=g["home"], away=g["away"], neutral=g["neutral"], s=g["model_spread"], t=g["model_total"])
                 for g in D["games"] if g.get("model_spread") is not None and not g.get("completed")]
        prog = ("global.window={MODEL:" + json.dumps(M) + "};" + fn +
                ";const G=" + json.dumps(games) + ";let dm=0,dt=0,mx=0;for(const g of G){const p=project(g.home,g.away,g.neutral);"
                "const e=Math.abs(-g.s-(p.ph-p.pa));dm+=e;dt+=Math.abs(g.t-(p.ph+p.pa));mx=Math.max(mx,e);}"
                "console.log(JSON.stringify({n:G.length,dm:G.length?dm/G.length:0,dt:G.length?dt/G.length:0,mx}));")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(prog)
        r = subprocess.run([node, f.name], capture_output=True, text=True)
        if r.returncode:
            check(False, f"matchup formula runs ({r.stderr.strip()[:200]})")
            return
        out = json.loads(r.stdout)
        if out["n"]:
            # Weekly projections can add manual adjustments, so allow a small average gap.
            check(out["dm"] < 1.0 and out["dt"] < 1.5,
                  f"matchup formula matches weekly projections (avg gap {out['dm']:.2f} pts margin, {out['dt']:.2f} total, {out['n']} games)")


def test_bracket():
    """Playoff odds (Games and Playoff pages): every round's chances add up, and finished games are certain."""
    import cfb_ui as ui
    node = shutil.which("node")
    site = C.SITE
    if not node or not (site / "data.js").exists() or not (site / "model.js").exists():
        print("skip  playoff odds (no node or no site data)")
        return
    prog = ("global.window={};" + (site / "data.js").read_text() + (site / "model.js").read_text() +
            "const D=window.DATA,MODEL=window.MODEL;" + ui.MODEL_FN + ui.BRACKET_FN +
            ";const B=window.BRACKET;let K=null;if(B){const q=Object.keys(B.qf[1]).filter(t=>B.qf[1][t]>0&&B.qf[1][t]<1);"
            "if(q.length===2){const k=B.pk(q[0],q[1]),f={};f[k]=q[1];const X=bracketOdds(f);"
            "K={team:q[1],qf:X.qf[1][q[1]],title:X.rows.reduce((a,r)=>a+r.title,0),gone:X.rows.find(r=>r.team===q[0]).title};}}"
            "console.log(JSON.stringify(B?{rows:B.rows,played:B.played,n:(D.playoff||[]).length,pick:K}:null));")
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
        f.write(prog)
    r = subprocess.run([node, f.name], capture_output=True, text=True)
    if r.returncode:
        check(False, f"playoff odds run ({r.stderr.strip()[:200]})")
        return
    out = json.loads(r.stdout)
    if not out:
        n = len(json.loads((site / "data.js").read_text().split("=", 1)[1].rstrip().rstrip(";")).get("playoff") or [])
        # Display only: an incomplete bracket hides the playoff odds but must not hold up the model's update.
        print(f"warn  playoff odds not shown ({n} playoff games found, but not all 12 seeds)" if n else
              "skip  playoff odds (no bracket this season yet)")
        return
    rows = out["rows"]
    t, s, q = (sum(x[k] for x in rows) for k in ("title", "semi", "qf"))
    check(abs(t - 1) < 1e-6 and abs(s - 2) < 1e-6 and abs(q - 4) < 1e-6,
          f"playoff odds add up (title {t:.3f}, final {s:.3f} of 2, semis {q:.3f} of 4)")
    lost = set()
    for k, w in out["played"].items():
        lost |= set(k.split("|")) - {w}
    check(all(x["title"] == 0 for x in rows if x["team"] in lost), "teams already eliminated have no playoff chances")
    k = out.get("pick")
    if k:
        check(abs(k["qf"] - 1) < 1e-9 and abs(k["title"] - 1) < 1e-6 and k["gone"] == 0,
              "a bracket pick makes that team certain to advance, knocks out the other, and the odds still add up")


def test_cfp_seeds():
    """The playoff bracket survives a schedule pull that drops the bracket details (as on Dec 21, 2026)."""
    import cfb_site as site
    fr = [(8, "BYU", 9, "Indiana", 31, 21), (6, "Tennessee", 11, "Iowa", 24, 25), (5, "Texas", 12, "Boise State", 44, 18),
          (7, "Miami", 10, "Texas Tech", 35, 33)]
    raw = [dict(id=i, homeTeam=h, awayTeam=a, homePoints=hp, awayPoints=ap, completed=True,
                notes="College Football Playoff First Round Game",
                playoff=dict(competition="cfp", round="first_round", homeSeed=hs, awaySeed=as_))
           for i, (hs, h, as_, a, hp, ap) in enumerate(fr)]
    qf = [("Georgia", "BYU", "Chick-fil-A Peach Bowl"), ("Utah", "Miami", "Vrbo Fiesta Bowl"),
          ("Notre Dame", "Iowa", "Goodyear Cotton Bowl Classic"), ("Wake Forest", "Texas", "Rose Bowl")]
    raw += [dict(id=10 + i, homeTeam=h, awayTeam=a, completed=False, notes=f"College Football Playoff Quarterfinal at the {b}")
            for i, (h, a, b) in enumerate(qf)]
    raw.append(dict(id=99, homeTeam="Montana State", awayTeam="Mercer", notes="FCS Championship - Quarterfinals"))
    games, seeds = site.cfp_games(raw)
    want = {"Georgia": 1, "Utah": 2, "Notre Dame": 3, "Wake Forest": 4, "Texas": 5, "Tennessee": 6, "Miami": 7,
            "BYU": 8, "Indiana": 9, "Texas Tech": 10, "Iowa": 11, "Boise State": 12}
    check(seeds == want and len(games) == 8, "playoff seeds are recovered when the quarterfinals lose their bracket details")
    check(all(g["hs"] and g["as"] for g in games) and {g["round"] for g in games} == {"first_round", "quarterfinal"},
          "every playoff game keeps its round and both seeds")
    games2, seeds2 = site.cfp_games([r for r in raw if r["id"] >= 10], known_seeds=want)
    check(seeds2 == want and all(g["hs"] and g["as"] for g in games2), "saved seeds fill in when the feed drops them all")


def test_ledger():
    """Every bet ever issued stays on record (an outside audit, Dec 21, 2026): a bet made by one policy and then
    replaced by a newer policy before kickoff is archived, and the every-bet view counts it."""
    import cfb_predict as predict
    now = pd.Timestamp("2026-11-15T12:00:00Z")
    base = dict(game_id=1, start="2026-11-21T17:00:00+00:00", home="Army", away="East Carolina", wk=13, low_conf=[],
                model_spread=-3.0, model_total=50.0, p_home_win=0.6, spread_flag=False, total_flag=True, total_side="over",
                total_edge=7.5, market=dict(spread=-3.0, total=42.5, books=[{"book": "x"}], total_books=3, total_ts=now.isoformat(),
                                            spread_books=3, spread_ts=now.isoformat()), fit_id="a")
    susp = getattr(C, "BETS_SUSPENDED", False)
    C.BETS_SUSPENDED = False
    try:
        st = predict.update_store({}, [base], now, "5|old")
        had = bool(st["1"].get("first_total_flag"))
        later = dict(base, model_total=52.0, market=dict(base["market"], total=44.5))
        st = predict.update_store(st, [later], now + pd.Timedelta(hours=20), "6|new")
    finally:
        C.BETS_SUSPENDED = susp
    arch = st["1"].get("issued") or []
    check(had and len(arch) == 1 and arch[0]["version"] == "5|old" and arch[0]["line"] == 42.5,
          "a bet replaced by a newer policy before kickoff is archived, not lost")
    st["1"]["version"] = "6|new"
    st["1"]["result"] = dict(home_pts=10, away_pts=6, err_margin=0, err_total=0)
    led = report.issued(st, None, 2026)
    v = {x["key"]: x for x in led["views"]}
    check(v["policy"]["n"] == 2 and v["earliest"]["n"] == 1 and v["policy"]["l"] == 2,
          "the every-bet view counts both policies' bets; the earliest view counts the game once")


def test_model2_first():
    """Model 2.0 is graded against the line that existed when it first forecast a game, and a stored first forecast
    that isn't the one made at the record's first time is never trusted."""
    import v2_live as VL
    p = dict(first_ts="2026-12-01T00:00:00+00:00", first=dict(ts="2026-12-05T00:00:00+00:00", spread=-3, line=-1))
    check(VL._first("999999", p) is None, "a first forecast saved later than the record's first time is rejected")
    p["first"]["ts"] = p["first_ts"]
    check(VL._first("999999", p) is p["first"], "the true first forecast is used")
    check(VL._side(-10, -3, 8) == "win" and VL._side(-10, -3, 1) == "loss" and VL._side(-3, -3, 5) is None,
          "spread side: model -10 vs line -3 takes the home side; exactly on the line is a pass")
    check(VL._side_total(50, 45, 49) == "win" and VL._side_total(40, 45, 49) == "loss", "total side: over and under graded")


def test_model2():
    """Model 2.0: valid simulated scores, and no look-ahead in the rating filter."""
    try:
        import v2_sim as SIM
        import v2_ratings as VR
    except Exception as e:  # research-only: report, but a missing module is a failure worth seeing
        check(False, f"Model 2.0 modules import ({e})")
        return
    h, a = SIM.simulate(31.0, 17.0, 11.5, 15.5, 16.0, n=40000, seed=1)
    m = h - a
    check(h.min() >= 0 and a.min() >= 0 and (h == h.astype(int)).all(), "Model 2.0 simulated scores are whole and never negative")
    check(not (m == 0).any(), "Model 2.0 simulated games never end tied")
    check(abs(h.mean() - 31) < 1.0 and abs(a.mean() - 17) < 1.0, f"Model 2.0 simulation keeps the projected points ({h.mean():.1f}, {a.mean():.1f})")
    am = np.abs(m)
    check((am == 7).mean() > (am == 6).mean() and (am == 3).mean() > (am == 2).mean(), "Model 2.0 margins land on 3 and 7 more than on 2 and 6")
    # look-ahead: changing a week-2 result must not change any week-1 or week-2 before-game rating
    G = pd.DataFrame(dict(game_id=[1, 2, 3, 4], season=2020, wk=[1, 1, 2, 2], neutral=False, completed=True,
                          home=["A", "C", "A", "B"], away=["B", "D", "C", "D"],
                          home_cls="fbs", away_cls="fbs", start=pd.to_datetime(["2020-09-05"] * 2 + ["2020-09-12"] * 2, utc=True)))

    def tg(pts3):
        rows = []
        for gid, hm, aw, hp, ap in ((1, "A", "B", 30, 20), (2, "C", "D", 24, 21), (3, "A", "C", pts3, 10), (4, "B", "D", 17, 14)):
            rows += [dict(game_id=gid, season=2020, wk=1 if gid < 3 else 2, team=hm, opp=aw, h=1, pts=hp),
                     dict(game_id=gid, season=2020, wk=1 if gid < 3 else 2, team=aw, opp=hm, h=-1, pts=ap)]
        return pd.DataFrame(rows)
    tiers = {2020: {t: "fbs" for t in "ABCD"}}
    p1, _, _ = VR.run_filter("pts", tg(28), G, {}, tiers, 100.0, 1.0, sd0=5.0, mu0=25.0)
    p2, _, _ = VR.run_filter("pts", tg(70), G, {}, tiers, 100.0, 1.0, sd0=5.0, mu0=25.0)
    check(np.allclose(p1.pts_h.to_numpy(), p2.pts_h.to_numpy()) and np.allclose(p1.pts_a.to_numpy(), p2.pts_a.to_numpy()),
          "Model 2.0 ratings: a game's result never changes its own or earlier before-game ratings")
    # kickoff order, not assigned week: a week-1 game played after a week-2 game must not inform it
    G2 = G.copy()
    G2["start"] = pd.to_datetime(["2020-09-12", "2020-09-12", "2020-09-05", "2020-09-05"], utc=True)
    q1, _, _ = VR.run_filter("pts", tg(28).assign(pts=lambda x: x.pts.where(x.game_id != 1, 30)), G2, {}, tiers, 100.0, 1.0, sd0=5.0, mu0=25.0)
    q2, _, _ = VR.run_filter("pts", tg(28).assign(pts=lambda x: x.pts.where(x.game_id != 1, 60)), G2, {}, tiers, 100.0, 1.0, sd0=5.0, mu0=25.0)
    a1 = q1.set_index("game_id").loc[[3, 4], ["pts_h", "pts_a"]].to_numpy()
    a2 = q2.set_index("game_id").loc[[3, 4], ["pts_h", "pts_a"]].to_numpy()
    check(np.allclose(a1, a2), "Model 2.0 ratings follow kickoff dates: a later game in an earlier week never informs an earlier game")
    # live grading: model home -10 vs a home -3.5 line, home wins 30-20 -> the home side covers
    import v2_live as VL
    rec = {"1": dict(margin=10.0, total=50.0, market=dict(spread=-3.5, total=45.0, open_spread=-14.0, open_total=55.0))}
    Gg = pd.DataFrame(dict(game_id=[1], completed=[True], home_pts=[30.0], away_pts=[20.0]))
    VL._grade(rec, Gg)
    r = rec["1"]["result"]
    check(r.get("ats_close") == "win" and r.get("ou_close") == "win", "Model 2.0 grading: home -10 vs -3.5, won 30-20 = spread win; 50 vs 45 over, 50 = win")
    check(r.get("ats_open") == "win" and r.get("ou_open") == "win", "Model 2.0 grading: model home -10 vs -14 = away +14, home won by 10 = win; 50 vs 55 under, 50 = win")
    v2 = C.SITE / "v2data.js"
    if v2.exists():
        try:
            t = v2.read_text()
            V = json.loads(t[t.index("=") + 1:].strip().rstrip(";"))
            ok = all(g.get("exp_home") is not None and g["exp_home"] >= 0 and g["exp_away"] >= 0
                     and 10 <= g["total"] <= 130 for g in V.get("games", []))
            check(ok, f"Model 2.0 projections are sensible ({len(V.get('games', []))} games)")
        except Exception as e:
            check(False, f"Model 2.0 data readable ({e})")


if __name__ == "__main__":
    test_model2()
    test_grading()
    test_best_line()
    test_prices_and_eligibility()
    test_cfbd_spellings()
    test_odds_matching()
    test_record_keeping()
    test_keep_rule()
    test_no_leakage()
    test_entry_rules()
    test_storage()
    test_published()
    test_bracket()
    test_cfp_seeds()
    test_ledger()
    test_model2_first()
    if FAIL:
        print(f"\n{len(FAIL)} check(s) failed. Nothing should be published until they pass.")
        sys.exit(1)
    print("\nAll checks passed.")
