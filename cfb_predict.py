"""Live predictions for the current week, edge flags, freezing at kickoff, and grading."""
import json
import math

import numpy as np
import pandas as pd

import cfb_config as C
import cfb_lines as lines
import cfb_fetch as fetch
import cfb_model as model
import cfb_ratings as Rt
import cfb_sim as sim
from cfb_lines import _f

STORE = C.DATA / "predictions.json"   # everything recorded before Oct 2026 (read only)
STORE_DIR = C.DATA / "predictions"    # one file per season and week: past weeks stop changing
OVERRIDES = C.DATA / "overrides.csv"
if not OVERRIDES.exists() and (C.DATA.parent / "overrides.csv").exists():
    OVERRIDES = C.DATA.parent / "overrides.csv"  # also accept the file at the repo root


def load_store():
    """Every recorded prediction, keyed by game id: the older single file, then the per-week files
    (newer, so they win when both have a game)."""
    s = json.loads(STORE.read_text()) if STORE.exists() else {}
    if STORE_DIR.exists():
        for f in sorted(STORE_DIR.glob("*/week-*.json")):
            s.update(json.loads(f.read_text()))
    return s


def _week_file(p):
    t = pd.Timestamp(p.get("start")) if p.get("start") else None
    season = (t.year if t.month >= 7 else t.year - 1) if t is not None else 0
    return STORE_DIR / str(season) / f"week-{int(p.get('wk') or 0):02d}.json"


def save_store(s):
    """Write each season-week's predictions to its own file, only when something in it changed."""
    groups = {}
    for k, p in s.items():
        groups.setdefault(_week_file(p), {})[k] = p
    for f, g in groups.items():
        txt = json.dumps(g, indent=1, sort_keys=True, default=str)
        if f.exists() and f.read_text() == txt:
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(txt)


def load_overrides():
    """data/overrides.csv: team,points,note — e.g. 'Colorado,-4,QB out'. Optional."""
    if not OVERRIDES.exists():
        return {}
    try:
        df = pd.read_csv(OVERRIDES, comment="#")
    except Exception:
        return {}
    out = {}
    for r in df.itertuples():
        try:
            out[str(r.team).strip()] = (float(r.points), str(getattr(r, "note", "") or ""))
        except (TypeError, ValueError):
            pass
    return out


def current_slate(games, now):
    up = games[~games.completed & (games.start > now - pd.Timedelta(hours=6))]
    if up.empty:
        return games.iloc[0:0], None
    wk = int(up.sort_values("start").iloc[0].wk)
    soon = up.start <= now + pd.Timedelta(days=6)
    keep = (games.wk == wk) | games.game_id.isin(up[soon].game_id)
    return games[keep].copy(), wk


def venue_map():
    m = {}
    for v in fetch.venues() or []:
        vid = v.get("id")
        lat = v.get("latitude")
        lon = v.get("longitude")
        loc = v.get("location") or {}
        if lat is None and isinstance(loc, dict):
            lat, lon = loc.get("x"), loc.get("y")
        if vid is not None and lat is not None and lon is not None:
            m[int(vid)] = (float(lat), float(lon), bool(v.get("dome")))
    return m


def game_weather(slate, now):
    vm = venue_map()
    todo = [r for r in slate.itertuples()
            if not r.completed and r.venue_id == r.venue_id and r.venue_id is not None
            and int(r.venue_id) in vm and not vm[int(r.venue_id)][2]
            and r.start - now < pd.Timedelta(days=7)]
    res = fetch.weather([vm[int(r.venue_id)][:2] for r in todo])
    out = {}
    for r, w in zip(todo, res):
        if not w or "hourly" not in w:
            continue
        times = pd.to_datetime(w["hourly"]["time"], utc=True)
        i = int(np.argmin(np.abs((times - r.start).total_seconds())))
        sl = slice(i, i + 3)  # kickoff through roughly halftime
        out[r.game_id] = dict(
            wind=float(np.mean(w["hourly"]["wind_speed_10m"][sl])),
            precip=float(np.sum(w["hourly"]["precipitation"][sl])),
            temp=float(w["hourly"]["temperature_2m"][i]),
        )
    for r in slate.itertuples():
        if r.venue_id == r.venue_id and r.venue_id is not None and int(r.venue_id) in vm and vm[int(r.venue_id)][2]:
            out[r.game_id] = dict(dome=True)
    return out


def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def entry_cautions(kind, mkt, model, line, threshold, now):
    """Reasons a gap can't become a NEW bet because of when or how it appeared (cfb_config.BET_WINDOW_H,
    BLOCK_MOVED_AWAY). The backtest only measured gaps at the opening line, so that is where bets are taken."""
    out = []
    if now is None or line is None:
        return out
    win = getattr(C, "BET_WINDOW_H", None)
    ets, el = mkt.get(f"entry_{kind}_ts"), mkt.get(f"entry_{kind}")
    if win and ets and pd.Timestamp(now) - pd.Timestamp(ets) > pd.Timedelta(hours=win):
        out.append(f"past the entry window: bets are only taken within {win:g} hours of the first quote")
    if getattr(C, "BLOCK_MOVED_AWAY", True) and el is not None:
        g0, g1 = abs(el - model), abs(line - model)
        if g0 < threshold <= g1 and g1 - g0 >= 0.5:
            out.append(f"the line moved away from the model after it opened (the gap was {g0:.1f} at the first quote)")
    return out


def predict_game(r, state, R, mkt, wx, ovr, tiers, gp, shrink=(1.0, 1.0), gctx_row=None, now=None,
                 recorded=(False, False), shrink_big=None):
    """One game's projection. The spread and total are the expected points (the numbers the backtest
    validated); the score simulation supplies the shape of the outcome distribution.

    now: when the lines were fetched (enables the entry-window and expected-value rules for new bets).
    recorded: (spread, total) whether a bet is already recorded for this game by this policy; a recorded
    bet keeps its line and is never re-judged by the entry rules.
    shrink_big: calibration factors measured on big gaps only (cfb_config.SHRINK_BIG_GAP)."""
    f = model.game_feats(R, r.home, r.away, r.neutral)
    conv = np.array(state["conv"])
    groups = state.get("groups", [])
    gx = dict(gctx_row or {})
    bt1 = pd.DataFrame([dict(season=r.season, game_id=r.game_id, home_tier=tiers.get(r.home, "FCS"),
                             away_tier=tiers.get(r.away, "FCS"), **f)])
    pr = model.predict_bt(bt1, conv, groups, state.get("total_model"))
    eh, ea = float(pr.pred_h.iloc[0]), float(pr.pred_a.iloc[0])
    base_total = eh + ea
    ch = state.get("challenger_total_model")  # shadow totals model: recorded, never bet
    ch_total = None
    if ch:
        try:
            cp = model.predict_bt(bt1, conv, groups, ch)
            ch_total = float(cp.pred_h.iloc[0] + cp.pred_a.iloc[0])
        except Exception:
            ch_total = None
    notes, low = [], []
    # QB change alert (information only: the model can't see who starts).
    for side, team in (("h", r.home), ("a", r.away)):
        d = gx.get(f"qbd_{side}")
        if d is not None and d == d and abs(d) > 0.05:
            reg = gx.get(f"qb_reg_{side}")
            notes.append(f"{team}: {gx.get(f'qb_exp_{side}') or 'a backup'} started last game"
                         f"{f' instead of {reg}' if reg else ' instead of the usual starter'}"
                         f" ({abs(d):.1f} yds/att {'better' if d > 0 else 'worse'} career)")
            low.append("QB change")
    for team, side in ((r.home, "h"), (r.away, "a")):
        if team in ovr:
            pts, note = ovr[team]
            if side == "h":
                eh += pts
            else:
                ea += pts
            notes.append(f"{team} {pts:+g} ({note})" if note else f"{team} {pts:+g}")
            low.append("manual adjustment")
    # Service-academy correction (see cfb_config.ACADEMIES): learned from out-of-sample errors.
    auto = []
    ac = state.get("academy") or {}
    ah, aa = r.home in (ac.get("teams") or []), r.away in (ac.get("teams") or [])
    if (ah or aa) and ac.get("n"):
        madj = ac["margin"] * (int(ah) - int(aa))
        tadj = ac["total"]
        eh += (madj + tadj) / 2
        ea += (tadj - madj) / 2
        who = " and ".join(t for t, x in ((r.home, ah), (r.away, aa)) if x)
        auto.append(f"Service-academy correction for {who}: margin {madj:+.1f} (home view), total {tadj:+.1f}"
                    if madj else f"Service-academy correction: total {tadj:+.1f}")
    drives = (f["p_h"] + f["p_a"]) / 2 / state["plays_per_drive"]
    spread = mkt.get("spread")
    total = mkt.get("total")
    # Fixed seed per game: identical inputs always give identical numbers (no run-to-run flicker)
    rng = np.random.default_rng([int(r.game_id), 7])
    h, a = sim.simulate(eh, ea, drives, state["sim_sd"], state["rho"], n=C.SIMS, rng=rng)
    # The simulation now supplies only the likely final scores shown on the page; no probability uses it.
    s = sim.summarize(h, a)
    s.update(margin=eh - ea, total_mean=eh + ea, home_mean=eh, away_mean=ea)
    # Win, cover, over and push chances and the 80% range come from a normal curve around the expected
    # points with the out-of-sample error size (better calibrated than the simulation in the backtest:
    # Brier 0.1674 vs 0.1678; its 80% range held 80% of results vs 75%). Spread pushes and the value of
    # a half point use the key-number distribution (lines.margin_pmf): out of sample it predicted pushes
    # on whole-number spreads better than the simulation or a smooth curve (log loss 0.174 vs 0.178 and
    # 0.185). All of it goes through lines._cover_prob, the same function that picks the best book.
    msd, tsd = state.get("margin_sd") or 16.0, state.get("total_sd") or 16.5
    key = state.get("key_margin")
    s["p_home_win"] = _ncdf((eh - ea) / msd)
    s["range80"] = [round((eh - ea) - 1.2816 * msd, 1), round((eh - ea) + 1.2816 * msd, 1)]
    # Cautions with a switch per market (see cfb_config). FCS games always block totals.
    tot_only, spr_only = [], []
    if "FCS" in (tiers.get(r.home), tiers.get(r.away)):
        (low if getattr(C, "FCS_BLOCKS_SPREADS", True) else tot_only).append("FCS opponent")
    if gp < 3:
        es, et = getattr(C, "EARLY_SEASON_BLOCKS_SPREADS", True), getattr(C, "EARLY_SEASON_BLOCKS_TOTALS", True)
        if es and et:
            low.append("early season")
        elif es:
            spr_only.append("early season")
        elif et:
            tot_only.append("early season")
    model_spread = round(-(eh - ea), 1)
    model_total = round(eh + ea, 1)
    # When the model and market differ a lot, the market usually knows something the model
    # doesn't (injury, QB, opt-outs): in the backtest the market was closer 2 times in 3.
    # Each caution applies only to its own bet: a big gap on the total doesn't block the spread.
    spread_caution, total_caution, soft = list(spr_only), list(tot_only), {}
    if spread is not None and abs(model_spread - spread) >= C.DISAGREE_SPREAD:
        spread_caution.append("big disagreement: check injury/QB news")
    elif spread is not None and abs(model_spread - spread) >= C.NEWS_NOTE:
        soft["spread"] = "8+ pts apart: worth a quick injury/QB news check"
    if total is not None and abs(model_total - total) >= C.DISAGREE_TOTAL:
        total_caution.append("big disagreement: check injury/QB news")
    elif total is not None and abs(model_total - total) >= C.NEWS_NOTE:
        soft["total"] = "8+ pts apart: worth a quick injury/QB news check"
    for k in ("spread", "total"):
        nb = mkt.get(f"{k}_books", len(mkt.get("books") or []))
        if 0 < nb < 3 and mkt.get(k) is not None and k not in soft:
            soft[k] = f"thin market: only {nb} book{'s' if nb > 1 else ''} quoting"
    w = wx or {}
    if not w.get("dome") and ((w.get("wind") or 0) >= C.WEATHER_WIND or (w.get("precip") or 0) >= C.WEATHER_RAIN):
        total_caution.append("wind/rain forecast: the model doesn't use weather, the market does")
    out = dict(
        game_id=int(r.game_id), start=r.start.isoformat(), wk=int(r.wk),
        home=r.home, away=r.away, neutral=bool(r.neutral),
        home_tier=tiers.get(r.home, "FCS"), away_tier=tiers.get(r.away, "FCS"),
        exp_home=round(eh, 1), exp_away=round(ea, 1),
        model_spread=model_spread, model_total=model_total,
        market=mkt, weather=wx or {}, notes=notes, auto_adj=auto, low_conf=sorted(set(low)), spread_caution=spread_caution,
        total_caution=total_caution, soft_notes=soft,
        ratings=dict(
            home_off=Rt._side(R["ppa"], r.home, 0), home_def=Rt._side(R["ppa"], r.home, 1),
            away_off=Rt._side(R["ppa"], r.away, 0), away_def=Rt._side(R["ppa"], r.away, 1),
            home_pace=f["p_h"], away_pace=f["p_a"],
        ),
        **s,
    )
    # Probabilities at the consensus line. "raw" is the model's own chance; the published one is
    # calibrated (shrunk toward a coin flip by how much of the model's edge held up in the backtest).
    # The calibration shrinks the model's edge, never the push: with no edge, winning and losing stay
    # equally likely whatever the push chance (before Oct 28, 2026 a likely push could add up to about
    # 2 points to the published chance of winning on lines of 3 and 7).
    if ch_total is not None:  # same manual and academy adjustments as the incumbent, so only the model differs
        out["challenger_total"] = round(ch_total + (eh + ea - base_total), 1)
    if spread is not None:
        e = spread - model_spread  # >0: home side has value
        side = "home" if e > 0 else "away"
        sl = spread if side == "home" else -spread
        out["p_home_cover"], out["p_push_spread"] = lines._cover_prob("spread", "home", spread, model_spread, msd, 1.0, key=key)
        out["spread_edge"] = round(abs(e), 1)
        out["spread_side"] = side
        out["spread_flag"] = abs(e) >= C.SPREAD_EDGE
        out["p_side_cover_raw"] = round(lines._cover_prob("spread", side, sl, model_spread, msd, 1.0, key=key)[0], 3)
        sh_s = _shrink_for(abs(e), shrink, shrink_big, 0)
        out["p_side_cover"] = round(lines._cover_prob("spread", side, sl, model_spread, msd, sh_s, key=key)[0], 3)
    if total is not None:
        e = model_total - total
        side = "over" if e > 0 else "under"
        out["p_over"], out["p_push_total"] = lines._cover_prob("total", "over", total, model_total, tsd, 1.0)
        out["total_edge"] = round(abs(e), 1)
        out["total_side"] = side
        out["total_flag"] = abs(e) >= C.TOTAL_EDGE
        out["p_side_total_raw"] = round(lines._cover_prob("total", side, total, model_total, tsd, 1.0)[0], 3)
        sh_t = _shrink_for(abs(e), shrink, shrink_big, 1)
        out["p_side_total"] = round(lines._cover_prob("total", side, total, model_total, tsd, sh_t)[0], 3)
    # Expected value per unit risked at -110 for the model's side, and the best single book by
    # expected value (line and price together), using the same calibrated probabilities.
    if spread is not None and out.get("spread_side"):
        out["ev_spread"] = round(lines.ev(out["p_side_cover"], out["p_push_spread"], None), 3)
        out["best_spread"] = lines.best_line(mkt.get("books") or [], "spread", out["spread_side"],
                                             model=model_spread, sd=msd, shrink=sh_s, key=key)
    if total is not None and out.get("total_side"):
        out["ev_total"] = round(lines.ev(out["p_side_total"], out["p_push_total"], None), 3)
        out["best_total"] = lines.best_line(mkt.get("books") or [], "total", out["total_side"],
                                            model=model_total, sd=tsd, shrink=sh_t)
    # Entry rules for NEW bets (added Nov 2026): taken near the open, not created by the line moving away,
    # and worth the price. Each one shows as a flag with its reason. Already-recorded bets are left alone.
    min_ev = getattr(C, "MIN_EV", None)
    for i, (kind, caut, thr, mdl) in enumerate((("spread", spread_caution, C.SPREAD_EDGE, model_spread),
                                               ("total", total_caution, C.TOTAL_EDGE, model_total))):
        if now is None or not out.get(f"{kind}_flag") or recorded[i]:
            continue
        caut += entry_cautions(kind, mkt, mdl, mkt.get(kind), thr, now)
        if min_ev is not None:
            ev = (out.get(f"best_{kind}") or {}).get("ev")
            ev = out.get(f"ev_{kind}") if ev is None else ev
            if ev is None or ev < min_ev:
                caut.append(f"expected value under {min_ev:.0%} at the best available price")
    return out


def _shrink_for(gap, shrink, shrink_big, i):
    """The calibration factor for one market: the big-gap factor when the gap is big enough."""
    big = getattr(C, "SHRINK_BIG_GAP", None)
    if shrink_big and big is not None and gap >= big and shrink_big[i] is not None:
        return shrink_big[i]
    return shrink[i]


def bet_eligible(p, kind, now):
    """A recorded bet needs a real sportsbook quote for THAT market (not the CollegeFootballData backup
    line): offered by at least one book in the newest snapshot, taken within the last
    C.BET_MAX_QUOTE_AGE_H hours. The other market's quote never counts. (C.BETS_SUSPENDED is applied
    where bets are recorded, in update_store and run.log_decisions, not here.)"""
    m = p.get("market") or {}
    if m.get(f"{kind}_src", "odds") != "odds" or not m.get("books"):
        return False
    if f"{kind}_books" in m:  # per-market freshness (snapshots taken since Oct 28, 2026)
        if not m.get(f"{kind}_books") or not m.get(f"{kind}_ts"):
            return False
        ts = m[f"{kind}_ts"]
    else:
        ts = m.get("last_ts")
    if not ts:
        return False
    return now - pd.Timestamp(ts) <= pd.Timedelta(hours=getattr(C, "BET_MAX_QUOTE_AGE_H", 36))


def update_store(store, preds, now, version):
    """Keep the latest pre-kickoff prediction per game (frozen at kickoff) and
    remember when and at what line each edge was first flagged.

    `version` identifies the model and edge thresholds. A flag only counts as a bet
    if it was made by the same version that made the final pre-kickoff prediction,
    so changing the model or the thresholds never leaves stale bets behind."""
    for p in preds:
        key = str(p["game_id"])
        old = store.get(key, {})
        if pd.Timestamp(p["start"]) <= now and old:
            continue  # frozen
        new = {**p, "updated": now.isoformat(), "version": version}
        # The first projection made for this game (by this model version), to show how much it has moved
        fm = old.get("first_model") if old.get("version") == version else None
        new["first_model"] = fm or dict(ts=now.isoformat(), spread=p["model_spread"], total=p["model_total"])
        new["track"], new["freeze"] = _track(old, p, now, version)
        # Every bet ever issued for this game stays on record: when a new policy takes over before kickoff,
        # the old policy's bet is archived here instead of disappearing (the Results page shows them all).
        hist = list(old.get("issued") or [])
        for kind in ("spread", "total"):
            f = old.get(f"first_{kind}_flag")
            if f and f.get("version") and f.get("version") != version and \
                    not any(h.get("market") == kind and h.get("ts") == f.get("ts") for h in hist):
                hist.append(dict(f, market=kind))
        if hist:
            new["issued"] = hist
        for kind, line_key in (("spread", "spread"), ("total", "total")):
            fk = f"first_{kind}_flag"
            if old.get(fk) and old[fk].get("version") == version:
                new[fk] = old[fk]  # already bet at an earlier line: keep that line
            elif (p.get(f"{kind}_flag") and not p["low_conf"] and not p.get(f"{kind}_caution") and bet_eligible(p, kind, now)
                  and not getattr(C, "BETS_SUSPENDED", False)):
                # Graded at the consensus line (conservative); the best single book is kept for reference
                m = p.get("market") or {}
                new[fk] = dict(ts=now.isoformat(), side=p[f"{kind}_side"], version=version,
                               line=m.get(line_key), model=p[f"model_{kind}"], best=p.get(f"best_{kind}"),
                               quote_ts=m.get(f"{kind}_ts") or m.get("last_ts"),
                               books=m.get(f"{kind}_books", len(m.get("books") or [])),
                               p=p.get("p_side_cover" if kind == "spread" else "p_side_total"),
                               ev=p.get(f"ev_{kind}"), fit=p.get("fit_id"))
        store[key] = new
    return store


# Frozen forecasts: the first forecast made inside each window before kickoff, kept forever. Comparing them
# shows how much each later piece of information (lines settling, injuries, weather) changed the forecast.
FREEZE_WINDOWS = ((72, 24), (24, 6), (6, 1), (1, 0))  # (hours before kickoff: from, to)


def _track(old, p, now, version):
    """The model's number and the market's middle line at every run where either changed (the "who moved"
    chart), and the frozen forecasts by window. Both only ever grow until kickoff."""
    m = p.get("market") or {}
    tr = list(old.get("track") or [])
    pt = dict(ts=now.isoformat(), ms=p.get("model_spread"), mt=p.get("model_total"), ls=m.get("spread"), lt=m.get("total"))
    if not tr or any(tr[-1].get(k) != pt[k] for k in ("ms", "mt", "ls", "lt")):
        tr.append(pt)
    fz = dict(old.get("freeze") or {})
    lead = (pd.Timestamp(p["start"]) - now).total_seconds() / 3600
    for hi, lo in FREEZE_WINDOWS:
        if lo < lead <= hi and str(hi) not in fz:
            fz[str(hi)] = dict(ts=now.isoformat(), lead_h=round(lead, 1), model_spread=p.get("model_spread"),
                               model_total=p.get("model_total"), p_home_win=p.get("p_home_win"),
                               spread=m.get("spread"), total=m.get("total"), version=version, fit=p.get("fit_id"))
    return tr[-80:], fz


def _ats(margin, side, line):
    if line is None:
        return None
    v = margin + line if side == "home" else -(margin + line)
    return "push" if v == 0 else ("win" if v > 0 else "loss")


def _ou(total, side, line):
    if line is None:
        return None
    v = (total - line) if side == "over" else (line - total)
    return "push" if v == 0 else ("win" if v > 0 else "loss")


def grade(store, games, mview, cfbd_lines):
    """(Re)grade every finished game from its frozen pre-kickoff prediction. A game counts
    toward the ATS / O-U record only if that prediction's own model version flagged it."""
    g = games.set_index("game_id")
    cl = cfbd_lines.set_index("game_id") if len(cfbd_lines) else None
    for key, p in store.items():
        gid = int(key)
        if gid not in g.index or not g.loc[gid, "completed"]:
            continue
        hp, ap = float(g.loc[gid, "home_pts"]), float(g.loc[gid, "away_pts"])
        mv = mview.get(gid, {})
        close_s, close_t = mv.get("spread"), mv.get("total")
        if cl is not None and gid in cl.index:
            close_s = close_s if close_s is not None else _f(cl.loc[gid, "cfbd_spread"])
            close_t = close_t if close_t is not None else _f(cl.loc[gid, "cfbd_total"])
        res = dict(
            home_pts=hp, away_pts=ap,
            err_home=(p["model_total"] - p["model_spread"]) / 2 - hp,  # the projected score shown on the site
            err_away=(p["model_total"] + p["model_spread"]) / 2 - ap,
            err_margin=-p["model_spread"] - (hp - ap),
            err_total=p["model_total"] - (hp + ap),
            close_spread=close_s, close_total=close_t, close_ts=mv.get("last_ts"),
        )
        if close_s is not None:
            res["mkt_err_margin"] = -close_s - (hp - ap)
        if close_t is not None:
            res["mkt_err_total"] = close_t - (hp + ap)
        # Every game, regardless of flags: the model's side against the closing line.
        # A model number exactly on the line is "no pick" and isn't counted.
        if close_s is not None and close_s - p["model_spread"] != 0:
            res["ats_all"] = _ats(hp - ap, "home" if close_s - p["model_spread"] > 0 else "away", close_s)
        if close_t is not None and p["model_total"] - close_t != 0:
            res["ou_all"] = _ou(hp + ap, "over" if p["model_total"] > close_t else "under", close_t)
        same = lambda f: f and f.get("line") is not None and f.get("version") is not None \
            and f.get("version") == p.get("version")
        fs = p.get("first_spread_flag")
        if same(fs):
            res["ats"] = _ats(hp - ap, fs["side"], fs["line"])
            if close_s is not None:
                res["clv_spread"] = (fs["line"] - close_s) if fs["side"] == "home" else (close_s - fs["line"])
        ft = p.get("first_total_flag")
        if same(ft):
            res["ou"] = _ou(hp + ap, ft["side"], ft["line"])
            if close_t is not None:
                res["clv_total"] = (close_t - ft["line"]) if ft["side"] == "over" else (ft["line"] - close_t)
        # Shadow record: flags that a caution kept from being bets, scored at the line the final
        # pre-kickoff prediction saw. Shown separately; never counted as bets.
        m = p.get("market") or {}
        if p.get("spread_flag") and not same(fs) and m.get("spread") is not None and p.get("spread_side"):
            res["ats_flagonly"] = _ats(hp - ap, p["spread_side"], m["spread"])
        if p.get("total_flag") and not same(ft) and m.get("total") is not None and p.get("total_side"):
            res["ou_flagonly"] = _ou(hp + ap, p["total_side"], m["total"])
        p["result"] = res
    return store
