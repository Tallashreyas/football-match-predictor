"""Upcoming round: latest Guardian team news -> absences -> forecast with the final model.

    python src/live.py                     (or update_upcoming.bat, or Refresh in the web app)

 1. this season's results so far   football-data.co.uk  -> data/live/<league>_<season>.csv
 2. this season's FPL player data   vaastav/Fantasy-Premier-League -> data/live/fpl/<season>/
 3. the latest "Premier League team news: predicted line-ups" article (Guardian API, key in .env)
 4. split it into matches and team blocks (match_news.py); absences by the LLM (llm_extract.py),
    or by the rule-based parser if Ollama is not running
 5. features for each fixture from all matches played so far - the same code as the evaluation
 6. Absence Impact Scores (absence_impact.py), forecast and explanation (models/final_model.json)
 7. bookmaker odds for the fixtures if football-data.co.uk has published them (fixtures.csv)
Output: data/live/upcoming.json, read by the web app. Live files stay out of data/raw, so the
evaluation and the report never change when the app is updated.

Replay mode (testing, no downloads):  python src/live.py --as-of 2026-02-21  [--check]
  pretends today is that date: only matches played before it, and the team-news article
  published in the week before it, from the files already in data/. The features of the first
  match day can be compared with the evaluation's match table (they must be identical).
"""
import argparse
import difflib
import glob
import io
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

try:   # optional: check HTTPS certificates with the operating system's certificate store
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    truststore = None

import absence_impact as AI
import match_news as MN
from app_service import OUT, absentee_list, explain_groups, probs_dict, season_label
from config import CFG, LEAGUE_CODE, ROOT
from explain_model import FEATURES, FinalModel, group_of
from match_table import DC_COLS, build_match_table, form_features, load_matches, market_probabilities
from ratings import DixonColes, elo_features, season_of

LIVE_DIR = os.path.join(ROOT, "data", "live")
OUT_PATH = os.path.join(LIVE_DIR, "upcoming.json")
# the address used by the site's own download links: its certificate does not cover "www."
FD_SEASON_URL = "https://football-data.co.uk/mmz4281/{code}/{league}.csv"
FD_FIXTURES_URL = "https://football-data.co.uk/fixtures.csv"
DAY_NAMES = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
SUFFIXES = ["", " city", " united", " town", " county", " athletic", " albion", " rovers", " wanderers",
            " hotspur", " forest", " fc"]
UK = "Europe/London"


class LiveError(Exception):
    pass


def fd_get(url, timeout=60):
    """GET a public football-data.co.uk file with normal certificate checks. Its HTTPS certificate
    chain is incomplete: browsers repair that themselves, plain Python refuses it
    (CERTIFICATE_VERIFY_FAILED). With the optional package truststore installed, Python checks the
    certificate with the operating system's own certificate store, which repairs it like a browser."""
    try:
        return requests.get(url, timeout=timeout)
    except requests.exceptions.SSLError:
        hint = ("(Installing truststore may help:  pip install truststore)  " if truststore is None else "")
        raise LiveError(
            f"The secure connection to football-data.co.uk was refused {hint}- if your browser also says "
            "'your connection is not private' for this site, your network is blocking it (campus and office "
            "networks often block betting-odds sites). Run update_upcoming.bat once on another network, e.g. "
            "a phone hotspot: the results file is saved in data/live and reused afterwards on any network.") from None


def log(msg, logs):
    print(msg)
    logs.append(msg)


# ---------------------------------------------------------------------------
# 1-2. downloads
# ---------------------------------------------------------------------------

def season_code(season):
    return f"{season % 100:02d}{(season + 1) % 100:02d}"


def decode(raw):
    """football-data files: UTF-8 with a byte-order mark (new) or Latin-1 (older)."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def read_fd_csv(text):
    text = text.lstrip("\ufeff")
    df = pd.read_csv(io.StringIO(text))
    df = df.dropna(subset=["HomeTeam", "AwayTeam"])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    return df


def download_results(season, logs):
    """This season's results so far. If the download fails, a copy saved earlier (by this script
    or by hand from the browser) in data/live/ is used instead, with a note in the log."""
    url = FD_SEASON_URL.format(code=season_code(season), league=LEAGUE_CODE)
    path = os.path.join(LIVE_DIR, f"{LEAGUE_CODE}_{season}.csv")
    manual = os.path.join(LIVE_DIR, f"{LEAGUE_CODE}.csv")          # name a browser download gets
    os.makedirs(LIVE_DIR, exist_ok=True)
    try:
        r = fd_get(url)
        if r.status_code == 404:
            raise LiveError(f"football-data.co.uk has no file for {season_label(season)} yet ({url})")
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
        text = decode(r.content)
    except (LiveError, requests.RequestException) as e:
        saved = next((p for p in (manual, path) if os.path.exists(p)), None)
        if saved is None:
            raise LiveError(str(e)) from None
        age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(saved))
        log(f"Download failed, using the saved file {os.path.basename(saved)} "
            f"({age.days} days old): {e}", logs)
        with open(saved, "rb") as f:
            text = decode(f.read())
    df = read_fd_csv(text)
    log(f"Results {season_label(season)}: {df['FTR'].notna().sum()} matches played so far", logs)
    return df


def download_fpl(season, logs):
    from collect_players import FILES, download
    folder = os.path.join(LIVE_DIR, "fpl", f"{season}-{str(season + 1)[-2:]}")
    os.makedirs(folder, exist_ok=True)
    base = CFG["players"]["source"]
    for name, rel in FILES.items():
        text = download(f"{base}/{os.path.basename(folder)}/{rel}")
        if text is None:
            log(f"FPL data for {os.path.basename(folder)} not available ({rel}); absences will be listed "
                "without player importance", logs)
            return None
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)
    log(f"FPL player data {os.path.basename(folder)} downloaded", logs)
    return folder


def download_fixture_odds(logs):
    try:
        r = fd_get(FD_FIXTURES_URL)
        r.raise_for_status()
        df = read_fd_csv(decode(r.content))
        df = df[df["Div"] == LEAGUE_CODE]
        log(f"Bookmaker odds for {len(df)} upcoming {LEAGUE_CODE} fixtures", logs)
        return df
    except Exception as e:                       # odds are optional
        log(f"No bookmaker odds for the fixtures ({type(e).__name__})", logs)
        return None


# ---------------------------------------------------------------------------
# 3-4. team news
# ---------------------------------------------------------------------------

def latest_article(now, logs, as_of=False):
    if as_of:                                   # replay: the stored articles
        arts = MN.load_articles()
        arts = arts[(arts["first_published"] < now) & (arts["first_published"] > now - timedelta(days=7))]
    else:
        import collect_news as CN
        try:
            key = CN.read_api_key()
            recs, _ = CN.fetch_range(requests.Session(), key, (now - timedelta(days=8)).date(), now.date())
        except SystemExit as e:                 # collect_news stops scripts with sys.exit
            raise LiveError(str(e)) from None
        arts = pd.DataFrame(recs)
        if arts.empty:
            raise LiveError("The Guardian API returned no Premier League articles for the last week")
        arts = arts[arts["title"].fillna("").str.contains(MN.TITLE_PATTERN)].copy()
        for c in ("first_published", "last_modified"):
            arts[c] = pd.to_datetime(arts[c], utc=True)
    if arts.empty:
        raise LiveError("No 'predicted line-ups' article in the last week")
    art = arts.sort_values("first_published").iloc[-1]
    log(f"Team news: '{art['title']}' published {art['first_published']:%a %d %b %H:%M} UTC", logs)
    return art


def team_aliases(teams):
    """match_news aliases plus every team name in this season's data (for promoted teams)."""
    aliases = dict(MN.TEAM_ALIASES)
    for t in teams:
        for suf in SUFFIXES:
            aliases.setdefault((t.lower() + suf).strip(), t)
    return aliases


def split_article(body, aliases):
    alt = "|".join(re.escape(a).replace("'", "['’]") for a in sorted(aliases, key=len, reverse=True))
    header = re.compile(rf"\b(?P<home>{alt}) v (?P<away>{alt}) (?P<day>{'|'.join(DAY_NAMES)})\b"
                        r"(?P<time>\s*\d{1,2}(?:\.\d{2})?\s*[ap]m)?", re.I)
    out = []
    for piece in body.split("***"):
        hits = list(header.finditer(piece))
        for h, nxt in zip(hits, hits[1:] + [None]):
            out.append((h, piece[h.start(): nxt.start() if nxt else len(piece)]))
    return out


def kickoff_from(published, day, time_txt):
    """Next date on/after publication (UK time) with that weekday; time from the header if given."""
    local = published.tz_convert(UK)
    target = DAY_NAMES.index(day.lower())
    date = (local + timedelta(days=(target - local.weekday()) % 7)).date()
    hh, mm = 15, 0
    m = re.search(r"(\d{1,2})(?:\.(\d{2}))?\s*([ap]m)", time_txt or "", re.I)
    if m:
        hh = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0)
        mm = int(m.group(2) or 0)
    return pd.Timestamp(datetime(date.year, date.month, date.day, hh, mm)).tz_localize(UK).tz_convert("UTC")


def extract(team, text, use_llm, logs):
    """Absence lists for one block: LLM (as in the evaluation), rule-based parser as fallback."""
    if use_llm:
        try:
            import llm_extract as LX
            raw = LX.ask(requests.Session(), team, text)
            lists, _dropped = LX.clean(raw, text)
            if lists is not None:
                return lists, "llm"
        except Exception as e:
            log(f"  LLM failed for {team} ({type(e).__name__}); using the rule-based parser", logs)
    parsed = MN.parse_fields(text)
    return {f.lower(): parsed[f] for f in MN.ABSENCE_FIELDS}, "rules"


def llm_available():
    try:
        r = requests.get(f"{CFG['llm']['url']}/api/tags", timeout=5)
        names = {m.get("name") for m in r.json().get("models", [])}
        return CFG["llm"]["model"] in names or f"{CFG['llm']['model']}:latest" in names
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 5. features
# ---------------------------------------------------------------------------

def fixture_features(played, fixtures):
    """Form, Elo and Dixon-Coles features for fixtures, from the played matches only."""
    rows = fixtures[["Date", "HomeTeam", "AwayTeam"]].copy()
    rows["Season"] = rows["Date"].map(season_of)
    for c in ("FTHG", "FTAG", "HS", "AS"):
        rows[c] = np.nan
    rows["FTR"] = None
    base = played[["Date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HS", "AS"]]
    allm = pd.concat([base, rows], ignore_index=True).sort_values("Date", kind="stable").reset_index(drop=True)
    is_fix = allm["FTR"].isna()
    form = form_features(allm)[is_fix]
    elo = elo_features(allm)[is_fix]
    dc = DixonColes().fit(played, fixtures["Date"].min()).predict(allm.loc[is_fix, "HomeTeam"],
                                                                   allm.loc[is_fix, "AwayTeam"])
    feats = pd.concat([allm.loc[is_fix, ["Date", "HomeTeam", "AwayTeam"]], form, elo,
                       pd.DataFrame(dc, index=form.index, columns=DC_COLS)], axis=1)
    return feats.reset_index(drop=True)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def build(as_of=None, use_llm=None):
    logs, warnings = [], []
    replay = as_of is not None
    now = pd.Timestamp(as_of, tz="UTC") if replay else pd.Timestamp(datetime.now(timezone.utc))
    season = season_of(now.tz_convert(None))
    history = load_matches()
    cur_season = None
    if replay:
        played = history[pd.to_datetime(history["Date"]) < now.tz_convert(None).normalize()].copy()
        fpl_folders = None
        odds = None
    else:
        cur = download_results(season, logs)
        cur = cur.dropna(subset=["FTR"]).copy()
        cur["Season"] = season
        cur["target"] = cur["FTR"].map({"H": 0, "D": 1, "A": 2})
        cur_season = cur.reset_index(drop=True)
        played = pd.concat([history[history["Season"] < season], cur], ignore_index=True)
        live_fpl = download_fpl(season, logs)
        fpl_folders = sorted(glob.glob(os.path.join(AI.FPL_DIR, "*"))) + ([live_fpl] if live_fpl else [])
        odds = download_fixture_odds(logs)
    played = played.sort_values("Date").reset_index(drop=True)

    art = latest_article(now, logs, as_of=replay)
    teams = sorted(set(played.loc[played["Season"] == played["Season"].max(), "HomeTeam"])
                   | set(played.loc[played["Season"] == played["Season"].max(), "AwayTeam"]))
    aliases = team_aliases(teams)
    known = sorted(set(played["HomeTeam"]) | set(played["AwayTeam"]))

    def canon(name):
        c = aliases.get(name.strip().lower().replace("’", "'"))
        if c:
            return c
        close = difflib.get_close_matches(name.title(), known, n=1, cutoff=0.75)
        return close[0] if close else None

    all_fx = []
    for h, section in split_article(art["body"], aliases):
        home, away = canon(h.group("home")), canon(h.group("away"))
        if home is None or away is None:
            warnings.append(f"Unknown team in '{h.group(0)}'")
            continue
        kick = kickoff_from(art["first_published"], h.group("day"), h.group("time"))
        hb, ab = MN.split_section(section, home, away)
        if hb is None:
            warnings.append(f"Could not split {home} v {away} into team blocks")
            continue
        all_fx.append({"HomeTeam": home, "AwayTeam": away, "Date": kick.tz_convert(None).normalize(),
                       "kickoff_utc": kick, "blocks": {"home": hb, "away": ab}})
    if not all_fx:
        raise LiveError("Could not find any matches in the latest team-news article")
    fixtures = [f for f in all_fx if f["kickoff_utc"] > now]
    if fixtures:
        mode, feat_played = "upcoming", played
        log(f"Fixtures still to play in the article: {len(fixtures)}", logs)
    else:
        # the round in the article has been played: forecast it as it would have been made
        # before kickoff, from the matches played before the article only, and show the results
        mode, fixtures = "last_round", all_fx
        cutoff = art["first_published"].tz_convert(UK).tz_localize(None).normalize()
        feat_played = played[played["Date"] < cutoff].reset_index(drop=True)
        log(f"All {len(fixtures)} matches in the latest article have been played: showing that round as "
            "forecast before kickoff, with the results", logs)
    feats = fixture_features(feat_played, pd.DataFrame(fixtures))

    # absences
    use_llm = llm_available() if use_llm is None else use_llm
    log("Extracting absences with " + (f"the LLM ({CFG['llm']['model']})" if use_llm
                                         else "the rule-based parser (Ollama is not running)"), logs)
    block_rows, sources = [], set()
    for i, f in enumerate(fixtures):
        for side in ("home", "away"):
            team = f["HomeTeam"] if side == "home" else f["AwayTeam"]
            lists, src = extract(team, f["blocks"][side], use_llm, logs)
            sources.add(src)
            block_rows.append({"match_id": i, "side": side, "team": team, "usable": True,
                               "kickoff_utc": f["kickoff_utc"], "block_text": f["blocks"][side],
                               **{f"x_{s}": json.dumps(lists.get(s, []), ensure_ascii=False)
                                  for s in ("injured", "doubtful", "suspended", "unavailable")}})
    blocks = pd.DataFrame(block_rows)
    fpl = AI.load_fpl(fpl_folders)
    fpl_teams = set(fpl["team"].unique())
    rename = {t: (difflib.get_close_matches(t, teams, n=1, cutoff=0.6) or [t])[0]
              for t in fpl_teams if t not in known}
    fpl["team"] = fpl["team"].replace(rename)
    scores = AI.score_blocks(blocks, fpl, source="x").set_index(["match_id", "side"])

    model = FinalModel.load()
    truth_source = history if replay else cur_season
    matches = []
    for i, f in enumerate(fixtures):
        side_info, ais = {}, {}
        for side, team in (("home", f["HomeTeam"]), ("away", f["AwayTeam"])):
            sc = scores.loc[(i, side)]
            b = blocks[(blocks["match_id"] == i) & (blocks["side"] == side)].iloc[0]
            lists = {s: json.loads(b[f"x_{s}"]) for s in ("injured", "doubtful", "suspended", "unavailable")}
            ais[side] = float(sc["ais_minutes"])
            side_info[side] = {"team": team, "ais": round(ais[side], 2), "key_out": int(sc["n_key_out"]),
                               "players": absentee_list(lists, sc["absent_detail"]),
                               "names_matched": int(sc["names_matched"]), "names_total": int(sc["names_total"])}
        gap = ais["away"] - ais["home"]
        news = {"source": "LLM extraction" if "llm" in sources else "rule-based parser",
                "article_url": art.get("url") or MN_URL(art), "published": f"{art['first_published']:%Y-%m-%d %H:%M}",
                "hours_before_kickoff": round((f["kickoff_utc"] - art["first_published"]).total_seconds() / 3600, 1),
                "home": side_info["home"], "away": side_info["away"], "gap": round(gap, 2)}
        bm, result = (replay_truth(truth_source, f) if (replay or mode == "last_round") else
                      (bookmaker(odds, f) if odds is not None else None, None))
        matches.append(forecast_entry(model, feats.loc[i, FEATURES], f, gap, news, bm, result,
                                      "played" if result else "upcoming", warnings))

    # the next fixtures whose team news is not out yet (statistics-only forecasts)
    if odds is not None and len(odds):
        taken = {(f["HomeTeam"], f["AwayTeam"]) for f in fixtures}
        nxt = odds[[(h, a) not in taken for h, a in zip(odds["HomeTeam"], odds["AwayTeam"])]].copy()
        nxt = nxt[nxt["HomeTeam"].isin(known) & nxt["AwayTeam"].isin(known)]
        if len(nxt):
            nxt["kickoff_utc"] = [kickoff_from_date(d, t) for d, t in zip(nxt["Date"], nxt.get("Time", ["15:00"] * len(nxt)))]
            nxt = nxt[nxt["kickoff_utc"] > now].sort_values("kickoff_utc").reset_index(drop=True)
            nf = [{"HomeTeam": r["HomeTeam"], "AwayTeam": r["AwayTeam"], "Date": r["Date"].normalize(),
                   "kickoff_utc": r["kickoff_utc"]} for _, r in nxt.iterrows()]
            if nf:
                nfeats = fixture_features(played, pd.DataFrame(nf))
                for i, f in enumerate(nf):
                    matches.append(forecast_entry(model, nfeats.loc[i, FEATURES], f, None, None,
                                                  bookmaker(odds, f), None, "no_news", warnings))
                log(f"Next fixtures without team news yet: {len(nf)}", logs)

    out = {"status": "ok", "mode": mode, "generated_at": f"{pd.Timestamp.now(tz=UK):%Y-%m-%d %H:%M} UK",
           "as_of": f"{now:%Y-%m-%d}" if replay else None, "replay": replay,
           "article": {"title": art["title"], "url": art.get("url") or MN_URL(art),
                       "published": f"{art['first_published']:%Y-%m-%d %H:%M} UTC"},
           "extractor": sorted(sources), "matches": matches, "warnings": warnings, "log": logs}
    return out, feats, fixtures


def kickoff_from_date(date, time_txt):
    hh, mm = 15, 0
    m = re.match(r"(\d{1,2}):(\d{2})", str(time_txt or ""))
    if m:
        hh, mm = int(m.group(1)), int(m.group(2))
    d = pd.Timestamp(date)
    return pd.Timestamp(datetime(d.year, d.month, d.day, hh, mm)).tz_localize(UK).tz_convert("UTC")


def forecast_entry(model, x, f, gap, news, bm, result, state, warnings):
    """One fixture for the app: forecasts with/without news, explanation, news, result if played."""
    x = x.astype(float).copy()
    missing = [c for c in FEATURES if np.isnan(x[c])]
    if missing:
        x[missing] = np.array(model.mean)[[FEATURES.index(c) for c in missing]]   # = the average match
        warnings.append(f"{f['HomeTeam']} v {f['AwayTeam']}: {len(missing)} features unavailable "
                        "(not enough recent matches), set to the average")
    xv = x.to_numpy()
    fc = {"without_news": probs_dict(model.predict(xv)[0])}
    if gap is not None:
        fc["with_news"] = probs_dict(model.predict(xv, gap)[0])
    if bm is not None:
        fc["bookmaker_pre_match"] = bm
    ex = model.explain(xv, gap)
    contrib = ex["features"].set_index("feature")["contribution"]
    groups = {g: float(v) for g, v in contrib.groupby(contrib.index.map(group_of)).sum().items()}
    expl = explain_groups(groups, None if gap is None else 2 * model.news_shift(gap),
                          f["HomeTeam"], f["AwayTeam"], contrib)
    expl["baseline"] = ex["baseline"]
    key = f"{f['HomeTeam']}-{f['AwayTeam']}-{f['Date']:%Y%m%d}".replace(" ", "_").replace("'", "")
    note = (f"Final model (trained on all seasons up to {season_label(model.spec['seasons'][1])}) on features "
            + ("from the matches played before the team news was published" if state == "played"
               else "from the matches played so far"))
    return {"kind": "upcoming", "state": state, "key": key, "home": f["HomeTeam"], "away": f["AwayTeam"],
            "date": f"{f['Date']:%Y-%m-%d}", "kickoff_uk": f"{f['kickoff_utc'].tz_convert(UK):%a %d %b %H:%M}",
            "season": season_label(season_of(f["Date"])), "forecast": fc, "news": news,
            "explanation": expl, "result": result, "note": note}


def MN_URL(art):
    return "https://www.theguardian.com/" + str(art["id"])


def bookmaker(odds, f):
    m = odds[(odds["HomeTeam"] == f["HomeTeam"]) & (odds["AwayTeam"] == f["AwayTeam"])]
    for pre in ("Avg", "B365", "PS"):
        cols = [f"{pre}H", f"{pre}D", f"{pre}A"]
        if len(m) and all(c in m.columns for c in cols) and m[cols].notna().all(axis=1).iloc[0]:
            inv = 1 / m[cols].iloc[0].to_numpy(dtype=float)
            return probs_dict(inv / inv.sum())
    return None


def replay_truth(history, f):
    m = history[(history["HomeTeam"] == f["HomeTeam"]) & (history["AwayTeam"] == f["AwayTeam"])
                & ((pd.to_datetime(history["Date"]) - f["Date"]).abs() <= pd.Timedelta(days=3))]
    if m.empty:
        return None, None
    r = m.iloc[0]
    try:
        mp = market_probabilities(m).iloc[0]
        bm = probs_dict([mp[f"market_open_{o}"] for o in OUT])
    except (KeyError, ValueError):
        bm = None
    return bm, {"home_goals": int(r["FTHG"]), "away_goals": int(r["FTAG"]), "outcome": OUT[int(r["target"])],
                "match_id": int(m.index[0])}


def check_against_evaluation(as_of):
    """Replay check: features and Absence Impact Scores of the replayed fixtures vs the
    evaluation's match table and team_news_features.csv (rule-based scores)."""
    from config import PROCESSED_DIR
    from match_table import MATCH_TABLE
    out, feats, _ = build(as_of, use_llm=False)
    table = pd.read_csv(MATCH_TABLE, index_col="match_id")
    tn = pd.read_csv(os.path.join(PROCESSED_DIR, "team_news_features.csv")).set_index(["match_id", "side"])
    rows = []
    for i, m in enumerate(out["matches"]):
        if not m["result"]:
            continue
        mid = m["result"]["match_id"]
        d = np.abs(table.loc[mid, FEATURES].to_numpy(float) - feats.loc[i, FEATURES].to_numpy(float))
        rows.append({"match": f"{m['home']} v {m['away']}", "day": m["kickoff_uk"][:3],
                     "form": d[:16].max(), "elo": d[16:20].max(), "dixon_coles": d[20:].max(),
                     "ais_identical": all(abs(m["news"][s]["ais"] - round(tn.loc[(mid, s), "ais_minutes"], 2)) < 1e-9
                                          for s in ("home", "away"))})
    print("\nLargest absolute difference to the evaluation's features (0 = identical):")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1e}"))
    print("Matches after the first match day can differ slightly in the Dixon-Coles features only if the\n"
          "evaluation refitted the goals model with that day's earlier results (unknown on the replay date).")


def refresh(as_of=None, use_llm=None):
    """Build the upcoming round and save it; never raises (errors go into the JSON)."""
    try:
        out, _, _ = build(as_of, use_llm)
    except LiveError as e:
        out = {"status": "error", "message": str(e), "matches": []}
    except requests.RequestException as e:
        out = {"status": "error", "message": f"Download failed: {e}", "matches": []}
    except Exception as e:                      # keep the web app alive whatever happens
        out = {"status": "error", "message": f"{type(e).__name__}: {e}", "matches": []}
    os.makedirs(LIVE_DIR, exist_ok=True)
    if out["status"] == "ok" or not os.path.exists(OUT_PATH):
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False, default=str)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", help="replay mode: pretend today is this date (YYYY-MM-DD)")
    ap.add_argument("--rules", action="store_true", help="use the rule-based parser instead of the LLM")
    ap.add_argument("--check", action="store_true", help="with --as-of: compare with the evaluation's features")
    a = ap.parse_args()
    if a.check:
        check_against_evaluation(a.as_of or "2026-02-21")
        sys.exit(0)
    res = refresh(a.as_of, False if a.rules else None)
    if res["status"] != "ok":
        sys.exit("Failed: " + res["message"])
    for m in res["matches"]:
        p = m["forecast"]["with_news"]
        print(f"  {m['kickoff_uk']}  {m['home']:>16} v {m['away']:<16}  home {p['home']:.0%}  draw {p['draw']:.0%}  "
              f"away {p['away']:.0%}   missing regulars: {m['news']['home']['key_out']} v {m['news']['away']['key_out']}")
    for w in res["warnings"]:
        print("  warning:", w)
    print(f"Saved {OUT_PATH}")
