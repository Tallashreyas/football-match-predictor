"""Grounded match brief: a short pre-match note written by the local LLM from given facts only.

The LLM (Ollama) receives a few lines of facts produced by the model: the forecast and its
favourite, the main reasons, the regular starters who are missing or doubtful, and how the team
news changed the forecast. It never sees the result or the article, so a brief for a past match
reads exactly as it would have before kickoff. qwen2.5:7b is used when it is installed (config.yaml
llm.brief_model overrides this), otherwise llm.model.

Every draft is checked against the facts before it is shown (check()):
  - every number and every capitalised name must appear in the facts;
  - every percentage must belong to the right team (or the draw), so "Leeds 37%" is refused
    when 37% is West Ham's, and a change of a few points cannot be written as "2.7%";
  - the first sentence must name the model's favourite;
  - "the goals model favours X" must name the team that reason really favours;
  - a doubtful player may not be called missing, and a missing player may not be called doubtful;
  - no result or score.
If both drafts fail, or Ollama is not running, a template brief built directly from the facts is
shown instead, and the response says which one was used and why.

Briefs are cached in data/processed/match_briefs.jsonl (keyed by match, facts, model and version).

  python src/match_brief.py --check-saved   re-check the briefs saved so far with the current checks
  python src/match_brief.py --templates     confirm the template passes the checks for every match
  python src/match_brief.py --sample 30     write LLM briefs for 30 matches and report how many pass
"""
import argparse
import hashlib
import json
import os
import re
import threading
import time
import unicodedata

import requests

from app_service import possessive
from config import CFG, PROCESSED_DIR, RESULTS_DIR, SEED

LLM = CFG["llm"]
CACHE = os.path.join(PROCESSED_DIR, "match_briefs.jsonl")
BRIEF_VERSION = 2
PREFERRED_MODELS = ("qwen2.5:7b",)          # used for briefs when installed (needs ~5 GB)
ALLOWED_WORDS = {"elo", "dixon", "coles", "premier", "league", "team", "news", "the", "a", "bookmakers",
                 "bookmaker", "model", "our", "with", "without", "however", "but", "and", "both", "draw",
                 "home", "away", "statistics", "goals", "absence", "impact", "score", "dixoncoles"}
STARTERS = {"in", "on", "at", "after", "before", "despite", "overall", "meanwhile", "their", "it", "they",
            "this", "these", "although", "while", "for", "according", "with", "without", "both", "however",
            "the", "a", "an", "team", "home", "away", "bookmakers", "our", "if", "as", "missing", "key",
            "long-run", "recent", "news", "absences", "main", "there", "so", "its", "his", "neither",
            "nobody", "no", "only", "all", "each", "elsewhere", "also", "and", "but", "that", "what"}
_lock = threading.Lock()
_models = {"time": 0.0, "names": None}

SYSTEM = ("You write short, neutral pre-match notes for a football forecasting app. Use only the facts "
          "you are given, and copy every name and number exactly as written in them.")
PROMPT = """Write a note of exactly 3 sentences and at most 70 words:
1. Who the model favours, with the model's percentages for both teams and the draw.
2. The main reasons, each with the team it favours.
3. The team news: who is missing, who is doubtful, and the effect of the team news.
Rules: write the team's name every time (never "they", "them" or "their"); call a doubtful player
doubtful, never missing; write no number that is not in the facts (no dates, scores or "points");
do not say who won.

Example facts:
{example_facts}
Example note:
{example_note}

Facts:
{facts}
Note:"""

EXAMPLE = {"home": "Northbridge", "away": "Eastport", "model": {"home": 48, "draw": 26, "away": 26},
           "favourite": "home",
           "reasons": [{"source": "elo", "text": "long-run team strength (Elo ratings)", "favours": "Northbridge"},
                       {"source": "form_away", "text": "Eastport's recent form", "favours": "Northbridge"},
                       {"source": "dixon_coles", "text": "the goals model (Dixon-Coles)", "favours": "Eastport"}],
           "news": {"home": {"missing": [], "doubtful": []},
                    "away": {"missing": ["Kowalski", "Adeyemi"], "doubtful": ["Ruiz"]},
                    "effect": {"side": "home", "before": 45, "after": 48}}}
EXAMPLE_NOTE = ("The model favours Northbridge: Northbridge win 48%, draw 26%, Eastport win 26%. "
                "Long-run team strength and Eastport's recent form both favour Northbridge, while the goals "
                "model favours Eastport. Eastport are missing Kowalski and Adeyemi, and Ruiz is doubtful for "
                "Eastport, so the team news raised Northbridge's win chance from 45% to 48%.")


# ---------------------------------------------------------------------------- facts as text
def _join(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _names(f):
    return {"home": f["home"], "away": f["away"]}


def facts_text(f):
    """The facts as the short labelled lines the LLM reads (also the vocabulary the check allows)."""
    n, p = _names(f), f["model"]
    lines = [f"Match: {f['home']} (home) v {f['away']} (away)",
             f"Model forecast: {f['home']} win {p['home']}%, draw {p['draw']}%, {f['away']} win {p['away']}%"]
    if f["favourite"]:
        other = "away" if f["favourite"] == "home" else "home"
        narrow = " (narrowly)" if p[f["favourite"]] - p[other] <= 3 else ""
        lines.append(f"Model favourite: {n[f['favourite']]}{narrow}")
    else:
        lines.append("Model favourite: none, the two teams are level")
    lines.append("Main reasons, strongest first:")
    lines += [f"- {r['text']} favours {r['favours']}" for r in f["reasons"]]
    news = f["news"]
    if news is None:
        lines.append("Team news: not published yet, so the forecast uses statistics only")
        return "\n".join(lines)
    parts = []
    for side in ("home", "away"):
        miss, dbt = news[side]["missing"], news[side]["doubtful"]
        parts.append(f"{n[side]} are missing {_join(miss)}" if miss else f"{n[side]} have no regular starters missing")
        if dbt:
            parts.append(f"{_join(dbt)} {'is' if len(dbt) == 1 else 'are'} doubtful for {n[side]}")
    lines.append("Team news (regular starters only): " + "; ".join(parts))
    e = news["effect"]
    lines.append(f"Effect of the team news: it raised {possessive(n[e['side']])} win chance from {e['before']}% to {e['after']}%"
                 if e else "Effect of the team news: none on the rounded forecast")
    return "\n".join(lines)


def template_brief(f):
    """Deterministic fallback, built only from the facts (passes check() by construction)."""
    n, p = _names(f), f["model"]
    lead = f"The model favours {n[f['favourite']]}" if f["favourite"] else "The model sees no clear favourite"
    s1 = f"{lead}: {f['home']} win {p['home']}%, draw {p['draw']}%, {f['away']} win {p['away']}%."
    reasons = [f"{r['text']} favours {r['favours']}" for r in f["reasons"][:2]]
    s2 = "The main reasons: " + "; ".join(reasons) + "."
    news = f["news"]
    if news is None:
        return f"{s1} {s2} The team news is not out yet, so this forecast uses statistics only."
    parts = []
    for side in ("home", "away"):
        miss, dbt = news[side]["missing"], news[side]["doubtful"]
        parts.append(f"{n[side]} are missing {_join(miss)}" if miss else f"{n[side]} have no regular starters missing")
        if dbt:
            parts.append(f"{_join(dbt)} {'is' if len(dbt) == 1 else 'are'} doubtful for {n[side]}")
    e = news["effect"]
    s4 = (f"The team news raised {possessive(n[e['side']])} win chance from {e['before']}% to {e['after']}%." if e
          else "The team news does not change the rounded forecast.")
    return f"{s1} {s2} {'; '.join(parts)}. {s4}"


# ---------------------------------------------------------------------------- the check
def _fold(s):
    s = str(s).replace("’", "'").replace("‘", "'")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


SOURCE_RE = {"elo": r"\belo\b|team strength|long[- ]run|long[- ]term|\bstrength\b",
             "dixon_coles": r"dixon|coles|goals? model",
             "news": r"team news|\babsences\b|missing players",
             "form": r"\bform\b"}
FAVOUR_RE = r"\bfavou?r(?:s|ed|ing)?\b|\bpoints? (?:to|towards)\b|\btilts?\b|\bbacks?\b|\bsupports?\b"
OUT_RE = (r"\bmissing\b|\bmiss(?:es)?\b|\bwithout\b|\bout\b|\babsent\b|\babsence\b|\binjur\w*|\bsuspen\w*"
          r"|\bunavailable\b")
DOUBT_RE = (r"\bdoubt\w*|\bfitness\b|\b(?:may|might|could) (?:miss|be missing|be out)\b|\buncertain\b"
            r"|\bquestionable\b|\blate test\b|\b50-50\b")
LOWER_RE = r"\bcut\b|\blower\w*|\breduc\w*|\bdrop\w*|\bfell\b|\bfall\w*|\bdown\b|\bdecreas\w*|\bworsen\w*"
NEWS_CTX_RE = r"news|\bfrom\b|before|without|absen|missing|rais|lift|boost|\bup\b"
RESULT_RE = r"\b(?:won|beat|beaten|defeated|lost to|drew with|final score|full[- ]time|scoreline)\b"
CLAUSE_RE = r"[,;:]|\bwhile\b|\bwhereas\b|\bbut\b|\balthough\b|\bthough\b"
PERCENT_RE = r"(?<![\d.])(-?\d+(?:\.\d+)?)\s*(?:%|per ?cent\b)"


def _spans(pattern, text):
    return [(m.start(), m.end()) for m in re.finditer(pattern, text)]


def _mentions(text, f):
    """Teams, the draw and the named players in folded text -> sorted (start, end, kind, value)."""
    out = []
    for side, name in _names(f).items():
        out += [(s, e, "team", side) for s, e in _spans(r"(?<![a-z])" + re.escape(_fold(name)) + r"(?![a-z])", text)]
    out += [(s, e, "alias", "draw") for s, e in _spans(r"\bdraw\b", text)]
    out += [(s, e, "alias", "home") for s, e in _spans(r"\bhome[- ]win\b|\bhome side\b|\bthe hosts\b", text)]
    out += [(s, e, "alias", "away") for s, e in _spans(r"\baway[- ]win\b|\baway side\b|\bthe visitors\b", text)]
    if f["news"]:
        for side in ("home", "away"):
            for status in ("missing", "doubtful"):
                for name in f["news"][side][status]:
                    pat = r"(?<![a-z])" + re.escape(_fold(name)) + r"(?![a-z])"
                    out += [(s, e, "player", (side, status, name)) for s, e in _spans(pat, text)]
    return sorted(out)


def _clauses(sentence):
    cuts = [0] + [m.start() for m in re.finditer(CLAUSE_RE, sentence)] + [len(sentence)]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def _owner(sent, ps, pe, ments, clause):
    """Which team (or the draw) a percentage at sent[ps:pe] belongs to."""
    sides = [m for m in ments if m[2] in ("team", "alias")]
    m = re.match(r"\s*(?:win\s+)?(?:chance\s+)?for\s+(?:a\s+|the\s+)?", sent[pe:pe + 40])
    if m:
        for s, _e, _k, v in sides:
            if s == pe + m.end():
                return v
    for lo, hi in (clause, (0, len(sent))):
        inside = [x for x in sides if lo <= x[0] < hi]
        before = [x for x in inside if x[1] <= ps]
        if before:
            return before[-1][3]
        after = [x for x in inside if x[0] >= pe]
        if after:
            return after[0][3]
    return None


def _check_sentence(i, sent, f, problems):
    n, p = _names(f), f["model"]
    effect = (f["news"] or {}).get("effect")
    ments = _mentions(sent, f)
    clauses = _clauses(sent)
    clause_of = lambda pos: next(c for c in clauses if c[0] <= pos < c[1]) if clauses else (0, len(sent))

    # percentages: each must be the model's number for the team (or draw) it is written with
    seen = {}
    for m in re.finditer(PERCENT_RE, sent):
        num, ps, pe = m.group(1), m.start(), m.end()
        clause = clause_of(ps)
        if "." in num or num.startswith("-"):
            problems.append(f"{num}% is not a forecast (a change in points?)")
            continue
        owner = _owner(sent, ps, pe, ments, clause)
        if owner is None:
            problems.append(f"{num}% is not tied to a team")
            continue
        val, ok = int(num), {p[owner]}
        if effect and owner == effect["side"] and re.search(NEWS_CTX_RE, sent):
            ok.add(effect["before"])
        if val not in ok:
            whose = "the draw's" if owner == "draw" else possessive(n[owner])
            problems.append(f"{num}% is not {whose} forecast ({p[owner]}%)")
        seen.setdefault(owner, []).append((ps, val))
        if any(re.search(pat, sent[clause[0]:clause[1]]) for k, pat in SOURCE_RE.items() if k != "news"):
            problems.append(f"{num}% is credited to a single reason")
    if effect and effect["before"] != effect["after"]:
        nums = seen.get(effect["side"], [])
        vals = [v for _p, v in nums]
        if effect["before"] in vals and effect["after"] in vals:
            frm = re.search(r"\bfrom\b", sent)
            first = min(nums)[1]
            if frm and frm.start() < min(nums)[0] and first != effect["before"]:
                problems.append(f"the team news raised {possessive(n[effect['side']])} chance from "
                                f"{effect['before']}%, not from {first}%")
            if re.search(LOWER_RE, sent):
                problems.append(f"the team news raised {possessive(n[effect['side']])} win chance, "
                                "it did not lower it")

    # the first sentence must name the model's favourite first
    if i == 0 and f["favourite"]:
        teams = [x for x in ments if x[2] == "team"]
        if not teams:
            problems.append("the first sentence does not name the favourite")
        elif teams[0][3] != f["favourite"]:
            problems.append(f"the model favours {n[f['favourite']]}, not {n[teams[0][3]]}")

    # reasons: "the goals model favours X" must name the team that reason favours
    reasons = {r["source"]: r["favours"] for r in f["reasons"]}
    for a, b in clauses:
        cl = sent[a:b]
        fav = re.search(FAVOUR_RE, cl)
        if not fav:
            continue
        cl_ments = [x for x in ments if a <= x[0] < b and x[2] == "team"]
        after = [x for x in cl_ments if x[0] >= a + fav.end()]
        sources = [k for k, pat in SOURCE_RE.items() if re.search(pat, cl[:fav.start()]) or re.search(pat, cl)]
        if not after:
            if sources and re.match(r"\W*(?:them|they|their|it)\b", cl[fav.end():]):
                problems.append("unclear which team a reason favours ('them')")
            continue
        team = n[after[0][3]]
        if not sources:
            if re.search(r"\bmodel\b|\bforecast\b", cl[:fav.start()]) and f["favourite"] and after[0][3] != f["favourite"]:
                problems.append(f"the model favours {n[f['favourite']]}, not {team}")
            continue
        for src in sources:
            if src == "form":                              # whose form: "Leeds's form" or "the form of Leeds"
                own = [sd for sd, t in n.items()
                       if re.search(re.escape(_fold(t)) + r"'s?\s+(?:\w+\s+){0,2}form\b", cl)
                       or re.search(r"\bform of (?:the\s+)?" + re.escape(_fold(t)), cl)]
                keys = [f"form_{own[0]}"] if len(own) == 1 else [k for k in reasons if k.startswith("form_")]
            else:
                keys = [src]
            expected = {reasons[k] for k in keys if k in reasons}
            label = {"elo": "long-run team strength", "dixon_coles": "the goals model",
                     "news": "the team news"}.get(src, "that form")
            if not expected:
                problems.append(f"{label} is not one of the main reasons given")
            elif team not in expected:
                problems.append(f"{label} favours {' / '.join(sorted(expected))}, not {team}")

    # players: missing vs doubtful, and the right team
    for a, b in clauses:
        cl = sent[a:b]
        doubt = _spans(DOUBT_RE, cl)
        out = [s for s in _spans(OUT_RE, cl) if not any(d0 <= s[0] < d1 for d0, d1 in doubt)]
        players = [x for x in ments if a <= x[0] < b and x[2] == "player"]
        if players and bool(doubt) != bool(out):
            said = "doubtful" if doubt else "missing"
            for _s, _e, _k, (side, status, name) in players:
                if status != said:
                    problems.append(f"{name} is {status}, not {said}")
        # "Leeds are missing A and B": A and B (up to the next team named) must be Leeds players
        for lead in re.finditer(r"(?:^|\band\s+|\bwith\s+)\W*(?:the\s+)?([a-z' -]+?)\s+(?:are|is|will be|remain)?\s*"
                                r"(?:missing|without|miss)\b", cl):
            side = next((sd for sd, t in n.items() if _fold(t) == lead.group(1).strip()), None)
            if side is None:
                continue
            nxt = [x[0] for x in ments if x[2] == "team" and x[0] >= a + lead.end()] + [b]
            new_subject = re.search(r"\band\s+(?:(?!and\b)[a-z'-]+\s+){1,3}(?:is|are)\b", cl[lead.end():])
            if new_subject:                                # "... and Krejci is doubtful": a new subject
                nxt.append(a + lead.end() + new_subject.start())
            for _s, _e, _k, (pside, _st, name) in [x for x in players if a + lead.end() <= x[0] < min(nxt)]:
                if pside != side:
                    problems.append(f"{name} plays for {n[pside]}, not {n[side]}")
    for side, team in n.items():
        for _s, _e, _k, (pside, _st, name) in [x for x in ments if x[2] == "player"]:
            if re.search(re.escape(_fold(team)) + r"'s?\s+" + re.escape(_fold(name)), sent) and pside != side:
                problems.append(f"{name} plays for {n[pside]}, not {team}")


def check(brief, f):
    """Return a list of problems (empty = the brief states only what the facts say)."""
    ftext = facts_text(f)
    numbers = set(re.findall(r"\d+(?:\.\d+)?", ftext))
    words = set(re.findall(r"[a-z]+", _fold(ftext))) | ALLOWED_WORDS
    problems = []
    for num in re.findall(r"(?<![\d.])\d+(?:\.\d+)?", brief):
        if num not in numbers:
            problems.append(f"number {num} is not in the facts")
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", brief.strip()) if s]
    for s in sentences:
        caps = re.findall(r"[A-ZÀ-ÖØ-Þ][\w'’-]*", s)
        if caps and s.startswith(caps[0]) and _fold(caps[0]) in STARTERS:
            caps = caps[1:]                              # an ordinary word that starts the sentence
        for w in caps:
            for part in re.findall(r"[a-z]+", _fold(w)):
                if len(part) > 2 and part not in words:      # skip possessive 's and initials
                    problems.append(f"'{w}' is not in the facts")
    folded = _fold(brief)
    if re.search(RESULT_RE, folded) or re.search(r"\b\d+\s*[-–]\s*\d+\b", brief):
        problems.append("mentions a result or a score")
    for i, s in enumerate(sentences):
        _check_sentence(i, _fold(s), f, problems)
    if len(brief.split()) > 95:
        problems.append("too long")
    if len(sentences) > 4:
        problems.append("more than 4 sentences")
    return list(dict.fromkeys(problems))


# ---------------------------------------------------------------------------- LLM and cache
def installed_models():
    """Names of the models Ollama has, or None when Ollama is not running (cached for a minute)."""
    if time.time() - _models["time"] < 60:
        return _models["names"]
    try:
        r = requests.get(f"{LLM['url']}/api/tags", timeout=3)
        r.raise_for_status()
        names = {m["name"] for m in r.json().get("models", [])}
    except (requests.RequestException, ValueError, KeyError):
        names = None
    _models.update(time=time.time(), names=names)
    return names


def brief_model():
    if LLM.get("brief_model"):
        return LLM["brief_model"]
    names = installed_models()
    if names is None:
        return None
    for m in PREFERRED_MODELS:
        if m in names:
            return m
    return LLM["model"]


def _key(key, facts, model):
    raw = json.dumps({"k": str(key), "f": facts, "m": model, "v": BRIEF_VERSION}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode()).hexdigest()


def _load_cache():
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                    cache[rec["hash"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue
    return cache


def _save(rec):
    with _lock, open(CACHE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _ask(facts, seed, model):
    prompt = PROMPT.format(example_facts=facts_text(EXAMPLE), example_note=EXAMPLE_NOTE, facts=facts_text(facts))
    body = {"model": model, "stream": False,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": seed, "num_predict": 200}}
    r = requests.post(f"{LLM['url']}/api/chat", json=body, timeout=LLM["timeout_seconds"])
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def get_brief(key, facts, use_llm=True):
    """-> {"text", "source": "llm" | "template", "model", "problems"}"""
    model = brief_model() if use_llm else None
    h = _key(key, facts, model)
    cached = _load_cache().get(h)
    if cached:
        return {k: cached.get(k) for k in ("text", "source", "model", "problems")}
    rec, drafts, problems = None, [], []
    if use_llm and model is None:
        problems = ["LLM not reachable (Ollama is not running)"]
    elif use_llm:
        for seed in (LLM["seed"], LLM["seed"] + 1):
            try:
                text = _ask(facts, seed, model)
            except requests.RequestException as e:
                problems = [f"LLM not reachable ({type(e).__name__})"]
                break
            problems = check(text, facts)
            if not problems:
                rec = {"text": text, "source": "llm", "model": model, "problems": []}
                break
            drafts.append({"text": text, "problems": problems})
    if rec is None:
        rec = {"text": template_brief(facts), "source": "template", "model": None, "problems": problems}
    if rec["source"] == "llm" or not any("not reachable" in p for p in problems):
        _save({"hash": h, "key": str(key), "version": BRIEF_VERSION, **rec, "llm_model": model, "drafts": drafts})
    return rec


# ---------------------------------------------------------------------------- command line
def _facts_for(app, key):
    import app_service as A
    m = app.match_detail(int(key)) if str(key).isdigit() else app.upcoming_detail(str(key))
    return m, A.brief_facts(m)


def check_saved(app):
    """Re-check every LLM brief saved so far against the current checks."""
    import pandas as pd
    rows = []
    for rec in _load_cache().values():
        drafts = [(rec["text"], rec.get("model"))] if rec["source"] == "llm" else []
        drafts += [(d["text"], rec.get("llm_model")) for d in rec.get("drafts", [])]
        for text, model in drafts:
            try:
                m, facts = _facts_for(app, rec["key"])
            except KeyError:
                continue
            probs = check(text, facts)
            rows.append({"key": rec["key"], "match": f"{m['home']} v {m['away']}", "version": rec.get("version", 1),
                         "model": model, "shown_in_app": rec["source"] == "llm", "passes_now": not probs,
                         "problems": "; ".join(probs), "text": text})
    out = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out.to_csv(os.path.join(RESULTS_DIR, "brief_checks.csv"), index=False, encoding="utf-8-sig")
    if out.empty:
        print("No LLM briefs saved yet.")
        return out
    for v, g in out.groupby("version"):
        print(f"Version {v} drafts: {len(g)}, pass the current checks: {int(g['passes_now'].sum())}")
    print(f"Details: {os.path.join(RESULTS_DIR, 'brief_checks.csv')}")
    return out


def check_templates(app):
    """The template must pass the checks for every match the app can show."""
    bad, n = [], 0
    keys = [r["id"] for r in app.match_list()] + [m["key"] for m in app.upcoming().get("matches", [])]
    for key in keys:
        _m, facts = _facts_for(app, key)
        probs = check(template_brief(facts), facts)
        n += 1
        if probs:
            bad.append((key, probs))
    print(f"Template briefs checked: {n}, with problems: {len(bad)}")
    for key, probs in bad[:10]:
        print(" ", key, probs)
    return bad


def sample(app, n):
    """Write LLM briefs for the matches the news moved most, some random ones and the live round."""
    import random
    rows = app.match_list()
    biggest = sorted(rows, key=lambda r: -abs(r["news_shift_home_pts"]))[:10]
    rest = [r for r in rows if r not in biggest]
    random.Random(SEED).shuffle(rest)
    keys = [r["id"] for r in biggest + rest[:max(0, n - 10)]] + [m["key"] for m in app.upcoming().get("matches", [])]
    print(f"Writing briefs for {len(keys)} matches with {brief_model() or 'no LLM (Ollama is not running)'}...")
    stats = {"llm": 0, "template": 0}
    for i, key in enumerate(keys, 1):
        m, facts = _facts_for(app, key)
        b = get_brief(key, facts)
        stats[b["source"]] += 1
        print(f"{i:3d}/{len(keys)} {m['home']} v {m['away']}: {b['source']}"
              + (f" ({b['problems'][0]})" if b["problems"] else ""))
    print(f"LLM briefs that passed the checks: {stats['llm']} of {len(keys)}; template used: {stats['template']}")
    check_saved(app)


if __name__ == "__main__":
    import app_service as A
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check-saved", action="store_true", help="re-check the saved briefs")
    ap.add_argument("--templates", action="store_true", help="check the template brief for every match")
    ap.add_argument("--sample", type=int, default=0, help="write LLM briefs for this many matches")
    a = ap.parse_args()
    data = A.AppData()
    if a.check_saved:
        check_saved(data)
    elif a.templates:
        check_templates(data)
    elif a.sample:
        sample(data, a.sample)
    else:
        mm, ff = _facts_for(data, data.match_list()[0]["id"])
        print(facts_text(ff))
        print(get_brief(mm["id"], ff))
