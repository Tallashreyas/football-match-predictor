"""Web API and web page for the team-news-aware forecasts.

Run from the project folder (or double-click run_app.bat):
    uvicorn api.app:app --port 8000
then open http://127.0.0.1:8000  (API documentation: http://127.0.0.1:8000/docs)

Endpoints
  GET  /api/about                     model facts and headline results
  GET  /api/seasons, /api/teams       filters for the match browser
  GET  /api/matches?season=&team=     past matches with team news (out-of-sample forecasts)
  GET  /api/match/{id}                one past match: forecast with/without news, absences, drivers
  GET  /api/match/{id}/brief          grounded LLM match brief (template if Ollama is off)
  GET  /api/upcoming                  the prepared upcoming round (data/live/upcoming.json)
  POST /api/upcoming/refresh          fetch the latest team news and forecast the round (1-3 min)
  GET  /api/upcoming/{key}/brief      match brief for an upcoming match
"""
import os
import sys
import threading
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import app_service as S  # noqa: E402
import match_brief as B  # noqa: E402

app = FastAPI(title="Team-news-aware match forecasts", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_data = None
_refresh_lock = threading.Lock()


def data():
    global _data
    if _data is None:
        _data = S.AppData()
    return _data


@app.get("/api/about")
def about():
    return data().about()


@app.get("/api/seasons")
def seasons():
    return data().seasons()


@app.get("/api/teams")
def teams():
    return data().teams()


@app.get("/api/matches")
def matches(season: Optional[int] = None, team: Optional[str] = None):
    return data().match_list(season, team)


@app.get("/api/match/{match_id}")
def match(match_id: int):
    try:
        return data().match_detail(match_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e.args[0]))


@app.get("/api/match/{match_id}/brief")
def match_brief(match_id: int, llm: bool = True):
    try:
        m = data().match_detail(match_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e.args[0]))
    return B.get_brief(match_id, S.brief_facts(m), use_llm=llm)


@app.get("/api/upcoming")
def upcoming():
    return data().upcoming()


@app.post("/api/upcoming/refresh")
def upcoming_refresh(as_of: Optional[str] = None, rules: bool = False):
    import live
    if not _refresh_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A refresh is already running")
    try:
        return live.refresh(as_of, False if rules else None)
    finally:
        _refresh_lock.release()


@app.get("/api/upcoming/{key}/brief")
def upcoming_brief(key: str, llm: bool = True):
    try:
        m = data().upcoming_detail(key)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e.args[0]))
    return B.get_brief(key, S.brief_facts(m), use_llm=llm)


# the web page (web/index.html, script.js, style.css) - mounted last so /api routes win
app.mount("/", StaticFiles(directory=os.path.join(ROOT, "web"), html=True), name="web")
