"""Serve the live-connected NeuroRoute SaaS Web Console and quick test page."""
from pathlib import Path
from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["Web Console"])
_UI_DIR = Path(__file__).resolve().parent
_CONSOLE_PATH = _UI_DIR / "console.html"
_TEST_PATH = _UI_DIR / "test_runner.html"


@router.get("/", response_class=HTMLResponse)
@router.get("/console", response_class=HTMLResponse)
def serve_console():
    return HTMLResponse(content=_CONSOLE_PATH.read_text(encoding="utf-8"))


@router.get("/test", response_class=HTMLResponse)
def serve_test_runner():
    return HTMLResponse(content=_TEST_PATH.read_text(encoding="utf-8"))
