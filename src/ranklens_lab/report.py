"""Render a portable RankLens report without network access or a web server."""

import base64
import hashlib
import json
from importlib.resources import files


def _asset(name: str) -> str:
    return files(__package__).joinpath("assets").joinpath(name).read_text(encoding="utf-8")


def _digest(text: str) -> str:
    return base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode("ascii")


def render_viewer(*, site: bool = False) -> str:
    """Package the importer as one offline file with no embedded user data.

    The public docs have relative links to the two sibling demos. A standalone
    copy can live anywhere, so explicit navigation goes to the public demos.
    """
    html = _asset("viewer.html")
    css = _asset("viewer.css")
    js = _asset("viewer.js")
    if not site:
        root = "https://huang-yuchi.github.io/ranklens-lab/"
        html = html.replace('href="./', f'href="{root}')
        js = js.replace('const root = "./";', f'const root = "{root}";')
    return (
        html.replace("__SCRIPT_HASH__", _digest(js))
        .replace("__STYLE_HASH__", _digest(css))
        .replace("__STYLES__", css)
        .replace("__SCRIPT__", js)
    )


def render_html(report: dict, corpus: dict[str, str] | None = None) -> str:
    """Embed a comparison and only the corpus entries needed to inspect its rankings.

    Open the UTF-8 result locally in a browser. It contains the original queries,
    relevance judgments and returned documents. Treat the file as sensitive.
    """
    referenced = {
        doc_id for row in report["rows"] for run in ("baseline", "candidate") for doc_id in row[run]
    }
    docs = {key: text for key, text in (corpus or {}).items() if key in referenced}
    # Data is embedded as inert JSON, never interpolated into executable code or markup.
    payload = json.dumps(
        {"report": report, "corpus": docs},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    script = _asset("report.js")
    css = _asset("report.css")
    return (
        _asset("report.html")
        .replace("__SCRIPT_HASH__", _digest(script))
        .replace("__STYLE_HASH__", _digest(css))
        .replace("__STYLES__", css)
        .replace("__SCRIPT__", script)
        .replace("__PAYLOAD__", payload)
    )
