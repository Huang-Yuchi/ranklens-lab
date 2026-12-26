"""Security and portability guarantees for the self-contained review report."""

import base64
import hashlib
import json
import re

import pytest

from ranklens_lab.metrics import compare
from ranklens_lab.report import render_html


def _payload(html):
    raw = html.split('id="ranklens-data" type="application/json">', 1)[1].split("</script>", 1)[0]
    return json.loads(raw)


def _report(query):
    return compare(
        [{"id": "q", "query": query, "qrels": {"a": 1}}],
        [{"id": "q", "ranking": ["a", "c"]}],
        [{"id": "q", "ranking": ["b", "c"]}],
        samples=0,
    )


def test_portable_report_includes_only_visible_documents():
    report = _report("最佳权重")
    docs = {"a": "before", "b": "after", "c": "both", "d": "unrelated"}
    html = render_html(report, docs)
    assert "unrelated" not in html
    assert _payload(html) == {
        "report": report,
        "corpus": {"a": "before", "b": "after", "c": "both"},
    }
    assert _payload(render_html(report))["corpus"] == {}


def test_untrusted_content_roundtrips_as_inert_data():
    text = '</ScRiPt><img src="x" onerror=alert(1)><!-- __SCRIPT__ & \u2028'
    html = render_html(_report(text), {"a": text})
    assert _payload(html)["report"]["rows"][0]["query"] == text
    assert _payload(html)["corpus"]["a"] == text
    assert "<img" not in html
    assert html.lower().count("</script>") == 2
    assert ".innerHTML" not in html


@pytest.mark.parametrize("tag", ["script", "style"])
def test_content_security_policy_matches_bundled_assets(tag):
    html = render_html(_report("How?"))
    assert "default-src 'none'" in html
    [body] = re.findall(f"<{tag}>(.*?)</{tag}>", html, re.DOTALL)
    digest = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
    assert f"{tag}-src 'sha256-{digest}'" in html


def test_nonfinite_values_never_reach_browser():
    report = _report("How?")
    report["delta"]["hit"] = float("nan")
    with pytest.raises(ValueError):
        render_html(report)
