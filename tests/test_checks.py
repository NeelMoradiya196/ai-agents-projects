"""
Offline tests for the safety checks (no API key, no network):  python -m pytest tests -q
"""
import pytest

from brief import sources
from brief.brief import numbers, number_supported, passages, to_markdown, verify
from brief.render import to_html


@pytest.mark.parametrize("claim,source,ok", [
    ("4.3 billion", "GDP was 4,300 million dollars", True),
    ("4.3 billion", "GDP 4.30 billion", True),
    ("7.1%", "growth of 7.0992789 percent", True),
    ("7.1%", "growth of 7.2 percent", False),
    ("1.2 crore", "12,000,000 units", True),
    ("55%", "about 54%", False),
    ("3,500 stores", "3500 stores", True),
    ("four million", "about 4 million units", True),
    ("four million", "about 3 million units", False),
    ("in 2023", "in 2023", True),
    ("in 2023", "in 2022", False),
])
def test_number_matching(claim, source, ok):
    assert all(number_supported(n, source) for n in numbers(claim)) is ok


def test_ordinals_and_words_inside_tokens_are_not_numbers():
    assert numbers("the 21st century and COVID-19") == [] or all(v != 21 for v, _ in numbers("the 21st century"))


def _p(pid, text):
    return {"id": pid, "text": text, "source": sources.Source("S1", "web", "t", "https://x.org", "x", text)}


def test_verify_removes_unsupported_numbers_and_uncited_claims():
    pmap = {"P1": _p("P1", "Sales reached 2.3 million units in 2025.")}
    draft = {"summary": [{"text": "Sales reached 2.3 million units in 2025.", "cites": ["P1"]}],
             "sections": [{"heading": "A", "sentences": [
                 {"text": "Sales reached 2.8 million units in 2025.", "cites": ["P1"]},   # wrong number
                 {"text": "The market is growing.", "cites": []},                          # no citation
                 {"text": "Sales were 2.3 million.", "cites": ["P9"]},                     # citation doesn't exist
             ]}],
             "key_figures": [{"label": "Sales", "value": "2.3 million", "year": "2025", "cite": "P1"},
                             {"label": "Share", "value": "40%", "year": "2025", "cite": "P1"}]}
    out, removed = verify(draft, pmap)
    assert len(out["summary"]) == 1 and out["sections"] == []
    assert [f["value"] for f in out["key_figures"]] == ["2.3 million"]
    reasons = {r["reason"].split(" (")[0] for r in removed}
    assert reasons == {"number not found in the cited source", "no valid citation"}


@pytest.mark.parametrize("url", ["http://127.0.0.1:8080/admin", "http://localhost/", "file:///etc/passwd",
                                 "ftp://example.com/x", "http://169.254.169.254/latest/meta-data", "http://10.0.0.5/"])
def test_private_and_non_http_urls_are_refused(url):
    assert sources._public_url(url) is False


def test_passages_keep_official_stats_and_rank_by_relevance():
    wb = sources.Source("S1", "world_bank", "GDP: X", "https://data.worldbank.org", "World Bank", "GDP growth 2025: 5.1")
    w = sources.Source("S2", "wikipedia", "Coffee", "https://w.org/c", "Wikipedia",
                       "Coffee is grown in Brazil.\n" + "Brazil produces the most coffee in the world, about a third.\n" * 3 +
                       "\nUnrelated paragraph about football clubs in Europe and their stadiums.")
    ps = passages([wb, w], "coffee production Brazil")
    assert ps[0]["source"].kind == "world_bank"
    assert any("coffee" in p["text"].lower() for p in ps[1:])


def test_html_output_escapes_source_text():
    b = {"status": "ok", "title": "<script>x</script>", "date": "2026-01-01",
         "summary": [{"text": "a <b>bold</b> claim", "refs": [1]}], "sections": [], "key_figures": [], "gaps": [],
         "sources": [{"n": 1, "title": "t\"><img src=x onerror=alert(1)>", "url": "https://x.org", "publisher": "x",
                      "published": "", "accessed": "2026-01-01"}],
         "audit": {"claims_kept": 1, "claims_drafted": 1, "removed": [], "sources_found": 1}}
    html = to_html(b, standalone=True)
    assert "<script>x" not in html and "<img src=x" not in html
    assert "[1]" in to_markdown(b)


def test_indicator_list_is_closed():
    assert sources.world_bank("NOT.A.REAL.CODE", "India") is None


def test_coverage_warning_only_for_topic_words_really_missing():
    from brief.brief import uncovered_terms
    src = [sources.Source("S1", "web", "t", "https://x.org", "x", "Japan has an aging population and low fertility.")]
    assert uncovered_terms("Ageing population of Japan", ["ageing population"], src) == []   # spelling variant
    assert uncovered_terms("Ageing population of Japan", ["Energiewende"], src) == []        # not in the topic
    assert uncovered_terms("Zyntrax cathodes in Japan", ["Zyntrax"], src) == ["Zyntrax"]
