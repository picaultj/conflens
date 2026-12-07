from conflens.scraper import AnthologyScraper

# Minified, unquoted-attribute HTML in the ACL Anthology's style.
LISTING = (
    '<span class=d-block><strong>'
    '<a class=align-middle href=/2024.acl-long.0/>Front Matter</a></strong></span>'
    '<span class=d-block><strong>'
    '<a class=align-middle href=/2024.acl-long.1/>'
    'Quantized Side <span class=acl-fixed-case>Tuning</span></a></strong></span>'
    '<span class=d-block><strong>'
    '<a class=align-middle href=/2024.acl-long.2/>Another &amp; Paper</a></strong></span>'
)

PAPER_PAGE = (
    '<meta content="Zhengxin Zhang" name=citation_author>'
    '<meta content="Dan Zhao" name=citation_author>'
    '<div class="card-body acl-abstract"><h5 class=card-title>Abstract</h5>'
    '<span>Finetuning large language models is effective.</span></div>'
)


def test_parse_listing_skips_frontmatter_and_cleans_titles(tmp_path):
    s = AnthologyScraper(cache_dir=str(tmp_path))
    papers = s.parse_listing(LISTING)
    ids = [p.paper_id for p in papers]
    assert ids == ["2024.acl-long.1", "2024.acl-long.2"]  # .0 front-matter dropped
    assert papers[0].title == "Quantized Side Tuning"       # nested span stripped
    assert papers[1].title == "Another & Paper"             # entity unescaped
    assert papers[0].pdf_url.endswith("/2024.acl-long.1.pdf")
    assert papers[0].url.endswith("/2024.acl-long.1/")


def test_parse_listing_can_include_frontmatter(tmp_path):
    s = AnthologyScraper(cache_dir=str(tmp_path))
    ids = [p.paper_id for p in s.parse_listing(LISTING, include_frontmatter=True)]
    assert "2024.acl-long.0" in ids


def test_parse_detail_extracts_abstract_and_authors():
    abstract, authors = AnthologyScraper.parse_detail(PAPER_PAGE)
    assert abstract == "Finetuning large language models is effective."
    assert authors == ["Zhengxin Zhang", "Dan Zhao"]


# Current Anthology markup: abstract in <div class=acl-markup-paragraphs><p>…</p>.
PAPER_PAGE_PARAGRAPHS = (
    '<meta content="Jaap Jumelet" name=citation_author>'
    '<div class="card-body acl-abstract"><h5 class=card-title>Abstract</h5>'
    '<div class=acl-markup-paragraphs><p>First paragraph.</p><p>Second <i>one</i>.</p>'
    "</div></div>"
)

# Pre-2020 event pages use "K19-1001"-style IDs; workshops use 2-digit volumes.
OLD_LISTING = (
    "<a href=/K19-1000/>Proceedings of CoNLL</a>"
    "<a href=/K19-1001/>Analysing Neural Language Models</a>"
    "<a href=/K19-1100/>The Hundredth Paper</a>"
    "<a href=/W19-4300/>Workshop Front Matter</a>"
    "<a href=/W19-4301/>A Workshop Paper</a>"
    "<a href=/volumes/K19-1/>Volume link (ignored)</a>"
)


def test_parse_detail_reads_current_paragraph_markup():
    abstract, authors = AnthologyScraper.parse_detail(PAPER_PAGE_PARAGRAPHS)
    assert abstract == "First paragraph. Second one."
    assert authors == ["Jaap Jumelet"]


def test_parse_listing_old_style_ids(tmp_path):
    s = AnthologyScraper(cache_dir=str(tmp_path))
    papers = s.parse_listing(OLD_LISTING)
    assert [p.paper_id for p in papers] == ["K19-1001", "K19-1100", "W19-4301"]
    assert papers[0].url.endswith("/K19-1001/")
    assert papers[0].pdf_url.endswith("/K19-1001.pdf")
    all_ids = [p.paper_id for p in s.parse_listing(OLD_LISTING, include_frontmatter=True)]
    assert "K19-1000" in all_ids and "W19-4300" in all_ids


def test_stale_empty_abstract_cache_is_refetched(tmp_path, monkeypatch):
    import json

    from conflens.models import Paper

    s = AnthologyScraper(cache_dir=str(tmp_path))
    p = Paper("2024.acl-long.1", "t", "https://aclanthology.org/2024.acl-long.1/", "")
    # Entry written by the old parser, which missed the paragraph markup.
    with open(s._abstract_cache_path(p.paper_id), "w") as fh:
        json.dump({"abstract": "", "authors": ["Old"]}, fh)
    calls = []
    monkeypatch.setattr(s, "_get", lambda url: calls.append(url) or PAPER_PAGE_PARAGRAPHS)

    s._fetch_detail(p)
    assert calls and p.abstract == "First paragraph. Second one."

    # The refreshed entry is versioned: a genuinely empty abstract now sticks.
    q = Paper("2024.acl-long.2", "t", "https://aclanthology.org/2024.acl-long.2/", "")
    monkeypatch.setattr(s, "_get", lambda url: calls.append(url) or "<html>no abstract</html>")
    s._fetch_detail(q)
    n = len(calls)
    s._fetch_detail(Paper("2024.acl-long.2", "t", q.url, ""))
    assert len(calls) == n  # served from cache, not refetched
