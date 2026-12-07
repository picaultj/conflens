import os

import pytest

from conflens import sources
from conflens.sources import SOURCES, PMLRSource, _latex_to_text, make_source

# Shape of a real proceedings.mlr.press/vNNN/assets/bib/bibliography.bib file.
BIB = r"""@Proceedings{ICML2025,
  title =     {Proceedings of the 42nd International Conference on Machine Learning},
  volume =    267
}



@InProceedings{pmlr-v267-a-mancisidor25a,
  title = 	 {Aggregation of Dependent {Expert} Distributions in {VAE}s},
  author =       {A. Mancisidor, Rogelio and Jenssen, Robert and Mitrovi\'{c}, Slobodan},
  booktitle = 	 {Proceedings of the 42nd International Conference on Machine Learning},
  pages = 	 {1--26},
  year = 	 {2025},
  volume = 	 {267},
  pdf = 	 {https://raw.githubusercontent.com/mlresearch/v267/main/assets/a-mancisidor25a/a-mancisidor25a.pdf},
  url = 	 {https://proceedings.mlr.press/v267/a-mancisidor25a.html},
  abstract = 	 {We propose <em>consensus of dependent experts</em> (CoDE).</p><p>It works.}
}

@InProceedings{pmlr-v267-abella25a,
  title = 	 {Breaking the $n^{1.5}$ Barrier: Can Learning from $D$ Tasks Generalize? A 68$\times$ Speed-up in $\ell_p$},
  author =       {Abella, \'{A}lvaro Rodr\'{\i}guez and Silvestre, Jo\~{a}o Pedro and Ajroldi, Niccol\`{o} and others},
  pdf = 	 {https://example.org/b.pdf},
  url = 	 {https://proceedings.mlr.press/v267/abella25a.html},
  abstract = 	 {Runs in $O(n\\, \\log n)$ time for $\epsilon$-accuracy.}
}

@InProceedings{pmlr-v267-haghtalab25a,
  title = 	 {Conference on Learning Theory 2025: Preface},
  author =       {Haghtalab, Nika and Moitra, Ankur}
}

@InProceedings{pmlr-v267-abella25a,
  title = 	 {Duplicate key is dropped},
  author =       {Someone, A.}
}
"""

INDEX = """
<ul>
  <li><a href="v306"><b>Volume 306</b></a> Proceedings of ICML 2026</li>
  <li><a href="v305"><b>Volume 305</b></a> Proceedings of CoRL 2025</li>
  <li><a href="v267"><b>Volume 267</b></a> Proceedings of ICML 2025</li>
  <li><a href="v258"><b>Volume 258</b></a> Proceedings of AISTATS 2025</li>
</ul>
"""


def test_parse_bib_extracts_full_records(tmp_path):
    papers = PMLRSource(cache_dir=str(tmp_path)).parse_bib(BIB)
    # @Proceedings record, the volume preface and the duplicate key are all skipped.
    assert [p.paper_id for p in papers] == ["pmlr-v267-a-mancisidor25a", "pmlr-v267-abella25a"]

    p0 = papers[0]
    assert p0.title == "Aggregation of Dependent Expert Distributions in VAEs"  # braces gone
    assert p0.authors == ["Rogelio A. Mancisidor", "Robert Jenssen", "Slobodan Mitrović"]
    assert p0.url == "https://proceedings.mlr.press/v267/a-mancisidor25a.html"
    assert p0.pdf_url.endswith("a-mancisidor25a.pdf")
    assert p0.abstract == "We propose consensus of dependent experts (CoDE). It works."

    p1 = papers[1]
    assert p1.title == (
        "Breaking the n^1.5 Barrier: Can Learning from D Tasks Generalize? "
        "A 68× Speed-up in ℓ_p"
    )
    assert p1.authors == ["Álvaro Rodríguez Abella", "João Pedro Silvestre", "Niccolò Ajroldi"]
    assert p1.abstract == "Runs in O(n log n) time for ε-accuracy."


@pytest.mark.parametrize(
    "raw, text",
    [
        (r"G\"{o}del and Erd\H{o}s", "Gödel and Erdős"),
        (r"\v{C}ech \c{c}a \l{}ukasz \o{}", "Čech ça łukasz ø"),
        (r"\mathcal{V}ista\mathcal{DPO}", "VistaDPO"),
        (r"Tom \& Jerry 50\%", "Tom & Jerry 50%"),
    ],
)
def test_latex_to_text(raw, text):
    assert _latex_to_text(raw) == text


def test_volume_resolution(tmp_path, monkeypatch):
    src = PMLRSource(cache_dir=str(tmp_path))
    monkeypatch.setattr(src, "_index", lambda force_refresh=False: src.parse_index(INDEX))
    assert src.volume("ICML 2025") == "267"
    assert src.volume("  icml   2026 ") == "306"          # case/space-insensitive
    assert src.volume("v258") == "258"
    assert src.volume("258") == "258"
    assert src.volume("https://proceedings.mlr.press/v305/") == "305"
    assert src.resolve_url("ICML 2025") == "https://proceedings.mlr.press/v267/"
    with pytest.raises(RuntimeError, match="Could not find a PMLR volume"):
        src.volume("ICML 1999")
    with pytest.raises(RuntimeError):
        src.volume("ICML")  # ambiguous prefix → ask for a year


def test_list_papers_fetches_bib_once_then_caches(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, timeout=0, headers=None):
        calls.append(url)
        return BIB

    monkeypatch.setattr(sources, "_robust_get", fake_get)
    src = PMLRSource(cache_dir=str(tmp_path))
    papers = src.list_papers("v267")
    assert calls == ["https://proceedings.mlr.press/v267/assets/bib/bibliography.bib"]
    assert len(papers) == 2
    again = src.list_papers("v267")
    assert len(calls) == 1 and [p.paper_id for p in again] == [p.paper_id for p in papers]


def test_list_papers_empty_volume_raises_and_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "_robust_get", lambda *a, **k: "<html>nothing</html>")
    src = PMLRSource(cache_dir=str(tmp_path))
    with pytest.raises(RuntimeError, match="no papers"):
        src.list_papers("v999")
    assert not os.path.exists(src._cache_path("999"))


@pytest.mark.parametrize(
    "key, venue", [("icml", "ICML"), ("aistats", "AISTATS"), ("colt", "COLT"),
                   ("uai", "UAI"), ("corl", "CoRL")],
)
def test_pmlr_venues_registered_and_routed(key, venue, tmp_path):
    entry = SOURCES[key]
    for field in ("label", "base", "target", "base_label", "target_label"):
        assert entry.get(field), f"{key}: missing {field}"
    assert entry["target"].startswith(venue + " 20")
    assert "auth_fields" not in entry
    assert isinstance(make_source(key, entry["base"], cache_dir=str(tmp_path)), PMLRSource)
