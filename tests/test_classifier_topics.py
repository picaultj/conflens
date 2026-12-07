import re

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from conflens import classifier, topics
from conflens.models import Paper
from conflens.pipeline import AnalysisCancelled


class FakeLLM(FunctionModel):
    """Offline PydanticAI model that answers every dedicated agent.

    Dispatches on the requesting agent's output schema and counts model calls,
    so tests can assert on cache hits.
    """

    def __init__(self):
        self.calls = 0
        super().__init__(self._respond)

    def _respond(self, messages, info: AgentInfo) -> ModelResponse:
        self.calls += 1
        user = messages[-1].parts[-1].content
        tool = info.output_tools[0]
        data = self._answer(tool.parameters_json_schema["properties"], user)
        return ModelResponse(parts=[ToolCallPart(tool.name, data)])

    @staticmethod
    def _answer(props, user):
        if "results" in props:  # classification
            idxs = [int(x) for x in re.findall(r"\[(\d+)\] Title", user)]
            return {"results": [
                {"index": i, "relevant": i % 2 == 0, "confidence": 0.9, "reason": "r"}
                for i in idxs
            ]}
        if "topics" in props:  # topic discovery
            return {"topics": [{"name": "T0", "description": "d0"},
                               {"name": "T1", "description": "d1"}]}
        if "assignments" in props:  # topic assignment (multi-topic)
            idxs = [int(x) for x in re.findall(r"\[(\d+)\]", user) if x.isdigit()]
            # index 0 spans both topics; the rest get a single topic.
            return {"assignments": [
                {"index": i, "topic_ids": [0, 1] if i == 0 else [i % 2]} for i in idxs
            ]}
        if "findings" in props:  # per-topic summary
            return {"description": "desc", "findings": ["a", "b", "c"]}
        raise AssertionError("unexpected schema")


def _papers(n=6):
    return [
        Paper(paper_id=f"p{i}", title=f"T{i}", url="u", pdf_url="", abstract="abs")
        for i in range(n)
    ]


def test_classification_cache_hit_and_threshold(tmp_path):
    papers = _papers()
    fc = FakeLLM()
    rel = classifier.classify_papers(
        fc, "Theme", papers, min_confidence=0.5, cache_dir=str(tmp_path), cache_sig="s"
    )
    assert [p.paper_id for p in rel] == ["p0", "p2", "p4"]
    first_calls = fc.calls
    assert first_calls > 0

    # Re-run: full cache hit → no new LLM calls.
    fc2 = FakeLLM()
    rel2 = classifier.classify_papers(
        fc2, "Theme", _papers(), min_confidence=0.5, cache_dir=str(tmp_path), cache_sig="s"
    )
    assert fc2.calls == 0
    assert [p.paper_id for p in rel2] == ["p0", "p2", "p4"]

    # Higher threshold reuses cache (no calls) and filters everything out (conf 0.9<0.95? no).
    fc3 = FakeLLM()
    rel3 = classifier.classify_papers(
        fc3, "Theme", _papers(), min_confidence=0.95, cache_dir=str(tmp_path), cache_sig="s"
    )
    assert fc3.calls == 0
    assert rel3 == []  # 0.9 < 0.95


def test_classification_new_theme_recomputes(tmp_path):
    fc = FakeLLM()
    classifier.classify_papers(fc, "A", _papers(), cache_dir=str(tmp_path), cache_sig="s")
    fc2 = FakeLLM()
    classifier.classify_papers(fc2, "B", _papers(), cache_dir=str(tmp_path), cache_sig="s")
    assert fc2.calls > 0  # different theme → cache miss


def test_classification_cancel():
    papers = _papers(50)
    n = {"c": 0}

    def cancel():
        n["c"] += 1
        if n["c"] >= 2:
            raise AnalysisCancelled()

    with pytest.raises(AnalysisCancelled):
        classifier.classify_papers(FakeLLM(), "X", papers, cancel=cancel)


def test_topic_modelling_and_summary(tmp_path):
    papers = _papers(4)
    fc = FakeLLM()
    tops = topics.model_topics_llm(fc, "Theme", papers, n_topics=2)
    # paper 0 is in two topics, so total assignments exceed paper count
    assert sum(t.count for t in tops) == len(papers) + 1
    assert all(p.topic_id is not None for p in papers)
    p0 = next(p for p in papers if p.paper_id == "p0")
    assert len(p0.topic_ids) == 2  # multi-topic assignment preserved

    fc2 = FakeLLM()
    topics.summarize_topics(fc2, "Theme", tops, papers, cache_dir=str(tmp_path), cache_sig="s")
    assert all(t.findings for t in tops)
    calls_after_first = fc2.calls

    # Re-run summary with same membership → cache hit.
    fc3 = FakeLLM()
    topics.summarize_topics(fc3, "Theme", tops, papers, cache_dir=str(tmp_path), cache_sig="s")
    assert fc3.calls == 0
    assert calls_after_first > 0
