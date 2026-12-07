import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.test import TestModel

from conflens import agents, llm


# -- model factory ------------------------------------------------------------ #
def test_make_model_anthropic():
    m = llm.make_model("anthropic", "claude-opus-4-8", api_key="k")
    assert isinstance(m, AnthropicModel)
    assert m.model_name == "claude-opus-4-8"


def test_make_model_openai_compatible_base_url():
    m = llm.make_model("openai", "gpt-5.4", api_key="k", base_url="https://proxy.example/v1")
    assert isinstance(m, OpenAIChatModel)
    assert m.model_name == "gpt-5.4"
    assert str(m.client.base_url).startswith("https://proxy.example/v1")


def test_make_model_litellm():
    m = llm.make_model("litellm", "openai/gpt-4o", api_key="k", base_url="https://litellm.example")
    assert isinstance(m, OpenAIChatModel)
    assert m.model_name == "openai/gpt-4o"
    assert str(m.client.base_url).startswith("https://litellm.example")


def test_make_model_strips_blank_inputs():
    m = llm.make_model("openai", "  gpt-5.4  ", api_key="  k ", base_url="   ")
    assert m.model_name == "gpt-5.4"


def test_make_model_rejects_unknown_provider_and_empty_model():
    with pytest.raises(llm.LLMError):
        llm.make_model("nope", "m", api_key="k")
    with pytest.raises(llm.LLMError):
        llm.make_model("openai", "  ", api_key="k")


def test_catalogue_consistent():
    for p in llm.PROVIDERS:
        assert llm.DEFAULT_MODELS[p]
        assert llm.MODEL_SUGGESTIONS[p]


def test_env_key_for(monkeypatch):
    monkeypatch.delenv("LITELLM_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "oa")
    assert llm.env_key_for("openai") == "oa"
    assert llm.env_key_for("litellm") == "oa"  # falls back to the OpenAI key
    monkeypatch.setenv("LITELLM_API_KEY", "ll")
    assert llm.env_key_for("litellm") == "ll"
    assert llm.env_key_for("unknown") is None


# -- dedicated agents ----------------------------------------------------------- #
@pytest.mark.parametrize(
    "agent, output_type",
    [
        (agents.classification_agent, agents.Classification),
        (agents.topic_discovery_agent, agents.TopicTaxonomy),
        (agents.topic_assignment_agent, agents.TopicAssignments),
        (agents.topic_summary_agent, agents.TopicSummary),
    ],
)
def test_each_agent_returns_its_typed_output(agent, output_type):
    out = llm.run_agent(agent, "prompt", TestModel())
    assert isinstance(out, output_type)


def test_run_agent_retries_invalid_output_then_succeeds():
    calls = {"n": 0}

    def respond(messages, info):
        calls["n"] += 1
        name = info.output_tools[0].name
        if calls["n"] == 1:  # schema violation → PydanticAI re-prompts the model
            return ModelResponse(parts=[ToolCallPart(name, {"description": 3})])
        return ModelResponse(parts=[ToolCallPart(name, {"description": "d", "findings": ["f"]})])

    out = llm.run_agent(agents.topic_summary_agent, "p", FunctionModel(respond))
    assert out.findings == ["f"]
    assert calls["n"] == 2


def test_run_agent_wraps_failures_in_llm_error():
    def never_valid(messages, info):
        return ModelResponse(parts=[TextPart("no structured answer")])

    with pytest.raises(llm.LLMError, match="topic-summary"):
        llm.run_agent(agents.topic_summary_agent, "p", FunctionModel(never_valid))
