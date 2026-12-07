"""Dedicated PydanticAI agents — one per LLM task.

Each agent owns its system prompt and a typed Pydantic output model; it is
model-agnostic and receives the model chosen in the UI at run time (see
:func:`conflens.llm.make_model` / :func:`conflens.llm.run_agent`).

==========================  =====================================================
Agent                       Task
==========================  =====================================================
``classification_agent``    Judge whether each paper is about the theme.
``topic_discovery_agent``   Derive a sub-topic taxonomy from the relevant papers.
``topic_assignment_agent``  Assign each paper to one or two of those topics.
``topic_summary_agent``     Describe a topic and extract its common findings.
==========================  =====================================================
"""

from __future__ import annotations

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from .llm import AGENT_RETRIES


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
class PaperJudgement(BaseModel):
    index: int = Field(description="The paper's index exactly as given in the prompt.")
    relevant: bool = Field(description="Whether the paper's core contribution is about the theme.")
    confidence: float = Field(description="Confidence in the judgement, in [0, 1].")
    reason: str = Field(description="One-sentence justification.")


class Classification(BaseModel):
    results: list[PaperJudgement]


CLASSIFICATION_SYSTEM = (
    "You are an expert research librarian for NLP and machine-learning venues. "
    "You decide whether each paper is genuinely about a given theme. Judge by the "
    "paper's actual contribution, not incidental keyword matches. Be precise: a paper "
    "that merely mentions the theme in passing is NOT relevant; a paper whose core "
    "contribution advances the theme IS relevant."
)

classification_agent: Agent[None, Classification] = Agent(
    output_type=Classification,
    system_prompt=CLASSIFICATION_SYSTEM,
    retries=AGENT_RETRIES,
    name="classification",
)


# ---------------------------------------------------------------------------
# Topic discovery
# ---------------------------------------------------------------------------
class TopicDraft(BaseModel):
    name: str = Field(description="Short, descriptive, conference-track-style topic name.")
    description: str = Field(description="One-sentence description of the topic.")


class TopicTaxonomy(BaseModel):
    topics: list[TopicDraft]


TOPIC_DISCOVERY_SYSTEM = (
    "You are a research analyst building a topic taxonomy. Given a set of papers that "
    "all relate to one broad theme, identify the most salient, distinct sub-topics. "
    "Topics must be specific enough to be useful and broad enough to group several "
    "papers. Avoid overlap; prefer descriptive, conference-track-style names."
)

topic_discovery_agent: Agent[None, TopicTaxonomy] = Agent(
    output_type=TopicTaxonomy,
    system_prompt=TOPIC_DISCOVERY_SYSTEM,
    retries=AGENT_RETRIES,
    name="topic-discovery",
)


# ---------------------------------------------------------------------------
# Topic assignment
# ---------------------------------------------------------------------------
class TopicAssignment(BaseModel):
    index: int = Field(description="The paper's index exactly as given in the prompt.")
    topic_ids: list[int] = Field(description="One or two topic ids, best-fitting first.")


class TopicAssignments(BaseModel):
    assignments: list[TopicAssignment]


TOPIC_ASSIGNMENT_SYSTEM = (
    "You assign each paper to the topic(s) it fits from a fixed list. Pick the single "
    "best-fitting topic (the primary) by the paper's core contribution. Add a SECOND "
    "topic only if the paper substantially contributes to it as well — most papers get "
    "one topic. Return `topic_ids` (one or two topic ids), best-fitting first."
)

topic_assignment_agent: Agent[None, TopicAssignments] = Agent(
    output_type=TopicAssignments,
    system_prompt=TOPIC_ASSIGNMENT_SYSTEM,
    retries=AGENT_RETRIES,
    name="topic-assignment",
)


# ---------------------------------------------------------------------------
# Per-topic synthesis
# ---------------------------------------------------------------------------
class TopicSummary(BaseModel):
    description: str = Field(description="1–2 sentences on what the papers are collectively about.")
    findings: list[str] = Field(description="5–10 main findings common across the papers.")


TOPIC_SUMMARY_SYSTEM = (
    "You are a research analyst synthesising a cluster of related papers. Write a "
    "short description of what the cluster is collectively about, then extract the "
    "MAIN FINDINGS that are COMMON across the papers — shared methods, recurring "
    "results, consensus positions, common problems or approaches. Focus on what "
    "recurs across multiple papers, NOT points specific to a single paper. Each "
    "finding must be a single, self-contained sentence."
)

topic_summary_agent: Agent[None, TopicSummary] = Agent(
    output_type=TopicSummary,
    system_prompt=TOPIC_SUMMARY_SYSTEM,
    retries=AGENT_RETRIES,
    name="topic-summary",
)
