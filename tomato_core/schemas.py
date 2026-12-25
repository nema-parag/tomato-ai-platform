from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field


class ToolFunctionDef(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)


class ToolDefinition(BaseModel):
    type: Literal["function"] = "function"
    function: ToolFunctionDef


class ToolCallFunction(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: Optional[Union[str, List[Dict[str, Any]]]] = None
    name: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None


class ResponseFormat(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["text", "json_object", "json_schema"] = "text"
    json_schema: Optional[Dict[str, Any]] = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: List[ChatMessage] = Field(min_length=1)
    temperature: Optional[float] = 0.0
    max_tokens: Optional[int] = 1024
    stream: bool = False
    tools: Optional[List[ToolDefinition]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    response_format: Optional[ResponseFormat] = None
    user: Optional[str] = None
    # Tomato optional extensions
    prompt_ref: Optional[str] = None
    prompt_variables: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: Optional[str] = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: UsageInfo


class EvalTeamCreateRequest(BaseModel):
    name: Optional[str] = None
    rpm: int = 60
    budget_inr: float = 500.0
    token_budget: int = 5_000_000
    routing_policy: Literal["cheapest", "fastest", "best_quality"] = "cheapest"
    blocked_topics: List[str] = Field(default_factory=list)
    cache_threshold: Optional[float] = None
    cache_ttl_sec: Optional[int] = None


class PromptCreateRequest(BaseModel):
    team_id: str
    slug: str
    template: str
    variables: List[str] = Field(default_factory=list)
    alias: Optional[str] = None


class PromptPromoteRequest(BaseModel):
    alias: str = "prod"
    version: int


class EvalDatasetCreateRequest(BaseModel):
    team_id: str
    name: str
    items: List[Dict[str, Any]]


class EvalRunCreateRequest(BaseModel):
    team_id: str
    dataset_id: str
    prompt_slug: str
    versions: List[int] = Field(default_factory=lambda: [1, 2])
    models: List[str] = Field(default_factory=lambda: ["gemini:gemini-3.5-flash-lite", "openai:gpt-4o-mini"])
