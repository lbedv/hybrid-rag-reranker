from collections.abc import Callable
from dataclasses import dataclass
import logging
from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from app.schemas.rag import (
    RagAgentRequest,
    RagResponse,
)
from app.schemas.search import SearchRequest, SearchResponse
from app.services.rag import (
    AgentIntent,
    GENERAL_INTENT,
    INSUFFICIENT_EVIDENCE_MESSAGE,
    BeforeLLMCall,
    CompletionService,
    RECENCY_SEVERITY_INTENT,
    completion_service,
    generate_rag_response,
)
from app.services.retriever import retrieve
from app.services.tracing import tracing


logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    request: RagAgentRequest
    original_query: str
    search_query: str
    retry_used: bool
    classification_fallback: bool
    intent: NotRequired[AgentIntent]
    search_response: NotRequired[SearchResponse]
    rag_response: NotRequired[RagResponse]


@dataclass(frozen=True)
class AgentExecution:
    response: RagResponse
    intent: AgentIntent
    retry_used: bool
    classification_fallback: bool


def run_rag_agent(
    db: Session,
    request: RagAgentRequest,
    *,
    service: CompletionService = completion_service,
    retrieve_fn: Callable[[Session, SearchRequest], SearchResponse] = retrieve,
    before_llm_call: BeforeLLMCall | None = None,
) -> AgentExecution:
    def classify(
        state: AgentState,
    ) -> dict[str, AgentIntent | bool]:
        try:
            with tracing.observation(
                "classify",
                input={"query": state["original_query"]},
            ) as span:
                intent = service.classify_intent(
                    state["original_query"],
                    before_llm_call=before_llm_call,
                )
                if intent not in {GENERAL_INTENT, RECENCY_SEVERITY_INTENT}:
                    raise RuntimeError(
                        "Intent classifier returned an unsupported intent"
                    )
                span.update(output={"intent": intent}, metadata={"intent": intent})
            return {"intent": intent, "classification_fallback": False}
        except Exception:
            logger.exception(
                "RAG agent intent classification failed; falling back to hybrid"
            )
            return {
                "intent": GENERAL_INTENT,
                "classification_fallback": True,
            }

    def retrieve_documents(state: AgentState) -> dict[str, SearchResponse]:
        agent_request = state["request"]
        intent = state.get("intent")
        if intent is None:
            raise RuntimeError("Cannot retrieve before classifying intent")
        mode = (
            "hybrid+rerank"
            if intent == RECENCY_SEVERITY_INTENT
            else "hybrid"
        )
        search_request = SearchRequest(
            query=state["search_query"],
            top_k=agent_request.top_k,
            mode=mode,
            category=agent_request.category,
            region=agent_request.region,
            weights=agent_request.weights,
            half_life_days=agent_request.half_life_days,
            now=agent_request.now,
        )
        with tracing.observation(
            "retrieve",
            input=search_request.model_dump(mode="json"),
        ) as span:
            search_response = retrieve_fn(db, search_request)
            span.update(
                output=search_response.model_dump(mode="json"),
                metadata={
                    "mode": search_response.mode,
                    "result_count": len(search_response.results),
                },
            )
        return {"search_response": search_response}

    def generate(state: AgentState) -> dict[str, RagResponse]:
        search_response = state.get("search_response")
        if search_response is None:
            raise RuntimeError("Cannot generate without retrieved documents")
        with tracing.observation(
            "generate",
            input={
                "query": state["original_query"],
                "sources": search_response.model_dump(mode="json")["results"],
            },
        ) as span:
            rag_response = generate_rag_response(
                query=state["original_query"],
                mode=search_response.mode,
                search_response=search_response,
                service=service,
                before_llm_call=before_llm_call,
            )
            span.update(
                output=rag_response.model_dump(mode="json"),
                metadata={"source_count": len(rag_response.sources)},
            )
        return {"rag_response": rag_response}

    def should_retry(state: AgentState) -> str:
        response = state.get("rag_response")
        if response is None:
            raise RuntimeError("Cannot select retry branch without a response")
        if (
            not state["retry_used"]
            and response.answer == INSUFFICIENT_EVIDENCE_MESSAGE
        ):
            return "retry"
        return "finish"

    def rewrite(state: AgentState) -> dict[str, str | bool]:
        with tracing.observation(
            "rewrite",
            input={
                "original_question": state["original_query"],
                "previous_search_query": state["search_query"],
            },
        ) as span:
            rewritten_query = service.rewrite_query(
                state["original_query"],
                state["search_query"],
                before_llm_call=before_llm_call,
            )
            if not rewritten_query.strip():
                raise RuntimeError("Query rewriter returned an empty query")
            span.update(
                output={"rewritten_query": rewritten_query.strip()},
                metadata={"retry_used": True},
            )
        return {
            "search_query": rewritten_query.strip(),
            "retry_used": True,
        }

    workflow = StateGraph(AgentState)
    workflow.add_node("classify", classify)
    workflow.add_node("retrieve", retrieve_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("rewrite", rewrite)
    workflow.add_edge(START, "classify")
    workflow.add_edge("classify", "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_conditional_edges(
        "generate",
        should_retry,
        {"retry": "rewrite", "finish": END},
    )
    workflow.add_edge("rewrite", "retrieve")

    result = workflow.compile().invoke(
        {
            "request": request,
            "original_query": request.query,
            "search_query": request.query,
            "retry_used": False,
            "classification_fallback": False,
        }
    )
    response = result.get("rag_response")
    intent = result.get("intent")
    if response is None or intent is None:
        raise RuntimeError("RAG agent graph completed without a final response")
    return AgentExecution(
        response=response,
        intent=intent,
        retry_used=result["retry_used"],
        classification_fallback=result["classification_fallback"],
    )
