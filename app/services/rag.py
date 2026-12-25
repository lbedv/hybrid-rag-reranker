import logging
import re
from collections.abc import Callable
from typing import Literal

from openai import OpenAI

from app.core.config import settings
from app.schemas.rag import RagResponse, RagSource
from app.schemas.search import SearchResponse
from app.services.tracing import record_token_usage, tracing

logger = logging.getLogger(__name__)

INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
UNCITED_ANSWER = "UNCITED_ANSWER"
RECENCY_SEVERITY_INTENT = "recency_severity"
GENERAL_INTENT = "general"
AgentIntent = Literal["general", "recency_severity"]
INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I couldn't find enough information in the retrieved incidents to answer "
    "this question."
)
UNCITED_ANSWER_MESSAGE = (
    "I couldn't provide a verifiably cited answer. Please consult the retrieved "
    "sources below."
)
BeforeLLMCall = Callable[[], None]
_METADATA_INTENT_TERMS = re.compile(
    r"\b(latest|newest|recent|most recent|current|today|yesterday|"
    r"critical|criticality|severity|severe|urgent|highest|priority)\b",
    re.IGNORECASE,
)
_QUESTION_FILLER_TERMS = {
    "a",
    "an",
    "are",
    "did",
    "do",
    "does",
    "for",
    "happen",
    "happened",
    "is",
    "it",
    "me",
    "of",
    "on",
    "please",
    "the",
    "there",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
}


class CompletionService:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        raw_key = api_key if api_key is not None else settings.OPENAI_API_KEY
        placeholder = "your_openai_api_key_here"
        stripped_key = raw_key.strip() if raw_key else None
        self.api_key = stripped_key if stripped_key and stripped_key != placeholder else None
        self.model = model or settings.COMPLETION_MODEL
        base_url = settings.OPENAI_BASE_URL
        if base_url is not None:
            base_url = base_url.strip() or None
        self._client: OpenAI | None = (
            OpenAI(
                api_key=self.api_key,
                base_url=base_url,
            )
            if self.api_key
            else None
        )

    @property
    def is_live(self) -> bool:
        return self._client is not None

    def classify_intent(
        self,
        query: str,
        *,
        before_llm_call: BeforeLLMCall | None = None,
    ) -> AgentIntent:
        if self._client is None:
            return (
                RECENCY_SEVERITY_INTENT
                if _METADATA_INTENT_TERMS.search(query)
                else GENERAL_INTENT
            )

        if before_llm_call is not None:
            before_llm_call()
        messages = [
            {
                "role": "system",
                "content": (
                    "Classify whether the question explicitly asks about "
                    "recency or incident severity. Reply with exactly "
                    "'recency_severity' or 'general'."
                ),
            },
            {"role": "user", "content": query},
        ]
        with tracing.observation(
            "classify-intent",
            as_type="generation",
            model=self.model,
            input=messages,
        ) as generation:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
                max_tokens=10,
            )
            generation.update(output=response.choices[0].message.content)
            record_token_usage(generation, response)
        intent = response.choices[0].message.content
        if not intent:
            raise RuntimeError("LLM returned an invalid intent classification")
        normalized_intent = intent.strip()
        if normalized_intent == GENERAL_INTENT:
            return GENERAL_INTENT
        if normalized_intent == RECENCY_SEVERITY_INTENT:
            return RECENCY_SEVERITY_INTENT
        raise RuntimeError("LLM returned an invalid intent classification")

    def rewrite_query(
        self,
        original_query: str,
        previous_search_query: str,
        *,
        before_llm_call: BeforeLLMCall | None = None,
    ) -> str:
        if self._client is None:
            terms = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", original_query)
            focused_terms = [
                term
                for term in terms
                if term.casefold() not in _QUESTION_FILLER_TERMS
            ]
            rewritten = " ".join(focused_terms)
            if rewritten.casefold() == previous_search_query.casefold():
                rewritten = f"{rewritten} incident".strip()
            if len(rewritten) > 500:
                rewritten = original_query
            return rewritten or original_query

        if before_llm_call is not None:
            before_llm_call()
        messages = [
            {
                "role": "system",
                "content": (
                    "Rewrite the search query for retrieving incident "
                    "records. Preserve concrete entities and constraints. "
                    "Return only a concise search query, not an answer."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Original question: {original_query}\n"
                    f"Previous search query: {previous_search_query}"
                ),
            },
        ]
        with tracing.observation(
            "rewrite-query",
            as_type="generation",
            model=self.model,
            input=messages,
        ) as generation:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
                max_tokens=100,
            )
            generation.update(output=response.choices[0].message.content)
            record_token_usage(generation, response)
        rewritten = response.choices[0].message.content
        if not rewritten or not rewritten.strip():
            raise RuntimeError("LLM returned an empty rewritten query")
        rewritten = rewritten.strip()
        if len(rewritten) > 500:
            raise RuntimeError("LLM returned a rewritten query longer than 500 characters")
        return rewritten

    def complete(
        self,
        query: str,
        search_response: SearchResponse,
        *,
        before_llm_call: BeforeLLMCall | None = None,
    ) -> str:
        if not search_response.results:
            return "I could not find any relevant incidents to answer this question."

        context = "\n\n".join(
            f"[{index}] {item.title}\nCategory: {item.category}\n"
            f"Region: {item.region or 'not specified'}\n"
            f"Severity: {item.severity_level}\n"
            f"Occurred at: {item.occurred_at.isoformat()}\n"
            f"Content: {item.content}"
            for index, item in enumerate(search_response.results, start=1)
        )

        if self._client is None:
            first = search_response.results[0]
            return (
                f"Based on the retrieved incidents, [1] {first.title} is the strongest "
                f"match for {query!r}. {first.content}"
            )

        prompt = (
            "Answer the user's question using only the retrieved incident context below.\n"
            "Cite every factual claim with the matching source number in brackets, for example [1].\n"
            "Use a separate bracket pair for each source, such as [1] [2].\n"
            f"If the context does not contain enough evidence, reply exactly "
            f"{INSUFFICIENT_EVIDENCE} with no citation or other text.\n"
            "Do not invent incidents, dates, categories, regions, or outcomes.\n\n"
            f"Retrieved context:\n{context}\n\n"
            f"Question: {query}"
        )

        if before_llm_call is not None:
            before_llm_call()
        messages = [
            {
                "role": "system",
                "content": "You are a grounded incident-response assistant.",
            },
            {"role": "user", "content": prompt},
        ]
        with tracing.observation(
            "generate-answer",
            as_type="generation",
            model=self.model,
            input=messages,
        ) as generation:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
                max_tokens=500,
            )
            generation.update(output=response.choices[0].message.content)
            record_token_usage(generation, response)
        answer = response.choices[0].message.content
        if not answer or not answer.strip():
            raise RuntimeError("LLM returned an empty response")
        answer = answer.strip()

        if answer == INSUFFICIENT_EVIDENCE:
            return answer

        citation_groups = re.findall(
            r"\[(\d+(?:\s*,\s*\d+)*)\]",
            answer,
        )
        citation_numbers = {
            int(number.strip())
            for group in citation_groups
            for number in group.split(",")
        }
        valid_numbers = set(range(1, len(search_response.results) + 1))
        if not citation_numbers:
            logger.warning(
                "LLM response omitted source citations; returning an abstention"
            )
            return UNCITED_ANSWER
        invalid_citations = citation_numbers - valid_numbers
        if invalid_citations:
            raise RuntimeError(
                f"LLM returned invalid source citations: {sorted(invalid_citations)}"
            )

        return answer


completion_service = CompletionService()


def generate_rag_response(
    query: str,
    mode: str,
    search_response: SearchResponse,
    service: CompletionService = completion_service,
    *,
    before_llm_call: BeforeLLMCall | None = None,
) -> RagResponse:
    answer = service.complete(
        query,
        search_response,
        before_llm_call=before_llm_call,
    )
    if answer == INSUFFICIENT_EVIDENCE:
        answer = INSUFFICIENT_EVIDENCE_MESSAGE
    elif answer == UNCITED_ANSWER:
        answer = UNCITED_ANSWER_MESSAGE

    sources = [
        RagSource(
            citation=index,
            id=str(item.id),
            title=item.title,
            content=item.content,
            category=item.category,
            region=item.region,
            severity_level=item.severity_level,
            occurred_at=item.occurred_at,
        )
        for index, item in enumerate(search_response.results, start=1)
    ]
    return RagResponse(
        query=query,
        answer=answer,
        mode=mode,
        sources=sources,
    )
