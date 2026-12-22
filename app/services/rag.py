import re

from openai import OpenAI

from app.core.config import settings
from app.schemas.rag import RagResponse, RagSource
from app.schemas.search import SearchResponse

INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I couldn't find enough information in the retrieved incidents to answer "
    "this question."
)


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

    def complete(self, query: str, search_response: SearchResponse) -> str:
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
            f"If the context does not contain enough evidence, reply exactly "
            f"{INSUFFICIENT_EVIDENCE} with no citation or other text.\n"
            "Do not invent incidents, dates, categories, regions, or outcomes.\n\n"
            f"Retrieved context:\n{context}\n\n"
            f"Question: {query}"
        )

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a grounded incident-response assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=500,
        )
        answer = response.choices[0].message.content
        if not answer or not answer.strip():
            raise RuntimeError("LLM returned an empty response")
        answer = answer.strip()

        if answer == INSUFFICIENT_EVIDENCE:
            return answer

        citation_numbers = {
            int(number)
            for number in re.findall(r"\[(\d+)\]", answer)
        }
        valid_numbers = set(range(1, len(search_response.results) + 1))
        if not citation_numbers:
            raise RuntimeError("LLM response does not contain any source citations")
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
) -> RagResponse:
    answer = service.complete(query, search_response)
    if answer == INSUFFICIENT_EVIDENCE:
        answer = INSUFFICIENT_EVIDENCE_MESSAGE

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
