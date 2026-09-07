"""Read endpoints for the WooCommerce product Q&A widget.

  POST /api/wordpress/productqa/retrieve/product   — the on-page product, by post ID
  POST /api/wordpress/productqa/retrieve/content   — merchant FAQ grounding
  POST /api/wordpress/productqa/retrieve/answer    — one grounded answer

All three are license + domain guarded. None of them see a customer identity:
the plugin keeps its transcripts in WordPress and sends only the question and
the product it's about.

Why a separate product endpoint from Magento's: Magento looks products up by
SKU, which is safe there because SKU is mandatory. WooCommerce makes SKU
optional and plenty of real stores leave it blank, so the only identifier
guaranteed to exist is the post ID. Looking up by post ID also removes an
entire failure mode — two products sharing a SKU is a data problem in
WooCommerce, not an error.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from backend.app.services.database import get_db
from backend.app.services.embedder import embed_query
from backend.app.services.embedding_key_service import (
    resolve_embedding_key,
    resolve_embedding_model,
)
from backend.app.services.qdrant_service import (
    retrieve_content_by_entity_ids,
    search_content as qdrant_search_content,
)
from backend.app.services import usage_service, web_search_service
from backend.app.services.web_search_key_service import resolve_web_search_key
from backend.app.utils.llm_logger import log_llm_call
from backend.app.utils.stage_timer import StageTimer

from backend.app.wordpress.productqa.services.common import authorize_request, decrypt_llm_key
from backend.app.wordpress.productqa.services.prompts import build_answer_prompt, scrub_pii

logger = logging.getLogger(__name__)

router = APIRouter()

# WordPress has no store views. The field is carried through anyway because
# point ids and payload filters are shaped around it across every platform —
# dropping it here would make WordPress points the odd ones out for no gain.
DEFAULT_STORE_CODE = "default"


# ── Schemas ──────────────────────────────────────────────────────────────────


class ProductLookupRequest(BaseModel):
    license_key: Optional[str] = None
    # WordPress post ID. Accepts a single id or a list — the widget only ever
    # asks for one, but the list form costs nothing and makes the endpoint
    # usable for a future "compare" surface.
    product_id: Optional[str] = None
    product_ids: list[str] = Field(default_factory=list)
    store_code: str = DEFAULT_STORE_CODE

    @field_validator("product_id", mode="before")
    @classmethod
    def _coerce_id(cls, value):
        # WordPress will happily send an int; Qdrant payloads store entity_id
        # as a string, so normalise before the filter is built.
        if value in (None, "", [], {}):
            return None
        return str(value).strip()

    @field_validator("product_ids", mode="before")
    @classmethod
    def _coerce_ids(cls, value):
        if value in (None, "", [], {}):
            return []
        if isinstance(value, (str, int)):
            return [str(value).strip()]
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        return []

    def resolved_ids(self) -> list[str]:
        ids = list(self.product_ids)
        if self.product_id and self.product_id not in ids:
            ids.insert(0, self.product_id)
        return ids


class ContentRetrieveRequest(BaseModel):
    license_key: Optional[str] = None
    query: str
    content_types: list[str] = Field(default_factory=lambda: ["faq"])
    limit: int = 3
    store_code: str = DEFAULT_STORE_CODE
    hybrid: bool = False

    @field_validator("content_types", mode="before")
    @classmethod
    def _coerce_types(cls, value):
        if value in (None, "", [], {}):
            return ["faq"]
        if isinstance(value, str):
            return [s.strip() for s in value.split(",") if s.strip()]
        if isinstance(value, list):
            return [str(v) for v in value if v not in (None, "")]
        return ["faq"]


class AnswerRequest(BaseModel):
    license_key: Optional[str] = None
    query: str
    sources: list[dict] = Field(default_factory=list)
    instruction: Optional[str] = None
    contact: Optional[dict] = None
    store_code: str = DEFAULT_STORE_CODE
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    web_search: bool = False
    product_id: Optional[str] = None

    @field_validator("contact", mode="before")
    @classmethod
    def _coerce_contact(cls, value):
        return value if isinstance(value, dict) else None

    @field_validator("product_id", mode="before")
    @classmethod
    def _coerce_product_id(cls, value):
        if value in (None, "", [], {}):
            return None
        return str(value).strip()


class WebSearchPrimeRequest(BaseModel):
    license_key: Optional[str] = None
    product_id: str
    store_code: str = DEFAULT_STORE_CODE
    domains: list[str] = Field(default_factory=list)
    thin_only: bool = False

    @field_validator("product_id", mode="before")
    @classmethod
    def _coerce_product_id(cls, value):
        if value in (None, "", [], {}):
            return ""
        return str(value).strip()


# ── Product lookup ───────────────────────────────────────────────────────────


@router.post("/wordpress/productqa/retrieve/product")
def retrieve_product(
    req: ProductLookupRequest,
    request: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    db: Session = Depends(get_db),
):
    """Fetch indexed products by WordPress post ID.

    A filter-scroll, not a vector search: no embedding call, no similarity
    floor, no LLM. The widget already knows exactly which product the shopper
    is looking at, so ranking it against anything would only introduce a way
    to return the wrong one.

    Returns an empty list rather than a 404 when the product isn't indexed —
    "not synced yet" is a normal state right after install, and the plugin
    turns it into a friendly "can't pull details right now" rather than an
    error.
    """
    license_data = authorize_request(
        request=request, db=db,
        authorization=authorization, x_api_key=x_api_key,
        request_license=req.license_key,
    )

    ids = req.resolved_ids()
    if not ids:
        raise HTTPException(status_code=400, detail="product_id is required")

    hits = retrieve_content_by_entity_ids(
        client_id=license_data["client_id"],
        domain=license_data["domain"],
        entity_ids=ids,
        content_types=["product"],
        store_code=req.store_code or DEFAULT_STORE_CODE,
        limit=len(ids),
    )

    return {"results": hits, "count": len(hits), "mode": "product_id"}


# ── FAQ / content retrieval ──────────────────────────────────────────────────


@router.post("/wordpress/productqa/retrieve/content")
def retrieve_content(
    req: ContentRetrieveRequest,
    request: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    x_llm_api_key_encrypted: Optional[str] = Header(None, alias="X-LLM-API-Key-Encrypted"),
    x_embedding_api_key_encrypted: Optional[str] = Header(None, alias="X-Embedding-API-Key-Encrypted"),
    x_embedding_provider: Optional[str] = Header(None, alias="X-Embedding-Provider"),
    x_embedding_model: Optional[str] = Header(None, alias="X-Embedding-Model"),
    db: Session = Depends(get_db),
):
    """Semantic search over the merchant's FAQ entries.

    Unlike the product lookup this DOES embed — the shopper's question has to
    be matched against FAQ answers by meaning, since nobody asks "what is your
    returns policy" using the words the merchant used to write it.
    """
    license_data = authorize_request(
        request=request, db=db,
        authorization=authorization, x_api_key=x_api_key,
        request_license=req.license_key,
    )

    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query is required")

    timer = StageTimer("wp/retrieve/content", request)

    embedding_api_key = resolve_embedding_key(
        x_embedding_api_key_encrypted,
        x_llm_api_key_encrypted,
        license_data["license_key"],
    )
    embedding_model = resolve_embedding_model(x_embedding_model, x_embedding_provider)
    query_vector = embed_query(
        req.query.strip(), embedding_api_key, license_data["client_id"], model=embedding_model
    )

    # BM25 alongside the dense vector when the merchant has hybrid on. Policy
    # questions lean on exact terms ("warranty", "restocking fee") that
    # semantic search tends to rank below near-synonyms. Soft-fails to
    # dense-only rather than 500ing on a cold fastembed cache.
    sparse_query_vector = None
    if req.hybrid:
        try:
            from backend.app.services.sparse_embedder import embed_sparse_query
            sparse_query_vector = embed_sparse_query(req.query.strip())
        except Exception as exc:
            logger.warning("wp retrieve/content sparse-embed failed: %s — dense-only", exc)
    timer.mark("embed")

    hits = qdrant_search_content(
        client_id=license_data["client_id"],
        domain=license_data["domain"],
        query_vector=query_vector,
        limit=req.limit,
        content_types=req.content_types or ["faq"],
        store_code=req.store_code or DEFAULT_STORE_CODE,
        hybrid=req.hybrid,
        sparse_query_vector=sparse_query_vector,
    )
    timer.mark("qdrant")
    timer.flush()

    return {"results": hits[: req.limit], "count": len(hits[: req.limit])}


def _run_prime_in_background(
    *,
    license_data: dict,
    payload: dict,
    product_id: str,
    store_code: str,
    api_key: str,
    domains: list[str],
) -> None:
    """The actual search, run AFTER the response has gone back to the caller.

    Two things here exist only because this runs post-response:
      1. ITS OWN DB SESSION. The Depends(get_db) session is closed when the
         handler returns.
      2. license_data PASSED EXPLICITLY into usage_service.record().
    """
    try:
        result = web_search_service.run_grounding(
            payload=payload,
            api_key=api_key,
            allowed_domains=domains,
        )
    except Exception as exc:
        logger.warning("wp web grounding prime failed for product %s: %s", product_id, exc)
        return

    if result is None:
        return

    web_search_service.set_cached(license_data["client_id"], store_code, product_id, result)

    usage = result.get("usage") or {}
    db = None
    try:
        from backend.app.services.database import SessionLocal

        db = SessionLocal()
        web_search_service.record_usage(
            db,
            license_data,
            int(usage.get("input", 0) or 0),
            int(usage.get("output", 0) or 0),
        )
    except Exception as exc:
        logger.warning("wp web grounding prime usage write failed for product %s: %s", product_id, exc)
    finally:
        if db is not None:
            try:
                db.close()
            except Exception:
                pass


# ── Web search prime ─────────────────────────────────────────────────────────


@router.post("/wordpress/productqa/retrieve/websearch/prime")
def websearch_prime(
    req: WebSearchPrimeRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    x_web_search_api_key_encrypted: Optional[str] = Header(
        None, alias="X-Web-Search-API-Key-Encrypted"
    ),
    db: Session = Depends(get_db),
):
    """Warm one product's web grounding into Redis. Returns immediately.

    Called on chat-card open, before the shopper has typed. Runs in a
    BackgroundTask so the HTTP response returns immediately without blocking.
    """
    license_data = authorize_request(
        request=request, db=db,
        authorization=authorization, x_api_key=x_api_key,
        request_license=req.license_key,
    )

    product_id = (req.product_id or "").strip()
    if not product_id:
        return {"status": "skipped", "reason": "no product_id"}

    client_id = license_data["client_id"]
    store_code = req.store_code or DEFAULT_STORE_CODE

    api_key = resolve_web_search_key(
        x_web_search_api_key_encrypted, license_data["license_key"]
    )
    if not api_key:
        return {"status": "skipped", "reason": "no web search key configured"}

    if web_search_service.get_cached(client_id, store_code, product_id) is not None:
        return {"status": "cached"}

    hits = retrieve_content_by_entity_ids(
        client_id=client_id,
        domain=license_data["domain"],
        entity_ids=[product_id],
        content_types=["product"],
        store_code=store_code,
        limit=1,
    )
    if not hits:
        return {"status": "skipped", "reason": "product not indexed"}

    payload = hits[0]

    if req.thin_only:
        is_thin, signals = web_search_service.evaluate_thinness(payload)
        logger.info(
            "wp web grounding thinness product_id=%s client=%s thin=%s copy=%d attrs=%d "
            "merchant_info=%s variants=%s",
            product_id, client_id, is_thin,
            signals["copy_chars"], signals["attributes"],
            signals["merchant_info"], signals["variants"],
        )
        if not is_thin:
            return {"status": "skipped", "reason": "product has sufficient data"}

    background_tasks.add_task(
        _run_prime_in_background,
        license_data=license_data,
        payload=payload,
        product_id=product_id,
        store_code=store_code,
        api_key=api_key,
        domains=req.domains,
    )
    return {"status": "priming"}


# ── Grounded answer ──────────────────────────────────────────────────────────


@router.post("/wordpress/productqa/retrieve/answer")
def retrieve_answer(
    req: AnswerRequest,
    request: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    x_llm_api_key_encrypted: Optional[str] = Header(None, alias="X-LLM-API-Key-Encrypted"),
    db: Session = Depends(get_db),
):
    """Answer one product question from the sources the caller supplies.

    Single-shot: one prompt, one completion, no tool loop. A product page
    widget is a spinner the shopper is watching, and the plugin has already
    handed over everything relevant — a retrieval loop would buy nothing and
    cost seconds.
    """
    license_data = authorize_request(
        request=request, db=db,
        authorization=authorization, x_api_key=x_api_key,
        request_license=req.license_key,
    )

    if not req.query.strip() or not req.sources:
        raise HTTPException(status_code=400, detail="query and sources are required")

    api_key = decrypt_llm_key(x_llm_api_key_encrypted, license_data["license_key"])
    client_id = license_data["client_id"]

    # ── Web grounding (AIProductQA) ──────────────────────────────────────────
    # A cache READ, never a fresh search at answer time.
    web_grounding: Optional[dict] = None
    if req.web_search:
        _pid = (req.product_id or "").strip()
        if not _pid:
            for _source in req.sources:
                if not isinstance(_source, dict):
                    continue
                if (_source.get("content_type") or "product") == "product":
                    _pid = str(_source.get("entity_id") or _source.get("product_id") or "").strip()
                    if _pid:
                        break
        if _pid:
            _cached = web_search_service.get_cached(
                client_id, req.store_code or DEFAULT_STORE_CODE, _pid
            )
            if _cached and _cached.get("found"):
                web_grounding = _cached

    from backend.app.magento.chatbot.agents.llm_factory import build_llm, resolve_provider_model

    # Low temperature: this answers questions of fact about a product the
    # merchant is legally responsible for describing accurately.
    llm = build_llm(
        provider=req.llm_provider,
        model=req.llm_model,
        api_key=api_key,
        temperature=0.2,
    )

    prompt = build_answer_prompt(
        query=req.query.strip(),
        sources=req.sources,
        instruction=req.instruction,
        contact=req.contact,
        web_grounding=web_grounding,
    )

    # Ask the factory what it built rather than re-deriving it. Most merchants
    # leave the model on "use the service default", and a locally-guessed
    # fallback here would file all of their usage under a model that was never
    # called — priced at zero, since that guess need not be in the pricing
    # table.
    provider_name, model_name = resolve_provider_model(req.llm_provider, req.llm_model)

    input_tokens = 0
    output_tokens = 0
    input_cost = 0.0
    output_cost = 0.0
    answer = ""

    with log_llm_call(
        provider=provider_name,
        model=model_name,
        purpose="wp_product_qa",
        prompt=prompt,
        client_id=client_id,
    ) as log_ctx:
        try:
            from langchain_core.messages import HumanMessage
            response = llm.invoke([HumanMessage(content=prompt)])
        except Exception as exc:
            logger.warning("wp retrieve/answer LLM invoke failed: %s", exc)
            raise HTTPException(status_code=502, detail="LLM unavailable")

        usage = getattr(response, "usage_metadata", None) or {}
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        answer = _extract_text(response.content).strip()

        from backend.app.services.llm_rerank_service import price_usage
        input_cost, output_cost = price_usage(model_name, input_tokens, output_tokens)

        log_ctx.record(
            response_text=answer,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=float(input_cost + output_cost),
            extra={"sources": len(req.sources or [])},
        )

    # THE ONE BILLABLE ROW FOR woo_product_qa.
    #
    # This endpoint is the terminal step of a Q&A: the widget calls
    # /retrieve/product and /retrieve/content first, and each of those spends an
    # embedding, but this is the row the shopper actually asked for and the only
    # one that fires exactly once per question. billable=True is what the
    # monthly quota counts, so a second one anywhere in the same turn would
    # halve every merchant's advertised allowance. The other rows of the turn
    # share this row's interaction_id — minted once by the chokepoint and
    # carried on license_data — and contribute their cost without counting as
    # requests.
    #
    # license_data is passed explicitly even though record() would find the same
    # dict in the request context: this handler is holding it, and an explicit
    # ctx is one less thing that can be true only by accident.
    #
    # Usage accounting must never be the reason an answer fails to reach the
    # shopper — the LLM call is already paid for by this point. Swallowed, but
    # not silently: a bare `except: pass` here is what hid `wp_product_qa`
    # being rejected as an unregistered query_type, and every answer went
    # unrecorded for as long as nobody thought to check. usage_events has no
    # allowlist for exactly that reason, but the swallow still logs.
    try:
        usage_service.record(
            db,
            license_data,
            "wp_product_qa",
            provider_name,
            model_name,
            input_tokens,
            output_tokens,
            float(input_cost),
            float(output_cost),
            usage_service.KIND_SERVE,
            billable=True,
        )
    except Exception as exc:
        logger.warning(
            "wp retrieve/answer usage not recorded for client %s (%s/%s "
            "tokens in=%s out=%s): %s",
            client_id, provider_name, model_name, input_tokens, output_tokens, exc,
        )

    return {
        "answer": scrub_pii(answer),
        "grounded": True,
        "web_sourced": bool(web_grounding),
        "web_citations": (web_grounding or {}).get("citations", []),
        "usage": {
            "input": input_tokens,
            "output": output_tokens,
            "cost": float(input_cost + output_cost),
            "provider": provider_name,
            "model": model_name,
        },
    }


def _extract_text(content) -> str:
    """LangChain returns either a plain string or a list of content blocks
    depending on the provider. Flatten both to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = []
        for block in content:
            if isinstance(block, str):
                chunks.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                chunks.append(str(block.get("text") or ""))
        return "".join(chunks)
    return str(content or "")
