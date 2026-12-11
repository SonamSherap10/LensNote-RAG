
import json
from time import perf_counter
from typing import Any
from uuid import UUID

from app.agent import ProductionAgent
from app.cache import ResponseCache
from app.security import SecurityPipeline
from app.monitoring import MetricsCollector, get_logger


logger = get_logger(__name__)


class InputRejectedError(ValueError):
    """Raised when the security pipeline rejects a user's question."""


class ChatService:
    """
    Coordinates the complete chat request pipeline.

    Responsibilities:
        1. Sanitize and check user input.
        2. Check Redis for a cached response.
        3. Invoke the RAG agent on a cache miss.
        4. Validate the generated answer.
        5. Cache successful responses.
        6. Record request metrics.
    """

    def __init__(
        self,
        agent: ProductionAgent,
        cache: ResponseCache,
        security: SecurityPipeline,
        metrics: MetricsCollector,
    ):
        self.agent = agent
        self.cache = cache
        self.security = security
        self.metrics = metrics

        # Configuration changes invalidate old cached answers.
        self.cache_model_signature = (
            "gemini-3.5-flash-lite:openai-gpt-oss-120b:prompt-v1"
        )

    async def process(
        self,
        question: str,
        user_id: UUID,
        topic_id: UUID | None = None,
    ) -> dict[str, Any]:
        """
        Process a user's chat request and return the response.

        The user_id must come from trusted backend authentication,
        not from an unverified value supplied by the client.
        """

        start_time = perf_counter()

        cache_hit: bool | None = None
        request_error = False

        # Token usage reported by the RAG agent.
        # Cache hits and requests rejected before the agent
        # invocation naturally retain zero values.
        input_tokens = 0
        output_tokens = 0

        try:
            # --------------------------------------------------
            # STEP 1: Basic input validation and sanitization
            # --------------------------------------------------

            if not isinstance(question, str) or not question.strip():
                raise ValueError("Question cannot be empty.")

            cleaned_question = self.security.input_sanitizer.clean(question)

            accepted, rejection_reason = self.security.check_input(
                cleaned_question
            )

            if not accepted:
                raise InputRejectedError(
                    rejection_reason or "Input rejected by security checks."
                )

            # Normalize optional topic ID for consistent cache keys.
            topic_key = str(topic_id) if topic_id else "all"

            # --------------------------------------------------
            # STEP 2: Check Redis cache
            # --------------------------------------------------

            try:
                cached_response = await self.cache.get(
                    query=cleaned_question,
                    user_id=str(user_id),
                    topic_id=topic_key,
                    note_id=None,
                    model=self.cache_model_signature,
                )

                if cached_response is not None:
                    try:
                        result = json.loads(cached_response)

                        if isinstance(result, dict):
                            cache_hit = True

                            logger.info(
                                "Chat response served from cache",
                                extra={
                                    "extra_data": {
                                        "user_id": str(user_id),
                                        "topic_id": topic_key,
                                        "cache": "hit",
                                    }
                                },
                            )

                            return result

                        logger.warning(
                            "Invalid cached response format; regenerating."
                        )

                    except (json.JSONDecodeError, TypeError):
                        logger.warning(
                            "Could not decode cached response; regenerating."
                        )

                cache_hit = False

            except Exception:
                # Cache should not prevent the RAG service from working.
                logger.exception(
                    "Redis lookup failed; continuing without cache.",
                    extra={
                        "extra_data": {
                            "user_id": str(user_id),
                            "topic_id": topic_key,
                        }
                    },
                )

            # --------------------------------------------------
            # STEP 3: Invoke the RAG agent
            # --------------------------------------------------

            logger.info(
                "Cache miss. Invoking RAG agent.",
                extra={
                    "extra_data": {
                        "user_id": str(user_id),
                        "topic_id": topic_key,
                        "cache": "miss",
                    }
                },
            )

            result = await self.agent.invoke(
                question=cleaned_question,
                user_id=user_id,
                topic_id=topic_id,
            )

            if not isinstance(result, dict):
                raise RuntimeError("Agent returned an invalid response.")

            # Extract token usage immediately after invocation.
            # This ensures usage is retained even if the agent
            # returns an error response.
            input_tokens = self._safe_token_count(
                result.get("input_tokens", 0)
            )
            output_tokens = self._safe_token_count(
                result.get("output_tokens", 0)
            )

            if result.get("error"):
                request_error = True

                logger.warning(
                    "RAG agent returned an error",
                    extra={
                        "extra_data": {
                            "error_stage": result.get("error_stage"),
                            "model_used": result.get("model_used"),
                            "input_tokens": input_tokens,
                            "output_tokens": output_tokens,
                            "user_id": str(user_id),
                            "topic_id": topic_key,
                        }
                    },
                )

                return result

            answer = result.get("response")

            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError("Agent returned an empty answer.")

            # --------------------------------------------------
            # STEP 4: Validate generated answer
            # --------------------------------------------------

            validated_answer, warnings = self.security.check_output(answer)

            result["answer"] = validated_answer

            if warnings:
                result["security_warnings"] = warnings

                logger.warning(
                    "Output validation produced warnings",
                    extra={
                        "extra_data": {
                            "warnings": warnings,
                            "user_id": str(user_id),
                        }
                    },
                )

            # --------------------------------------------------
            # STEP 5: Cache successful response
            # --------------------------------------------------

            if not warnings:
                try:
                    serialized_response = json.dumps(result)

                    await self.cache.set(
                        query=cleaned_question,
                        response=serialized_response,
                        user_id=str(user_id),
                        topic_id=topic_key,
                        note_id=None,
                        model=self.cache_model_signature,
                    )

                except Exception:
                    logger.exception(
                        "Could not cache response; returning generated answer.",
                        extra={
                            "extra_data": {
                                "user_id": str(user_id),
                                "topic_id": topic_key,
                            }
                        },
                    )

            return result

        except Exception:
            request_error = True

            logger.exception(
                "Chat request failed.",
                extra={
                    "extra_data": {
                        "user_id": str(user_id),
                        "topic_id": str(topic_id) if topic_id else "all",
                    }
                },
            )

            raise

        finally:
            # --------------------------------------------------
            # STEP 6: Record request metrics
            # --------------------------------------------------

            elapsed_ms = (perf_counter() - start_time) * 1000

            try:
                self.metrics.record_request(
                    latency_ms=elapsed_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    error=request_error,
                    cache_hit=cache_hit,
                )

            except Exception:
                # Monitoring failures must not break chat requests.
                logger.exception("Failed to record request metrics.")

    @staticmethod
    def _safe_token_count(value: Any) -> int:
        """
        Convert token usage to a safe non-negative integer.

        Missing or invalid usage metadata is treated as zero.
        """

        if isinstance(value, bool):
            return 0

        try:
            count = int(value)
        except (TypeError, ValueError, OverflowError):
            return 0

        return max(count, 0)
