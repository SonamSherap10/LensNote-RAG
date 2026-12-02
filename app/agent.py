
"""
LangGraph production agent for LensNote.

Features:
- Gemini as the primary LLM.
- Groq as the fallback LLM.
- Configurable retries for the primary model.
- Graceful error handling.
- LangSmith tracing.
"""

import logging
from typing import Annotated, Optional, Any
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    BaseMessage,
)

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from langsmith import traceable

from app.config import get_settings


logger = logging.getLogger(__name__)


# =========================================================
# 1. AGENT STATE
# =========================================================

class AgentState(TypedDict):
    """
    Shared state passed between LangGraph nodes.

    messages:
        Conversation history. add_messages appends new messages.

    error:
        Stores the most recent provider error, if any.

    retry_count:
        Number of failed primary-model attempts.

    model_used:
        Actual model selected to produce the response.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    error: Optional[str]
    retry_count: int
    model_used: str


# =========================================================
# 2. PRODUCTION AGENT
# =========================================================

class ProductionAgent:

    def __init__(self):

        settings = get_settings()

        self.primary_model = settings.primary_model
        self.fallback_model = settings.fallback_model
        self.max_retries = settings.max_retries

        # Primary: Google Gemini
        self.primary_llm = ChatGoogleGenerativeAI(
            model=self.primary_model,
            temperature=0,
            timeout=30,
            max_retries=0,
        )

        # Fallback: Groq-hosted model
        self.fallback_llm = ChatGroq(
            model=self.fallback_model,
            temperature=0,
            timeout=30,
            max_retries=0,
        )

        self.graph = self._build_graph()

    # =====================================================
    # 3. GRAPH NODES AND ROUTING
    # =====================================================

    def _build_graph(self):

        # -----------------------------------------------
        # PRIMARY MODEL
        # -----------------------------------------------

        def process_primary(state: AgentState) -> dict:
            """
            Try Gemini.

            If Gemini fails, increase retry_count.
            The graph decides whether to retry or use Groq.
            """

            try:
                response = self.primary_llm.invoke(
                    state["messages"]
                )

                logger.info(
                    "Primary model succeeded: %s",
                    self.primary_model,
                )

                return {
                    "messages": [response],
                    "error": None,
                    "model_used": self.primary_model,
                }

            except Exception as exc:

                logger.exception(
                    "Primary model failed: %s",
                    self.primary_model,
                )

                return {
                    "error": str(exc),
                    "retry_count": state["retry_count"] + 1,
                    "model_used": "",
                }

        # -----------------------------------------------
        # FALLBACK MODEL
        # -----------------------------------------------

        def try_fallback(state: AgentState) -> dict:
            """
            Try Groq after Gemini has exhausted its retries.
            """

            try:
                response = self.fallback_llm.invoke(
                    state["messages"]
                )

                logger.info(
                    "Fallback model succeeded: %s",
                    self.fallback_model,
                )

                return {
                    "messages": [response],
                    "error": None,
                    "model_used": self.fallback_model,
                }

            except Exception as exc:

                logger.exception(
                    "Fallback model failed: %s",
                    self.fallback_model,
                )

                return {
                    "error": str(exc),
                    "model_used": "",
                }

        # -----------------------------------------------
        # ERROR HANDLER
        # -----------------------------------------------

        def handle_error(state: AgentState) -> dict:
            """
            Return a safe response when both providers fail.

            The internal provider error remains in state for
            logging and debugging. It is not shown to the user.
            """

            return {
                "messages": [
                    AIMessage(
                        content=(
                            "I'm sorry, LensNote is temporarily "
                            "unable to process your request. "
                            "Please try again shortly."
                        )
                    )
                ],
                "model_used": "error_handler",
            }

        # -----------------------------------------------
        # ROUTING AFTER GEMINI
        # -----------------------------------------------

        def route_after_primary(state: AgentState) -> str:
            """
            Decide whether to:
            - Finish successfully.
            - Retry Gemini.
            - Switch to Groq.
            """

            if state.get("error") is None:
                return "done"

            if state["retry_count"] <= self.max_retries:
                return "retry"

            return "fallback"

        # -----------------------------------------------
        # ROUTING AFTER GROQ
        # -----------------------------------------------

        def route_after_fallback(state: AgentState) -> str:

            if state.get("error") is None:
                return "done"

            return "error"

        # =================================================
        # 4. BUILD LANGGRAPH STATE MACHINE
        # =================================================

        graph = StateGraph(AgentState)

        graph.add_node("primary", process_primary)
        graph.add_node("fallback", try_fallback)
        graph.add_node("error", handle_error)

        # Starting point
        graph.add_edge(START, "primary")

        # Gemini routing
        graph.add_conditional_edges(
            "primary",
            route_after_primary,
            {
                "done": END,
                "retry": "primary",
                "fallback": "fallback",
            },
        )

        # Groq routing
        graph.add_conditional_edges(
            "fallback",
            route_after_fallback,
            {
                "done": END,
                "error": "error",
            },
        )

        # Error handler finishes the graph
        graph.add_edge("error", END)

        return graph.compile()

    # =====================================================
    # 5. PUBLIC INVOKE METHOD
    # =====================================================

    @traceable(name="lensnote_production_agent")
    def invoke(self, message: str) -> dict:
        """
        Entry point for the rest of LensNote.

        Returns:
            {
                "response": str,
                "model_used": str,
                "error": str | None
            }
        """

        result = self.graph.invoke(
            {
                "messages": [
                    HumanMessage(content=message)
                ],
                "error": None,
                "retry_count": 0,
                "model_used": "",
            }
        )

        final_message = result["messages"][-1]

        return {
            "response": self._content_to_text(
                final_message.content
            ),
            "model_used": result.get("model_used", "unknown"),
            "error": result.get("error"),
        }

    # =====================================================
    # 6. NORMALIZE MODEL RESPONSE
    # =====================================================

    @staticmethod
    def _content_to_text(content: Any) -> str:
        """
        Gemini may return content in different formats.
        Normalize text content for the FastAPI response.
        """

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            text_parts = []

            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)

                elif isinstance(item, dict):
                    text_value = item.get("text")

                    if isinstance(text_value, str):
                        text_parts.append(text_value)

            return "\n".join(text_parts)

        return str(content)
