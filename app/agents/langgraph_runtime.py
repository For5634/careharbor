from __future__ import annotations

from typing import TypedDict

from sqlalchemy.orm import Session

from app.agents.runtime import AgentContext, AgentRunResult, AgentRuntimeService
from app.core.config import Settings
from app.core.enums import IntentType
from app.models.entities import ChatSession, UserAccount


class GraphState(TypedDict):
    context: AgentContext
    runtime: "LangGraphAgentRuntimeService"


class LangGraphAgentRuntimeService(AgentRuntimeService):
    """LangGraph implementation of the bounded CareHarbor agent loop."""

    framework_name = "langgraph"
    _compiled_graph = None

    def __init__(self, db: Session, settings: Settings, memory=None):
        super().__init__(db, settings, memory=memory)
        self.graph = self._get_compiled_graph()

    def run(self, user: UserAccount, session: ChatSession, original_input: str, model_input: str) -> AgentRunResult:
        context = AgentContext(user=user, session=session, original_input=original_input, model_input=model_input)
        graph_limit = self.max_steps * 3 + 2
        state = self.graph.invoke({"context": context, "runtime": self}, {"recursion_limit": graph_limit})
        return self._result(state["context"])

    @classmethod
    def _get_compiled_graph(cls):
        if cls._compiled_graph is None:
            cls._compiled_graph = cls._build_graph()
        return cls._compiled_graph

    @classmethod
    def _build_graph(cls):
        from langgraph.graph import END, StateGraph

        graph = StateGraph(GraphState)
        graph.add_node("controller", cls._controller_node)
        graph.add_node("memory", cls._memory_node)
        graph.add_node("supervisor", cls._supervisor_node)
        graph.add_node("knowledge", cls._knowledge_node)
        graph.add_node("risk_guardian", cls._risk_guardian_node)
        graph.add_node("companion", cls._companion_node)
        graph.add_node("counselor", cls._counselor_node)

        graph.set_entry_point("controller")
        graph.add_conditional_edges(
            "controller",
            cls._select_next_agent,
            {
                "memory": "memory",
                "supervisor": "supervisor",
                "knowledge": "knowledge",
                "risk_guardian": "risk_guardian",
                "companion": "companion",
                "counselor": "counselor",
                "end": END,
            },
        )
        graph.add_edge("memory", "controller")
        graph.add_edge("supervisor", "controller")
        graph.add_edge("knowledge", "controller")
        graph.add_edge("risk_guardian", "controller")
        graph.add_edge("companion", "controller")
        graph.add_edge("counselor", "controller")
        return graph.compile()

    @staticmethod
    def _controller_node(state: GraphState) -> GraphState:
        return state

    @staticmethod
    def _memory_node(state: GraphState) -> GraphState:
        state["runtime"]._run_agent(state, state["runtime"].memory_agent)
        return state

    @staticmethod
    def _supervisor_node(state: GraphState) -> GraphState:
        state["runtime"]._run_agent(state, state["runtime"].supervisor_agent)
        return state

    @staticmethod
    def _knowledge_node(state: GraphState) -> GraphState:
        state["runtime"]._run_agent(state, state["runtime"].knowledge_agent)
        return state

    @staticmethod
    def _risk_guardian_node(state: GraphState) -> GraphState:
        state["runtime"]._run_agent(state, state["runtime"].risk_guardian_agent)
        return state

    @staticmethod
    def _companion_node(state: GraphState) -> GraphState:
        state["runtime"]._run_agent(state, state["runtime"].companion_agent)
        return state

    @staticmethod
    def _counselor_node(state: GraphState) -> GraphState:
        state["runtime"]._run_agent(state, state["runtime"].counselor_agent)
        return state

    def _run_agent(self, state: GraphState, agent) -> None:
        context = state["context"]
        if context.finished or len(context.steps) >= self.max_steps:
            context.finished = True
            return
        before = len(context.steps)
        ran = agent(before + 1, context)
        if not ran and len(context.steps) == before:
            context.finished = True

    @staticmethod
    def _select_next_agent(state: GraphState) -> str:
        context = state["context"]
        runtime = state["runtime"]
        if context.finished or len(context.steps) >= runtime.max_steps:
            return "end"
        if not context.memory_loaded:
            return "memory"
        if not context.intent_routed:
            return "supervisor"
        if not context.risk_assessed:
            return "risk_guardian"
        if context.intent == IntentType.CHAT:
            return "companion" if not context.response_planned else "end"
        if not context.knowledge_handled:
            return "knowledge"
        if not context.response_planned:
            return "counselor"
        return "end"
