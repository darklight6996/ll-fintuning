"""
core package: merges root core/ with ll-finetuning/rag/core/ so that a single
`core.X` import resolves regardless of which directory a given module physically
lives in. Most modules (config, model_router, chat_assistant, llm_service,
constrained_decoding, session_manager, command_executor, ...) exist
ONLY under ll-finetuning/rag/core/ -- the __path__.append() below is what makes
`from core.config import ...` etc. find them at all, and must stay.

Four root modules -- scope, os_detector, tool_manager, agent_router -- are thin
re-exports of the real implementations in ll-finetuning/rag/core/. Edit the
rag/core files, not the root ones. (`core.scope` and `rag.core.scope` therefore
expose the same class objects.)

ai_planner, action_contract, investigation, assistant_loop and egress_proxy live
only in this directory. This directory comes first on __path__, so a module added
here shadows a rag/core module of the same name: never create a second copy.
"""

from pathlib import Path

# Extend package search path to include ll-finetuning/rag/core -- required for
# every module that exists ONLY there (see docstring above).
_RAG_CORE = Path(__file__).resolve().parent.parent / "rag" / "core"
if _RAG_CORE.exists() and str(_RAG_CORE) not in __path__:
    __path__.append(str(_RAG_CORE))

from .scope import Scope
from .os_detector import OSInfo, detect_os, is_admin_or_root
from .tool_manager import ToolManager, TOOL_PACKAGE_MAP
from .agent_router import AgentRouter, AgentMetadata, AGENT_REGISTRY

__all__ = [
    "Scope",
    "OSInfo",
    "detect_os",
    "is_admin_or_root",
    "ToolManager",
    "TOOL_PACKAGE_MAP",
    "AgentRouter",
    "AgentMetadata",
    "AGENT_REGISTRY",
]
