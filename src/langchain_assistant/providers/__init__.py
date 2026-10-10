"""Chat model providers for the agent; agent.py picks one."""

from langchain_assistant.providers.gemini import get_model_gemini

__all__ = ["get_model_gemini"]
