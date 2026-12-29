############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# text_completion_out.py: Chat answer to OpenAI text completion
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""/v1/completions runs as a chat request; this gives its answer the format
OpenAI documents for that endpoint."""

from typing import Any, Dict


def chat_to_text_completion(chat: Dict[str, Any]) -> Dict[str, Any]:
    """Turn a chat answer, or one chunk of a streamed one, into a text completion.

    OpenAI uses the same object for both. ``reasoning_content`` is an extra
    field, only present when the model reasoned, as in the chat formats.
    """
    choices = []
    for chat_choice in chat.get("choices") or []:
        part = chat_choice.get("message") or chat_choice.get("delta") or {}
        choice = {
            "text": part.get("content") or "",
            "index": chat_choice.get("index", 0),
            "logprobs": None,
            "finish_reason": chat_choice.get("finish_reason"),
        }
        if part.get("reasoning_content"):
            choice["reasoning_content"] = part["reasoning_content"]
        choices.append(choice)
    return {**chat, "object": "text_completion", "choices": choices}
