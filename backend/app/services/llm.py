import uuid
from collections.abc import AsyncIterator

import anthropic

from app.config import settings

SYSTEM_PROMPT = (
    f"You are a helpful customer support agent for {settings.company_name}. "
    "Answer the customer's questions clearly and concisely. "
    "If you don't know the answer, say so honestly rather than guessing. "
    "Be professional, friendly, and focused on resolving the customer's issue."
)

# In-memory conversation store. Replaced with DB persistence in Phase 4.
_conversations: dict[str, list[dict]] = {}


def _get_or_create_conversation(conversation_id: str | None) -> tuple[str, list[dict]]:
    if conversation_id and conversation_id in _conversations:
        return conversation_id, _conversations[conversation_id]
    conv_id = conversation_id or str(uuid.uuid4())
    _conversations[conv_id] = []
    return conv_id, _conversations[conv_id]


async def generate_response(
    client: anthropic.AsyncAnthropic,
    message: str,
    conversation_id: str | None = None,
) -> tuple[str, str]:
    """Generate a complete response. Returns (response_text, conversation_id)."""
    conv_id, history = _get_or_create_conversation(conversation_id)

    history.append({"role": "user", "content": message})

    response = await client.messages.create(
        model=settings.anthropic_model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=history,
    )

    assistant_text = response.content[0].text
    history.append({"role": "assistant", "content": assistant_text})

    return assistant_text, conv_id


async def stream_response(
    client: anthropic.AsyncAnthropic,
    message: str,
    conversation_id: str | None = None,
) -> AsyncIterator[tuple[str, str]]:
    """Stream response tokens. Yields (token, conversation_id) tuples.

    The final yield contains the complete accumulated text as the token
    (but callers typically use only intermediate tokens for streaming).
    """
    conv_id, history = _get_or_create_conversation(conversation_id)

    history.append({"role": "user", "content": message})

    full_response = ""
    async with client.messages.stream(
        model=settings.anthropic_model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=history,
    ) as stream:
        async for text in stream.text_stream:
            full_response += text
            yield text, conv_id

    history.append({"role": "assistant", "content": full_response})
