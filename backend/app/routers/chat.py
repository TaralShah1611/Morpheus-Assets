import json
import logging

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect

from app.models.schemas import ChatRequest, ChatResponse
from app.services import llm

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: Request, body: ChatRequest):
    """Send a message and get a complete response."""
    client = request.app.state.anthropic_client

    response_text, conversation_id = await llm.generate_response(
        client=client,
        message=body.message,
        conversation_id=body.conversation_id,
    )

    return ChatResponse(response=response_text, conversation_id=conversation_id)


@router.websocket("/chat/ws")
async def chat_ws(websocket: WebSocket):
    """Stream responses token-by-token over WebSocket.

    Client sends: {"message": "...", "conversation_id": "..." (optional)}
    Server sends: {"type": "token", "content": "..."}  (repeated)
                  {"type": "done", "conversation_id": "..."}
    """
    await websocket.accept()
    client = websocket.app.state.anthropic_client

    try:
        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)
            message = data.get("message", "")
            conversation_id = data.get("conversation_id")

            if not message:
                await websocket.send_json({"type": "error", "content": "Empty message"})
                continue

            async for token, conv_id in llm.stream_response(
                client=client,
                message=message,
                conversation_id=conversation_id,
            ):
                await websocket.send_json({"type": "token", "content": token})

            await websocket.send_json({"type": "done", "conversation_id": conv_id})

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except json.JSONDecodeError:
        await websocket.send_json({"type": "error", "content": "Invalid JSON"})
        await websocket.close()
