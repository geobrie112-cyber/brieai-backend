from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import tempfile
from pathlib import Path
from typing import AsyncIterator

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from safety import sanitize_output, sanitize_input, SafetyResult
from smart_engine import smart_response


app = FastAPI(title="BRIE Model Server", version="3.0.0")

cors_origins = os.getenv("BRIE_CORS_ORIGINS", "").split(",")
cors_origins = [o.strip() for o in cors_origins if o.strip()]
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


class ChatMessage(BaseModel):
    role: str = Field(pattern=r"^(user|assistant|system|tool)$")
    content: str = Field(min_length=1, max_length=12000)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    max_tokens: int = Field(default=120, ge=1, le=8192)
    temperature: float = Field(default=0.8, ge=0.05, le=1.5)
    top_k: int | None = Field(default=50, ge=1, le=500)
    top_p: float = Field(default=0.95, ge=0.05, le=1.0)
    repetition_penalty: float = Field(default=1.05, ge=0.5, le=2.0)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    mode: str = Field(default="general", max_length=40)
    projectContext: dict | None = None
    conversationHistory: list[ChatMessage] | None = None
    maxTokens: int = Field(default=256, ge=1, le=8192)
    temperature: float = Field(default=0.8, ge=0.05, le=1.5)
    enableTools: bool = Field(default=True)


class CodeRequest(BaseModel):
    code: str = Field(min_length=1, max_length=50000)
    language: str = Field(default="text", max_length=40)
    instruction: str = Field(default="", max_length=4000)


class ToolCall(BaseModel):
    name: str
    arguments: dict


TOOL_DEFINITIONS = [
    {
        "name": "execute_python",
        "description": "Execute Python code and return the output. Use for calculations, data processing, or testing logic.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute"}
            },
            "required": ["code"]
        }
    },
    {
        "name": "search_code",
        "description": "Search for code patterns in the indexed project.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "language": {"type": "string", "description": "Programming language filter"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "generate_tests",
        "description": "Generate unit tests for the given code.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Code to generate tests for"},
                "language": {"type": "string", "description": "Programming language"},
                "framework": {"type": "string", "description": "Test framework to use"}
            },
            "required": ["code", "language"]
        }
    },
    {
        "name": "explain_code",
        "description": "Provide a detailed explanation of the given code.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Code to explain"},
                "language": {"type": "string", "description": "Programming language"}
            },
            "required": ["code"]
        }
    },
    {
        "name": "fix_code",
        "description": "Analyze and fix bugs in the given code.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Code with potential bugs"},
                "error": {"type": "string", "description": "Error message if available"},
                "language": {"type": "string", "description": "Programming language"}
            },
            "required": ["code", "language"]
        }
    },
    {
        "name": "refactor_code",
        "description": "Refactor code for better structure, performance, or readability.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Code to refactor"},
                "language": {"type": "string", "description": "Programming language"},
                "goals": {"type": "string", "description": "Refactoring goals (e.g., 'performance', 'readability')"}
            },
            "required": ["code", "language"]
        }
    },
]


class ModelRuntime:
    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.model_name = "brie_unloaded"
        self.device = os.getenv("BRIE_DEVICE", "cpu")
        self.load_error: str | None = None
        self._kv_cache: dict[str, tuple] = {}

    def load(self) -> None:
        checkpoint = os.getenv("BRIE_MODEL_CHECKPOINT")
        tokenizer_path = os.getenv("BRIE_TOKENIZER_PATH")
        if not checkpoint or not tokenizer_path:
            self.load_error = "BRIE_MODEL_CHECKPOINT and BRIE_TOKENIZER_PATH are not configured."
            return
        try:
            import torch

            from brie_model_lab.src.brie_bpe_tokenizer import BrieBPETokenizer
            from brie_model_lab.src.brie_transformer import BrieDecoderOnlyTransformer

            self.tokenizer = BrieBPETokenizer.load(Path(tokenizer_path))
            self.model = BrieDecoderOnlyTransformer.load_checkpoint(Path(checkpoint), map_location=self.device)
            self.model.to(self.device)
            self.model.eval()
            self.model_name = self.model.config.name
        except Exception as exc:
            self.load_error = str(exc)

    def generate(self, prompt: str, request: GenerateRequest | ChatRequest) -> str:
        if self.model is None or self.tokenizer is None:
            return self._fallback_response(prompt)
        import torch

        max_tokens = getattr(request, "max_tokens", getattr(request, "maxTokens", 256))
        input_ids = torch.tensor([self.tokenizer.encode(prompt)], dtype=torch.long, device=self.device)
        output = self.model.generate(
            input_ids,
            max_new_tokens=max_tokens,
            temperature=request.temperature,
            top_k=getattr(request, "top_k", 50),
            top_p=getattr(request, "top_p", 0.95),
            repetition_penalty=getattr(request, "repetition_penalty", 1.05),
            eos_id=self.tokenizer.eos_id,
        )
        return self.tokenizer.decode(output[0].detach().cpu().tolist())

    def generate_stream(self, prompt: str, request: GenerateRequest | ChatRequest) -> AsyncIterator[str]:
        if self.model is None or self.tokenizer is None:
            yield json.dumps({"token": self._fallback_response(prompt)}) + "\n"
            return
        import torch

        max_tokens = getattr(request, "max_tokens", getattr(request, "maxTokens", 256))
        input_ids = torch.tensor([self.tokenizer.encode(prompt)], dtype=torch.long, device=self.device)
        generated = input_ids

        logits, _, kv_caches = self.model(generated, start_pos=0)
        next_logits = logits[:, -1, :] / max(request.temperature, 1e-6)

        if hasattr(request, "top_k") and request.top_k:
            from brie_model_lab.src.brie_transformer import apply_top_k_top_p
            next_logits = apply_top_k_top_p(next_logits, top_k=request.top_k, top_p=getattr(request, "top_p", 0.95))

        probs = torch.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        generated = torch.cat([generated, next_id], dim=1)

        token_text = self.tokenizer.decode(next_id[0].detach().cpu().tolist())
        yield json.dumps({"token": token_text}) + "\n"

        for pos in range(1, max_tokens):
            logits, _, kv_caches = self.model(
                next_id, kv_caches=kv_caches, start_pos=generated.shape[1] - 1
            )
            next_logits = logits[:, -1, :] / max(request.temperature, 1e-6)
            next_logits = apply_top_k_top_p(next_logits, top_k=getattr(request, "top_k", 50), top_p=getattr(request, "top_p", 0.95))
            probs = torch.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_id], dim=1)

            token_text = self.tokenizer.decode(next_id[0].detach().cpu().tolist())
            yield json.dumps({"token": token_text}) + "\n"

            if self.tokenizer.eos_id is not None and int(next_id.item()) == self.tokenizer.eos_id:
                break

    def _fallback_response(self, prompt: str) -> str:
        if "hello" in prompt.lower() or "hi" in prompt.lower():
            return "Hello! I'm BRIE AI. How can I help you today?"
        if "help" in prompt.lower():
            return "I can help you with coding, study, business planning, creative writing, and more. What would you like to work on?"
        return "I'm BRIE AI, your intelligent assistant. The model server is reachable but no trained checkpoint is loaded yet. I can still help with basic tasks using my built-in knowledge."

    def execute_python(self, code: str) -> dict:
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                f.flush()
                result = subprocess.run(
                    ['python', f.name],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                os.unlink(f.name)
                return {
                    "success": result.returncode == 0,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
        except subprocess.TimeoutExpired:
            return {"success": False, "stdout": "", "stderr": "Execution timed out (30s limit)"}
        except Exception as e:
            return {"success": False, "stdout": "", "stderr": str(e)}


runtime = ModelRuntime()


@app.on_event("startup")
async def startup() -> None:
    runtime.load()


def require_internal_token(x_brie_internal_token: str | None = Header(default=None)) -> None:
    expected = os.getenv("BRIE_INTERNAL_API_SECRET")
    if not expected:
        raise HTTPException(status_code=503, detail="Internal API secret is not configured.")
    if not x_brie_internal_token or not secrets.compare_digest(x_brie_internal_token, expected):
        raise HTTPException(status_code=403, detail="Invalid internal API token.")


@app.get("/health")
async def health() -> dict:
    return {
        "ok": True,
        "modelLoaded": runtime.model is not None,
        "model": runtime.model_name,
        "device": runtime.device,
        "loadError": runtime.load_error,
        "version": "3.0.0",
    }


@app.get("/model/info", dependencies=[Depends(require_internal_token)])
async def model_info() -> dict:
    config = getattr(runtime.model, "config", None)
    return {
        "model": runtime.model_name,
        "loaded": runtime.model is not None,
        "config": getattr(config, "__dict__", None),
        "tools": [t["name"] for t in TOOL_DEFINITIONS],
    }


@app.get("/v1/tools", dependencies=[Depends(require_internal_token)])
async def list_tools() -> dict:
    return {"tools": TOOL_DEFINITIONS}


@app.post("/v1/tools/execute", dependencies=[Depends(require_internal_token)])
async def execute_tool(tool_call: ToolCall) -> dict:
    if tool_call.name == "execute_python":
        code = tool_call.arguments.get("code", "")
        result = runtime.execute_python(code)
        return {"result": result}
    return {"error": f"Unknown tool: {tool_call.name}"}


@app.post("/v1/generate", dependencies=[Depends(require_internal_token)])
async def generate(request: GenerateRequest) -> dict:
    input_check = sanitize_input(request.prompt)
    if not input_check.is_safe:
        return {"reply": "I cannot process that request due to safety concerns.", "model": runtime.model_name, "safety": input_check.to_dict()}

    if runtime.model is not None:
        reply = runtime.generate(request.prompt, request)
    else:
        reply = smart_response(request.prompt)
    safety = sanitize_output(reply)
    return {"reply": safety.redacted_text, "model": runtime.model_name, "safety": safety.to_dict()}


def _build_chat_prompt(request: ChatRequest) -> str:
    parts = [f"Mode: {request.mode}"]

    if request.projectContext and isinstance(request.projectContext.get("chunks"), list):
        context = "\n\n".join(
            f"{chunk.get('filePath')}:{chunk.get('startLine')}-{chunk.get('endLine')}\n{chunk.get('content')}"
            for chunk in request.projectContext["chunks"][:8]
        )
        parts.append(f"Project context:\n{context}")

    if request.conversationHistory:
        history_lines = []
        for msg in request.conversationHistory[-12:]:
            role = "User" if msg.role == "user" else "BRIE"
            history_lines.append(f"{role}: {msg.content}")
        parts.append("Conversation:\n" + "\n".join(history_lines))

    if request.enableTools:
        tool_names = ", ".join(t["name"] for t in TOOL_DEFINITIONS)
        parts.append(f"Available tools: {tool_names}")

    parts.append(f"User: {request.message}\nBRIE:")
    return "\n\n".join(parts)


@app.post("/v1/chat", dependencies=[Depends(require_internal_token)])
async def chat(request: ChatRequest) -> dict:
    input_check = sanitize_input(request.message)
    if not input_check.is_safe:
        return {"reply": "I cannot process that request due to safety concerns.", "model": runtime.model_name, "safety": input_check.to_dict()}

    if runtime.model is not None:
        prompt = _build_chat_prompt(request)
        reply = runtime.generate(prompt, request)
    else:
        reply = smart_response(request.message, request.mode)
    safety = sanitize_output(reply)
    return {"reply": safety.redacted_text, "model": runtime.model_name, "safety": safety.to_dict()}


@app.post("/v1/code/complete", dependencies=[Depends(require_internal_token)])
@app.post("/v1/code/explain", dependencies=[Depends(require_internal_token)])
@app.post("/v1/code/fix", dependencies=[Depends(require_internal_token)])
@app.post("/v1/code/refactor", dependencies=[Depends(require_internal_token)])
@app.post("/v1/code/tests", dependencies=[Depends(require_internal_token)])
async def code_action(request: CodeRequest) -> dict:
    input_check = sanitize_input(request.code + " " + request.instruction)
    if not input_check.is_safe:
        return {"reply": "I cannot process that request due to safety concerns.", "model": runtime.model_name, "safety": input_check.to_dict()}

    action = request.instruction or "Analyze"
    prompt = (
        f"Developer action: {action}\n"
        f"Language: {request.language}\n\n"
        "Provide:\n"
        "1. Explanation of the code\n"
        "2. Code (with syntax highlighting)\n"
        "3. Suggested commands\n"
        "4. Warnings or edge cases\n"
        "5. Test suggestions\n\n"
        f"Code:\n```{request.language}\n{request.code}\n```\nBRIE:"
    )
    generated = GenerateRequest(prompt=prompt, max_tokens=512)
    reply = runtime.generate(prompt, generated)
    safety = sanitize_output(reply)
    return {"reply": safety.redacted_text, "model": runtime.model_name, "safety": safety.to_dict()}


@app.post("/v1/chat/stream", dependencies=[Depends(require_internal_token)])
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    input_check = sanitize_input(request.message)
    if not input_check.is_safe:
        async def safe_error():
            yield f"data: {json.dumps({'error': 'Safety filter blocked this request.'})}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(safe_error(), media_type="text/event-stream")

    if runtime.model is not None:
        prompt = _build_chat_prompt(request)

        async def events() -> AsyncIterator[str]:
            for chunk in runtime.generate_stream(prompt, request):
                yield f"data: {chunk}"
            yield "data: [DONE]\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")
    else:
        reply = smart_response(request.message, request.mode)

        async def smart_events() -> AsyncIterator[str]:
            for word in reply.split(" "):
                yield f"data: {json.dumps({'token': word + ' '})}\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(smart_events(), media_type="text/event-stream")
