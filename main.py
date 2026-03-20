from __future__ import annotations

import asyncio
import base64
import os
import re
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from io import BytesIO
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from loguru import logger
from PIL import Image
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

load_dotenv()

DEFAULT_LAYOUT_URL = "https://kbact1t0lcc0f5oa.aistudio-app.com/layout-parsing"
LANGUAGE_PATTERN = re.compile(r"^[a-z]{2}$")

# loguru 配置：stderr + 文件，文件自动轮转，写入即落盘
logger.remove()
_log_format = (
    "{time:YYYY-MM-DDTHH:mm:ss.SSS} {level: <5} "
    "[{extra[request_id]}] {name}:{function}:{line} — {message}"
)
logger.add(
    sink=sys.stderr,
    format=_log_format,
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
)
_log_path = os.getenv("LOG_FILE", "logs/lit-ocr.log").strip() or "logs/lit-ocr.log"
logger.add(
    sink=_log_path,
    format=_log_format,
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    rotation=int(os.getenv("LOG_MAX_BYTES", str(10 * 1024 * 1024))),
    retention=int(os.getenv("LOG_BACKUP_COUNT", "5")),
    encoding="utf-8",
    enqueue=True,
)
logger.configure(extra={"request_id": "-"})

app = FastAPI(title="lit-ocr", version="0.1.0")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        hdr = request.headers.get("x-request-id")
        rid = (hdr or "").strip() or str(uuid.uuid4())
        t0 = time.perf_counter()
        status_code = 500
        with logger.contextualize(request_id=rid):
            try:
                response = await call_next(request)
                status_code = response.status_code
                response.headers["X-Request-ID"] = rid
                return response
            finally:
                duration_ms = (time.perf_counter() - t0) * 1000
                client = request.client.host if request.client else "-"
                logger.info(
                    "http_request method={} path={} client={} status={} duration_ms={:.2f}",
                    request.method,
                    request.url.path,
                    client,
                    status_code,
                    duration_ms,
                )


app.add_middleware(RequestLoggingMiddleware)  # ty: ignore[invalid-argument-type]


def _settings() -> tuple[str, str, float, int, int]:
    token = os.getenv("PADDLE_ACCESS_TOKEN", "").strip()
    url = os.getenv("PADDLE_LAYOUT_API_URL", DEFAULT_LAYOUT_URL).strip() or DEFAULT_LAYOUT_URL
    timeout = float(os.getenv("PADDLE_REQUEST_TIMEOUT_SECONDS", "120"))
    concurrency = int(os.getenv("PADDLE_CONCURRENCY", "1"))
    max_retries = int(os.getenv("PADDLE_MAX_RETRIES", "3"))
    return token, url, timeout, concurrency, max_retries


# 并发信号量在首次请求时根据配置初始化
_upstream_semaphore: asyncio.Semaphore | None = None


def _get_semaphore(concurrency: int) -> asyncio.Semaphore:
    global _upstream_semaphore
    if _upstream_semaphore is None:
        _upstream_semaphore = asyncio.Semaphore(max(1, concurrency))
    return _upstream_semaphore


def _maybe_resize_image(file_bytes: bytes, max_side: int = 2000) -> bytes:
    """如果图片最长边超过 max_side，等比缩放后以 JPEG 质量 90 返回；否则原样返回。"""
    try:
        img = Image.open(BytesIO(file_bytes))
        w, h = img.size
        if max(w, h) <= max_side:
            return file_bytes
        ratio = max_side / max(w, h)
        new_size = (int(w * ratio), int(h * ratio))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return buf.getvalue()
    except Exception:
        return file_bytes


def _normalize_bbox(raw: Any) -> list[float] | None:
    if raw is None or not isinstance(raw, (list, tuple)) or len(raw) < 1:
        return None
    first = raw[0]
    if isinstance(first, (int, float)) and len(raw) >= 4:
        x1, y1, x2, y2 = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
        if x2 <= x1:
            x1, x2 = min(x1, x2), max(x1, x2)
        if y2 <= y1:
            y1, y2 = min(y1, y2), max(y1, y2)
        return [x1, y1, x2, y2]
    if isinstance(first, (list, tuple)) and len(first) >= 2:
        try:
            xs = [float(p[0]) for p in raw]
            ys = [float(p[1]) for p in raw]
        except TypeError, ValueError, IndexError:
            return None
        return [min(xs), min(ys), max(xs), max(ys)]
    return None


def _layout_to_results(layout_parsing_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for page in layout_parsing_results:
        pruned = page.get("prunedResult") or {}
        if not isinstance(pruned, dict):
            continue
        blocks = pruned.get("parsing_res_list") or []
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            if not isinstance(block, dict):
                continue
            text = str(block.get("block_content") or "").strip()
            if not text:
                continue
            bbox = _normalize_bbox(block.get("block_bbox"))
            if bbox is None:
                continue
            score = block.get("block_score")
            conf = max(0.0, min(1.0, float(score))) if isinstance(score, (int, float)) else 1.0
            out.append({"text": text, "bbox": bbox, "confidence": conf})
    return out


async def _post_paddle_layout(
    client: httpx.AsyncClient,
    url: str,
    token: str,
    file_bytes: bytes,
) -> tuple[int, Any, dict[str, str]]:
    payload = {
        "file": base64.b64encode(file_bytes).decode("ascii"),
        "fileType": 1,
        "useDocOrientationClassify": False,
        "useDocUnwarping": False,
        "useChartRecognition": False,
    }
    headers = {
        "Authorization": f"token {token}",
        "Content-Type": "application/json",
    }
    resp = await client.post(url, json=payload, headers=headers)
    try:
        body = resp.json()
    except ValueError:
        body = None
    return resp.status_code, body, dict(resp.headers)


def _parse_retry_after(headers: dict[str, str], attempt: int) -> float:
    """从 Retry-After 头解析等待秒数，不存在则用指数退避 1s, 2s, 4s..."""
    raw = headers.get("retry-after", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return min(2**attempt, 30.0)


async def _call_paddle_with_retry(
    client: httpx.AsyncClient,
    url: str,
    token: str,
    file_bytes: bytes,
    max_retries: int,
    semaphore: asyncio.Semaphore,
) -> tuple[int, Any]:
    """带并发控制和 429 重试的上游调用。"""
    async with semaphore:
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            status, body, resp_headers = await _post_paddle_layout(client, url, token, file_bytes)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            if status != 429:
                if attempt > 0:
                    logger.info(
                        "paddle retry_succeeded attempt=%s http_status=%s elapsed_ms=%.2f",
                        attempt,
                        status,
                        elapsed_ms,
                    )
                return status, body

            # 429: 记录并退避重试
            body_repr = str(body)[:500] if body else "none"
            if attempt >= max_retries:
                logger.error(
                    "paddle rate_limited exhausted_retries attempts=%s http_status=429 "
                    "elapsed_ms=%.2f body=%s",
                    attempt + 1,
                    elapsed_ms,
                    body_repr,
                )
                return status, body

            wait = _parse_retry_after(resp_headers, attempt)
            logger.warning(
                "paddle rate_limited attempt=%s/%s http_status=429 elapsed_ms=%.2f "
                "wait_seconds=%.1f body=%s",
                attempt + 1,
                max_retries + 1,
                elapsed_ms,
                wait,
                body_repr,
            )
            await asyncio.sleep(wait)

        return status, body  # unreachable, satisfies type checker


@app.post("/ocr")
async def ocr(
    file: UploadFile | None = File(default=None),
    language: str = Form(default="en"),
):
    t_ocr = time.perf_counter()

    lang = language.strip().lower()
    if not LANGUAGE_PATTERN.fullmatch(lang):
        logger.warning("ocr rejected reason=invalid_language language=%r", language)
        return JSONResponse(
            status_code=400,
            content={"error": "invalid language: expected ISO 639-1 two-letter code"},
        )

    if file is None or not (file.filename or "").strip():
        logger.warning("ocr rejected reason=missing_file")
        return JSONResponse(
            status_code=400,
            content={"error": "missing or empty file field"},
        )

    file_bytes = await file.read()
    if not file_bytes:
        logger.warning("ocr rejected reason=empty_body filename=%s", file.filename)
        return JSONResponse(
            status_code=400,
            content={"error": "empty file body"},
        )

    raw_size = len(file_bytes)
    file_bytes = _maybe_resize_image(file_bytes)
    if len(file_bytes) != raw_size:
        logger.info("ocr resized original_bytes=%s resized_bytes=%s", raw_size, len(file_bytes))

    fname = file.filename or ""
    logger.info(
        "ocr accepted filename=%s language=%s file_bytes=%s",
        fname,
        lang,
        len(file_bytes),
    )

    token, url, timeout, concurrency, max_retries = _settings()
    if not token:
        logger.error("ocr failed reason=paddle_token_missing")
        return JSONResponse(
            status_code=500,
            content={"error": "PADDLE_ACCESS_TOKEN is not configured"},
        )

    semaphore = _get_semaphore(concurrency)

    try:
        t_up = time.perf_counter()
        async with httpx.AsyncClient(timeout=timeout) as client:
            status, body = await _call_paddle_with_retry(
                client, url, token, file_bytes, max_retries, semaphore
            )
        upstream_ms = (time.perf_counter() - t_up) * 1000
    except httpx.RequestError:
        logger.exception(
            "ocr upstream request error url_host=%s", url.split("://")[-1].split("/")[0]
        )
        return JSONResponse(
            status_code=500,
            content={"error": "upstream OCR request failed"},
        )

    if status != 200 or not isinstance(body, dict):
        body_repr = str(body)[:500] if body else "none"
        logger.error(
            "ocr upstream bad response http_status=%s body_is_dict=%s body=%s",
            status,
            isinstance(body, dict),
            body_repr,
        )
        return JSONResponse(
            status_code=500,
            content={"error": "upstream OCR request failed"},
        )

    err_code = body.get("errorCode")
    if err_code not in (None, 0, "0"):
        msg = body.get("errorMsg") or "upstream OCR error"
        logger.error(
            "ocr upstream business error errorCode=%r errorMsg=%s",
            err_code,
            msg[:500] if isinstance(msg, str) else msg,
        )
        return JSONResponse(
            status_code=500,
            content={"error": str(msg)},
        )

    result = body.get("result")
    if not isinstance(result, dict):
        logger.error("ocr invalid body shape missing_result_dict")
        return JSONResponse(
            status_code=500,
            content={"error": "invalid upstream response"},
        )

    layout = result.get("layoutParsingResults")
    if not isinstance(layout, list):
        logger.error("ocr invalid body shape layoutParsingResults_not_list")
        return JSONResponse(
            status_code=500,
            content={"error": "invalid upstream response: missing layoutParsingResults"},
        )

    t_map = time.perf_counter()
    typed_layout = [p for p in layout if isinstance(p, dict)]
    results = _layout_to_results(typed_layout)
    map_ms = (time.perf_counter() - t_map) * 1000
    total_ms = (time.perf_counter() - t_ocr) * 1000

    logger.info(
        "ocr success upstream_http=%s upstream_ms=%.2f map_ms=%.2f results_count=%s total_ms=%.2f",
        status,
        upstream_ms,
        map_ms,
        len(results),
        total_ms,
    )
    return {"results": results}
