# lit-ocr

LiteParse 兼容的 OCR HTTP 服务：将 `POST /ocr`（multipart 图片）转发到 Paddle 云端 layout-parsing，并返回 `text` + `bbox` + `confidence`。

## 运行

1. 复制环境变量模板：`cp .env.sample .env`，在 `.env` 中填写 `PADDLE_ACCESS_TOKEN`。
2. 安装依赖：`just sync` 或 `uv sync --all-groups`。
3. 启动：`just serve` 或 `just dev`（热重载），等价于 `uv run uvicorn main:app --host 0.0.0.0 --port 8080`。

## 开发

- 代码检查与类型检查：`just check`（Ruff + ty）
- 单独运行：`just lint` / `just format` / `just typecheck`

需安装 [just](https://github.com/casey/just)；也可直接 `uv run ruff check .`、`uv run ty check`。

## 自测

```bash
curl -X POST http://localhost:8080/ocr \
  -F "file=@your.png" \
  -F "language=en"
```

与 LiteParse 联用：`lit parse document.pdf --ocr-server-url http://localhost:8080/ocr`

API 约定见 [ocr-spec.md](ocr-spec.md)。

## 日志

请求会写入 **控制台（stderr）** 与 **`LOG_FILE` 指向的轮转日志文件**（默认 `logs/lit-ocr.log`）。每条日志带 `request_id`；可传入请求头 `X-Request-ID` 与上游联调，响应中会回显同一 `X-Request-ID`。环境变量见 [.env.sample](.env.sample) 中的 `LOG_*`。**不记录 token 与文件内容。**
