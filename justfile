# lit-ocr — 常用任务（需要已安装 https://github.com/casey/just ）

set dotenv-load := false

default:
    @just --list

# 安装运行时 + 开发依赖
sync:
    uv sync --all-groups

# Ruff：仅检查
lint:
    uv run ruff check .

# Ruff：自动修复可修复项
lint-fix:
    uv run ruff check --fix .

# Ruff：格式化
format:
    uv run ruff format .

# Ruff：CI 用（不写入文件）
format-check:
    uv run ruff format --check .

# ty 类型检查
typecheck:
    uv run ty check

# 一次跑完 lint + format 检查 + ty
check: lint format-check typecheck

# 本地启动 API（默认 8080，与 ocr-spec 示例一致）
serve host="0.0.0.0" port="8080":
    uv run uvicorn main:app --host {{host}} --port {{port}}

# 开发模式热重载
dev host="0.0.0.0" port="8080":
    uv run uvicorn main:app --host {{host}} --port {{port}} --reload
