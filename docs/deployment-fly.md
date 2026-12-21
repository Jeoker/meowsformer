# Docker 与 Fly.io 部署

本地开发见 [`README.md`](../README.md) 与 [`development-overview.md`](./development-overview.md)。本文描述多阶段 Docker 镜像与 Fly.io 部署配置。

---

## Docker 镜像

| 文件 | 作用 |
|------|------|
| [`Dockerfile`](../Dockerfile) | 多阶段镜像：`node:20-bookworm-slim` 构建 `src/ui` → `static/ui`；`python:3.12-slim-bookworm` 运行 FastAPI。 |
| [`requirements-docker.txt`](../requirements-docker.txt) | 容器运行时精简依赖（不含离线工具 `librosa`、`zenodo-get` 及测试依赖）。 |
| [`.dockerignore`](../.dockerignore) | 缩小构建上下文：忽略 `src/ui/node_modules`、`src/ui/dist`、`assets/raw_data`、`docs`、`tests`、宿主 `requirements.txt` 等。 |

### 系统包与端口

- 系统依赖：仅需 `libsndfile1`（供 `soundfile` 进行内存 WAV 编码），无需 `ffmpeg` 或 ChromaDB。
- 端口：镜像暴露 `EXPOSE 8080` 且默认 `ENV PORT=8080`，启动命令为 `uvicorn main:app --host 0.0.0.0 --port ${PORT}`。
- 本地运行镜像时将宿主端口映射到容器 `8080`：

```bash
docker build -t meowsformer .
docker run --rm -p 8000:8080 --env-file .env meowsformer
```

### 构建参数 `FETCH_DATA`

设置 `--build-arg FETCH_DATA=true` 时，镜像构建阶段会临时安装 `zenodo-get`、执行 `python -m tools.download_datasets` 下载并安全解压 Zenodo 语料，再卸载 `zenodo-get`，使容器内可直接读取匹配出的 WAV 文件。`fly.toml` 默认开启 `FETCH_DATA = "true"`。

### 可选环境变量

- `OPENAI_API_KEY`（必填）：通过 `fly secrets set` 或 `--env-file` 注入，勿写入镜像。
- `LLM_MODEL`（默认 `gpt-4o`）、`WHISPER_LANGUAGE`（默认空，自动检测）。
- `CORS_ALLOW_ORIGINS`（同源部署无需设置）。
- `LOG_FILE` / `STATS_FILE`（默认不写本地文件；容器环境推荐直接采集 stderr 日志）。

---

## Fly.io

- [`fly.toml`](../fly.toml) 中 `internal_port = 8080`，健康检查路径 `GET /health`。
- 常用命令：

```bash
fly auth login
fly secrets set OPENAI_API_KEY=sk-...
fly deploy
fly status
fly logs
```

### 验收检查

1. `GET /health` 返回 200 且包含 `"status": "ok"` 与 `"samples_loaded"`。
2. `GET /`、`GET /about`、`GET /privacy` 均返回 200（SPA history fallback）。
3. `WS /ws/translate` 完成录音流式转写、标签匹配与猫叫播放。
4. 本地可使用 `bash scripts/run_e2e_test.sh` 执行端到端冒烟验证（自动映射宿主 `8000` 到容器 `8080`）。
