# Meowsformer — 开发概览

> 项目总览与快速启动见根目录 [`README.md`](../README.md)  
> 模块详解与协议细节见 [`docs/technical-reference.md`](./technical-reference.md)  
> 测试命令与覆盖范围见 [`docs/project-testing.md`](./project-testing.md)  
> 历史阶段报告保留在 [`docs/batch-reports/`](./batch-reports/)（仅供参考，以当前主线文档与代码为准）

---

## 1. 当前架构（单一主线）

Meowsformer 已收敛为单一主线架构：**Vue 3 前端 SPA + FastAPI WebSocket 流式后端（`/ws/translate`）**。

历史上实验过的 Flet 移动端（`src/flet_mobile/`）、REST 上传端点（`/api/translate`, `/api/v1/translate`）、PSOLA/DSP 合成引擎（`src/engine/`）及 ChromaDB/RAG 管线（`app/db/`、`rag_service`）已全部移除，不再维护。

```text
Browser (Vue 3 + TypeScript + Tailwind)
  │  WebSocket /ws/translate (16 kHz 16-bit PCM + JSON config/stop)
  ▼
FastAPI (main.py + app/api/ws_endpoints.py)
  ├── 异步非阻塞中间转写 (in-memory WAV + 有界 PCM 缓冲 + Whisper 错误退避)
  ├── 滚动推测 LLM 目标标签生成 (GPT-4o via AsyncInstructor, 4 个计分维度)
  ├── 并行 Stop 收尾 (最终转写 ∥ 推测任务等待，文本相似则复用缓存)
  └── 确定性加权 Jaccard 匹配 (483 条 CatMeows 样本 + 可选品种 +0.05 boost, clamp <= 1.0)
        └── 返回 base64 WAV + 匹配标签 + 理由
```

---

## 2. 技术栈

| 类别 | 技术 |
|------|------|
| **后端语言与框架** | Python 3.12 (3.10+)、FastAPI、Uvicorn、Starlette WebSocket |
| **数据校验与配置** | Pydantic V2、`pydantic-settings` |
| **AI / 转写** | OpenAI API（`whisper-1`、`gpt-4o`），`AsyncOpenAI` + `instructor` |
| **音频封装** | `numpy`、`soundfile`（纯内存 WAV 编码，运行时无需 FFmpeg） |
| **离线数据工具** | `tools/download_datasets.py`（`zenodo-get` + 安全归档解压）、`tools/build_tags.py`（`librosa`） |
| **前端** | Vue 3、Vue Router（History 模式）、TypeScript、Vite 5、Tailwind CSS |
| **日志** | `loguru`（默认输出至 stderr；`LOG_FILE` 显式配置时才写文件） |
| **测试** | Python `unittest`（事件驱动异步测试，零真实 API 调用） |
| **部署** | 多阶段 `Dockerfile`（Node 构建 Vue → `static/ui`，Python 运行 FastAPI，监听 `PORT=8080`）+ Fly.io |

---

## 3. 搭建与运行

### 后端

```bash
python -m venv .venv
# source .venv/bin/activate  (或 Windows: .\.venv\Scripts\Activate.ps1)
pip install -r requirements.txt

# 配置 .env（必填 OPENAI_API_KEY）
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 前端开发

```bash
cd src/ui
npm ci
npm run dev
```

Vite 运行在 `http://localhost:5173`，将 `/ws`、`/health`、`/stats` 代理至 `http://localhost:8000`。

### 离线语料与标签工具（按需）

`assets/audio_db/registry.json` 与 `assets/audio_db/tagged_samples.json` 已随仓库提供；如需本地播放匹配出的 WAV 文件，先下载语料：

```bash
python -m tools.download_datasets
# 如需重算标签索引：
python -m tools.build_tags
```

---

## 4. 关键运行时约定

- **SPA History Fallback：** 当 `static/ui/index.html` 存在时，FastAPI 为 `/about`、`/privacy` 等前端路由回退返回 `index.html`，同时拒绝路径穿越与缺失静态资源（返回 404）。
- **无副作用启动与测试：** 未配置 `LOG_FILE` / `STATS_FILE` 时，运行服务或测试不会在工作目录生成 `app.log` 或 `stats.json`。
- **CORS 规范：** 默认允许本地 Vite 开发源，永不将 `allow_origins=["*"]` 与 `allow_credentials=True` 组合。
- **AdSense 配置：** 广告位 ID 默认使用真实单元 ID，可通过 `VITE_ADSENSE_SLOT_*` 覆盖；桌面双侧广告栏仅在 `xl`（`>=1280px`）视口挂载渲染。
- **部署详情：** Docker 与 Fly.io 见 [`docs/deployment-fly.md`](./deployment-fly.md)。
