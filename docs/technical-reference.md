# Meowsformer — 技术参考手册

本文档记录当前 Vue 3 + WebSocket 主线的目录结构、模块职责、匹配算法与协议细节。  
项目总览见 [`README.md`](../README.md)，测试说明见 [`docs/project-testing.md`](./project-testing.md)。

---

## 1. 目录结构

```text
/
├── main.py                                    # FastAPI 工厂 (create_app)、lifespan、CORS、/health、/stats、SPA 回退
├── app/
│   ├── request_stats.py                       # 内存请求计数（路径基数上限 + 可选原子落盘）
│   ├── api/
│   │   └── ws_endpoints.py                    # WebSocket /ws/translate、异步中间转写、滚动推测、并行 Stop
│   ├── core/
│   │   ├── config.py                          # Pydantic Settings (.env)
│   │   └── api_client.py                      # OpenAI / AsyncOpenAI / AsyncInstructor 客户端工厂
│   ├── data/
│   │   └── meow_catalog.py                    # 标签词汇表与规则打标引擎（供离线 build_tags 使用）
│   ├── schemas/
│   │   └── ws_messages.py                     # WebSocket 消息与 TargetTagSet / TaggedSampleInfo 模型
│   └── services/
│       ├── sample_matcher.py                  # 4 维归一化加权 Jaccard 匹配引擎 + 品种 boost clamp
│       ├── sound_selection_service.py         # Async LLM 目标标签生成 + SpeculativeCache + 线程化 WAV base64
│       └── streaming_transcription_service.py # 有界 PCM 缓冲 + 奇数字节安全 + 内存 WAV + Whisper 错误退避
├── src/ui/                                    # Vue 3 + TypeScript + Vite + Tailwind SPA
│   ├── index.html, package.json, vite.config.ts
│   ├── tsconfig.json, tsconfig.node.json      # 均启用 noEmit，构建不产出 vite.config.js/.d.ts
│   ├── public/
│   │   ├── ads.txt
│   │   └── examples/example-meow.wav
│   └── src/
│       ├── main.ts, App.vue, index.css, env.d.ts
│       ├── router/index.ts                    # createWebHistory: /, /about, /privacy
│       ├── config/adsense.ts                  # AdSense 发布商与默认单元 ID（可由 VITE_* 覆盖）
│       ├── types/api.ts                       # 镜像后端 WS Pydantic 模型
│       ├── composables/
│       │   ├── useStreamingTranslation.ts     # WS 状态机、麦克风采集与重采样至 16kHz、完整生命周期清理
│       │   ├── useAudioPreview.ts             # base64 WAV → Blob → ObjectURL 播放
│       │   └── useConsent.ts                  # AdSense 同意状态与按需脚本加载
│       ├── pages/
│       │   ├── TranslatePage.vue
│       │   ├── AboutPage.vue
│       │   └── PrivacyPage.vue
│       └── components/
│           ├── ads/ (AdUnit.vue, ConsentBanner.vue, PageSideAds.vue)
│           └── translate/ (DemoHero, ConnectionStatus, BreedPreference, RecordingDeck,
│                           LiveFeed, ErrorBanner, ResultSection, ResultCard, HowItWorks, TrustAndLimits)
├── assets/audio_db/
│   ├── registry.json                          # 483 条 CatMeows 元数据
│   └── tagged_samples.json                    # 预生成的多维标签索引
├── tools/
│   ├── download_datasets.py                   # Zenodo 下载 + 安全 zip/tar 解压 + registry 构建
│   ├── build_tags.py                          # 离线声学特征提取（librosa）与标签构建
│   └── test_api_key.py                        # OpenAI API 连通性检查脚本
├── scripts/
│   └── run_e2e_test.sh                        # Docker (-p 8000:8080) / 本地 E2E 冒烟脚本
├── tests/                                     # 聚焦主线 unittest 测试套件
├── Dockerfile, fly.toml, .dockerignore
├── requirements.txt                           # 完整依赖（含测试与离线工具）
└── requirements-docker.txt                    # 容器运行时最小依赖
```

---

## 2. 配置与启动 (`app/core/config.py`, `main.py`, `app/request_stats.py`)

### `Settings`

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `OPENAI_API_KEY` | `"sk-placeholder"` | OpenAI API 密钥 |
| `DEBUG_MODE` | `False` | FastAPI debug 与本地 reload 开关 |
| `LLM_MODEL` | `"gpt-4o"` | `sound_selection_service` 使用的模型名 |
| `WHISPER_LANGUAGE` | `""` | 可选 ISO-639-1 语言代码；为空则由 Whisper 自动检测 |
| `CORS_ALLOW_ORIGINS` | `""` | 逗号分隔的允许源；为空默认 `http://localhost:5173,http://127.0.0.1:5173`；支持 `"*"` 且恒定 `allow_credentials=False` |
| `LOG_FILE` | `None` | 显式设置时在 lifespan 启动阶段添加 loguru 文件输出；默认不生成 `app.log` |
| `STATS_FILE` | `None` | 显式设置时加载并周期/关停原子写入计数；默认纯内存计数 |

### Lifespan、Health 与 SPA 回退

- `create_app(ui_static_dir=None)` 使用 FastAPI `lifespan` 上下文管理器：启动时加载 `tagged_samples.json` 与 `request_stats` 并创建周期保存任务；关停时取消保存任务并执行最后一次保存。
- `GET /health` 返回 `{"status": "ok", "app": "Meowsformer", "samples_loaded": <int>}`。
- `GET /stats` 返回 `uptime_seconds`、`total_translate_calls`（统计 `/ws/translate`）和 `requests_by_path`（超过 200 条独立路径后归并到 `__other__`）。
- 当 `static/ui/index.html` 存在时，兜底路由按路径安全校验（`relative_to`）直接返回已有静态文件，对缺失静态资源与保留前缀（`api/`、`ws/`、`assets/`）返回 404，对前端客户端路由（`/`、`/about`、`/privacy`）返回 `index.html`。

---

## 3. 匹配引擎 (`app/services/sample_matcher.py`)

匹配引擎对 LLM 输出的 `TargetTagSet` 在 **4 个计分维度** 上计算归一化加权 Jaccard 相似度（已移除 `breed_voice` 维度权重与提示词项）：

| 维度 | 权重 |
|------|------|
| `emotion` | `1/3` |
| `intent` | `1/3` |
| `acoustic` | `1/6` |
| `social_context` | `1/6` |

- 权重总和为 `1.0`；若某些维度在目标标签中为空，按非空维度的权重和做归一化，保证基础分始终位于 `[0.0, 1.0]`。
- 若客户端指定了 `breed_preference` 且样本品种匹配，则施加 `BREED_BOOST = 0.05` 并截断至 `min(1.0, score)`。
- 排序规则：`(-score, sample.id)`，保证确定性。

---

## 4. 流式转写服务 (`app/services/streaming_transcription_service.py`)

- **有界 PCM 缓冲：** 默认上限 60 秒 16 kHz 16-bit mono（`1,920,000` 字节，偶数对齐）；`add_chunk()` 超出上限时截断并返回 `False`。
- **奇数字节安全：** `_pcm_to_wav_bytes()` 丢弃末尾单个不成帧字节，避免 `np.frombuffer(..., np.int16)` 抛 `ValueError`。
- **纯内存 WAV：** 通过 `io.BytesIO` + `soundfile.write(..., format="WAV", subtype="PCM_16")` 生成带 `.name = "audio.wav"` 的内存文件对象提交给 `AsyncOpenAI`，不写临时磁盘文件。
- **错误退避与并发保护：** 中间转写失败时按指数退避 `5s → 10s → 20s → 30s`（成功后重置）；`_in_flight` 标志防止并发重复触发。

---

## 5. WebSocket 协议与并发流程 (`app/api/ws_endpoints.py`)

### 协议限制与校验

- 文本控制帧上限 `4,096` 字节；须为合法 JSON 对象，按 `WSConfigMessage` 校验 `config`，未知类型与异常统一返回脱敏错误信息，不向客户端泄漏内部异常字符串。
- 单个二进制音频帧上限 `262,144` 字节（256 KiB）；触发缓冲上限时提示客户端一次。

### 非阻塞与取消机制

1. 接收循环中满足 `should_transcribe()` 且无在途中间任务时，以独立后台任务 `_run_intermediate_transcription()` 运行 Whisper，不阻塞后续音频帧或 `stop` 接收。
2. 中间文本按 `_word_count()`（CJK 字符与拉丁词分离计数，避免中文在 `split()` 中被重复计数）达到 `>= 5` 词时，取消旧推测任务并启动新 `_speculative_analysis()`。
3. 收到 `stop` 后：
   - 取消在途中间任务；
   - 并行启动 `transcribe_final()` 与等待推测任务（超时 5s 则取消并回收）；
   - 若 `SpeculativeCache.is_similar(final_text)` 命中则复用标签，否则重新调用 `generate_target_tags()`；
   - 调用 `select_and_encode()`（WAV 读取通过 `asyncio.to_thread` 执行）并发送 `WSResultMessage`；
   - 在 `finally` 中调用 `await session.areset()` 重置单轮状态（保留 `breed_preference` 与连接）。
4. 连接断开或异常退出时，`finally` 中调用 `await session.areset()` 取消并等待所有后台任务结束。

---

## 6. 前端关键实现 (`src/ui/`)

- **`useStreamingTranslation.ts`：** 复用已打开连接时同样发送最新 `config`（含清空品种为 `null`）；隔离陈旧 socket 回调；连接意外断开或麦克风权限等待期间被取消时自动释放 `MediaStream` 与音频节点；`ScriptProcessorNode` 通过零增益 `GainNode` 接入输出避免扬声器回声。
- **`adsense.ts` / `PageSideAds.vue` / `AdUnit.vue`：** 三个广告位默认使用真实单元 ID；侧栏广告通过 `matchMedia("(min-width: 1280px)")` 条件挂载，且 `AdUnit` 在元素宽度为 0 时不触发 `adsbygoogle.push({})`。
- **`tsconfig.json` / `tsconfig.node.json`：** 均启用 `"noEmit": true`，构建脚本执行 `vue-tsc --noEmit && tsc --noEmit -p tsconfig.node.json && vite build`。
