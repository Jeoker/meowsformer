# Meowsformer — 测试文档

---

## 运行命令

### 后端单元测试（Python `unittest`）

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

### 前端类型检查与构建（Vue 3 + TypeScript + Vite）

```bash
cd src/ui
npm run build
```

### E2E 冒烟测试（Docker 或本地）

```bash
bash scripts/run_e2e_test.sh
```

---

## 测试套件概览

所有后端测试均不调用真实 OpenAI 接口、不依赖外网、不依赖任意墙钟 `sleep`（异步并发场景使用 `asyncio.Event` 确定性同步），且运行后不在工作树产生 `app.log` 或 `stats.json`。

| 测试文件 | 覆盖模块 | 覆盖要点 |
|----------|----------|----------|
| `tests/test_api_client.py` | `app/core/api_client.py`, `app/core/config.py` | OpenAI / AsyncOpenAI / AsyncInstructor 工厂、配置默认值与已移除旧字段、CORS 解析、服务客户端懒加载缓存 |
| `tests/test_meow_catalog.py` | `app/data/meow_catalog.py` | 标签词汇表、`tag_emotion` / `tag_intent` / `tag_acoustic` / `tag_social_context` / `tag_breed_voice` / `tag_sample_metadata` |
| `tests/test_sample_matcher.py` | `app/services/sample_matcher.py` | 4 维权重（无 `breed_voice`，和为 1.0）、部分维度归一化、加权 Jaccard、`BREED_BOOST=0.05` 与 `<=1.0` 截断、确定性并列排序、真实 `tagged_samples.json` 加载与缺失处理 |
| `tests/test_sound_selection_service.py` | `app/services/sound_selection_service.py` | 系统提示词不含 `breed_voice`、`generate_target_tags` 异步调用与脱敏兜底、`CancelledError` 传播、`SpeculativeCache`、`select_and_encode` 跳过缺失 WAV 与分值截断 |
| `tests/test_streaming_transcription_service.py` | `app/services/streaming_transcription_service.py` | 有界 PCM 缓冲截断、奇数字节安全编码、内存 WAV `BytesIO` 提交、Whisper 指数错误退避与恢复重置、最终转写失败回退 |
| `tests/test_ws_endpoints.py` | `app/api/ws_endpoints.py` | CJK/英文混排词数统计、入参校验与错误脱敏、非阻塞中间转写、滚动推测与取消、断开连接清理、并行 Stop（命中/未命中/超时/取消/回退）、跨轮次会话重置 |
| `tests/test_main_app.py` | `main.py`, `app/request_stats.py` | 主线路由注册、`/health` 与 `/stats`、lifespan 与按需 stats 原子落盘、路径基数上限、CORS 规范、默认不生成 `app.log`、SPA history fallback 与路径穿越拦截 |
| `tests/test_download_datasets.py` | `tools/download_datasets.py` | CatMeows 文件名解析、VA 规则、目录与 WAV 扫描、Zenodo 下载封装、ZIP/TAR 安全解压（拦截路径穿越与符号链接）、registry 构建与保存 |

共享测试常量位于 `tests/shared_params.py`（纯值常量，无业务导入）。

---

## 测试规范

- 统一使用标准库 `unittest` 与 `unittest.IsolatedAsyncioTestCase`。
- 异步时序验证优先使用 `asyncio.Event` / `asyncio.Queue` 实现确定性同步，避免固定 `sleep`。
- 所有临时文件写入 `tempfile.TemporaryDirectory()`，测试结束后清理，严禁污染工作树。
