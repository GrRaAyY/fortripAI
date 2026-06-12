# Note QA MVP

一个基于个人笔记的最小可运行 AI 问答助手。用户上传笔记后，系统解析文本、切分段落、建立本地检索索引，并让大模型只基于检索到的笔记片段回答问题。

## 项目目标

本项目只追求满足核心要求的 MVP：

- 支持上传个人笔记。
- 支持基于已上传笔记提问。
- 回答必须带引用编号。
- 引用能回到真实原文片段、文件名、页码或段落号。
- 证据不足时明确拒答。
- 可部署为公网可访问的 FastAPI 应用。

## 功能取舍

已实现：

- 单用户模式。
- 支持 `txt`、`md`、`pdf`。
- PDF 使用 `pypdf` 抽取文本。
- SQLite 保存文档、片段和问答日志。
- 本地文件保存原始上传文件。
- 本地 hashing embedding + numpy 余弦相似度检索。
- OpenAI compatible Chat API 生成受约束答案。
- 单页完成上传、处理、索引重建和问答。

暂不实现：

- 登录和多用户隔离。
- OCR 和扫描版 PDF。
- `docx`、图片、网页抓取。
- 向量数据库、rerank、多路召回。
- 多轮对话、流式输出、Agent 工作流。

这些取舍是为了尽快跑通“上传笔记 -> 检索证据 -> 受约束问答 -> 引用溯源”的核心链路。

## 技术栈

- Python 3.10+
- FastAPI
- Jinja2
- SQLite
- pypdf
- numpy
- httpx

## 本地运行

1. 创建并激活虚拟环境。

2. 安装依赖：

```bash
pip install -r requirements.txt
```

3. 配置环境变量。复制 `.env.example` 为 `.env`，并填写：

```env
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
CHAT_MODEL=qwen3.6-27b
CHAT_TEMPERATURE=0
ANSWER_MAX_TOKENS=800
```

4. 启动服务：

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

5. 打开：

```text
http://127.0.0.1:8000
```

## 使用流程

1. 在页面选择一个或多个 `txt`、`md`、`pdf` 文件。
2. 点击“上传并建立索引”。
3. 等待页面显示上传、解析、切分和索引重建完成。
4. 在提问框输入问题。
5. 查看答案和下方引用证据。

## API

### `POST /api/upload`

上传一个或多个文件，返回每个文件的 `document_id`。

### `POST /api/process`

批量解析并切分文档。

请求示例：

```json
{
  "document_ids": [1, 2, 3]
}
```

### `POST /api/index/rebuild`

基于 `chunks` 表重建本地向量索引。

### `POST /api/ask`

基于已上传笔记提问。

请求示例：

```json
{
  "question": "当前系统支持哪些文件格式？",
  "top_k": 8
}
```

响应包含：

- `answer`
- `citations`
- `enough_evidence`
- `message`

## 问答与溯源流程

1. 系统先把问题转换成本地向量。
2. 使用 numpy 从本地索引中检索 top-k 相关片段。
3. 如果最高相似度过低，直接拒答。
4. 如果证据足够，只把检索到的片段发送给 Chat API。
5. Prompt 要求模型只能基于证据回答，并为关键判断添加 `[1]` 形式引用。
6. 后端只接受能映射回真实 chunk 的引用。
7. 前端展示答案、引用编号、文件名、页码、段落号和原文片段。

## 证据不足处理

当检索结果为空、相似度过低、模型返回无有效引用，或模型输出无法解析时，系统返回固定拒答：

```text
当前已上传笔记没有足够依据回答该问题。下面是系统检索到的最接近片段，但它们不足以直接支持结论。
```

拒答时仍会展示最接近的候选片段，方便人工核验。

## Docker 运行

构建镜像：

```bash
docker build -t note-qa-mvp .
```

运行容器：

```bash
docker run --rm -p 8000:8000 --env-file .env -v ./data:/app/data note-qa-mvp
```

## Fly.io 部署建议

1. 安装并登录 Fly CLI。
2. 创建应用：

```bash
fly launch
```

3. 设置环境变量：

```bash
fly secrets set OPENAI_API_KEY=your-api-key
fly secrets set OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
fly secrets set CHAT_MODEL=qwen3.6-27b
fly secrets set CHAT_TEMPERATURE=0
fly secrets set ANSWER_MAX_TOKENS=800
```

4. 为持久化数据创建 volume，并挂载到 `/app/data`。

5. 部署：

```bash
fly deploy
```

## 验证清单

- `/health` 返回 `{"status":"ok"}`。
- 页面可以上传 `txt`、`md`、`pdf`。
- 上传后能自动处理文档并重建索引。
- 对笔记中存在答案的问题，系统返回答案和引用。
- 引用原文能够支撑答案。
- 对笔记外问题，系统返回 `enough_evidence=false` 和拒答文案。

## Embedding 配置

当前默认使用本地语义 embedding：

```env
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=BAAI/bge-small-zh
EMBEDDING_BATCH_SIZE=32
EMBEDDING_QUERY_PREFIX=为这个句子生成表示以用于检索相关文章：
```

运行前需要安装：

```bash
pip install sentence-transformers
```

首次重建索引时会加载或下载 `BAAI/bge-small-zh`。切换 embedding provider 或 embedding model 后，必须重新点击“上传并建立索引”或调用：

```text
POST /api/index/rebuild
```

如果只是本地调试、暂时不想加载模型，可以显式设置：

```env
EMBEDDING_PROVIDER=hashing
```

注意：hashing 只是兜底方案，检索精度明显弱于 `BAAI/bge-small-zh`。
