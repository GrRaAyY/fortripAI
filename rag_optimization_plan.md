# RAG 检索精度优化方案

## 1. 当前问题诊断

当前 MVP 已经跑通了上传、解析、切分、索引、检索、问答和引用展示，但检索精度差是预期内的问题，主要原因不是问答模型，而是召回阶段太弱。

当前检索链路是：

1. `chunker.py` 把文档切成 chunk。
2. `embedding_service.py` 使用本地 2-gram hashing 生成 256 维向量。
3. `vector_index_service.py` 把向量保存到 `data/vectors/chunk_embeddings.npy`。
4. `retrieval_service.py` 对问题也生成 hashing 向量，然后用点积排序取 top-k。
5. `answerer.py` 只基于检索结果回答。

这导致几个明显问题：

- hashing embedding 只看字符片段重合，不理解语义。
- 问题和答案使用不同表达时，很容易召回失败。
- 当前没有关键词召回兜底，专有名词、编号、英文缩写也可能丢。
- 证据阈值只看最高相似度，分数本身又来自弱 embedding，容易误判证据不足。
- chunk 切分还存在中文标点正则乱码风险，可能导致片段边界不稳定。
- 没有检索评估集，优化后很难判断是否真的变好。

因此后续优化的优先级应是：先提升召回，再调阈值，再提升排序和引用质量。

## 2. 优化目标

本阶段目标不是做复杂 RAG 平台，而是在当前 MVP 架构上显著改善“文档中明明有答案但检索不出来”的问题。

验收目标：

- 对用户手工准备的 10 到 20 个问题，相关 chunk 至少进入 top-8。
- 对明显在笔记内的问题，`/api/ask` 不应因为检索失败而拒答。
- 对笔记外问题，仍能保持拒答，不因为放宽召回而胡编。
- 引用仍然映射到真实 chunk，不能只给整篇文档级引用。

## 3. 总体路线

按 MVP 后续优化的节奏，建议分三阶段做：

1. P0：低成本修复和可观测性。
2. P1：替换真正的语义 embedding。
3. P2：增加混合召回和轻量重排。

不建议一开始就上向量数据库、复杂 reranker 或 Agent。当前数据规模是 20 到 200 份笔记，本地 numpy + SQLite 仍然足够。

## 4. P0：低成本修复

### 4.1 修复 chunker 中文标点正则

当前 `chunker.py` 的 `SENTENCE_END_PATTERN` 疑似出现编码乱码，应该恢复为明确的中文标点：

```python
SENTENCE_END_PATTERN = re.compile(r".+?(?:[。？！；]|$)", re.S)
```

目的：

- 保证长段落能按中文句子切开。
- 避免过长 chunk 包含多个无关主题。
- 提升引用片段的可读性。

验收：

- 上传中文长段落文档后，chunk 不再异常过长。
- 问答引用片段不会大段混杂多个主题。

### 4.2 调整 chunk 大小

当前 txt/md 使用：

- `TEXT_MIN_CHUNK_CHARS = 150`
- `TEXT_MAX_CHUNK_CHARS = 400`
- `TEXT_OVERLAP_CHARS = 50`

建议调整为：

- `TEXT_MIN_CHUNK_CHARS = 250`
- `TEXT_MAX_CHUNK_CHARS = 700`
- `TEXT_OVERLAP_CHARS = 100`

PDF 保持或轻微收紧：

- `DEFAULT_MIN_CHUNK_CHARS = 300`
- `DEFAULT_MAX_CHUNK_CHARS = 800`
- `DEFAULT_OVERLAP_CHARS = 120`

原因：

- 当前 chunk 可能偏短，语义上下文不足。
- 稍微增大 chunk 可以让 embedding 包含完整事实。
- 保留重叠能降低答案被切断的概率。

验收：

- 同一文档切出的 chunk 数量不要暴涨。
- 每个 chunk 一般包含一个相对完整观点或事实。

### 4.3 增加检索调试信息

新增一个开发用接口或调试模式，优先建议新增接口：

```text
POST /api/debug/retrieve
```

它可以复用 `/api/retrieve`，但额外返回：

- top-k score
- chunk_id
- filename
- paragraph_label
- content 前 300 字

如果不想新增接口，也可以暂时在页面或日志中展示 `/api/retrieve` 结果。

目的：

- 用户发现“检索不出来”时，能先判断是 chunk 问题、embedding 问题还是阈值问题。
- 后续优化 embedding 时可以直接比较结果。

验收：

- 输入问题后能看到 top-k 候选片段和分数。

### 4.4 暂时放宽证据阈值

当前：

```python
MIN_EVIDENCE_SCORE = 0.2
```

在 hashing embedding 阶段，分数并不可靠。建议 P0 暂时改为：

```python
MIN_EVIDENCE_SCORE = 0.12
```

同时在 `answerer.py` 中继续让模型二次判断 `enough_evidence`，避免过度放宽后直接胡编。

注意：

- 这是临时措施，不是最终优化。
- 替换语义 embedding 后需要重新校准阈值。

验收：

- 明确存在答案的问题不再频繁被检索层提前拒答。
- 明确无关问题仍能在问答层拒答。

## 5. P1：替换真正语义 embedding

这是提升最大的一步。

当前 hashing embedding 只能作为 MVP 占位实现。后续应改成真正的语义 embedding API，并保持外部接口不变：

- `embed_text(text: str) -> np.ndarray`
- `embed_texts(texts: Sequence[str]) -> np.ndarray`

### 5.1 推荐方案

优先使用与当前 Chat API 同供应商的 OpenAI compatible embedding API。

当前 Chat API 已使用：

- `OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`
- `CHAT_MODEL=qwen3.6-27b`

建议新增配置：

```env
EMBEDDING_MODEL=需要开发前根据供应商文档确认
EMBEDDING_BATCH_SIZE=32
```

关键决策点：

- 如果希望部署简单、语义效果稳定，建议使用云端 embedding API。
- 如果希望完全本地运行、避免 embedding 调用费用，可以选择本地 sentence-transformers 中文模型，但会增加模型下载、部署体积和启动成本。

默认建议：

```text
先使用云端 embedding API。
```

原因：

- 当前项目已经依赖 Chat API。
- 无需下载本地模型。
- 部署体积小。
- 20 到 200 份笔记的 embedding 成本和延迟可接受。

### 5.2 实现方式

重构 `embedding_service.py`：

1. 保留当前函数签名。
2. 新增 API embedding 实现。
3. 将旧 hashing embedding 保留为 fallback，方便无 key 时本地调试。
4. 向量维度不要写死为 `256`，改为根据 API 返回向量自动确定。

建议结构：

```python
def embed_text(text: str) -> np.ndarray:
    return embed_texts([text])[0]

def embed_texts(texts: Sequence[str]) -> np.ndarray:
    if settings.embedding_provider == "api":
        return embed_texts_with_api(texts)
    return embed_texts_with_hashing(texts)
```

新增配置：

```env
EMBEDDING_PROVIDER=api
EMBEDDING_MODEL=...
EMBEDDING_BATCH_SIZE=32
```

### 5.3 索引兼容

当前 `vector_index_service.py` 使用：

```python
from app.services.embedding_service import EMBEDDING_DIM, embed_texts
```

替换语义 embedding 后需要改掉固定维度依赖：

- 空索引时可以保存 shape 为 `(0, 0)` 的矩阵。
- 非空索引时维度来自 API 返回结果。
- `load_chunk_index()` 不再依赖固定 `EMBEDDING_DIM`。

建议：

```python
EMPTY_EMBEDDINGS = np.zeros((0, 0), dtype=np.float32)
```

验收：

- 重建索引后 `.npy` 的 shape 应为 `(chunk_count, embedding_dim)`。
- `chunk_index.json` 数量应与矩阵行数一致。

### 5.4 失败处理

embedding API 失败时：

- 索引重建接口返回明确错误，不要生成半成品索引。
- 前端显示“索引重建失败”。
- 不建议静默 fallback 到 hashing，否则用户会误以为语义 embedding 已生效。

例外：

- 本地开发时如果 `EMBEDDING_PROVIDER=hashing`，可以明确使用 hashing。

## 6. P2：混合召回

替换语义 embedding 后，仍建议增加关键词召回兜底。

### 6.1 为什么需要混合召回

语义 embedding 对自然语言问答更强，但关键词召回对以下情况更稳：

- 人名、项目名、会议名
- 编号、日期、版本号
- 英文缩写
- 文件中特有术语
- 问题和答案字面高度重合的场景

### 6.2 最小实现

不引入 Elasticsearch，不引入 BM25 第三方库。先用 SQLite 中的 chunks 做本地关键词打分。

新增 `keyword_retrieval_service.py`：

1. 从数据库加载所有 chunk。
2. 对问题做简单分词或字符 n-gram。
3. 计算关键词重合分。
4. 返回 top-k keyword chunks。

中文 MVP 简化方案：

- 连续中文可用 2-gram / 3-gram。
- 英文、数字按空格和标点切 token。
- 文件名也可以参与轻量加权。

### 6.3 融合策略

在 `retrieval_service.py` 中融合两路结果：

- vector top 12
- keyword top 12
- 合并去重
- 用简单加权分排序

建议公式：

```text
final_score = 0.7 * normalized_vector_score + 0.3 * normalized_keyword_score
```

如果某个 chunk 只来自一路召回，另一项分数记 0。

验收：

- 专有名词问题即使语义向量没召回，也能通过 keyword 召回进入 top-k。
- 语义问题仍主要由 vector 召回支撑。

## 7. P3：轻量重排

如果 P1 + P2 后仍然存在 top-k 里相关片段排序靠后的问题，再做重排。

### 7.1 MVP 重排方案

不引入 rerank 模型，先用 Chat API 做小规模判断：

1. 取融合召回 top 12。
2. 让模型判断每个 chunk 是否直接支持问题。
3. 输出 chunk_id 列表和 support 分数。
4. 后端按 support 分数重排，取前 6 个给最终 answer prompt。

优点：

- 不需要新增模型供应商。
- 能显著降低“召回到了但没排进证据”的问题。

缺点：

- 增加一次模型调用。
- 延迟和成本更高。

默认建议：

```text
P3 暂不做，等 P1/P2 验证后再决定。
```

## 8. 评估集设计

优化 RAG 之前必须先有小评估集，否则只能凭感觉调。

新增文件：

```text
data/eval/retrieval_cases.json
```

格式：

```json
[
  {
    "question": "某个会议决定了什么？",
    "expected_keywords": ["会议名", "决定事项"],
    "expected_filename": "meeting.md",
    "note": "答案明确存在于该文件某段"
  }
]
```

首批准备 10 到 20 条即可：

- 5 条事实型问题。
- 5 条专有名词/编号问题。
- 3 条跨表述问题。
- 3 条无答案问题。

### 8.1 评估指标

先用人工友好的指标：

- Hit@8：top-8 是否包含相关 chunk。
- Hit@4：top-4 是否包含相关 chunk。
- Refusal pass：无答案问题是否拒答。

### 8.2 调试脚本

建议新增脚本：

```text
scripts/evaluate_retrieval.py
```

功能：

1. 读取 `retrieval_cases.json`。
2. 对每个问题调用检索服务。
3. 输出 top-k 文件名、段落、分数。
4. 根据 `expected_filename` 和 `expected_keywords` 粗略判断是否命中。

不要求首版完全自动准确，重点是让开发者快速比较优化前后。

## 9. 推荐开发顺序

### 第 1 步：修复 chunker 和阈值

文件：

- `app/services/chunker.py`
- `app/services/retrieval_service.py`

内容：

- 修复中文标点正则。
- 调整 chunk 大小和 overlap。
- 临时降低 `MIN_EVIDENCE_SCORE`。

验收：

- 重新上传并处理测试文档。
- 重建索引。
- 检查相关问题能否进入 `/api/retrieve` top-8。

### 第 2 步：增加检索调试能力

文件：

- `app/main.py`

内容：

- 新增 `/api/debug/retrieve` 或让前端临时展示 `/api/retrieve` 结果。

验收：

- 用户能看到问题对应的 top-k 候选片段。

### 第 3 步：建立检索评估集

文件：

- `data/eval/retrieval_cases.json`
- `scripts/evaluate_retrieval.py`

内容：

- 准备 10 到 20 个问题。
- 输出每个问题 top-k 检索结果。

验收：

- 能跑出优化前 baseline。

### 第 4 步：替换语义 embedding

文件：

- `app/config.py`
- `.env.example`
- `app/services/embedding_service.py`
- `app/services/vector_index_service.py`

内容：

- 增加 embedding 配置。
- 用 API embedding 替代 hashing。
- 取消固定 `EMBEDDING_DIM` 依赖。
- 重建索引。

验收：

- `.npy` 向量维度来自 API。
- 评估集 Hit@8 明显高于 baseline。

### 第 5 步：增加混合召回

文件：

- `app/services/keyword_retrieval_service.py`
- `app/services/retrieval_service.py`

内容：

- 增加关键词召回。
- 融合 vector 和 keyword 得分。

验收：

- 专有名词、编号、日期问题的召回明显提升。

### 第 6 步：重新校准拒答阈值

文件：

- `app/services/retrieval_service.py`
- `app/services/answerer.py`

内容：

- 根据评估集分数重新设置 `MIN_EVIDENCE_SCORE`。
- 保证无答案问题仍拒答。

验收：

- 有答案问题不轻易拒答。
- 无答案问题不轻易放行。

## 10. 需要用户决策的点

### 决策 1：embedding 使用云端还是本地

推荐：

```text
云端 embedding API。
```

原因：

- 当前项目已经使用云端 Chat API。
- 开发最快。
- 部署最简单。

可选：

```text
本地 sentence-transformers 中文模型。
```

代价：

- 需要下载模型。
- Docker 镜像更大。
- 部署和启动更慢。

### 决策 2：是否接受额外一次模型重排调用

推荐：

```text
先不做，等 P1/P2 后再看。
```

原因：

- 当前最大短板是召回，不是重排。
- 先替换 embedding 和混合召回，性价比最高。

### 决策 3：是否保留 hashing embedding fallback

推荐：

```text
保留，但必须显式设置 EMBEDDING_PROVIDER=hashing 才启用。
```

原因：

- 方便无网络环境调试。
- 避免 API 失败时静默退回低质量检索。

## 11. 最小推荐结论

如果只做最值得做的三件事，建议顺序是：

1. 修复 chunker 标点正则并调整 chunk 大小。
2. 替换为真实语义 embedding API。
3. 增加关键词召回兜底。

这三步完成后，当前“文档中有答案但检索不出来”的问题会明显改善，而且仍然保持 MVP 架构简单、可部署、可调试。
