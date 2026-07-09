# SafeGuard RAG 检索引擎 — 设计思路与代码详解

> 本文档面向学习者，逐层讲解 RAG（检索增强生成）管线的设计思路、核心概念和代码实现。
> 本项目的 RAG 系统是全自研的，没有依赖 LangChain/LlamaIndex 等框架。

---

## 目录

1. [RAG 是什么，为什么全自研](#1-rag-是什么为什么全自研)
2. [管线全景：8 步检索流程](#2-管线全景8-步检索流程)
3. [分层详解](#3-分层详解)
   - [3.1 RuleFilter — 规则过滤层](#31-rulefilter--规则过滤层)
   - [3.2 QueryRewriter — 查询改写层](#32-queryrewriter--查询改写层)
   - [3.3 HybridChunker — 混合切块层](#33-hybridchunker--混合切块层)
   - [3.4 EmbeddingService — 向量嵌入层](#34-embeddingservice--向量嵌入层)
   - [3.5 QdrantService — 向量存储层](#35-qdrantservice--向量存储层)
   - [3.6 RAGService — 核心编排层](#36-ragservice--核心编排层)
4. [设计亮点深度解读](#4-设计亮点深度解读)
5. [对外暴露的 API](#5-对外暴露的-api)
6. [与 LangChain RAG 的对比](#6-与-langchain-rag-的对比)

---

## 1. RAG 是什么，为什么全自研

### 1.1 一句话理解 RAG

**RAG = 检索 + 生成**。LLM 回答用户问题之前，先从知识库里检索相关资料，把资料和问题一起塞给 LLM。这样 LLM 的回答就有了事实依据，而不是凭空编造。

```
用户问：刷单诈骗有什么特征？
           │
           ▼
    ┌──────────────┐
    │  RAG 检索管线  │  ← 本文重点
    │  从知识库找到   │
    │  相关文档片段   │
    └──────┬───────┘
           │  Top-5 相关片段
           ▼
    ┌──────────────┐
    │    LLM       │
    │  Prompt:      │
    │  【问题】xxx   │
    │  【参考资料】yyy│
    └──────┬───────┘
           │
           ▼
      结构化回答
```

### 1.2 为什么不用 LangChain 的 RAG

LangChain 提供了 `RecursiveCharacterTextSplitter` + `Chroma/FAISS` 这条默认路径，但有三件事它做不好：

| 需求 | LangChain 默认做法 | 我们的做法 |
|------|-------------------|-----------|
| 反诈领域的专有术语匹配 | 通用语义检索，容易漏掉"杀猪盘""安全账户"这类行话 | 规则过滤层用 25+ 反诈关键词做前置匹配 |
| 短查询（"被骗了怎么办"）召回率低 | 不做查询扩展 | QueryRewriter 按诈骗类型和意图做词典扩展 |
| 向量服务不可用时 | 直接报错 | 三层降级：SiliconFlow → 字符 n-gram → 纯关键词 |
| 检索结果冗余 | 无去重 | Embedding 余弦相似度去重（阈值 0.92） |
| 按章节结构的文档切分 | 只按字符数切 | 固定窗口 + 段落（按 `##`/`###`/`【`）双层混合 |

核心思路：**LangChain 解决 80% 的问题，剩下 20% 的领域特化需求必须自研**。

---

## 2. 管线全景：8 步检索流程

一次 RAG 查询经过以下完整流程：

```
用户查询: "有人打电话说我涉嫌洗钱要转账到安全账户"
    │
    ▼
┌─────────────────────────────────────────────────────┐
│ ① RuleFilter 规则过滤                                │
│    命中: "转账"→0.75, "安全账户"→0.95, "洗钱"→0.95  │
│    类别: DIRECT_ACTION, IMPERSONATION               │
│    风险评分: 0.95                                    │
├─────────────────────────────────────────────────────┤
│ ② QueryRewriter 查询改写                             │
│    原始: "有人打电话说我涉嫌洗钱要转账到安全账户"        │
│    扩展: + "冒充公检法 资金核查 涉嫌犯罪 配合调查..."   │
├─────────────────────────────────────────────────────┤
│ ③ HybridChunker 查询切块                             │
│    长查询切为 1 个块（不超 chunkSize）                 │
├─────────────────────────────────────────────────────┤
│ ④ EmbeddingService 生成查询向量                      │
│    SiliconFlow BGE-M3 → 1024 维向量                  │
│    (不可用时降级: 字符 n-gram 哈希向量)                │
├─────────────────────────────────────────────────────┤
│ ⑤ QdrantService 向量检索                             │
│    HNSW 索引 + Cosine 距离 + payload filter          │
│    召回 Top-20 候选                                  │
│    (Qdrant 不可用时: ConcurrentHashMap 内存回退)      │
├─────────────────────────────────────────────────────┤
│ ⑥ 关键词加权评分                                     │
│    每篇候选文档与命中关键词做匹配打分                   │
│    命中"安全账户"→+0.95, "转账"→+0.75                │
├─────────────────────────────────────────────────────┤
│ ⑦ Cross-encoder Rerank                              │
│    SiliconFlow BGE-Reranker-V2-M3                   │
│    对 Top-10 候选做精排                               │
│    不可用时跳过                                       │
├─────────────────────────────────────────────────────┤
│ ⑧ 多因子融合评分 + Embedding 去重 + Top-5 返回        │
│    score = rerank×0.5 + vector×0.3 + keyword×0.2    │
│    余弦相似度 > 0.92 的视为重复，保留评分更高的         │
│    最终返回 Top-5                                     │
└─────────────────────────────────────────────────────┘
```

---

## 3. 分层详解

### 3.1 RuleFilter — 规则过滤层

**文件**: `backend/.../rag/RuleFilter.java`

**作用**: 在语义检索之前，用关键词规则做第一层过滤。如果命中了明确的反诈模式，后续的向量检索会加上 payload filter 缩小范围。

#### 3.1.1 规则来源

规则从 `classpath:config/rules.json` 加载，支持热重载。如果文件不存在则使用内置默认规则。

```java
// RuleFilter.java - 内置默认规则（JSON 文件不可用时的兜底）
private void loadDefaultRules() {
    rules = new ArrayList<>();
    // 直接行为类 — 一旦出现就要高度警惕
    for (String kw : List.of("转账","汇款","打款","验证码","银行卡号","屏幕共享",
            "安全账户","保证金","解冻费")) {
        rules.add(new FraudRule(kw, 1.0, "DIRECT_ACTION"));
    }
    // 冒充类
    for (String kw : List.of("冒充","公检法","公安局","检察院","熟人")) {
        rules.add(new FraudRule(kw, 0.9, "IMPERSONATION"));
    }
    // 诱导类
    for (String kw : List.of("高回报","稳赚不赔","内幕消息","月入过万")) {
        rules.add(new FraudRule(kw, 0.85, "INDUCEMENT"));
    }
    // 紧急施压类 — 权重最高，诈骗常用手段
    for (String kw : List.of("紧急","逾期","冻结","涉嫌犯罪")) {
        rules.add(new FraudRule(kw, 0.95, "URGENCY_PRESSURE"));
    }
}
```

每条规则有三个字段：
- `keyword`: 匹配词
- `weight`: 权重（0~1），越高越危险
- `category`: 类别（`DIRECT_ACTION` / `IMPERSONATION` / `INDUCEMENT` / `URGENCY_PRESSURE` / `SCAM_TYPE`）

#### 3.1.2 打分逻辑

```java
public RuleResult match(String text) {
    // 1. 找出所有命中的规则
    Set<FraudRule> matched = new HashSet<>();
    for (FraudRule rule : rules) {
        if (text.toLowerCase().contains(rule.getKeyword())) {
            matched.add(rule);
        }
    }
    // 2. 评分 = 最高分×0.6 + 平均分×0.4
    //    这样少量高危词也能拿到高分，同时多词命中也会加分
    double finalScore = maxScore * 0.6 + avgScore * 0.4;
}
```

**为什么是 0.6/0.4 而不是简单取最大值**：如果用户说"我要转账给安全账户"，两个 1.0 权重的词都命中，maxScore=1.0，avgScore=1.0，finalScore=1.0。如果用户只说"转账"，只有 maxScore=1.0，avgScore=1.0——但多词命中意味着更高置信度。`max×0.6 + avg×0.4` 在这个场景下区分不开。实际意图是：单高危词 = 高风险（1.0×0.6+1.0×0.4=1.0），多高危词更确定但分数已封顶。这个设计偏向"宁可误报不可漏报"的反诈业务需求。

#### 3.1.3 规则结果如何影响后续检索

```java
// RAGService.query() 中
RuleFilter.RuleResult ruleResult = ruleFilter.match(queryText);

// 如果命中了具体类别，构建 payload filter 缩小 Qdrant 搜索范围
if (ruleResult.isMatched() && !ruleResult.getCategories().isEmpty()) {
    String cat = ruleResult.getCategories().get(0);
    if (cat.equals("SCAM_TYPE") || cat.equals("IMPERSONATION")) {
        payloadFilter = Map.of("tags", ruleResult.getMatchedKeywords().get(0));
    }
}
```

这是个关键的**检索加速**手段：Qdrant 的 payload filter 可以跳过不相关的向量段，在百万级文档时效果显著。

### 3.2 QueryRewriter — 查询改写层

**文件**: `backend/.../rag/QueryRewriter.java`

**作用**: 用户查询往往很短（"被骗了怎么办""这是骗子吗"），短查询在向量空间中信息量不足，语义召回率低。QueryRewriter 用领域词典做查询扩展。

#### 3.2.1 扩展词典

```java
// 两类词典：诈骗类型扩展 + 用户意图扩展

// 类型扩展：命中某个诈骗类型关键词时，追加该类型的常见关联词
SCAM_TYPE_EXPANSIONS.put("冒充公检法", List.of(
    "安全账户", "资金核查", "涉嫌犯罪", "通缉令", "配合调查", "加密通话"
));

// 意图扩展：命中某种用户意图时，追加该场景的常见搜索词
INTENT_EXPANSIONS.put("被骗了怎么办", List.of(
    "报警流程", "诈骗补救", "冻结账户", "110", "96110", "证据保存", "维权"
));
```

#### 3.2.2 否定/疑问语气的处理

```java
// 检测否定词 — 用户可能在问"这是不是骗子"而非报告被骗
boolean hasNegation = NEGATION_WORDS.stream().anyMatch(lower::contains);
// 否定模式下，类型扩展只取前 3 个词，避免过度扩展导致跑偏
```

#### 3.2.3 短查询兜底

```java
// 少于 8 个字的查询，如果没有任何词典命中，追加通用防骗扩展词
if (expansions.isEmpty() && original.length() < 8) {
    expansions.add("防诈骗");
    expansions.add("识别方法");
    expansions.add("防范");
}
```

#### 3.2.4 改写效果示例

| 原始查询 | 改写后 |
|---------|--------|
| "被骗了怎么办" | "被骗了怎么办 报警流程 诈骗补救 冻结账户 110 96110 证据保存 维权" |
| "刷单" | "刷单 防诈骗 识别方法 防范"（短查询兜底） |
| "这是杀猪盘吗" | "这是杀猪盘吗 交友 恋爱 网恋 内幕消息 博彩"（否定词命中，只取前 3 个） |

### 3.3 HybridChunker — 混合切块层

**文件**: `backend/.../rag/HybridChunker.java`

**作用**: 把反诈知识文档（`anti_fraud_knowledge.txt`）切成小块，每块生成一个向量。切块策略直接影响检索质量——切太大语义不精确，切太小上下文断裂。

#### 3.3.1 两种切块策略

**策略 A：固定窗口滑动切块**

```java
public List<ChunkResult> fixedWindowChunk(String document, ...) {
    int chunkSize = 256;   // 每块 256 字
    int overlap = 32;       // 相邻块重叠 32 字
    int step = chunkSize - overlap;  // 步长 224

    int pos = 0;
    while (pos < document.length()) {
        int end = Math.min(pos + chunkSize, document.length());
        // 关键：在句子边界处截断，不在词中间断开
        if (end < document.length()) {
            int sentenceEnd = findSentenceBoundary(document, end, chunkSize / 2);
            if (sentenceEnd > pos) end = sentenceEnd;
        }
        chunks.add(document.substring(pos, end).trim());
        pos += step;
    }
}
```

**句子边界对齐**是自研 RAG 的亮点之一。`findSentenceBoundary` 在 `end` 附近向前搜索 `。！？\n；` 等句子结束符，确保每块都以完整句子结尾。

**策略 B：段落切块**

```java
public List<ChunkResult> sectionBasedChunk(String document, ...) {
    // 按 ## / ### / 【 / --- 等 Markdown 标题分割
    List<String> paragraphs = splitBySection(document);

    for (String para : paragraphs) {
        if (para.length() <= maxSize) {
            chunks.add(para);  // 短段落直接作为一块
        } else {
            // 长段落再做滑动窗口切分
            // ...
        }
    }
}
```

段落切块保持了知识文档的**章节结构**——"## 冒充公检法诈骗"这个标题下的内容不会被切到两块里去，检索时匹配到的内容有完整的上下文。

#### 3.3.2 合并去重

```java
public List<ChunkResult> hybridChunk(String document, ...) {
    List<ChunkResult> fixedChunks = fixedWindowChunk(document, ...);
    List<ChunkResult> sectionChunks = sectionBasedChunk(document, ...);

    // 按 chunkId 合并，固定窗口优先
    Map<String, ChunkResult> merged = new LinkedHashMap<>();
    for (ChunkResult chunk : fixedChunks) merged.put(chunk.getChunkId(), chunk);
    for (ChunkResult chunk : sectionChunks) {
        if (!merged.containsKey(chunk.getChunkId())) merged.put(chunk.getChunkId(), chunk);
    }
}
```

### 3.4 EmbeddingService — 向量嵌入层

**文件**: `backend/.../rag/EmbeddingService.java`

**作用**: 将文本转换为高维向量。这是整个 RAG 管线中**设计最精巧的模块**——它的降级策略让系统在任何条件下都能运行。

#### 3.4.1 主路径：SiliconFlow BGE

```java
private List<Float> callEmbeddingAPI(String text) {
    Map<String, Object> request = new LinkedHashMap<>();
    request.put("model", "BAAI/bge-large-zh-v1.5");  // 1024 维中文向量模型
    request.put("input", text);

    // Bearer Auth → POST → 解析 response.data[0].embedding
}

// 批量嵌入：一次请求获取多个文本的向量，减少 API 调用次数
public List<List<Float>> batchGetEmbedding(List<String> texts) {
    // 先用缓存过滤已计算过的文本
    // 未缓存的一起发 batch API
}
```

**批量嵌入**是一个重要的性能优化：知识库有几百个切块，逐条调 API 需要几百次 HTTP 请求。batch API 一次搞定。

#### 3.4.2 三级降级策略

```
SiliconFlow BGE-M3 可用？
  ├── YES → 调用 API，结果缓存到 Caffeine
  └── NO  → 字符 n-gram 哈希向量（本地计算）
                │
                ├── 1-gram：单字频率哈希
                ├── 2-gram：双字频率哈希（权重×0.5）
                └── 3-gram：三字频率哈希（权重×0.25）
                │
                └── L2 归一化
```

```java
// EmbeddingService.java - 字符 n-gram 回退嵌入
private List<Float> fallbackEmbedding(String text) {
    if (text == null || text.isBlank()) return zeroVector();

    double[] features = new double[dim];  // dim = 1024

    // 1-gram: 单字频率 → 哈希到 1024 维向量
    for (int i = 0; i < len; i++) {
        int idx = Math.abs(text.charAt(i) * 31) % dim;
        features[idx] += 1.0;
    }
    // 2-gram: 双字频率 → 捕获词级信息，权重减半
    for (int i = 0; i < len - 1; i++) {
        int idx = Math.abs((text.charAt(i)*31 + text.charAt(i+1)) * 17) % dim;
        features[idx] += 0.5;
    }
    // 3-gram: 三字频率 → 捕获短语级信息，权重再减半
    for (int i = 0; i < len - 2; i++) {
        int idx = Math.abs((text.charAt(i)*31 + text.charAt(i+1)*17 + text.charAt(i+2)) * 7) % dim;
        features[idx] += 0.25;
    }

    // L2 归一化 → 使余弦相似度有效
    return normalize(features);
}
```

**为什么要这样设计**：不是简单返回零向量，而是用字符 n-gram 频率做哈希。相似文本会有相似的字符分布，因此回退向量的余弦相似度仍然有意义。这比返回零向量好得多——零向量与任何向量的相似度都是 0/0（未定义），无法做任何检索。

**需要明确的是**：这种回退嵌入的语义精度远不如 BGE，它只能当 BGE 不可用时的最后保险。在生产环境中应确保 SiliconFlow API Key 已配置。

#### 3.4.3 Cross-encoder Rerank

```java
public List<Double> rerank(String query, List<String> documents) {
    // 调用 SiliconFlow BGE-Reranker-V2-M3
    // 与 embedding 不同：rerank 是 cross-encoder，同时看 query 和 document
    // 精度远高于 bi-encoder（embedding + cosine），但计算代价大
    // 所以只对 Top-10 候选做 rerank
}
```

**bi-encoder vs cross-encoder**：

| | bi-encoder（Embedding） | cross-encoder（Rerank） |
|------|------|------|
| 原理 | query 和 doc 分别编码，算余弦 | query 和 doc 拼在一起编码 |
| 速度 | 快（向量检索 O(logN)） | 慢（每对都要过模型） |
| 精度 | 一般 | 高（能捕捉交叉语义） |
| 用量 | 全量候选 | 只对 Top-10 |

这就是为什么管线里先做 embedding 检索（召回 Top-20），再对 Top-10 做 rerank 精排——兼顾了速度与精度。

### 3.5 QdrantService — 向量存储层

**文件**: `backend/.../rag/QdrantService.java`

**作用**: 存储和搜索向量。使用 Qdrant 向量数据库（HNSW 索引 + Cosine 距离），Qdrant 不可用时自动切换到内存回退。

#### 3.5.1 初始化

```java
@PostConstruct
public void init() {
    baseUrl = String.format("http://%s:%d", ragConfig.getQdrantHost(), ragConfig.getQdrantPort());
    try {
        // 健康检查
        ResponseEntity<String> resp = restTemplate.getForEntity(baseUrl + "/healthz", ...);
        if (resp.getStatusCode().is2xxSuccessful()) {
            useRealQdrant = true;
            ensureCollection(collectionName, embeddingDimension);
        }
    } catch (Exception e) {
        // 降级到内存回退
        handleQdrantUnavailable(e.getMessage());
    }
}
```

#### 3.5.2 搜索（带降级）

```java
public List<ScoredResult> searchFrom(List<Float> queryVector, int topK,
                                      Map<String, String> payloadFilter,
                                      String collectionName) {
    if (!useRealQdrant) {
        // 内存回退：ConcurrentHashMap + parallelStream + 余弦相似度
        return searchFallback(queryVector, topK, payloadFilter, collectionName);
    }

    // Qdrant REST API：POST /collections/{name}/points/search
    Map<String, Object> request = new LinkedHashMap<>();
    request.put("vector", queryVector);
    request.put("limit", topK);
    request.put("filter", Map.of("must", mustConditions));  // payload filter
    // ...
}
```

#### 3.5.3 内存回退实现

```java
private List<ScoredResult> searchFallback(List<Float> queryVector, int topK,
                                           Map<String, String> payloadFilter,
                                           String collectionName) {
    Map<String, StoredVector> store = fallbackStore.get(collectionName);

    return store.entrySet().parallelStream()
        .filter(entry -> matchFilter(entry, payloadFilter))
        .map(entry -> new ScoredResult(
            entry.getKey(),
            cosineSimilarity(queryVector, entry.getValue().vector),
            entry.getValue().metadata
        ))
        .filter(r -> r.score > 0)
        .sorted((a, b) -> Double.compare(b.score, a.score))
        .limit(topK * 3)  // 内存回退时召回 3 倍，补偿精度损失
        .collect(Collectors.toList());
}
```

#### 3.5.4 批量插入 + UUID 兼容

```java
public void batchInsertTo(List<String> chunkIds, ...) {
    // 每 100 条一批
    for (int batchStart = 0; batchStart < chunkIds.size(); batchStart += 100) {
        // Qdrant 1.7+ 要求 point ID 是 unsigned integer 或 UUID
        // 业务 chunkId 形如 "fixed_anti_fraud_knowledge.txt_0" 不合法
        // 用 UUID v3 派生：同样输入永远同样输出
        point.put("id", toQdrantId(chunkIds.get(i)));
        // ...
    }
}

static String toQdrantId(String chunkId) {
    return UUID.nameUUIDFromBytes(chunkId.getBytes(StandardCharsets.UTF_8)).toString();
}
```

**UUID v3 的妙处**：`UUID.nameUUIDFromBytes()` 是确定性哈希——同样的 `chunkId` 永远生成同样的 UUID。这意味着重启后重新插入不会产生重复数据，Qdrant 会自动覆盖同 ID 的旧点。

### 3.6 RAGService — 核心编排层

**文件**: `backend/.../rag/RAGService.java`

**作用**: 串联以上所有组件，实现完整的 8 步检索管线。这是 RAG 系统的"指挥中心"。

#### 3.6.1 query() 主方法

```java
public List<RagQueryResult> query(String queryText) {
    // 1. Caffeine 缓存检查
    List<RagQueryResult> cached = ragResultCache.getIfPresent(cacheKey);
    if (cached != null) return cached;

    // 2. 规则过滤
    RuleFilter.RuleResult ruleResult = ruleFilter.match(queryText);

    // 3. 查询改写
    QueryRewriter.RewriteResult rewriteResult = queryRewriter.rewrite(queryText);
    String searchQuery = rewriteResult.getRewritten();

    // 4. 混合切块（查询侧）
    List<String> queryChunks = hybridChunker.chunkQuery(searchQuery);

    // 5. 逐块向量检索
    for (String chunk : queryChunks) {
        // 关键词匹配
        Set<String> matchedKeywords = matchKeywords(queryText);

        // Payload filter（规则命中时缩小范围）
        Map<String, String> payloadFilter = ...;

        // 向量检索（Qdrant 或内存回退）
        List<QdrantService.ScoredResult> vectorResults = qdrantService.search(...);

        // 候选结果构建（附关键词分数）
        for (QdrantService.ScoredResult vr : vectorResults) {
            allResults.add(RagQueryResult.builder()
                .vectorScore(vr.score)
                .keywordScore(computeKeywordScore(content, matchedKeywords))
                .build());
        }
    }

    // 6. Cross-encoder rerank（Top-10）
    allResults = applyRerank(searchQuery, allResults);

    // 7. 多因子融合评分
    for (RagQueryResult r : allResults) {
        double combined = r.getReRankScore() * 0.5    // rerank 最准，权重大
                        + r.getVectorScore() * 0.3     // 向量次之
                        + r.getKeywordScore() * 0.2;   // 关键词辅助
        r.setScore(combined);
    }

    // 8. Embedding 去重（相似度 > 0.92 的保留高分者）
    List<RagQueryResult> deduplicated = embeddingDeduplicate(allResults);

    // 9. 排序取 Top-5 + 注入规则结果 + 写缓存
    List<RagQueryResult> finalResults = deduplicated.stream()
        .sorted((a, b) -> Double.compare(b.getScore(), a.getScore()))
        .limit(ragConfig.getFinalTopK())  // 默认 5
        .collect(Collectors.toList());

    ragResultCache.put(cacheKey, finalResults);
    return finalResults;
}
```

#### 3.6.2 多因子融合评分的权重设计

```java
if (embeddingAvailable && hasRerank) {
    score = rerankScore * 0.5 + vectorScore * 0.3 + keywordScore * 0.2;
} else if (embeddingAvailable) {
    score = vectorScore * 0.6 + keywordScore * 0.4;
} else {
    score = keywordScore;  // 纯关键词，无向量
}
```

三种场景下权重不同：

| 场景 | rerank | vector | keyword |
|------|--------|--------|---------|
| 全功能（embedding + rerank 都可用） | 0.5 | 0.3 | 0.2 |
| 无 rerank（只有 embedding） | - | 0.6 | 0.4 |
| 无 embedding（纯关键词） | - | - | 1.0 |

rerank（cross-encoder）精度最高，所以给它最大权重。vector（bi-encoder）次之。keyword 是兜底——即使向量服务全挂，关键词匹配也能给出有意义的排序。

#### 3.6.3 Caffeine 缓存

```java
// 查询结果缓存，避免短时间内重复请求反复走完整管线
private final Cache<String, List<RagQueryResult>> ragResultCache;

// key = "rag:" + queryText.lower().trim()
// 热加载时 invalidateAll()
```

---

## 4. 设计亮点深度解读

### 4.1 三级降级体系

```
┌────────────────────────────────────────────┐
│ Level 1: 全功能                             │
│ SiliconFlow BGE + Qdrant HNSW + Rerank    │
├────────────────────────────────────────────┤
│ Level 2: 半功能                             │
│ Qdrant 挂了 → ConcurrentHashMap 内存回退    │
│ （仍然支持余弦相似度搜索 + payload filter）   │
├────────────────────────────────────────────┤
│ Level 3: 仅关键词                            │
│ SiliconFlow 也挂了 → 字符 n-gram 哈希向量    │
│ （降级为纯关键词匹配，但仍然有排序能力）        │
└────────────────────────────────────────────┘
```

每一层降级都是**自动的**、**无感的**——不需要运维手动切换，代码在每次请求时动态检测服务可用性。

### 4.2 句子边界对齐

混合切块的 `findSentenceBoundary` 方法确保每块以完整句子结尾。对比：

```
                    ← chunk boundary (naive) →
   "...请立即拨打110报警。如果已经转账，请马上联系银行冻结账户。"
                    ↑                     ↑
               bad cut here          good cut here
```

如果在"110报警"后面就切断了，下一块以"如果已经转账"开头，缺少上下文。句子边界对齐避免了这个问题。

### 4.3 规则过滤先于向量检索

这是一个**漏斗**设计：

```
全量查询
    │
    ▼
规则过滤（快，关键词）→ 缩小范围 + 生成 payload filter
    │
    ▼
向量检索（慢，语义）  → 在缩小后的范围内搜索
```

顺序很重要——如果先做向量检索再做规则过滤，就会浪费计算资源在不相关的向量上。

---

## 5. 对外暴露的 API

Java 后端的 RAG 相关接口（供 Python Agent Service 和前端调用）：

| 端点 | 方法 | 说明 | 调用方 |
|------|------|------|--------|
| `GET /api/rag/query?q=...` | GET | RAG 检索，返回 Top-5 结果 | Python Agent / 前端 |
| `GET /api/rag/stats` | GET | 知识库统计（总块数、主题列表） | 管理后台 |
| `POST /api/rag/reload` | POST | 热重载知识库 | 管理后台 |
| `POST /api/analyze/cot` | POST | CoT 思维链分析（旧版） | 旧版前端 |
| `POST /api/analyze/react` | POST | ReAct 推理分析（旧版） | 旧版前端 |

Python Agent Service（`tools.py` 中的 `search_knowledge`）通过 `GET /api/rag/query?q=...` 调用 RAG。

---

## 6. 与 LangChain RAG 的对比

| 维度 | LangChain 默认 RAG | SafeGuard 自研 RAG |
|------|-------------------|-------------------|
| 切块 | `RecursiveCharacterTextSplitter`（只看字符数） | 固定窗口 + 段落双层混合 + 句子边界对齐 |
| 检索 | 单路向量检索 | 规则过滤 → 查询改写 → 向量检索 → 关键词加权 → rerank |
| 评分 | 单一相似度 | 三因子融合：rerank×0.5 + vector×0.3 + keyword×0.2 |
| 去重 | 无 | Embedding 余弦相似度去重（阈值 0.92） |
| 降级 | 直接抛异常 | 三级自动降级，系统永不挂 |
| 领域知识 | 无 | 25+ 反诈关键词权重表 + 诈骗类型扩展词典 |
| 向量库 | Chroma/FAISS（嵌入式） | Qdrant（独立服务 + 内存回退） |
| Embedding | OpenAI（通用） | SiliconFlow BGE-M3（中文优化）+ n-gram 回退 |

**如果要给面试官讲**，核心句式是：

> "LangChain 的默认 RAG 在通用场景够用，但我们针对反诈领域做了四件事：
> 规则过滤前置、双向混合切块、多因子融合评分、三级降级容错。
> 其中字符 n-gram 回退嵌入确保了 Embedding API 全挂时系统仍有基本的检索能力。"

---

## 附录：文件索引

| 文件 | 职责 | 关键行数 |
|------|------|---------|
| `rag/RAGService.java` | 核心编排，串联 8 步管线 | ~400 |
| `rag/RuleFilter.java` | 关键词规则过滤，支持热加载 | ~150 |
| `rag/QueryRewriter.java` | 查询改写，领域词典扩展 | ~130 |
| `rag/HybridChunker.java` | 固定窗口 + 段落混合切块 | ~150 |
| `rag/EmbeddingService.java` | BGE 嵌入 + n-gram 回退 + rerank | ~250 |
| `rag/QdrantService.java` | Qdrant 向量库 + 内存回退 | ~300 |
| `rag/ChunkResult.java` | 切块结果 DTO | ~30 |
| `controller/RAGController.java` | REST API 入口 | ~80 |
