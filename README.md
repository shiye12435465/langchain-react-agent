# LangChain ReAct Agent

基于 LangChain / LangGraph 的 ReAct 智能客服 Agent，集成 RAG 检索、工具调用与 Streamlit 界面。

## 二次开发改动

- 封装 `CustomDashScopeEmbeddings` 分批策略，解决 `text-embedding-v4` 单次 10 条上限，避免修改第三方库
- 模型名支持环境变量覆盖（`CHAT_MODEL_NAME` / `EMBEDDING_MODEL_NAME`）
- Middleware 增加工具调用耗时监控（成功/失败）
- RAG 空检索兜底，并实测分析 Chroma 相似度分数分布（0.51～0.65 重叠，阈值过滤不可行）
