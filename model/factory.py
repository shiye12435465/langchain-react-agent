import os
from abc import ABC, abstractmethod
from typing import Optional
from langchain_core.embeddings import Embeddings
from langchain_community.chat_models.tongyi import BaseChatModel
from langchain_community.embeddings import DashScopeEmbeddings
class CustomDashScopeEmbeddings(DashScopeEmbeddings):
    """为 text-embedding-v4 等有批量上限的模型做分批封装，避免修改第三方库源码。"""

    def embed_documents(self, texts, **kwargs):
        batch_size = 10
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            results.extend(super().embed_documents(batch, **kwargs))
        return results

from langchain_community.chat_models.tongyi import ChatTongyi
from utils.config_handler import rag_conf


class BaseModelFactory(ABC):
    @abstractmethod
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        pass


class ChatModelFactory(BaseModelFactory):
    def generator(self)->Optional[Embeddings | BaseChatModel]:
        return ChatTongyi(model=os.getenv("CHAT_MODEL_NAME", rag_conf["chat_model_name"]))


class EmbeddingsFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return CustomDashScopeEmbeddings(model=os.getenv("EMBEDDING_MODEL_NAME", rag_conf["embedding_model_name"]))


chat_model = ChatModelFactory().generator()

embed_model = EmbeddingsFactory().generator()
