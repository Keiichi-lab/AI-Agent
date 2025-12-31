"""
ツールモジュール - 社内ナレッジ検索とWeb検索ツール
"""
from typing import List
from langchain.tools import tool
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_tavily import TavilySearch

from config import TAVILY_API_KEY


def create_retriever():
    """ベクトルストアとRetrieverを作成"""
    # ダミーの社内ドキュメント
    documents = [
        Document(
            page_content="ソフトウェアのライセンス申請は、IT部門のポータルサイトから専用フォームを提出してください。",
            metadata={"source": "IT規定_v1.2"}
        ),
        Document(
            page_content="PCの交換は、入社から4年経過後、または重大な物理的損傷がある場合に申請可能です。",
            metadata={"source": "資産管理規定_v2.0"}
        )
    ]
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_documents(documents, embeddings)
    return vectorstore.as_retriever()


# Retrieverのインスタンスを作成
retriever = create_retriever()


@tool
def internal_knowledge_search(query: str) -> List[Document]:
    """社内のIT規定や資産管理に関するドキュメントを検索し、関連情報を返します。"""
    return retriever.invoke(query)


@tool
def web_search(query: str) -> List[Document]:
    """一般的な質問や、社内情報では解決しない場合に、Webで最新の情報を検索します。"""
    tavily_tool = TavilySearch(max_results=2, api_key=TAVILY_API_KEY)
    results = tavily_tool.invoke(query)
    return [Document(page_content=res) for res in results]
