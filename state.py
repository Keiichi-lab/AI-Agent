"""
状態定義モジュール - エージェントの状態を管理するTypeDict
"""
from typing import TypedDict, Literal, List
from langchain_core.documents import Document


class AgentState(TypedDict):
    """エージェントのワークフロー全体で共有される状態"""
    question: str                                    # ユーザーからの元の質問
    documents: List[Document]                        # 検索されたDocumentオブジェクトのリスト
    generation: str                                  # LLMによって生成された最終回答
    route: Literal["web", "internal", "general"]     # ルーティング結果
    is_relevant: bool                                # ドキュメントの関連性評価結果
