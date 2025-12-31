"""
ノードモジュール - LangGraphの各ノード（処理ステップ）を定義
"""
from typing import Literal
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain

from config import llm
from state import AgentState
from tools import internal_knowledge_search, web_search


# --- 構造化出力の定義 ---

class RouteQuery(BaseModel):
    """ユーザーの質問を分類するための構造化出力"""
    route: Literal["general", "internal", "web"]


class GradeDocuments(BaseModel):
    """ドキュメントの関連性を評価するための構造化出力"""
    is_relevant: bool
    reason: str


# 構造化出力を強制するLLMチェインを作成
router = llm.with_structured_output(RouteQuery)
grader = llm.with_structured_output(GradeDocuments)

# RAG回答生成用のチェイン
rag_prompt = ChatPromptTemplate.from_template(
    "情報:\n{context}\n\n上記の情報だけを使って、質問に答えてください:\n{input}"
)
rag_chain = create_stuff_documents_chain(llm, rag_prompt)


# --- ノード関数 ---

def router_node(state: AgentState) -> dict:
    """ユーザーの質問を分析し、適切なルートに振り分ける"""
    print("--- ノード: ルーター ---")
    prompt = f"""
    ユーザーからの以下の質問の意図を分析し、最も適切なルートを'general'、'internal'、'web'の中から一つだけ選んで分類してください。

    1. **general**: 質問が単純な挨拶、感謝、または一般的な会話である場合。
        例: 「こんにちは」「ありがとう」「調子はどう？」

    2. **internal**: 質問が社内のIT規定、資産管理（PC交換など）、ライセンス申請に関する具体的な知識を必要とする場合。
        例: 「PCの交換条件は？」「ライセンスの申請方法を教えて」

    3. **web**: 上記のいずれにも当てはまらない、最新の技術情報や一般的な知識に関する質問の場合。
        例: 「LangGraphの最新バージョンは？」「今日の東京の天気は？」

    質問: "{state['question']}"
    """
    result = router.invoke(prompt)
    print(f"-> ルーティング結果: {result.route}")
    return {"route": result.route}


def internal_search_node(state: AgentState) -> dict:
    """社内ナレッジベースを検索する"""
    print("--- ノード: 社内ナレッジ検索 ---")
    docs = internal_knowledge_search.invoke(state["question"])
    return {"documents": docs}


def web_search_node(state: AgentState) -> dict:
    """Webで情報を検索する"""
    print("--- ノード: Web検索 ---")
    docs = web_search.invoke(state["question"])
    return {"documents": docs}


def evaluate_retrieval_node(state: AgentState) -> dict:
    """取得したドキュメントの関連性を評価する"""
    print("--- ノード: ドキュメント評価 ---")
    retrieved_docs = "\n\n".join([d.page_content for d in state['documents']])

    prompt = f"""
    ユーザーの質問に対して、以下のドキュメントは関連性があり、回答の根拠として十分ですか？
    'is_relevant' を true または false で、その理由(reason)を簡潔に述べてください。

    ドキュメント:
    {retrieved_docs}

    ユーザーの質問: {state['question']}
    """
    result = grader.invoke(prompt)
    print(f"-> 評価結果: {'関連性あり' if result.is_relevant else '関連性なし'} (理由: {result.reason})")
    return {"is_relevant": result.is_relevant}


def generate_answer_node(state: AgentState) -> dict:
    """検索結果を基に回答を生成する"""
    print("--- ノード: 回答生成 (RAG/Web) ---")
    generation = rag_chain.invoke({
        "input": state["question"],
        "context": state["documents"]
    })
    return {"generation": generation}


def general_response_node(state: AgentState) -> dict:
    """一般的な会話（雑談）に応答する"""
    print("--- ノード: 一般応答 (雑談) ---")
    generation = llm.invoke(state["question"]).content
    return {"generation": generation}
