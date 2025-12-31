"""
グラフモジュール - LangGraphワークフローの構築
"""
from langgraph.graph import StateGraph, END

from state import AgentState
from nodes import (
    router_node,
    internal_search_node,
    web_search_node,
    evaluate_retrieval_node,
    generate_answer_node,
    general_response_node,
)


def create_workflow():
    """エージェントのワークフローグラフを構築してコンパイル"""
    workflow = StateGraph(AgentState)

    # ノードをグラフに追加
    workflow.add_node("router", router_node)
    workflow.add_node("internal_search", internal_search_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("evaluate_retrieval", evaluate_retrieval_node)
    workflow.add_node("generate_answer", generate_answer_node)
    workflow.add_node("general_response", general_response_node)

    # エントリーポイントを設定
    workflow.set_entry_point("router")

    # ① ルーター後の分岐
    workflow.add_conditional_edges(
        "router",
        lambda state: state["route"],
        {
            "internal": "internal_search",
            "web": "web_search",
            "general": "general_response"
        }
    )

    # ② 社内検索後 → 評価へ
    workflow.add_edge("internal_search", "evaluate_retrieval")

    # ③ 評価後の分岐（自己修正ループ）
    workflow.add_conditional_edges(
        "evaluate_retrieval",
        lambda state: "yes" if state["is_relevant"] else "no",
        {
            "yes": "generate_answer",  # 関連性があれば回答生成へ
            "no": "web_search",        # 関連性がなければWeb検索へ
        }
    )

    # ④ Web検索後 → 回答生成へ
    workflow.add_edge("web_search", "generate_answer")

    # ⑤ 終点
    workflow.add_edge("generate_answer", END)
    workflow.add_edge("general_response", END)

    # グラフをコンパイルして返す
    return workflow.compile()
