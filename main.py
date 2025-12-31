"""
メインモジュール - エージェントの実行エントリーポイント
"""
from graph import create_workflow


def main():
    """エージェントを実行するメイン関数"""
    # ワークフローを作成
    app = create_workflow()

    print("=" * 50)
    print("RAG AI Agent - 自己修正機能付き")
    print("=" * 50)

    # --- ケース1: 単純な挨拶 ---
    print("\n--- ケース1: 一般応答パスのテスト ---")
    inputs1 = {"question": "こんにちは！調子はどうですか？"}
    result1 = app.invoke(inputs1)
    print("\n[最終回答]:\n", result1["generation"])

    print("\n" + "=" * 50 + "\n")

    # --- ケース2: 社内知識で解決できる質問 ---
    print("--- ケース2: 社内ナレッジパスのテスト ---")
    inputs2 = {"question": "PCの交換条件は？"}
    result2 = app.invoke(inputs2)
    print("\n[最終回答]:\n", result2["generation"])

    print("\n" + "=" * 50 + "\n")

    # --- ケース3: 社内知識になく、Web検索で解決する質問（自己修正） ---
    print("--- ケース3: 自己修正パスのテスト ---")
    inputs3 = {"question": "MATLABのライセンス申請方法について教えて"}
    result3 = app.invoke(inputs3)
    print("\n[最終回答]:\n", result3["generation"])


def interactive_mode():
    """対話モードでエージェントを実行"""
    app = create_workflow()

    print("=" * 50)
    print("RAG AI Agent - 対話モード")
    print("終了するには 'quit' または 'exit' と入力してください")
    print("=" * 50)

    while True:
        print()
        question = input("質問を入力してください: ").strip()

        if question.lower() in ["quit", "exit", "q"]:
            print("終了します。")
            break

        if not question:
            print("質問を入力してください。")
            continue

        result = app.invoke({"question": question})
        print("\n[回答]:\n", result["generation"])


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive_mode()
    else:
        main()
