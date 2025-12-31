"""
設定モジュール - 環境変数とLLMの設定
"""
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# .envファイルから環境変数を読み込み
load_dotenv()

# APIキーの取得
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# LLMインスタンスの作成
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
