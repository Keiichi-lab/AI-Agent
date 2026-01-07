# CLAUDE.md

This file provides guidance to Claude Code when working with this codebase.

## Project Overview

RAG AI Agent with self-correction capabilities using LangGraph. The agent routes user questions to appropriate sources (internal knowledge base, web search, or general conversation), evaluates retrieved information relevance, and automatically falls back to web search when internal knowledge is insufficient.

## Tech Stack

- **LangGraph** - Workflow/graph construction
- **LangChain** - LLM chains and prompt management
- **OpenAI GPT-4o-mini** - Language model
- **ChromaDB** - Vector database for internal knowledge
- **Tavily API** - Web search
- **Pydantic** - Structured output definitions

## Project Structure

```
AI-Agent/
├── main.py          # Entry point (demo/interactive mode)
├── config.py        # Environment variables and LLM configuration
├── state.py         # AgentState TypedDict definition
├── tools.py         # Tool definitions (RAG search, web search)
├── nodes.py         # LangGraph node functions
├── graph.py         # Workflow graph construction
└── requirements.txt # Dependencies
```

## Architecture Flow

1. **Router Node** - Analyzes question intent, routes to: `general`, `internal`, or `web`
2. **Internal Search Node** - Searches ChromaDB vector store
3. **Evaluate Retrieval Node** - Assesses document relevance (self-correction point)
4. **Web Search Node** - Falls back to Tavily web search if internal docs are not relevant
5. **Generate Answer Node** - RAG-based answer generation
6. **General Response Node** - Handles casual conversation

## Common Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run demo mode (3 test cases)
python main.py

# Run interactive mode
python main.py --interactive
```

## Environment Variables

Required in `.env` file:
- `OPENAI_API_KEY` - OpenAI API key
- `TAVILY_API_KEY` - Tavily API key for web search

## Key Implementation Details

- **Structured outputs** use Pydantic models (`RouteQuery`, `GradeDocuments`) in `nodes.py`
- **State management** via `AgentState` TypedDict in `state.py`
- **Self-correction loop**: If `evaluate_retrieval_node` determines documents are not relevant (`is_relevant=False`), the workflow automatically routes to `web_search_node`
- **Vector store** is created in-memory with sample documents in `tools.py:create_retriever()`

## Customization Points

- Add internal documents in `tools.py` → `create_retriever()` function
- Modify routing rules in `nodes.py` → `router_node()` prompt
- Adjust LLM model in `config.py` (currently `gpt-4o-mini`)
