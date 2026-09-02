"""
MCP 文件读取 + LangGraph 工作流 - 最小测试脚本
"""

import asyncio
import sys
from pathlib import Path

# 中文 Windows 下若输出被重定向（非终端）默认按 GBK 编码，会乱码，统一成 UTF-8
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI

from backend.config import API_KEY, BASE_URL, MODEL_NAME


async def main():
    # 1. 连接 MCP 获取工具
    client = MultiServerMCPClient({
        "file-reader": {
            # 必须用「模块」方式 (-m) 启动：server.py 里有相对导入
            # (from .file_handlers import ...)，直接按脚本路径运行会报
            # "attempted relative import with no known parent package"。
            # 用 sys.executable 确保子进程与当前进程使用同一解释器
            # （fastmcp / 本机依赖都装在这个虚拟环境里）。
            # cwd 指向项目根（本脚本位于 D:\Ai_chat\MCP.py），保证 -m MCP.server 可导入。
            "command": sys.executable,
            "args": ["-m", "MCP.server"],
            "cwd": str(Path(__file__).resolve().parent),
            "transport": "stdio",
            "env": {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
        }
    })
    tools = await client.get_tools()

    # 2. 初始化模型并绑定工具
    llm = ChatOpenAI(model=MODEL_NAME, api_key=API_KEY, base_url=BASE_URL)
    llm_with_tools = llm.bind_tools(tools)

    # 3. 节点函数
    def call_model(state: MessagesState):
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    # 4. 构建工作流
    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", tools_condition)
    builder.add_edge("tools", "call_model")
    graph = builder.compile()

    # 5. 运行
    user_msg = "读取 C:\\Users\\35227\\Desktop\\test.docx 的内容"
    result = await graph.ainvoke({"messages": [("user", user_msg)]})

    # 6. 输出最终回复
    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())