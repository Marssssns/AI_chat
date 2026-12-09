"""心跳（Heartbeat）：后台定时任务模块。

与主聊天工作流完全隔离——执行层复用同一批工具实例但另开一张运行记录表，
投递层只往 outbox 写行、由 QQ 插件轮询拉走。

分包，由 scheduler 串起来：
  tasks          —— 任务库（scheduler.md 的读写、.bak 恢复、乐观锁）
  scheduler_tool —— AI 增删查改任务的工具
  execute        —— 执行层（独立 LangGraph，工具受限，不读历史、不落主表）
  deliver        —— 投递层（入队 + worker：出队调主图生成文案 → 置 ready）
  scheduler      —— 主循环（固定周期读任务、到点执行），跑在 uvicorn 的 loop 上

这里刻意不做 re-export：scheduler 会拉起几乎所有子模块，若在此处 import 它，
任何 `from backend.heartbeat import config` 都会顺带把整棵树点亮，容易踩循环导入。
用的人直接 `from backend.heartbeat.scheduler import scheduler`。
"""
