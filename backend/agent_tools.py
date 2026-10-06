"""规划工具：todo_write —— 让 agent 在动手前把任务拆开，并预判哪几步该交给子 agent。

**为什么需要它**（来自 s05/s06 的一次真实 A/B 运行：20 个文件、每个写一句话）：
模型不是不会规划——它那 3 条 todo 的第 2 条正好就是该委派的那一步。问题是规划发生
在**动手之后**，而且 todo 的 schema 里没有「这步该交给子 agent」这个槽位。于是它把
20 个文件的全文全灌进自己的上下文，还额外花 4 次调用去追编码乱码。
所以缺的不是规划能力，是**一个能把委派决策写下来的字段**，以及**一个让规划发生在
上下文最短时刻的时机**（第一次 think，什么都还没读进来，判断最准）。

**为什么无状态**：这个工具每次收到的是**全量清单**——模型不是「加一条 / 改一条」，
是每回把整张表重新交上来。所以它就是个纯函数：进 list[TodoItem]，出「校验结果 +
渲染文本」。不需要模块级单例（s05.py 的 `TODO = TodoManager()` 是进程级单例，
Ai_chat 是多会话服务，两个用户同时聊天会互相覆盖），也不需要按会话建字典或建表：
**状态就在最后一次调用的参数里**，而那个参数已经随 trace 落进
conversation_history.process_trace 了。

**存库与实时输出**：和别的工具没有任何区别。tools_node 本来就会为每次调用写两条
trace（tool_call 带完整 arguments、tool_result 带本函数的返回文本）并推两个 SSE
事件，前端渲染成一张普通工具卡片，卡片正文就是 render() 的清单。
刷新时 appendTraceToFlow 重放 trace 走同一条路径，所以「实时 == 刷新后」是白送的。
不建表、不加事件类型、不加前端组件。
"""

from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

# 三态：待办 / 正在做 / 已完成。刻意不引入「已取消」——要取消就把该条删掉重发全量清单，
# 少一个状态就少一处模型能用错的地方。
TodoStatus = Literal["pending", "in_progress", "completed"]


class TodoItem(BaseModel):
    """任务清单里的一条。schema 会随 bind_tools 一并交给模型，Field 描述即使用说明。"""

    content: str = Field(description="这一步要做什么，一句话说清")
    status: TodoStatus = Field(
        default="pending",
        description="pending=待办；in_progress=正在做（全表至多一条）；completed=已完成",
    )
    delegate: bool = Field(
        default=False,
        description=(
            "这一步是不是要交给子 agent 做。标记后请用 task 工具执行它。"
            "典型该标 true 的：批量读多个文件、读网页取梗概、需要多轮检索才出结论"
            "——过程很长但你自己只需要一个结论的活。"
            "一步就能查到的小事不要标（直接查比派人去查更快）。"
        ),
    )


class TodoManager:
    """一次调用的校验器 + 渲染器。

    刻意不持有跨调用状态：每次 todo_write 都 new 一个。清单本身由调用方全量传入，
    所以这个类没有「上一版清单」这个概念，也就不存在被并发会话写花的问题。
    """

    def __init__(self, todos: list[TodoItem]) -> None:
        self.todos = todos

    def validate(self) -> str | None:
        """返回错误说明；None 表示通过。

        「至多一条 in_progress」不是格式校验，是规划本身的意义：它逼模型对「现在做哪一步」
        表态。允许同时挂三条在做，等于允许它把清单当成许愿池。
        """
        if not self.todos:
            return "错误：任务清单不能为空。请至少给出一条待办，把要做的事写清楚。"

        blank = [i for i, t in enumerate(self.todos, 1) if not t.content.strip()]
        if blank:
            return (
                f"错误：第 {_join_nums(blank)} 条没有写 content。"
                "每一条都要说清「这一步要做什么」。"
            )

        running = [i for i, t in enumerate(self.todos, 1) if t.status == "in_progress"]
        if len(running) > 1:
            return (
                f"错误：有 {len(running)} 条同时标成了 in_progress（第 {_join_nums(running)} 条）。"
                "一次只能有一条「正在做」——请把其余的改回 pending，然后只专注当前这一步，"
                "重新提交完整清单。"
            )
        return None

    def render(self) -> str:
        """渲染成人读的清单，这段文本就是前端那张工具卡片的正文。

        「待委派」标记**必须出现在文本里**：delegate 字段只活在一次调用的 arguments 里，
        若不落到返回文本，模型下一轮就看不到自己的委派决策了（下一轮它看到的是这条
        tool 消息，不是当初的 args）。这是整个规划-委派链路能不能接上的关键。
        """
        done = sum(1 for t in self.todos if t.status == "completed")
        lines = [f"【任务清单】进度 {done}/{len(self.todos)}", ""]

        for i, t in enumerate(self.todos, 1):
            line = f"  {i}. {_MARK[t.status]} {t.content.strip()}"
            if t.status == "in_progress":
                line += "  ← 正在做"
            if t.delegate:
                line += "  【待委派】"
            lines.append(line)

        # 只统计还没做完的委派项：做完了还催一遍会让模型重复派人。
        todo_delegated = [
            i for i, t in enumerate(self.todos, 1) if t.delegate and t.status != "completed"
        ]
        if todo_delegated:
            lines += [
                "",
                f"第 {_join_nums(todo_delegated)} 步已标记为待委派：请用 task 工具执行，"
                "prompt 要自包含（子 agent 看不到你和用户的对话）。",
            ]
        return "\n".join(lines)


_MARK = {"completed": "[x]", "in_progress": "[~]", "pending": "[ ]"}


def _join_nums(nums: list[int]) -> str:
    return "、".join(str(n) for n in nums)


@tool
def todo_write(todos: list[TodoItem]) -> str:
    """
    param: todos - 完整的任务清单（不是增量）。每条含 content、status、delegate。
    做什么的: 把任务拆成有条理的清单，并在拆分时标注哪几步该交给子 agent。
              在动手之前先规划，且规划时把委派决策一并定下来。
              什么时候**不用**它：一步就能答上来的小事（闲聊、单个事实、直接照做就行的
              指令）。为这类事拆解只是多一张没用的卡片，还白占一轮。
    大致流程与解释:
        1. 全量提交清单：每次都要把**整张表**重新交上来，包括已经做完的那些
           （status 改成 completed）。没有「追加一条」这种用法。
        2. 标出正在做的那一条（status="in_progress"），**全表至多一条**。
           这条会被界面高亮，也是你下一步该做的事。
        3. 判断哪些步骤该标 delegate=true：过程很长、但你自己只需要一个结论的活。
           典型是「批量读一批文件」「读网页取梗概」「要连着检索好几轮才出结论」。
           相反，一步就能查到的小事不要委派——直接查比派人去查更快。
        4. 标了 delegate 的步骤，用 task 工具执行它。
        5. 任务推进或方向变了就再调一次本工具更新清单，别让清单和实际做的事脱节。
    注意: 本工具可以和别的工具**放在同一轮并行发出**（例如同时发出 todo_write 和第一个
          探查工具）——规划不该单独占一轮。校验不通过时会返回错误说明，请照它改正后
          重新提交完整清单。
    return: 渲染好的清单文本（含进度与「待委派」标记），或校验错误说明
    """
    manager = TodoManager(todos)
    error = manager.validate()
    if error:
        return error
    return manager.render()
