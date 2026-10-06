"""SSE 帧序列化辅助（text/event-stream）。

统一约定：每个事件帧 data 都是一行 JSON（payload 序列化时转义内嵌换行），
因此前端只需按 \\n\\n 分帧、逐行解析 event:/data: 即可，天然规避文本含换行的问题。

事件类型（业务侧）：
    session    会话标识      {session_id}   （固定首帧，图启动前下发）
    thinking   思考文本片段  {text}
    tool_call  工具开始      {id, name, arguments}
    tool_result 工具结果     {tool_call_id, name, output, sub_session_id?, full_text?, file_path?}
                             id / tool_call_id 是配对的硬依据：同轮并行时前端拿到的是一串
                             没有先后关系的 call/result，只能靠 id 配对（见 index.html 的
                             pendingCards/pendingResults）。sub_session_id 仅在本次调用是
                             task（子 agent）且子会话确实落了库时才出现，前端据此把折叠块
                             挂上去、并在刷新后顺着它拉回子会话内容。
    message    最终答案片段  {text}
    error      错误          {message}
    paused     暂停收尾      {session_id}   （用户点了暂停；之后必跟一个 done，见下）
    approval_required
               待人工审批    {query, file_path, session_id}
                             delete_file 在工具内部 interrupt 时会推这条；前端据此弹审批卡，
                             用户答复后 POST /answer 续跑。之后必跟一个 done（见下）。
    done       收尾          {response, session_id, row_id?, paused?, awaiting_approval?}
                             row_id 为本轮落库后的自增 id，是前端「修改 / 重新生成」的锚点；
                             paused=true 表示这一轮被用户暂停、没有落库（此时无 row_id）。
                             awaiting_approval=true 表示这一轮停在等审批上、**尚未结束**
                             （无 row_id，前端不要收尾本轮，等 /answer 的流接着渲染）。

子 agent 事件：task 工具把父的 emitter 包了一层，子图推的每个事件都以 sub_ 前缀转发，
payload 里额外带 sub_session_id（子会话 id）与 call_id（父这一轮的 task 调用 id）。
    sub_thinking / sub_tool_call / sub_tool_result / sub_message
                            同上面各事件，只是归到子 agent 的折叠块下渲染。
                            之所以要加前缀：子图复用同一批节点函数、推同一个 emitter，
                            不区分的话子 agent 的推理与答案会直接流进用户的气泡里。
                            子 agent 的答案**不是**本轮答案——它只是 task 的返回值，
                            由父 agent 消化后写进自己的正文，那才是最终答案。
"""

import json


def sse_frame(event: str, payload: dict) -> bytes:
    """把一个事件编码为 `event: …\\ndata: …\\n\\n` 字节串。"""
    data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {data}\n\n".encode("utf-8")


# SSE 注释帧：纯保活（15s 心跳），不产生业务事件，前端解析时跳过 `:` 开头行。
HEARTBEAT = b": hb\n\n"
