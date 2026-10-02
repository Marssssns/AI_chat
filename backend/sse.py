"""SSE 帧序列化辅助（text/event-stream）。

统一约定：每个事件帧 data 都是一行 JSON（payload 序列化时转义内嵌换行），
因此前端只需按 \\n\\n 分帧、逐行解析 event:/data: 即可，天然规避文本含换行的问题。

事件类型（业务侧）：
    session    会话标识      {session_id}   （固定首帧，图启动前下发）
    thinking   思考文本片段  {text}
    tool_call  工具开始      {name, arguments}
    tool_result 工具结果     {name, output}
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
"""

import json


def sse_frame(event: str, payload: dict) -> bytes:
    """把一个事件编码为 `event: …\\ndata: …\\n\\n` 字节串。"""
    data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {data}\n\n".encode("utf-8")


# SSE 注释帧：纯保活（15s 心跳），不产生业务事件，前端解析时跳过 `:` 开头行。
HEARTBEAT = b": hb\n\n"
