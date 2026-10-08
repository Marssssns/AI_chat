"""网页渲染抓取工具：fetch_rendered_preview / fetch_rendered_full。

与 backend/rag/file_tools.py 的读文件工具是同一套两步式约定：

    fetch_rendered_preview(@tool)  只返回抓到的正文前 WEB_FETCH_PREVIEW_CHARS 字 + 截断标记
                                   ——廉价探针，模型据此判断这页是否相关、要不要取全文。
    fetch_rendered_full(@tool)     同一份内容取完整版，ToolMessage 原样整段注入上下文，
                                   上限由 WEB_FETCH_FULL_MAX_CHARS 兜底（0 = 不限）。
                                   另有父 agent 闸门：整页超过 WEB_FETCH_PARENT_MAX_CHARS
                                   时不返回正文，只回一行「请派子 agent 去读」的警告
                                   （见 backend/agent_identity）。子 agent 不受此限。

**为什么需要它**：有相当一部分页面 HTTP 返回 200，HTML 里却只有一个空的挂载点
（`<div id="root"></div>`），正文全靠浏览器执行 JS、请求接口之后再渲染进 DOM。
这类页面静态抓取（curl / 官方 fetch 服务器 / open-websearch 的非渲染路径）拿到的只是空壳。
本工具用 agent-browser（无头 Chromium CLI）真正跑一遍页面 JS，再取正文。

**取正文有三条路径，按优先级依次尝试**（这是本文件的主要复杂度所在）：

    1. 站点快捷通道   识别出 DeepSeek 分享链接就直接打它的内容接口（见 _deepseek_share_id）。
                      一次给全、又准又快。接口失败会静默落回下面两条，不会让整次调用失败。
    2. 虚拟列表滚动   页面若用虚拟列表（DOM 里只保留视口附近那一窗），直接读 DOM 只能拿到
                      一小片——实测某分享页只拿到全文的 5.5%。此时逐屏滚动累积、按重叠拼接。
    3. 普通取值       都不是就直接 `get text body`，一次性拿全。

**为什么必须有第 2 条**：聊天记录 / 信息流类页面普遍虚拟化，滚过去的 DOM 节点会被回收复用。
判据是「滚动后 innerText 长度会变」——长度不变说明没虚拟化，就不必付滚动的代价
（见 _sweep_virtual_list 里的安全阀）。

**与已有 fetchWebContent 的关系**：那个（vendor/open-websearch）以静态抓取为主，
只在检测到验证码页 / 空体时才回退浏览器，对普通网页更快；本工具**每一页都走真实渲染**，
专治 SPA。两者共存，由模型按各自 docstring 的措辞自行选。

**为什么不放在 MCP 子进程里**：本工具实质就是「一段 Python 函数，subprocess 调个 exe」，
没有任何异质运行时需要桥接。项目的 MCP 那套是为了接 Go 二进制、Node 服务、官方参考服务器
之类的异质进程；给一个本地函数再套一层 stdio JSON-RPC 子进程，只会多一个进程和一层协议，
换不到隔离或复用上的任何好处。故与 delete_file / write_file 一样，直接做成主进程 @tool。

**依赖**：agent-browser 是外部 CLI（`npm install -g agent-browser`），不在 requirements.txt 里，
装没装不影响启动（workflow 侧按可选增量能力处理，未就绪只记警告）。
DeepSeek 快捷通道只用标准库 urllib，不引入任何第三方依赖。
"""

import asyncio
import glob
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import NamedTuple, Optional
from urllib.parse import urlparse

from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from backend.agent_identity import large_read_gate
from backend.config import (
    AGENT_BROWSER_BIN,
    AGENT_BROWSER_CHROMIUM,
    WEB_FETCH_FULL_MAX_CHARS,
    WEB_FETCH_INCLUDE_THINKING,
    WEB_FETCH_PARENT_MAX_CHARS,
    WEB_FETCH_PREVIEW_CHARS,
    WEB_FETCH_SWEEP_BATCH,
    WEB_FETCH_SWEEP_TIMEOUT_SEC,
    WEB_FETCH_SWEEP_WAIT_MS,
    WEB_FETCH_TIMEOUT_SEC,
    WEB_FETCH_WAIT_MS,
)

logger = logging.getLogger(__name__)


class _CliResult(NamedTuple):
    """一次 CLI 调用的结果。

    刻意让属性名与 subprocess.CompletedProcess 对齐（returncode/stdout/stderr），
    调用处读起来和用 CompletedProcess 时一样，但它是从临时文件读出来的——
    不能用 CompletedProcess 正是因为它逼着人走管道，见 _run_cli 的注释。
    """

    returncode: int
    stdout: str
    stderr: str


# 求解结果缓存：定位一次就够，避免每次调用都翻目录。
# 只缓存成功结果——找不到时允许下次重试（用户可能刚装好 agent-browser）。
_bin_cache: Optional[str] = None
_chromium_cache: Optional[str] = None

# 给子进程超时留的余量：close 是收尾动作，不该拖到把整轮对话卡住。
_CLOSE_TIMEOUT_SEC = 30.0


def _resolve_agent_browser() -> Optional[str]:
    """定位 agent-browser 的原生可执行文件，找不到返回 None。

    只认真正的可执行文件，**不认 .cmd / .ps1 那两个 shim**：它们是批处理/脚本外套，
    CreateProcess 不经 cmd.exe 时跑不起来，绕过去就得 shell=True，把引号转义和命令注入的
    风险一起引进来。所以这里宁可返回 None，也不回退到 shim。
    """
    global _bin_cache
    if _bin_cache:
        return _bin_cache

    found: Optional[str] = None

    if AGENT_BROWSER_BIN:
        candidate = Path(AGENT_BROWSER_BIN).expanduser()
        if candidate.is_file():
            found = str(candidate)
    elif os.name == "nt":
        # npm 全局目录：%APPDATA%\npm\node_modules\agent-browser\bin\ 下的原生 exe。
        # 包名里的 win32 指目标平台，不是宿主位数，故 arm64 机器上也是 win32-x64。
        appdata = os.environ.get("APPDATA")
        if appdata:
            base = Path(appdata) / "npm" / "node_modules" / "agent-browser" / "bin"
            for name in ("agent-browser-win32-x64.exe", "agent-browser-win32-arm64.exe"):
                candidate = base / name
                if candidate.is_file():
                    found = str(candidate)
                    break

    if found is None:
        # 兜底走 PATH。Windows 上 shutil.which 可能命中 .CMD（PATHEXT 里含它），
        # 那不是能直接 CreateProcess 的东西，按上面同一条理由丢弃。
        which = shutil.which("agent-browser")
        if which and not which.lower().endswith((".cmd", ".bat", ".ps1")):
            found = which

    if found:
        _bin_cache = found
    return found


def _resolve_chromium() -> Optional[str]:
    """定位无头浏览器可执行文件，找不到返回 None（交给 agent-browser 自己探测）。

    不喂这个值时 agent-browser 会报 "Chrome not found"——它自己的探测会翻
    agent-browser cache / 系统 Chrome / Puppeteer cache / Playwright cache 四处，
    实测在只装了 Playwright 版 Chromium 的机器上依然找不到，必须手动指路。
    """
    global _chromium_cache
    if _chromium_cache:
        return _chromium_cache

    found: Optional[str] = None

    if AGENT_BROWSER_CHROMIUM:
        candidate = Path(AGENT_BROWSER_CHROMIUM).expanduser()
        if candidate.is_file():
            found = str(candidate)
    elif os.name == "nt":
        candidates: list[str] = []
        local = os.environ.get("LOCALAPPDATA")
        if local:
            # 版本号倒序，优先用最新那份 Playwright Chromium。
            # win64 / win 两种目录名各出现在不同的 Playwright 大版本里。
            for pattern in (
                Path(local) / "ms-playwright" / "chromium-*" / "chrome-win64" / "chrome.exe",
                Path(local) / "ms-playwright" / "chromium-*" / "chrome-win" / "chrome.exe",
            ):
                candidates += sorted(glob.glob(str(pattern)), reverse=True)
        candidates += [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        ]
        for candidate in candidates:
            if Path(candidate).is_file():
                found = candidate
                break

    if found:
        _chromium_cache = found
    return found


def _brief(text: Optional[str], limit: int = 300) -> str:
    """把可能很长的 stderr/错误体压成一行短句，免得错误串本身就顶爆上下文。"""
    flat = " ".join((text or "").split())
    return flat[:limit] + ("…" if len(flat) > limit else "")


def _call_cli_blocking(cmd: list[str], timeout: float, env: dict) -> "_CliResult":
    """阻塞地跑一次 CLI，用临时文件接 stdout/stderr。

    单独拆出来是为了让 asyncio.to_thread 拿到一个纯同步函数。
    全程不碰管道，理由见 _run_cli 的注释。
    """
    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        proc = subprocess.run(
            cmd,
            stdout=out_f,
            stderr=err_f,
            # 同理别让它继承我们的 stdin，否则同样会攥着句柄不放
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            env=env,
        )
        out_f.seek(0)
        err_f.seek(0)
        # Windows 上按 cp936 解码是默认行为，而网页正文多为中文，写死 utf-8 免得乱码
        return _CliResult(
            returncode=proc.returncode,
            stdout=out_f.read().decode("utf-8", "replace"),
            stderr=err_f.read().decode("utf-8", "replace"),
        )


async def _run_cli(args: list[str], session: str, timeout: float) -> "_CliResult":
    """调一次 agent-browser CLI，返回 (returncode, stdout, stderr)。

    两个坑，都是实测踩出来的：

    1. **必须用 asyncio.to_thread(subprocess.run, ...)**：uvicorn --reload 在 Windows 上
       会把事件循环换成 SelectorEventLoop，asyncio 的子进程 API 在那上面不可用
       （delete_file 对 rm 是同样的处理）。阻塞的 subprocess.run 丢线程池即可。

    2. **绝对不能用 capture_output=True / PIPE**：agent-browser 是「CLI + 常驻 daemon」
       的结构，daemon 由 CLI 拉起后会**继承它的 stdout/stderr 管道写端**并一直持有，
       于是 subprocess.run 等管道 EOF 永远等不到，直接死锁。更阴的是 Windows 上
       subprocess.run 的超时清理路径自己会调 communicate() 去排空管道，
       **连 timeout= 都救不了**，会卡死在超时处理里（已实测：20 秒超时形同虚设）。
       改用临时文件接输出——没有管道可等，进程一退就返回。
    """
    bin_path = _resolve_agent_browser()
    if bin_path is None:
        raise RuntimeError(
            "找不到 agent-browser 可执行文件。请先安装（npm install -g agent-browser），"
            "或用 AGENT_BROWSER_BIN 指定原生 exe 的路径"
        )

    env = os.environ.copy()
    chromium = _resolve_chromium()
    if chromium:
        env["AGENT_BROWSER_EXECUTABLE_PATH"] = chromium

    cmd = [bin_path, "--session", session, *args]
    return await asyncio.to_thread(_call_cli_blocking, cmd, timeout, env)


def _validate_url(url: str) -> Optional[str]:
    """只放行 http/https 的完整地址；合规返回 None，否则返回错误串。"""
    raw = (url or "").strip()
    if not raw:
        return "Error: url 不能为空"
    try:
        parsed = urlparse(raw)
    except Exception as exc:  # urlparse 极少抛，但不值得让它掀翻整轮
        return f"Error: URL 解析失败：{exc}"
    if parsed.scheme.lower() not in ("http", "https"):
        return f"Error: 只支持 http/https 链接；收到 {raw!r}（file:// 之类一律拒绝）"
    if not parsed.netloc:
        return f"Error: URL 缺少主机名：{raw!r}"
    return None


def _extract_text(raw: str) -> str:
    """从 `get text body --json` 的输出里取出正文纯文本。"""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return f"Error: 无法解析浏览器返回的 JSON：{_brief(raw)}"
    if not isinstance(payload, dict):
        return f"Error: 浏览器返回结构异常：{_brief(raw)}"
    if not payload.get("success"):
        return f"Error: 浏览器取值失败：{_brief(str(payload.get('error')))}"

    data = payload.get("data")
    text = data.get("text") if isinstance(data, dict) else data
    if not text or not str(text).strip():
        return (
            "Error: 页面渲染后正文为空——可能是纯图片页、需要登录，"
            "或渲染等待时间不够（可调大 WEB_FETCH_WAIT_MS）"
        )
    return str(text)


# ── 路径一：DeepSeek 分享页快捷通道 ────────────────────────────────────
# 这类页面全是虚拟列表，滚 DOM 又慢又容易漏；而它的内容接口一次就给全
# （实测：376 条消息 / 47.7 万字，一次 3.4MB JSON）。识别到就直接走接口。

_DS_HOST = "chat.deepseek.com"
_DS_SHARE_RE = re.compile(r"^/share/([A-Za-z0-9_-]+)/?$")
_DS_API = "https://chat.deepseek.com/api/v0/share/content?share_id={share_id}"
_DS_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


def _deepseek_share_id(url: str) -> Optional[str]:
    """是 DeepSeek 分享链接就返回 share_id，否则 None。"""
    parsed = urlparse(url)
    if parsed.netloc.lower() != _DS_HOST:
        return None
    match = _DS_SHARE_RE.match(parsed.path)
    return match.group(1) if match else None


def _assemble_deepseek_text(payload) -> str:
    """把分享接口返回的 messages 拼成可读文本。

    正文不在 `content` 字段里，而是按类型拆在 `fragments` 里：
    USER 消息是 REQUEST，ASSISTANT 消息是 RESPONSE（外加 THINK 思考过程、TIP 提示等）。
    只取 REQUEST / RESPONSE；THINK 由 WEB_FETCH_INCLUDE_THINKING 决定要不要。
    """
    messages = payload["data"]["biz_data"]["messages"]
    if not isinstance(messages, list) or not messages:
        return "Error: DeepSeek 分享接口未返回任何消息"

    blocks: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        chunks: list[str] = []
        for fragment in message.get("fragments") or []:
            if not isinstance(fragment, dict):
                continue
            ftype = fragment.get("type")
            content = fragment.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            if ftype in ("REQUEST", "RESPONSE"):
                chunks.append(content.strip())
            elif ftype == "THINK" and WEB_FETCH_INCLUDE_THINKING:
                chunks.append("[思考]\n" + content.strip())
        if not chunks:
            continue
        role = str(message.get("role") or "").upper()
        label = {"USER": "用户", "ASSISTANT": "助手"}.get(role, role or "?")
        blocks.append(f"【{label}】\n" + "\n\n".join(chunks))

    if not blocks:
        return "Error: DeepSeek 分享接口返回了消息，但没有任何正文片段"
    return (
        f"（DeepSeek 分享内容，共 {len(messages)} 条消息；"
        f"走的是内容接口直取，不是 DOM 滚动）\n\n" + "\n\n".join(blocks)
    )


def _fetch_deepseek_share_blocking(share_id: str) -> Optional[str]:
    """走内容接口直取分享内容。

    返回 None 表示**这次没拿到、但值得再试**（网络抖动、返回体结构不认识），
    调用方据此落回浏览器路径。

    返回字符串表示**已经有定论了**，不管好坏都直接用它，不要再开浏览器——
    分享不存在时接口会明确给 `biz_code != 0`（实测 "share does not exist"），
    这是权威答复；当成失败去开浏览器，只会白等八秒、再拿回页面上那句更含糊的
    「你访问的链接不存在」。
    """
    request = urllib.request.Request(
        _DS_API.format(share_id=share_id),
        headers={"User-Agent": _DS_UA, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=WEB_FETCH_TIMEOUT_SEC) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        logger.warning("调用 DeepSeek 分享接口失败，落回浏览器：%s", exc)
        return None

    # data 这一层缺失就说明返回体不是我们认识的样子（比如被拦截页替换了）
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        logger.warning(
            "DeepSeek 分享接口返回结构不认识，落回浏览器：%s",
            _brief(json.dumps(payload, ensure_ascii=False)),
        )
        return None

    biz_code = data.get("biz_code")
    if biz_code not in (0, None):
        return f"Error: DeepSeek 分享链接不可用（biz_code={biz_code}）：{data.get('biz_msg') or '无说明'}"

    try:
        return _assemble_deepseek_text(payload)
    except (KeyError, TypeError) as exc:
        logger.warning("DeepSeek 分享接口正文解析失败，落回浏览器：%s", exc)
        return None


# ── 路径二：虚拟列表滚动累积 ───────────────────────────────────────────
# 聊天记录 / 信息流类页面普遍用虚拟列表：DOM 里只保留视口附近那一窗，滚过去的节点
# 立刻回收复用。直接读 DOM 只能拿到一小片（实测某分享页只拿到全文 5.5%），必须滚动累积。
#
# 累积有两条子路径，优先用**按键去重**：
#
#   keyed   条目带 data-*-key / data-*-index 这类宿主自己维护的稳定键
#           （实测某分享页每条消息带 data-virtual-list-item-key="81"、"82"…，页头是 -999）。
#           有键就按"键 → 文本"存字典，最后按键排序输出。精确、不可能重复、也没法漏。
#   window  没有这样的键，退回到"每屏 innerText 按重叠拼接"的启发式。
#           这条不可靠——锚点在长文本里会认错位置（实测 44 万字时突然涨到 156 万字，
#           就是锚点失配后走了"保守直接拼"、把整段重复贴进去），只作兜底。
#
# 滚动推进同样是两条：keyed 模式**按已渲染条目的最底部自适应推进**，
# 因为虚拟列表的渲染缓冲远大于视口（实测渲染区高 16654px、视口才 509px），
# 按视口比例迈小步纯属空转——20 多批才走完一半；window 模式没有可靠的边界信息，
# 只能按视口比例迈固定小步。

# 键属性候选，按可靠性排序。挑中哪个不影响正确性，只影响排序依据。
_ITEM_KEY_ATTRS = (
    "data-virtual-list-item-key",
    "data-vlist-item-key",
    "data-item-index",
    "data-row-index",
    "data-index",
    "data-key",
)

_ITEM_SELECTOR = ",".join(f"[{attr}]" for attr in _ITEM_KEY_ATTRS)

# 找「值得滚动」的容器：可纵向滚动、高度够大、内容高度是视口两倍以上。
# 命中的话给它打个标记属性，后续批次靠这个属性找回同一个元素。
#
# 顺带做两件一次性的事，都挂在 window 上供后续批次复用：
#   1. 清空累加器/字典。同一页面跨 eval 存活，不清会把上一轮抓的内容带进来。
#   2. 定义取条目、取键的两个函数。定义一次就够了，省得每批 JS 里重复一遍。
_DETECT_VIRTUAL_JS = r"""
(() => {
  window.__wfAcc = '';
  window.__wfItems = {};
  window.__wfTop = {};

  // 取键：按候选属性顺序，第一个有值的算数
  window.__wfKeyOf = (n) => {
    for (const a of __KEY_ATTRS__) {
      const v = n.getAttribute(a);
      if (v !== null && v !== '') return v;
    }
    return null;
  };

  // 取条目：命中键属性的节点里，取"同一个父节点下兄弟最多"的那一组。
  // 不这么筛的话，页面别处的 data-index（分页器、tab 之类）会混进来。
  window.__wfPickItems = (el) => {
    const nodes = [];
    for (const n of el.querySelectorAll(__ITEM_SEL__)) {
      if ((n.innerText || '').trim()) nodes.push(n);
    }
    const byParent = new Map();
    for (const n of nodes) {
      const p = n.parentElement;
      if (!byParent.has(p)) byParent.set(p, []);
      byParent.get(p).push(n);
    }
    let best = [];
    for (const arr of byParent.values()) if (arr.length > best.length) best = arr;
    return best;
  };

  const hits = [];
  for (const el of document.querySelectorAll('*')) {
    const oy = getComputedStyle(el).overflowY;
    if ((oy === 'auto' || oy === 'scroll') &&
        el.clientHeight > 200 && el.scrollHeight > el.clientHeight * 2) {
      hits.push(el);
    }
  }
  document.querySelectorAll('[data-wf-sweep]').forEach(e => e.removeAttribute('data-wf-sweep'));
  if (!hits.length) return 'NONE';
  hits.sort((a, b) => b.scrollHeight - a.scrollHeight);
  const el = hits[0];
  el.setAttribute('data-wf-sweep', '1');
  return JSON.stringify({
    scrollHeight: el.scrollHeight,
    clientHeight: el.clientHeight,
    ratio: +(el.scrollHeight / el.clientHeight).toFixed(1),
    keyedItems: window.__wfPickItems(el).length
  });
})()
"""

# 一批滚 __STEPS__ 步，然后只回传长度（不搬全文，全文最后取一次）。
# 之所以分批：把整个滚到底塞进一次 eval 会撞上 CLI 的连接超时（实测 175 秒的
# 单次 eval 直接报 os error 10060）。每批只跑几秒就回传，稳。
#
# 状态全部挂在 window 上，不放批次局部变量：虚拟列表滚过去就把节点回收了
# （实测某页滚到底后 innerText 从 20090 字掉到 3915 字），每批各攒各的、
# Python 侧再"替换"，等于每批都把上一批的内容原地覆盖——长度永远不涨。
_SWEEP_JS_TMPL = r"""
(async () => {
  const el = document.querySelector('[data-wf-sweep]');
  const items = window.__wfItems || (window.__wfItems = {});
  const tops = window.__wfTop || (window.__wfTop = {});
  let acc = window.__wfAcc || '';
  const atBottom = () => el.scrollTop >= el.scrollHeight - el.clientHeight - 8;

  // 兜底路径的重叠拼接：在已累积内容的尾部找这一屏开头，命中处即重叠起点。
  const merge = (acc, chunk) => {
    if (!acc) return chunk;
    if (!chunk) return acc;
    const BACK = 20000, ANCHOR = 300;
    const tail = acc.length > BACK ? acc.slice(-BACK) : acc;
    const anchor = chunk.slice(0, ANCHOR);
    if (!anchor) return acc;
    const idx = tail.lastIndexOf(anchor);
    if (idx === -1) return acc + '\n' + chunk;
    const overlap = tail.length - idx;
    if (overlap >= chunk.length) return acc;
    return acc + chunk.slice(overlap);
  };

  const report = (fin) => {
    let keyed = 0, len = 0;
    for (const k in items) { keyed++; len += items[k].length; }
    return JSON.stringify({ done: fin, len: keyed ? len : acc.length,
                            items: keyed, scrollTop: el ? Math.round(el.scrollTop) : 0 });
  };

  if (!el) return report(true);

  for (let i = 0; i < __STEPS__; i++) {
    const nodes = window.__wfPickItems(el);
    if (nodes.length) {
      // keyed：按键存文本，顺便记下每条在内容里的绝对位置（用于排序兜底）
      const base = el.getBoundingClientRect().top - el.scrollTop;
      let maxTop = -Infinity;
      for (const n of nodes) {
        const k = window.__wfKeyOf(n);
        if (k === null) continue;
        if (!(k in items)) items[k] = n.innerText;
        const t = Math.round(n.getBoundingClientRect().top - base);
        if (!(k in tops)) tops[k] = t;
        if (t > maxTop) maxTop = t;
      }
      if (atBottom()) return report(true);
      // 自适应推进：滚到当前渲染区域底部再往回留三成视口做重叠。
      // 已渲染的条目这一轮全收进去了，所以推到它底部不会漏任何东西。
      const target = maxTop - Math.round(el.clientHeight * 0.3);
      const floor = el.scrollTop + Math.max(1, Math.floor(el.clientHeight * 0.5));
      el.scrollTop = Math.min(Math.max(target, floor), el.scrollHeight);
    } else {
      // 兜底：没有键可用，只能整块取 + 重叠拼接，按视口比例迈固定小步
      acc = merge(acc, el.innerText);
      if (atBottom()) { window.__wfAcc = acc; return report(true); }
      el.scrollTop = Math.min(
        el.scrollTop + Math.floor(el.clientHeight * 0.75), el.scrollHeight);
    }
    await new Promise(r => setTimeout(r, __WAIT__));
  }
  window.__wfAcc = acc;
  return report(false);
})()
"""

# 累积结果只在最后取一次，早取等于白搬几十次。
_READ_SWEEP_RESULT_JS = r"""
(() => {
  const items = window.__wfItems || {};
  const tops = window.__wfTop || {};
  const keys = Object.keys(items);
  if (keys.length) {
    // 键全是整数就按数值排（宿主一般是消息序号，页头那种负数是-999、自然排最前）；
    // 不是就按记录下来的绝对位置排。两种都排不出顺序的话，维持插入顺序——即滚动顺序。
    const numeric = keys.every(k => /^-?\d+$/.test(k));
    keys.sort(numeric ? ((a, b) => a - b)
                      : ((a, b) => (tops[a] === undefined ? 0 : tops[a]) -
                                   (tops[b] === undefined ? 0 : tops[b])));
    return keys.map(k => items[k]).join('\n\n');
  }
  return window.__wfAcc || '';
})()
"""

# 把两个占位符换成字面量。放在模块层做一次，别每批 JS 都拼一遍。
_DETECT_JS = (
    _DETECT_VIRTUAL_JS.replace("__KEY_ATTRS__", json.dumps(list(_ITEM_KEY_ATTRS)))
    .replace("__ITEM_SEL__", json.dumps(_ITEM_SELECTOR))
)

# "没长进"按**绝对字符数**判，不能按百分比：累加器到 40 万字之后，
# 每批新进的几千字只占不到 1%，用百分比阈值会把正常的虚拟列表判成"停滞"
# （实测 #12 +0.8%、#13 +0.7%、#14 +0.6%，一路"停滞"下去）。
_STAGNANT_EPSILON = 50
_STAGNANT_LIMIT = 3


async def _eval_js(session: str, js: str, timeout: float) -> str:
    """在页面里跑一段 JS，返回它给的字符串；失败返回 "Error: " 串。

    `eval --json` 的实际形状是（实测，别照直觉猜）：

        {"success": true, "data": {"origin": "https://…/", "result": <JS 返回值>}, "error": null}

    脚本返回值嵌在 `data.result` 里，**外面还套着 `origin`（执行时的页面地址）**。
    少剥这一层就会把整个 dict 当成结果字符串，后面 json.loads 必然失败——
    症状是「检测虚拟列表永远检测不出 NONE，滚动累积永远报解析异常」。
    """
    result = await _run_cli(["eval", js, "--json"], session, timeout)
    if result.returncode != 0:
        return f"Error: 执行页面脚本失败（rc={result.returncode}）：{_brief(result.stderr or result.stdout)}"
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return f"Error: 无法解析页面脚本输出：{_brief(result.stdout)}"
    if not isinstance(payload, dict):
        return f"Error: 页面脚本输出结构异常：{_brief(result.stdout)}"
    if not payload.get("success", True):
        return f"Error: 页面脚本执行失败：{_brief(str(payload.get('error')))}"

    data = payload.get("data")
    if isinstance(data, dict) and "result" in data:
        data = data["result"]
    return "" if data is None else str(data)


async def _sweep_virtual_list(session: str) -> Optional[str]:
    """页面是虚拟列表就滚动累积全文；不是则返回 None（调用方走普通取值）。

    返回 None 表示「不是虚拟列表」，返回字符串表示结果（可能是 "Error: " 串）。
    """
    detect = await _eval_js(session, _DETECT_JS, WEB_FETCH_TIMEOUT_SEC)
    if detect.startswith("Error:"):
        return detect
    if detect.strip() == "NONE":
        return None
    logger.info("检测到可滚动容器（%s），开始滚动累积正文", _brief(detect, 120))

    # 进度用哪个指标看模式：按键去重时看"已收到多少个不同的键"（键数不涨 = 真的没新内容，
    # 比字数准得多）；兜底路径没有键，只能看字数。模式一旦定下就不会中途变。
    try:
        keyed = int(json.loads(detect).get("keyedItems") or 0) > 0
    except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
        keyed = False
    metric = "items" if keyed else "len"
    metric_name = "新增条目" if keyed else "新增字数"
    # 阈值得跟着指标走：键数是"个"，一批多十几个；字数是"字符"，一批多几千。
    # 拿 50 去卡键数会永远成立（每批都算"没长进"）。
    epsilon = 1 if keyed else _STAGNANT_EPSILON

    deadline = time.monotonic() + WEB_FETCH_SWEEP_TIMEOUT_SEC
    prev_progress = -1
    stagnant = 0

    js = _SWEEP_JS_TMPL.replace("__STEPS__", str(max(1, WEB_FETCH_SWEEP_BATCH))).replace(
        "__WAIT__", str(max(0, WEB_FETCH_SWEEP_WAIT_MS))
    )

    while time.monotonic() <= deadline:
        raw = await _eval_js(session, js, WEB_FETCH_TIMEOUT_SEC)
        if raw.startswith("Error:"):
            logger.warning("滚动累积批次失败，返回已收集的部分：%s", _brief(raw))
            break

        try:
            state = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("滚动累积批次返回异常：%s", _brief(raw))
            break

        progress = int(state.get(metric) or 0)
        finished = bool(state.get("done"))

        # 安全阀：容器高只是因为文章长、并非虚拟列表时，滚动不会带来任何新内容。
        # 连续几批一点没长就判定为非虚拟列表，落回普通取值，免得白滚几十秒。
        if prev_progress >= 0 and progress - prev_progress < epsilon:
            stagnant += 1
            if stagnant >= _STAGNANT_LIMIT and not finished:
                logger.info("滚动 %d 批没有%s，判定为非虚拟列表，回退普通取值", stagnant, metric_name)
                return None
        else:
            stagnant = 0
        prev_progress = progress

        if finished:
            break
    else:
        logger.warning(
            "虚拟列表滚动累积超出 %g 秒预算，返回已收集的部分", WEB_FETCH_SWEEP_TIMEOUT_SEC
        )

    # 累积全文只在最后取一次，前面每批只回传长度
    text = await _eval_js(session, _READ_SWEEP_RESULT_JS, WEB_FETCH_TIMEOUT_SEC)
    if text.startswith("Error:"):
        return text
    if not text.strip():
        return "Error: 滚动累积未取到任何正文"
    return f"（虚拟列表滚动累积，共 {len(text)} 字）\n\n{text}"


# ── 三路调度 ──────────────────────────────────────────────────────────


async def _render_page(url: str) -> str:
    """抓取页面内容；失败返回 "Error: " 串。

    所有异常都收敛成错误串返回，不抛给上层、不中断对话轮
    （与 file_tools._read_via_mcp / _write_via_mcp 同一约定）。

    依次尝试：站点接口直取 → 浏览器渲染（虚拟列表滚动 / 普通取值）。
    """
    bad = _validate_url(url)
    if bad:
        return bad

    # 路径一：已知站点的内容接口。取到结论（含"分享不存在"这种权威否定）就直接用它，
    # 只有接口没给出可用答复（None）才继续往下开浏览器。
    share_id = _deepseek_share_id(url)
    if share_id:
        text = await asyncio.to_thread(_fetch_deepseek_share_blocking, share_id)
        if text is not None:
            return text

    # 每次调用一个独立会话：agent-browser 有常驻 daemon，同会话并发会互相踩。
    session = f"wf{uuid.uuid4().hex[:12]}"
    try:
        opened = await _run_cli(["open", url], session, WEB_FETCH_TIMEOUT_SEC)
        if opened.returncode != 0:
            return (
                f"Error: 打开页面失败（rc={opened.returncode}）："
                f"{_brief(opened.stderr or opened.stdout)}"
            )

        if WEB_FETCH_WAIT_MS > 0:
            # 等页面 JS 把正文渲染进 DOM。等待本身失败不致命（有些页没有待处理请求
            # 会让 wait 直接返回失败），故不检查 returncode，继续往下取值。
            await _run_cli(["wait", str(WEB_FETCH_WAIT_MS)], session, WEB_FETCH_TIMEOUT_SEC)

        # 路径二：虚拟列表滚动累积。返回 None 表示不是虚拟列表。
        swept = await _sweep_virtual_list(session)
        if swept is not None:
            return swept

        # 路径三：普通取值。
        got = await _run_cli(["get", "text", "body", "--json"], session, WEB_FETCH_TIMEOUT_SEC)
        if got.returncode != 0:
            return (
                f"Error: 读取页面正文失败（rc={got.returncode}）："
                f"{_brief(got.stderr or got.stdout)}"
            )
        return _extract_text(got.stdout)

    except subprocess.TimeoutExpired:
        return f"Error: 抓取超时（超过 {WEB_FETCH_TIMEOUT_SEC:g} 秒）：{url}"
    except Exception as exc:
        return f"Error: {exc}"
    finally:
        # 无论成败都要关掉：会话不 close 的话浏览器进程会一直挂着泄漏。
        # 这里用短超时，收尾动作不该把整轮对话卡住；失败也只记 debug 日志。
        try:
            await _run_cli(["close"], session, _CLOSE_TIMEOUT_SEC)
        except Exception:
            logger.debug("关闭 agent-browser 会话 %s 失败", session, exc_info=True)


@tool
async def fetch_rendered_preview(url: str) -> str:
    """
    param: url - 要抓取的网页地址，必须是完整的 http/https 链接
    做什么的: 抓取这个页面的正文，但**只返回开头一小段**。这是廉价探针：先花很小的代价
              看一眼这页讲的是什么，判断是否相关，确认相关再调 fetch_rendered_full 取全文。
              内部会自动选用最合适的抓法（站点内容接口 / 虚拟列表滚动 / 普通渲染取值），
              你不需要关心用的是哪种。
    什么时候用它（重要）: 当页面是**靠 JavaScript 渲染**的单页应用（SPA）、或者**长对话 /
              信息流类页面**时——特征是静态抓取只能拿到空壳、或抓回来没有实际内容。
              典型的如各种"分享对话/分享文章"页面、前端框架构建的站点。
              **普通静态网页优先用 fetchWebContent**（它更快）；只有它拿回来是空壳、
              或你确信这页必须跑 JS 才有内容时，才用本工具。
    大致流程与解释:
        1. 校验 URL 必须是 http/https
        2. 已知站点（如 DeepSeek 分享页）优先直取它的内容接口，一次拿全
        3. 否则开无头 Chromium 打开页面、等渲染，检测是不是虚拟列表
           （DOM 只保留一窗）：是就逐屏滚动累积，不是就直接读
        4. 截到 WEB_FETCH_PREVIEW_CHARS 字返回
    注意: 长对话类页面可能要滚几十屏，一次调用可能花十几秒甚至更久，这是正常的，别因此重试。
          URL 必须是完整地址（带 http:// 或 https://），不要只给域名。
    return: 正文预览（带总字数与截断标记），或 "Error: " 开头的错误说明
    """
    text = await _render_page(url)
    if text.startswith("Error:"):
        return text
    if WEB_FETCH_PREVIEW_CHARS > 0 and len(text) > WEB_FETCH_PREVIEW_CHARS:
        return (
            f"（抓到正文共 {len(text)} 字，以下为前 {WEB_FETCH_PREVIEW_CHARS} 字预览；"
            f"确认相关请调用 fetch_rendered_full 取完整内容）\n\n"
            f"{text[:WEB_FETCH_PREVIEW_CHARS]}…"
        )
    return f"（抓到正文共 {len(text)} 字）\n\n{text}"


@tool
async def fetch_rendered_full(
    url: str,
    confirm_large: bool = False,
    runtime: ToolRuntime = None,
) -> str:
    """
    param: url - 要抓取的网页地址，必须是完整的 http/https 链接
           confirm_large - 可选，默认 false。只有在你确实需要「逐字全文」（要引用具体
                          数值 / 措辞）时才传 true——见下面「注意」第 2 条
    做什么的: 和 fetch_rendered_preview 是同一份内容，区别只在**给全**：完整正文原样返回，
              不再截断（上限由 WEB_FETCH_FULL_MAX_CHARS 兜底，默认 0 = 不限）。
    大致流程与解释: 与 fetch_rendered_preview 完全一致（重新抓一遍），只是不截断。
    注意: 1. 正文可能非常长——长对话页动辄几十万字，会整段进上下文，**确认这页相关之后再调**。
             已经调过 preview 且内容无关的页面不要再调这个。
          2. **正文超过上限时本工具不会返回内容，只回一行警告**——这是刻意的：大内容应该
             派子 agent 去读、只把结论带回来。要走这条路用 task 工具；
             确实需要逐字全文时，才传 confirm_large=true 重调一次。
    return: 抓到的完整正文、劝退警告，或 "Error: " 开头的错误说明
    """
    text = await _render_page(url)
    if text.startswith("Error:"):
        return text

    # 父 agent 闸门（在截断之前判）：整页过大就不给正文，改派子 agent 去读。
    # 子 agent 不受此限——子图里没有 task，挡它等于这趟委派白费。
    # 网页没有「窄读」参数，故 narrowed 恒为 False，唯一豁免是 confirm_large。
    gate = large_read_gate(
        runtime,
        size=len(text),
        limit=WEB_FETCH_PARENT_MAX_CHARS,
        target=url,
        unit="字",
        confirmed=confirm_large,
    )
    if gate is not None:
        return gate

    if WEB_FETCH_FULL_MAX_CHARS > 0 and len(text) > WEB_FETCH_FULL_MAX_CHARS:
        return (
            f"（正文共 {len(text)} 字，超出上限，已截断到 {WEB_FETCH_FULL_MAX_CHARS} 字）\n\n"
            f"{text[:WEB_FETCH_FULL_MAX_CHARS]}…"
        )
    return text
