"""心跳模块配置。

全部走环境变量，默认值保证「不改 .env 也能跑」。
"""

import os
from datetime import datetime, time
from pathlib import Path

# 仓库根（backend/heartbeat/config.py → backend/heartbeat → backend → 根）
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# 自己加载一次项目根 .env：正常启动时 backend.config 已经 load_dotenv 过了，
# 但心跳模块要能被单独 import（自检脚本、命令行触发），不能指望别人的 import 副作用。
# load_dotenv 默认 override=False，不会盖掉真实环境变量，重复调用是安全的。
from dotenv import load_dotenv  # noqa: E402

load_dotenv(_REPO_ROOT / ".env")


def _flag(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off", "")


# ── 总开关与节奏 ────────────────────────────────────────────────
HEARTBEAT_ENABLED = _flag("HEARTBEAT_ENABLED", "1")
# 醒来的周期。默认 30 秒。
HEARTBEAT_INTERVAL_SEC = int(os.getenv("HEARTBEAT_INTERVAL_SEC", "30"))
# 深夜免打扰。00-7 表示 00:00 起、07:00 止；空串表示关闭。
HEARTBEAT_QUIET_HOURS = os.getenv("HEARTBEAT_QUIET_HOURS", "0-7").strip()

# ── 任务库 ──────────────────────────────────────────────────────
def _default_scheduler_path() -> Path:
    """任务库的默认位置：AI 自己的可写目录。

    这个文件是**AI 自己维护**的——它在对话里用 scheduler 工具增删任务，心跳再读。
    所以它必须落在 write_file 能写的那个目录里（WRITE_OUTPUT_DIR），否则整条链断在第一步：
    AI 写不进去，心跳永远读到空任务表。
    """
    from backend.config import WRITE_OUTPUT_DIR

    d = Path(WRITE_OUTPUT_DIR).expanduser()
    if not d.is_absolute():
        # 与 rag.file_tools._write_output_dir 的约定一致：相对路径按项目根解析
        d = _REPO_ROOT / d
    return d / "scheduler.md"


HEARTBEAT_SCHEDULER_PATH = Path(os.getenv("HEARTBEAT_SCHEDULER_PATH") or _default_scheduler_path())

# ── 日志 ──────────────────────────────────────────────────────
# 心跳是无人值守跑的：没有终端可看，出了异常只写 stderr 就等于没写。
# 落盘才能事后查——表里那几列只记结果，traceback 才记原因。
HEARTBEAT_LOG_DIR = Path(os.getenv("HEARTBEAT_LOG_DIR") or (_REPO_ROOT / "logs"))
HEARTBEAT_LOG_MAX_BYTES = int(os.getenv("HEARTBEAT_LOG_MAX_BYTES", str(2 * 1024 * 1024)))
HEARTBEAT_LOG_BACKUPS = int(os.getenv("HEARTBEAT_LOG_BACKUPS", "3"))

# ── 执行层（独立图，复用主图工具实例）───────────────────────────
HEARTBEAT_EXEC_TIMEOUT_SEC = float(os.getenv("HEARTBEAT_EXEC_TIMEOUT_SEC", "420"))
HEARTBEAT_EXEC_MAX_ROUNDS = int(os.getenv("HEARTBEAT_EXEC_MAX_ROUNDS", "6"))

# ── 投递层 ──────────────────────────────────────────────────────
HEARTBEAT_DELIVER_INTERVAL_SEC = int(os.getenv("HEARTBEAT_DELIVER_INTERVAL_SEC", "30"))
HEARTBEAT_DELIVER_TIMEOUT_SEC = float(os.getenv("HEARTBEAT_DELIVER_TIMEOUT_SEC", "120"))

# 渠道切到 QQ 后仍沿用 "wechat" 这个会话 id：旧对话历史要接着用，id 改了等于换新会话。
HEARTBEAT_WECHAT_SESSION_ID = os.getenv("HEARTBEAT_WECHAT_SESSION_ID", "wechat")

# ── 内部接口鉴权 ────────────────────────────────────────────────
HEARTBEAT_TOKEN = os.getenv("HEARTBEAT_TOKEN", "")
HEARTBEAT_TOKEN_HEADER = "X-Internal-Token"


def quiet_hours_range() -> tuple[time, time] | None:
    """解析 HEARTBEAT_QUIET_HOURS（"23-8" 这类），返回 (start, end)；解析不了就 None。"""
    raw = HEARTBEAT_QUIET_HOURS
    if not raw or "-" not in raw:
        return None
    left, _, right = raw.partition("-")
    try:
        start_h = int(left.strip())
        end_h = int(right.strip())
    except ValueError:
        return None
    if not (0 <= start_h <= 23 and 0 <= end_h <= 24):
        return None
    # end_h == 24 视作零点，和 0 等价
    return time(hour=start_h), time(hour=end_h % 24)


def in_quiet_hours(now: datetime | None = None) -> bool:
    """当前是否处于免打扰时段。跨零点的区间（23-8）正确处理。"""
    rng = quiet_hours_range()
    if rng is None:
        return False
    start, end = rng
    if start == end:
        return False
    cur = (now or datetime.now()).time()
    if start < end:
        return start <= cur < end
    # 跨零点：23:00–08:00
    return cur >= start or cur < end
