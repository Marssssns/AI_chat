"""把长文件按二级标题拆成真文件。

只处理副本（VIKING_DOCS_DIR），原件（VIKING_SOURCE_DIR）永远只读。

为什么拆：一份 87KB 的《经验册》如果只出一张摘要卡，卡上只能写「这是一本经验册」，
问到其中某一条具体内容时卡片命中不了，AI 只能把整本读一遍；而如果切成 39 张卡却
不拆文件，卡片说「第 18 条讲这个」，AI 去读时拿到的仍是整本 87KB。拆成真文件之后，
「卡片粒度」和「读取粒度」才对得上。

拆完留下什么：
    经验册.md                  改写成总目录（原文件头 + 指向各节的链接清单）
    经验册/第-10-条-xxx.md      每个二级标题一个文件，标题降一级
原位置的 .md 必须留着，因为正文里有大量「见 经验册.md 第 10 条」这类引用，删掉就成死链。
"""

import logging
import re
from pathlib import Path

from backend.config import (
    VIKING_DOCS_DIR,
    VIKING_SPLIT_MIN_BYTES,
    VIKING_SPLIT_MIN_SECTIONS,
)

logger = logging.getLogger(__name__)

# 配置里给的是字符串，这里统一成 Path 再往下用
DOCS_ROOT = Path(VIKING_DOCS_DIR)

# Windows 文件名非法字符 + 换行制表符，统一换成连字符
_ILLEGAL = re.compile(r'[\\/:*?"<>|\r\n\t]')
# 连续空白压成一个空格：标题里的缩进和双空格不该进文件名
_SPACES = re.compile(r"\s+")
# 围栏代码块的起止行（``` 或 ~~~，允许前面有缩进）
_FENCE = re.compile(r"^\s*(```|~~~)")
# 一级或二级标题。只认这两个：三级标题是节内的子结构，不单独成文件
_HEADING_1_2 = re.compile(r"^(#{1,2})\s+(.*)$")
# 上次拆分产出的 sidecar 与总目录都不该再被当成待拆对象
_SKIP_NAMES = frozenset({".abstract.md", ".overview.md"})


def safe_name(title: str) -> str:
    """把标题变成能当文件名的一段字。

    param: title - 标题原文，可能带 **加粗**、`反引号`、斜杠、问号
    做什么的: 去掉 Markdown 装饰与 Windows 非法字符，压掉多余空白，截到固定长度
    大致流程与解释:
        1. 先剥 ** 与反引号 —— 它们在文件名里没有意义，只会让名字变长
        2. 非法字符换连字符：Windows 上这些字符会让 open() 直接失败
        3. 连续空白压成一个空格，去掉首尾空白
        4. 去掉结尾的点和空格：Windows 会静默吃掉结尾的点，导致「写进去的名字」
           和「磁盘上的名字」不一致，后面按名字找文件就会找不到
        5. 超长截断到 40 字，截断后再清一次结尾的点，避免截在「.」上
    return: 可直接当文件名的字符串；标题全被清空时返回「未命名」
    """
    text = title.replace("**", "").replace("`", "")
    text = _ILLEGAL.sub("-", text)
    text = _SPACES.sub(" ", text).strip()
    text = text.rstrip(". ")
    if len(text) > 40:
        text = text[:40].rstrip(". ")
    return text or "未命名"


def scan_sections(lines: list[str]) -> list[tuple[int, str]]:
    """找出所有二级标题的位置。

    param: lines - 文件按行切开的内容
    做什么的: 返回 [(行下标, 标题原文)]，供调用方按区间取每一节
    大致流程与解释:
        1. 逐行扫，用 in_fence 跟踪自己是不是在 ``` 代码块里
        2. 代码块里出现的 ## 是内容不是标题——`未知领域求解法.md` 的「留档模板」
           整段就是一个 Markdown 模板，里面七行 ## 必须原样留着，不能被当成节
        3. 只收二级标题。一级标题是文件自己的名字，不参与切分
    return: 列表，元素是 (行下标, 标题原文)；没有二级标题时返回空列表
    """
    found: list[tuple[int, str]] = []
    in_fence = False
    for index, line in enumerate(lines):
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _HEADING_1_2.match(line)
        if match and len(match.group(1)) == 2:
            found.append((index, match.group(2).strip()))
    return found


def shift_headings(lines: list[str]) -> list[str]:
    """把一段内容的标题整体降一级。

    param: lines - 一个节的全部行（首行是它的 ## 标题）
    做什么的: ## → #、### → ##，让每个节文件都是一个层级完整的独立文档
    大致流程与解释:
        1. 同样要跟踪围栏代码块：模板里的 ## 是内容，降级了就破坏原文
        2. 只降一级。原节的 ### 变成 ##，正好与「这个文件自己的正文」同层
    return: 降级后的行列表
    """
    shifted: list[str] = []
    in_fence = False
    for line in lines:
        if _FENCE.match(line):
            in_fence = not in_fence
            shifted.append(line)
            continue
        if in_fence:
            shifted.append(line)
            continue
        match = _HEADING_1_2.match(line)
        if match and len(match.group(1)) == 2:
            shifted.append(f"# {match.group(2)}")
        elif line.startswith("### "):
            shifted.append(line[1:])
        else:
            shifted.append(line)
    return shifted


def _unique_path(folder: Path, base: str) -> Path:
    """在目录里取一个不撞名的路径。

    param: folder - 目标目录
           base - 已经清理过的文件名（不含 .md）
    做什么的: 同名时依次试 base-2、base-3……直到空位
    大致流程与解释:
        1. 先试原名
        2. 撞了就加序号重试，序号从 2 起——同一天可能记了三条不同的事，
           标题恰好一样，这时候不该让后一条覆盖前一条
    return: 当前不存在的 Path
    """
    candidate = folder / f"{base}.md"
    index = 2
    while candidate.exists():
        candidate = folder / f"{base}-{index}.md"
        index += 1
    return candidate


def split_file(path: Path) -> dict | None:
    """把一个长文件按二级标题拆开，并把原文件改写成总目录。

    param: path - 要拆的文件绝对路径
    做什么的: 拆出 N 个节文件放进同名目录，原文件变成「文件头 + 链接清单」
    大致流程与解释:
        1. 读全文，找出所有二级标题的位置；不足两个就直接返回（拆不出东西）
        2. 第一个二级标题之前的部分是「文件头」——通常写着这份文件是什么、
           什么时候建的。它留在总目录里，因为那正是总目录该回答的问题
        3. 逐节切出来，标题降一级，这样每个新文件都能独立阅读
        4. 原文件改写：一级标题 + 文件头 + 链接清单。清单里保留原样标题，
           这样「第 10 条」这种字样在总目录里看得见，引用不断
        5. 改写后的总目录只剩一个二级标题（「全部条目」），下次再跑时
           scan_sections 拿不到两个标题，自然跳过——这就是幂等
    return: {"file","section_count","folder","files"}；不满足拆分条件时返回 None
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    sections = scan_sections(lines)
    if len(sections) < VIKING_SPLIT_MIN_SECTIONS:
        return None

    head_end = sections[0][0]
    # 文件头里的一级标题（# 经验册）不进总目录正文——总目录会自己写一个
    body_head = [
        line for line in lines[:head_end] if not _HEADING_1_2.match(line)
    ]
    while body_head and not body_head[0].strip():
        body_head.pop(0)
    while body_head and not body_head[-1].strip():
        body_head.pop()

    original_title = path.stem
    folder = path.parent / original_title
    folder.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    links: list[str] = []
    for order, (start, title) in enumerate(sections):
        end = sections[order + 1][0] if order + 1 < len(sections) else len(lines)
        chunk = shift_headings(lines[start:end])
        target = _unique_path(folder, safe_name(title))
        target.write_text("\n".join(chunk).rstrip() + "\n", encoding="utf-8")
        written.append(target.name)
        links.append(f"- [{title}]({original_title}/{target.name})")

    total_lines = [
        f"# {original_title}",
        "",
        "> 这份文件按条目拆开了，每一条都是独立文件。下面是全部条目。",
        "",
    ]
    if body_head:
        total_lines.extend(body_head)
        total_lines.extend(["", "## 全部条目", ""])
    else:
        total_lines.append("## 全部条目")
        total_lines.append("")
    total_lines.extend(links)
    path.write_text("\n".join(total_lines).rstrip() + "\n", encoding="utf-8")

    return {
        "file": str(path.relative_to(DOCS_ROOT)),
        "section_count": len(sections),
        "folder": str(folder.relative_to(DOCS_ROOT)),
        "files": written,
    }


def split_all() -> list[dict]:
    """遍历副本，把满足条件的长文件全部拆开。

    param: 无
    做什么的: 对每份「超过字节阈值且至少有两个二级标题」的文件调用 split_file
    大致流程与解释:
        1. 递归取所有 .md，跳过隐藏的 sidecar 和上一次拆分产出的文件
        2. 两个条件同时满足才拆：字节数够大、二级标题够多。只看标题数会把
           「5 个小节但总共才 2KB」的文件也拆成 5 份，反而更碎；只看字节数会把
           一份长但没结构的流水账拆不出来
        3. 逐个拆，失败只记日志继续——一份拆坏了不该让整轮停住
    return: 每份被拆文件的摘要信息列表
    """
    all_files = [item for item in sorted(DOCS_ROOT.rglob("*.md"))]
    # 拆分目录的名字来自某份 .md 的文件名（经验册.md → 经验册/），先算好集合，
    # 后面逐份判断时直接查，不用每次都重扫全树
    stems = {item.stem for item in all_files}
    results: list[dict] = []
    for path in all_files:
        if path.name in _SKIP_NAMES:
            continue
        relative_parts = path.relative_to(DOCS_ROOT).parts
        if any(part in stems for part in relative_parts[:-1]):
            continue
        if path.stat().st_size < VIKING_SPLIT_MIN_BYTES:
            continue
        try:
            info = split_file(path)
        except OSError:
            logger.exception("拆分失败：%s", path)
            continue
        if info is None:
            continue
        results.append(info)
        logger.info(
            "拆分 %s → %s/ 共 %d 个文件",
            info["file"],
            info["folder"],
            info["section_count"],
        )
    return results


def main() -> None:
    """命令行入口：拆完打印一份清单。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    results = split_all()
    total = sum(item["section_count"] for item in results)
    logger.info("共拆分 %d 个文件，拆出节文件 %d 个", len(results), total)
    for item in results:
        logger.info("  %s → %d 节", item["file"], item["section_count"])


if __name__ == "__main__":
    main()
