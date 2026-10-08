# 导入 asyncio 模块，用于异步编程和事件循环
import asyncio
# 导入 base64 模块，用于处理 Base64 编码的文件数据
import base64
# 导入 logging 模块，用于记录日志
import logging
# 导入 tempfile 模块，用于获取系统临时目录
import tempfile
# 导入 uuid 模块，用于生成唯一文件 ID
import uuid
# 导入 os 模块，用于路径展开和文件操作
import os
# 导入 sys 模块，用于命令行退出
import sys
# 导入 glob 模块，但实际未使用（可忽略）
import glob
# 从 pathlib 导入 Path，方便处理文件路径
from pathlib import Path
# 导入类型注解常用类型
from typing import Any, Dict, List, Optional, Union

# 导入异步文件操作库 aiofiles，用于非阻塞读写文件
import aiofiles
# 导入 FastMCP，用于构建 MCP 服务
from fastmcp import FastMCP
# 从当前包的 file_handlers 模块导入各文件处理器类和异常类
from .file_handlers import ExcelHandler, PDFHandler, PPTHandler, TextHandler, WordHandler, FileHandlerError

# 配置日志格式为 INFO 级别
logging.basicConfig(level=logging.INFO)
# 获取当前模块的 logger
logger = logging.getLogger(__name__)

# 创建一个名为 "mcp-file-reader" 的 FastMCP 实例
mcp = FastMCP(name="mcp-file-reader")

# 定义一个字典，将文件扩展名映射到对应的处理器实例
handlers = {
    'xlsx': ExcelHandler(),
    'xls': ExcelHandler(),
    'pdf': PDFHandler(),
    'pptx': PPTHandler(),
    'ppt': PPTHandler(),
    'docx': WordHandler(),
    'doc': WordHandler(),
    # 纯文本类统一走 TextHandler（原样返回正文，自动识别 utf-8 / GBK / utf-16）
    'md': TextHandler(),
    'markdown': TextHandler(),
    'txt': TextHandler(),
    'log': TextHandler(),
    'csv': TextHandler(),
    'json': TextHandler(),
    'yaml': TextHandler(),
    'yml': TextHandler(),
}

# 在系统临时目录下创建专用的子目录用于存放上传的文件
temp_dir = Path(tempfile.gettempdir()) / "mcp-file-reader"
# 确保目录存在，若不存在则创建
temp_dir.mkdir(exist_ok=True)

# 全局字典，用于记录已上传文件的信息（键为文件 ID）
uploaded_files: Dict[str, Dict[str, Any]] = {}

# search_documents 单次最多检查多少个文件。这不是「性能上限」，而是**成本上限**：
# 非纯文本后缀每检查一个文件都要走「base64 上传 → 读回」两趟（为了复用上面这套解码器），
# 代价随文件数线性增长。纯文本后缀走直读快路径、不付这份代价，所以这个数能给得比较宽。
SEARCH_MAX_FILES = int(os.getenv("SEARCH_DOCUMENTS_MAX_FILES", "200"))

# 走「直读」快路径的后缀：这些文件由 TextHandler 处理，不必绕 base64 上传 + 读回两趟
# （那两趟存在的唯一理由是让二进制格式复用解码器，纯文本不需要）。
# 从 handlers 表**派生**而不是手写一份：以后往表里加文本后缀会自动进快路径，把某个后缀
# 换成真解码器（或反过来）也会自动跟着变，不会两边各记一份、慢慢对不上。
# 判据是「读它需不需要解码器」，不是「它是不是文档」。
PLAIN_TEXT_EXTS = frozenset(ext for ext, h in handlers.items() if isinstance(h, TextHandler))


@mcp.tool()
async def read_file(file_path: str, sheet_name: Optional[str] = None, page_range: Optional[str] = None) -> str:
    """
    param: file_path - 要读取的文件的路径字符串
           sheet_name - 可选，Excel 工作表名称
           page_range - 可选，PDF 页码范围（如 "1-3"）
    做什么的: 根据文件扩展名分发到对应的处理器，异步读取文件内容并返回文本
    大致流程与解释:
        1. 将路径展开（处理 ~）并转换为 Path 对象
        2. 检查文件是否存在
        3. 提取扩展名并验证是否有对应处理器
        4. 调用处理器的 read_file 方法（异步）获取内容
        5. 返回内容；若出错则捕获并返回错误信息
    return: 文件内容的文本字符串，或错误提示
    """
    """Read Excel, PDF, PPT, Word, Markdown and other text files and return content as text."""
    # 尝试处理异常
    try:
        # 将传入的路径字符串转为 Path 对象，并展开用户目录符号 ~
        file_path_obj = Path(file_path).expanduser()
        # 检查文件是否存在，不存在则返回提示
        if not file_path_obj.exists():
            return f"File not found: {file_path_obj}"

        # 获取文件后缀并转为小写，去掉点号
        extension = file_path_obj.suffix.lower().lstrip('.')
        # 检查是否有对应处理器
        if extension not in handlers:
            return f"Unsupported file format: {extension}"

        # 根据扩展名获取处理器
        handler = handlers[extension]
        # 异步调用处理器的 read_file 方法，传入文件路径和可选参数
        content = await handler.read_file(
            file_path_obj,
            sheet_name=sheet_name,
            page_range=page_range
        )

        # 返回读取到的内容
        return content
    except FileHandlerError as e:
        # 捕获文件处理自定义异常，返回错误信息
        return f"File reading error: {str(e)}"
    except Exception as e:
        # 捕获所有其他异常
        return f"Error: {str(e)}"


@mcp.tool()
async def list_supported_formats() -> str:
    """
    param: 无
    做什么的: 列出所有支持的文件格式及其扩展名
    大致流程与解释: 遍历预定义的格式字典，生成格式化的文本列表
    return: 支持的文件格式说明字符串
    """
    """Return list of supported file formats."""
    # 定义支持的格式字典
    formats = {
        "Excel": [".xlsx", ".xls"],
        "PDF": [".pdf"],
        "PowerPoint": [".pptx", ".ppt"],
        "Word": [".docx", ".doc"],
        "Text": [".md", ".markdown", ".txt", ".log", ".csv", ".json", ".yaml", ".yml"]
    }

    # 构建文本输出
    format_text = "Supported file formats:\n\n"
    for format_name, extensions in formats.items():
        format_text += f"• {format_name}: {', '.join(extensions)}\n"

    return format_text


@mcp.tool()
async def get_file_info(file_path: str) -> str:
    """
    param: file_path - 文件路径字符串
    做什么的: 获取并返回指定文件的基本信息（名称、路径、大小、修改时间、扩展名、是否支持）
    大致流程与解释:
        1. 展开路径并检查文件存在性
        2. 获取文件状态信息（stat）
        3. 构建信息字典并格式化为文本
    return: 文件信息文本，或错误信息
    """
    """Return basic information about a file."""
    try:
        file_path_obj = Path(file_path).expanduser()
        if not file_path_obj.exists():
            return f"File not found: {file_path_obj}"

        # 获取文件状态信息
        stat = file_path_obj.stat()
        # 构建信息字典
        info = {
            "Filename": file_path_obj.name,
            "Path": str(file_path_obj.absolute()),
            "Size": f"{stat.st_size:,} bytes",
            "Modified": stat.st_mtime,
            "Extension": file_path_obj.suffix,
            "Supported": file_path_obj.suffix.lower().lstrip('.') in handlers
        }

        # 生成文本输出
        info_text = "File information:\n\n"
        for key, value in info.items():
            info_text += f"• {key}: {value}\n"

        return info_text
    except Exception as e:
        return f"File info error: {str(e)}"


@mcp.tool()
async def upload_file(file_data: str, filename: str) -> str:
    """
    param: file_data - Base64 编码的文件内容字符串
           filename - 原始文件名
    做什么的: 将 Base64 编码的文件数据解码并临时存储，返回文件 ID 和相关信息
    大致流程与解释:
        1. 验证参数非空
        2. 解码 Base64 数据为字节
        3. 生成唯一文件 ID 并构造临时文件路径
        4. 使用 aiofiles 异步写入文件
        5. 将文件信息存入全局字典 uploaded_files
        6. 返回包含文件 ID、大小等信息的成功文本
    return: 上传成功信息或错误信息字符串
    """
    """Upload and temporarily store Base64 encoded file data."""
    try:
        if not file_data or not filename:
            return "file_data and filename are required."

        # 解码 Base64 数据为字节
        file_bytes = base64.b64decode(file_data)

        # 生成唯一文件 ID
        file_id = str(uuid.uuid4())

        # 构造临时文件路径
        temp_file_path = temp_dir / f"{file_id}_{filename}"
        # 使用 aiofiles 异步写文件
        async with aiofiles.open(temp_file_path, 'wb') as f:
            await f.write(file_bytes)

        # 构建文件信息并存入全局字典
        file_info = {
            "file_id": file_id,
            "filename": filename,
            "file_path": str(temp_file_path),
            "file_size": len(file_bytes),
            "upload_time": asyncio.get_event_loop().time()
        }
        uploaded_files[file_id] = file_info

        # 返回成功信息
        result_text = f"File upload successful!\n"
        result_text += f"• File ID: {file_id}\n"
        result_text += f"• Filename: {filename}\n"
        result_text += f"• File size: {len(file_bytes):,} bytes\n"
        result_text += f"• Supported: {filename.split('.')[-1].lower() in handlers}"

        return result_text

    except Exception as e:
        return f"File upload error: {str(e)}"


@mcp.tool()
async def read_uploaded_file(file_id: str, sheet_name: Optional[str] = None, page_range: Optional[str] = None) -> str:
    """
    param: file_id - 上传时返回的文件 ID
           sheet_name - 可选，Excel 工作表名称
           page_range - 可选，PDF 页码范围
    做什么的: 根据文件 ID 读取已上传的文件内容
    大致流程与解释:
        1. 检查文件 ID 是否存在于 uploaded_files
        2. 获取文件路径和扩展名
        3. 验证格式并调用对应处理器读取
        4. 返回包含文件名、内容长度和完整内容的文本
    return: 读取结果文本，或错误提示
    """
    """Read uploaded file and return content."""
    try:
        # 检查文件 ID 是否存在
        if file_id not in uploaded_files:
            return f"File ID not found: {file_id}"

        file_info = uploaded_files[file_id]
        file_path = Path(file_info["file_path"])
        filename = file_info["filename"]

        extension = file_path.suffix.lower().lstrip('.')
        if extension not in handlers:
            return f"Unsupported file format: {extension}"

        handler = handlers[extension]
        content = await handler.read_file(
            file_path,
            sheet_name=sheet_name,
            page_range=page_range
        )

        result_text = f"Uploaded file read successful!\n"
        result_text += f"• Filename: {filename}\n"
        result_text += f"• Content length: {len(content)} characters\n\n"
        result_text += "File content:\n"
        result_text += content

        return result_text

    except Exception as e:
        return f"Uploaded file read error: {str(e)}"


@mcp.tool()
async def list_uploaded_files() -> str:
    """
    param: 无
    做什么的: 返回所有已上传文件的列表（ID、文件名、大小、上传时间）
    大致流程与解释: 遍历全局字典 uploaded_files 并格式化输出
    return: 上传文件列表文本，或 "No uploaded files."
    """
    """Return list of uploaded files."""
    if not uploaded_files:
        return "No uploaded files."

    result_text = "Uploaded files list:\n\n"
    for file_id, file_info in uploaded_files.items():
        result_text += f"• File ID: {file_id}\n"
        result_text += f"  - Filename: {file_info['filename']}\n"
        result_text += f"  - Size: {file_info['file_size']:,} bytes\n"
        result_text += f"  - Upload time: {file_info['upload_time']:.2f}\n\n"

    return result_text


@mcp.tool()
async def delete_uploaded_file(file_id: str) -> str:
    """
    param: file_id - 要删除的文件 ID
    做什么的: 删除指定 ID 的临时上传文件，并从字典中移除记录
    大致流程与解释:
        1. 检查文件 ID 是否存在
        2. 从文件系统删除文件（如果存在）
        3. 从 uploaded_files 字典中移除条目
    return: 删除成功或失败信息
    """
    """Delete uploaded file."""
    try:
        if file_id not in uploaded_files:
            return f"File ID not found: {file_id}"

        file_info = uploaded_files[file_id]
        file_path = Path(file_info["file_path"])

        # 如果文件存在则删除
        if file_path.exists():
            file_path.unlink()

        # 从字典中移除记录
        del uploaded_files[file_id]

        return f"File deleted successfully: {file_info['filename']}"

    except Exception as e:
        return f"File deletion error: {str(e)}"


@mcp.tool()
async def search_documents(keywords: List[str], search_path: str = "~/Documents", file_types: List[str] = None) -> str:
    """
    param: keywords - 要搜索的关键字列表
           search_path - 搜索根目录，默认为 ~/Documents
           file_types - 要搜索的文件扩展名列表，默认为支持的全部类型
    做什么的: 在指定目录中递归搜索特定类型的文件，查找内容中包含任一关键字的文件，并返回匹配文件信息
    大致流程与解释:
        1. 设置默认文件类型（如果未提供）
        2. 验证关键字非空
        3. 展开搜索路径并检查存在性
        4. 使用 glob 递归查找所有指定类型的文件，去重（按路径排序）并排除 node_modules
        5. 最多处理前 SEARCH_MAX_FILES 个：纯文本后缀直接读，其余走
           「读二进制 -> Base64 -> 上传 -> 读回」（为复用解码器）-> 检查关键字 -> 记录匹配
        6. 生成匹配报告并返回
    注意: 本工具是按**内容**搜，不是列目录——文件名里没有关键字、内容里也没有的文件不会出现。
          想知道目录里到底有哪些文件，用 list_files（backend/rag/file_tools.py）或 get_file_info。
          报告头会写清「命中多少个候选、本次实际检查了多少个」，别把前者当成进度。
    return: 搜索结果文本（匹配文件列表或未找到提示）
    """
    """Search for specific content in Documents directory and analyze files."""
    if file_types is None:
        file_types = ["pdf", "docx", "xlsx", "pptx", "doc", "xls", "ppt",
                      "md", "markdown", "txt", "log", "csv"]

    if not keywords:
        return "Keywords are required for search."

    # 统一成「不带点的小写后缀」再拼 glob。模型常按 list_supported_formats 的格式
    # 传 ".md" 过来，直接拼会得到 "**/*..md"（两个点）→ 一个文件都匹配不到，
    # 但报告里只显示 "Found 0 files"，看着像目录里没文件，极难排查。
    file_types = [t.strip().lstrip(".").lower() for t in file_types]
    file_types = [t for t in file_types if t]
    if not file_types:
        return "No valid file types to search. Pass extensions like ['md', 'pdf']."

    try:
        search_path = os.path.expanduser(search_path)
        search_path = Path(search_path)

        if not search_path.exists():
            return f"Search path does not exist: {search_path}"

        # 收集所有指定类型的文件
        found_files = []
        for file_type in file_types:
            pattern = f"**/*.{file_type}"
            files = list(search_path.glob(pattern))
            found_files.extend(files)

        # 去重、排序、排除 node_modules。
        # 排序不只是为了好看：set 的顺序取决于字符串哈希，而 Python 的哈希种子每进程一个，
        # 本 MCP 又是每次工具调用新起一个 stdio 会话（见 workflow 里 _load_mcp_tools 的说明）
        # ——不排序的话，同一个目录同样一批文件，每次调用截出来的那前 N 个都不一样，
        # 模型只能靠反复换关键字碰运气凑全集。
        found_files = sorted(
            {f for f in found_files if "node_modules" not in str(f)}, key=lambda f: str(f)
        )

        targets = found_files[:SEARCH_MAX_FILES] if SEARCH_MAX_FILES > 0 else found_files

        result_text = f"🔍 Searching in: {search_path}\n"
        result_text += f"📝 Keywords: {', '.join(keywords)}\n"
        result_text += f"📁 命中 {len(found_files)} 个候选文件，本次检查前 {len(targets)} 个\n"
        if len(found_files) > len(targets):
            result_text += (
                f"   （候选总数多于本次检查数，剩下 {len(found_files) - len(targets)} 个"
                f"这次没看；要覆盖它们请收窄 search_path 或分批搜）\n"
            )
        result_text += "\n"

        matching_files = []
        failed_files = []

        for file_path in targets:
            try:
                ext = file_path.suffix.lower().lstrip('.')
                if ext in PLAIN_TEXT_EXTS:
                    # 纯文本快路径：省掉 base64 上传 + 读回两趟往返，但**仍然调同一个
                    # 解码器**。别在这里自己 open()——TextHandler 有
                    # utf-8-sig → gb18030 → utf-16 的解码阶梯，Windows 中文环境下的
                    # .md / .txt 常是 GBK，裸 utf-8 直接读会得到满篇乱码。
                    content = await handlers[ext].read_file(file_path)
                else:
                    with open(file_path, 'rb') as f:
                        file_bytes = f.read()
                    file_data = base64.b64encode(file_bytes).decode('utf-8')

                    # 上传文件（临时存储）
                    upload_result = await upload_file(file_data, file_path.name)

                    # 从上传结果中提取文件 ID
                    if "File ID:" not in upload_result:
                        failed_files.append((file_path.name, "上传未返回 File ID"))
                        continue
                    file_id = upload_result.split("File ID:")[1].split("\n")[0].strip()

                    # 读取上传文件内容
                    read_result = await read_uploaded_file(file_id)
                    # 无论读回成功与否都删掉临时文件——原来只在成功分支里删，
                    # 读回失败时那份 base64 副本会一直留在临时目录里。
                    await delete_uploaded_file(file_id)

                    if "File content:" not in read_result:
                        failed_files.append((file_path.name, "读回未返回内容"))
                        continue
                    content = read_result.split("File content:")[1].strip()

            except Exception as e:
                # 不再静默 continue：失败的文件必须显式报出来。否则它会从结果里凭空消失，
                # 「数出 38 个、只见到 37 个」这类偏差正好藏在这种地方。
                failed_files.append((file_path.name, f"{type(e).__name__}: {e}"))
                continue

            found_keywords = [kw for kw in keywords if kw.lower() in content.lower()]
            if found_keywords:
                matching_files.append({
                    'file': file_path.name,
                    'path': str(file_path),
                    'keywords': found_keywords,
                    'content_preview': content[:300] + "..." if len(content) > 300 else content
                })

        if matching_files:
            result_text += f"🎯 Found {len(matching_files)} file(s) with matching content:\n\n"
            for i, file_info in enumerate(matching_files, 1):
                result_text += f"{i}. 📄 {file_info['file']}\n"
                result_text += f"   Path: {file_info['path']}\n"
                result_text += f"   Keywords: {', '.join(file_info['keywords'])}\n"
                result_text += f"   Preview: {file_info['content_preview']}\n\n"
        else:
            result_text += "❌ No files found with matching content.\n"
            result_text += (
                "💡 注意本工具是按内容搜：文件在、但内容里没有这些关键字的，不会出现在结果里。"
                "想确认目录里有哪些文件，换 list_files / get_file_info。"
            )

        if failed_files:
            result_text += f"\n⚠️ 另有 {len(failed_files)} 个文件没能检查（已跳过，不计入上面任何数字）：\n"
            for name, why in failed_files:
                result_text += f"   - {name}：{why}\n"

        return result_text

    except Exception as e:
        return f"Search error: {str(e)}"


@mcp.tool()
async def analyze_file_content(file_path: str, extract_patterns: List[str] = None) -> str:
    """
    param: file_path - 要分析的文件路径
           extract_patterns - 要提取的模式列表（字符串），用于匹配文件内容中的行
    做什么的: 分析指定文件，返回完整内容，并根据提取模式抽取相关行
    大致流程与解释:
        1. 检查文件是否存在
        2. 读取文件二进制并编码为 Base64
        3. 上传文件获取 ID，然后读取内容
        4. 构建结果文本：包含文件元信息和完整内容
        5. 如果提供了提取模式，则按行匹配模式，抽取匹配的行并追加到结果
        6. 删除临时文件并返回结果
    return: 文件分析结果文本，或错误信息
    """
    """Analyze specific file content in detail and extract structured information."""
    if extract_patterns is None:
        extract_patterns = []

    try:
        file_path_obj = Path(file_path).expanduser()
        if not file_path_obj.exists():
            return f"File not found: {file_path}"

        with open(file_path, 'rb') as f:
            file_bytes = f.read()
        file_data = base64.b64encode(file_bytes).decode('utf-8')

        # 上传文件并获取 ID
        upload_result = await upload_file(file_data, file_path_obj.name)

        if "File ID:" in upload_result:
            file_id = upload_result.split("File ID:")[1].split("\n")[0].strip()

            # 读取上传文件
            read_result = await read_uploaded_file(file_id)

            if "File content:" in read_result:
                content = read_result.split("File content:")[1].strip()

                result_text = f"📋 Analyzing: {file_path_obj.name}\n"
                result_text += f"📁 Path: {file_path}\n"
                result_text += f"📊 Content length: {len(content)} characters\n\n"

                result_text += "📄 FULL CONTENT:\n"
                result_text += "=" * 60 + "\n"
                result_text += content + "\n"
                result_text += "=" * 60 + "\n\n"

                if extract_patterns:
                    result_text += "🔍 EXTRACTED INFORMATION:\n"
                    result_text += "=" * 60 + "\n"

                    lines = content.split('\n')
                    extracted_info = {}

                    for pattern in extract_patterns:
                        extracted_info[pattern] = []
                        for line in lines:
                            line = line.strip()
                            if pattern.lower() in line.lower():
                                extracted_info[pattern].append(line)

                    for pattern, matches in extracted_info.items():
                        if matches:
                            result_text += f"\n📌 {pattern.upper()}:\n"
                            for match in matches:
                                result_text += f"   • {match}\n"
                        else:
                            result_text += f"\n📌 {pattern.upper()}: No matches found\n"

                await delete_uploaded_file(file_id)

                return result_text

        return "Failed to process file."

    except Exception as e:
        return f"Analysis error: {str(e)}"


def cli_main():
    """
    param: 无
    做什么的: 命令行入口点，启动 MCP 服务器
    大致流程与解释:
        1. 调用 mcp.run() 启动服务（阻塞）
        2. 捕获键盘中断并记录日志
        3. 其他异常记录错误并退出
    return: 无
    """
    """Entry point for the command line interface."""
    try:
        # 启动 MCP 服务（阻塞直到收到中断）
        mcp.run()
    except KeyboardInterrupt:
        logger.info("Server interrupted by user")
    except Exception as e:
        logger.error(f"CLI error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    cli_main()