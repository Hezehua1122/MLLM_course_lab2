"""本地文献与图像管理助手。"""
import argparse
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.dont_write_bytecode = True

from library import index_folder, open_library, organize, parse_topics, scan, search
from report import check_output, export_archive, export_search

DEFAULT_DB = Path(__file__).resolve().parent / "temp" / "library.sqlite"


class CommandParser(argparse.ArgumentParser):
    def format_help(self):
        text = super().format_help()
        for source, target in [
            ("usage:", "用法"), ("options:", "选项"), ("positional arguments:", "位置参数"),
            ("show this help message and exit", "查看命令帮助"),
        ]:
            text = text.replace(source, target)
        return text


def arguments():
    parser = CommandParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(os.getenv("LIBRARY_DB", DEFAULT_DB)),
                        help="索引数据库路径")
    commands = parser.add_subparsers(dest="command", required=True, title="功能")
    for name, title in [("index_papers", "导入论文库"), ("index_images", "导入图片库")]:
        cmd = commands.add_parser(name, help=title, description=title)
        cmd.add_argument("folder", type=Path, help="待导入的目录")
    for name, title in [("search_paper", "检索论文"), ("search_image", "以文搜图")]:
        cmd = commands.add_parser(name, help=title, description=title)
        cmd.add_argument("query", help="检索问题或图片描述")
        cmd.add_argument("-k", "--top-k", type=int, default=5, help="最多返回的文件数")
        cmd.add_argument("--files-only", action="store_true", help="仅输出文件路径")
        cmd.add_argument("--html", type=Path, help="生成可直接打开的结果页面")
    for name, title in [("add_paper", "添加并分类单篇论文"), ("organize_papers", "批量整理论文")]:
        cmd = commands.add_parser(name, help=title, description=title)
        cmd.add_argument("source", type=Path, help="论文文件" if name == "add_paper" else "论文目录")
        cmd.add_argument("--topics", required=True, help="以逗号分隔的主题")
        cmd.add_argument("--output", type=Path, help="归档根目录")
        cmd.add_argument("--dry-run", action="store_true", help="预览分类并保留原文件位置")
        cmd.add_argument("--html", type=Path, help="生成归档清单页面")
    return parser.parse_args()


def run(db, args):
    if getattr(args, "html", None):
        if args.html.resolve() == args.db.expanduser().resolve():
            raise ValueError("报告和数据库需要使用不同的文件名")
        check_output(args.html)
    if args.command.startswith("index_"):
        kind = "paper" if args.command == "index_papers" else "image"
        count, updated, kept, failed = index_folder(db, args.folder.resolve(), kind)
        print(f"扫描 {count} 个文件，新增或更新 {updated} 个，沿用 {kept} 个，跳过 {failed} 个。")
        return 1 if failed else 0

    if args.command.startswith("search_"):
        kind = "paper" if args.command == "search_paper" else "image"
        query = args.query.strip()
        if not query or args.top_k < 1:
            raise ValueError("请输入检索内容，并将返回数量设为正整数")
        records = search(db, kind, query, args.top_k)
        if not records:
            print("未找到有效索引，请先导入对应目录。", file=sys.stderr)
            return 1
        for i, row in enumerate(records, 1):
            if args.files_only:
                print(row["path"])
                continue
            page = f"  第 {row['page']} 页" if row["page"] else ""
            print(f"{i:02d}  {row['score']:.4f}  {row['path']}{page}")
            if row["text"]:
                print("    " + row["text"][:240])
        if args.html:
            export_search(args.html, kind, query, records)
        return 0

    topics = parse_topics(args.topics)
    if args.source.is_symlink():
        raise ValueError("请选择实际文件或目录")
    source = args.source.resolve()
    if args.command == "add_paper":
        if not source.is_file() or source.suffix.lower() != ".pdf":
            raise ValueError("请指定一个 PDF 文件")
        paths, root = [source], source.parent
    else:
        paths, root = scan(source, "paper"), source
    if args.output:
        root = args.output.resolve()
    if not paths:
        print("目录中没有 PDF 文件。")
        return 0
    records = organize(db, paths, root, topics, args.dry_run)
    for row in records:
        print(f"{row['path'].name} → {row['target']}")
    action = "预览" if args.dry_run else "归档"
    print(f"{action} {len(records)} 篇，跳过 {len(paths) - len(records)} 篇。")
    if args.html:
        export_archive(args.html, records, topics, args.dry_run)
    return int(len(paths) != len(records))


def main():
    args = arguments()
    try:
        with closing(open_library(args.db.expanduser().resolve())) as db:
            return run(db, args)
    except (OSError, ValueError, sqlite3.Error) as error:
        print(f"操作失败，{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
