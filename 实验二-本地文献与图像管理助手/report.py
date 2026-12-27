"""将检索与归档结果导出为可在本地浏览的页面。"""
from collections import defaultdict
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile

STYLE = """
*{box-sizing:border-box}
body{background:#f4f6f8;color:#172e38;margin:0;font:16px/1.55 Arial,"Microsoft YaHei",sans-serif}
main{max-width:1216px;margin:auto;padding:34px 40px}
header,footer,.line,.rank,.info{display:flex;align-items:center;justify-content:space-between;gap:12px}
header{font-size:16px;color:#11665d;border-bottom:1px solid #bdcece;padding-bottom:17px}
strong{display:flex;align-items:center;gap:12px;letter-spacing:1px}
strong:before{content:"";width:21px;height:20px;background:linear-gradient(90deg,#167d72 22%,transparent 22% 38%,#167d72 38% 60%,transparent 60% 77%,#ed945e 77%);transform:skew(-9deg)}
h1{font-size:32px;line-height:1.35;margin:24px 0;letter-spacing:.5px}
small,footer{color:#556976;font-size:15px}
a{display:block;color:inherit;text-decoration:none;overflow-wrap:anywhere}
a:hover{color:#0e766b;background:#f5fffb}
section,.paper,.photo{background:white;border:1px solid #dbe4e7;border-radius:13px;overflow:hidden}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:17px}
.photo img{width:100%;height:194px;object-fit:cover;display:block;background:#e9edf0}
.info{padding:13px 15px;font:15px/1.5 monospace}
.info b,.rank b{color:#0f7467;font-variant-numeric:tabular-nums}
.paper{margin-bottom:13px;display:grid;grid-template-columns:60px 1fr;gap:15px;padding:20px 24px}
.no{font:700 25px/1.3 monospace;color:#178273;border-right:1px solid #d4e0e1}
.rank{font-size:21px;font-weight:600}
.rank b{font-size:16px}
.rank small{font-weight:400;margin-left:14px}
p{margin:8px 0 0;line-height:1.45;color:#455966;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
section{padding:15px 19px 19px}
.line{border-bottom:1px solid #e3e9eb;padding-bottom:10px;margin-bottom:9px}
h2{font-size:20px;margin:0}
.line b{color:#14766b;font-size:17px}
.files{display:flex;gap:5px 8px;flex-wrap:wrap}
.files a{background:#f1f5f6;border-radius:5px;padding:3px 8px;font-size:14px}
footer{border-top:1px solid #d6e0e4;padding-top:14px;margin-top:23px}
@media(max-width:900px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:650px){main{padding:18px}.grid{grid-template-columns:1fr}.paper{grid-template-columns:1fr}.no{display:none}.rank{flex-wrap:wrap}h1{font-size:25px}}
"""


def check_output(path):
    if path.suffix.lower() not in (".htm", ".html"):
        raise ValueError("请将导出文件的扩展名设为 .html")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("请选择常规 HTML 文件作为输出路径")
    with NamedTemporaryFile(dir=path.parent):
        pass


def save(path, mode, title, body, note):
    doc = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>{STYLE}</style></head><body><main>
<header><strong>本地文献与图像助手</strong><span>{mode}</span></header>
<h1>{escape(title)}</h1>{body}
<footer><span>{note}</span><span>点击结果打开原文件</span></footer>
</main></body></html>"""
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp.write(doc)
    try:
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def export_search(path, kind, query, records):
    cards = []
    for i, row in enumerate(records, 1):
        url, name = escape(row["path"].as_uri()), escape(row["path"].name)
        score = f"{row['score']:.4f}"
        if kind == "image":
            cards.append(f"""<a href="{url}" class="photo"><img src="{url}" alt="{name}">
<div class="info"><b>{i:02d}</b><span>{name}</span><b>{score}</b></div></a>""")
        else:
            page = row["page"]
            cards.append(f"""<a href="{url}#page={page}" class="paper"><div class="no">{i:02d}</div>
<div><div class="rank"><span>{name}<small>第 {page} 页</small></span><b>相关度 {score}</b></div>
<p>{escape(row['text'][:450])}</p></div></a>""")
    body = "".join(cards)
    mode, metric = "论文检索", "综合相关度"
    if kind == "image":
        body = f'<div class="grid">{body}</div>'
        mode, metric = "以文搜图", "余弦相似度"
    save(path, mode, query, body, f"前 {len(cards)} 项结果 · 按{metric}降序排列")


def export_archive(path, records, topics, dry_run):
    groups = defaultdict(list)
    for row in records:
        item = row["path"] if dry_run else row["target"]
        groups[row["topic"]].append(f'<a href="{escape(item.as_uri())}">{escape(item.name)}</a>')
    cards = []
    for topic in topics:
        links = groups[topic]
        cards.append(f"""<section><div class="line"><h2>{escape(topic)}</h2><b>{len(links)} 篇</b></div>
<div class="files">{''.join(links)}</div></section>""")
    mode = "分类预览" if dry_run else "归档结果"
    title = f"{len(records)} 篇论文 · {len(topics)} 个主题"
    save(path, mode, title, '<div class="grid">' + "".join(cards) + "</div>", "按主题查看论文")
