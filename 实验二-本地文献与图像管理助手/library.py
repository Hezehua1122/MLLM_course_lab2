"""本地索引、语义检索与论文归档。"""
import os
import re
import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

from encoders import IMAGE_MODEL, PAPER_MODEL, encoder, read_image
from ranking import classify, paper_scores, topic_vectors

SUFFIXES = {"paper": {".pdf"}, "image": {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}}
MODELS = {"paper": PAPER_MODEL, "image": IMAGE_MODEL}


def open_library(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS files (
            id INTEGER PRIMARY KEY, path TEXT UNIQUE, kind TEXT, model TEXT, stamp TEXT
        );
        CREATE TABLE IF NOT EXISTS parts (
            file_id INTEGER REFERENCES files(id) ON DELETE CASCADE,
            page INTEGER, text TEXT, vector BLOB
        );
        CREATE INDEX IF NOT EXISTS by_file ON parts(file_id);
    """)
    return db


def scan(root, kind):
    if not root.is_dir():
        raise ValueError(f"找不到目录 {root}")
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in SUFFIXES[kind]
                  and p.is_file() and not p.is_symlink())


def stamp(path):
    info = path.stat()
    return f"{info.st_size}-{info.st_mtime_ns}"


def current(db, path, kind):
    return db.execute("SELECT id FROM files WHERE path=? AND stamp=? AND kind=? AND model=?",
                      (str(path), stamp(path), kind, MODELS[kind])).fetchone()


def store(db, path, kind, pieces, vectors):
    with db:
        db.execute("DELETE FROM files WHERE path=?", (str(path),))
        key = db.execute("INSERT INTO files(path,kind,model,stamp) VALUES(?,?,?,?)",
                         (str(path), kind, MODELS[kind], stamp(path))).lastrowid
        db.executemany("INSERT INTO parts VALUES(?,?,?,?)",
                       ((key, page, text, v.astype('float32').tobytes())
                        for (page, text), v in zip(pieces, vectors, strict=True)))


def index_paper(db, path):
    if current(db, path, "paper"):
        return False
    model = encoder("paper")
    pieces = list(model.split(path))
    if not pieces:
        raise ValueError("未提取到正文")
    vectors = model.encode([text for _, text in pieces])
    store(db, path, "paper", pieces, vectors)
    return True


def report_failure(path, error):
    if isinstance(error, pdfium.PdfiumError):
        reason = "无法解析 PDF，请检查文件完整性或加密状态"
    elif isinstance(error, OSError):
        reason = "文件读写失败，请检查格式和访问权限"
    else:
        reason = str(error)
    print(f"跳过 {path.name}，{reason}", file=sys.stderr)


def index_folder(db, root, kind):
    paths = scan(root, kind)
    pending = []
    failures = 0
    for path in paths:
        if not current(db, path, kind):
            pending.append(path)
    for start in range(0, len(pending), 12):
        batch = []
        for path in pending[start:start + 12]:
            try:
                if kind == "paper":
                    index_paper(db, path)
                else:
                    batch.append((path, read_image(path)))
            except (OSError, ValueError, pdfium.PdfiumError) as error:
                failures += 1
                report_failure(path, error)
        if batch:
            vectors = encoder(kind).pictures([img for _, img in batch])
            for (path, _), vector in zip(batch, vectors):
                store(db, path, kind, [(0, "")], [vector])
    return len(paths), len(pending) - failures, len(paths) - len(pending), failures


def excerpt(text):
    # 从下一句开始展示被窗口截断的英文段落。
    if text and (text[0].islower() or text[0] in ".,;:)]"):
        boundary = re.search(r"[.!?]\s+(?=[A-Z])", text[:120])
        if boundary:
            text = text[boundary.end():]
    return text


def search(db, kind, query, top_k):
    rows = db.execute("""SELECT f.path, f.stamp, p.page, p.text, p.vector FROM files f
                         JOIN parts p ON p.file_id=f.id WHERE f.kind=? AND f.model=?
                         ORDER BY f.id, p.page, p.rowid""",
                      (kind, MODELS[kind])).fetchall()
    if not rows:
        return []
    matrix = np.stack([np.frombuffer(row[-1], dtype="float32") for row in rows])
    if kind == "paper":
        scores = paper_scores(query, rows, matrix)
    else:
        scores = matrix @ encoder(kind).query(query)
    best = {}
    for i in np.argsort(-scores, kind="stable"):
        name, version, page, snippet, _ = rows[i]
        if name in best:
            continue
        path = Path(name)
        if path.is_file() and stamp(path) == version:
            best[name] = dict(path=path, page=page, text=excerpt(snippet), score=float(scores[i]))
        if len(best) == top_k:
            break
    return list(best.values())


def parse_topics(value):
    topics = list(dict.fromkeys(t.strip() for t in re.split("[,，]", value) if t.strip()))
    if not topics or any(t in {".", ".."} or re.search(r'[\\/:*?"<>|\x00-\x1f]', t) for t in topics):
        raise ValueError("请用逗号分隔主题，每个主题须是有效的文件夹名")
    return topics


def paper_topic(db, path, topics, vectors):
    index_paper(db, path)
    rows = db.execute("""SELECT p.vector, p.text FROM parts p JOIN files f ON f.id=p.file_id
                         WHERE f.path=? ORDER BY p.page, p.rowid LIMIT 3""", (str(path),)).fetchall()
    return classify(rows, topics, vectors)


def plan_target(path, directory, reserved):
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise ValueError(f"目标不是有效的归档目录 {directory}")
    if directory == path.parent:
        return path
    dest = directory / path.name
    number = 1
    while os.path.lexists(dest) or dest in reserved:
        dest = directory / f"{path.stem}_{number}{path.suffix}"
        number += 1
    return dest


def move(db, path, dest):
    if dest == path:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    # 独占目标文件名，避免并发整理时覆盖同名文件。
    dest.touch(exist_ok=False)
    try:
        shutil.move(str(path), str(dest))
    except Exception:
        if path.exists():
            dest.unlink(missing_ok=True)
        raise
    try:
        with db:
            db.execute("DELETE FROM files WHERE path=?", (str(dest),))
            db.execute("UPDATE files SET path=?,stamp=? WHERE path=?",
                       (str(dest), stamp(dest), str(path)))
    except Exception:
        shutil.move(str(dest), str(path))
        raise


def organize(db, paths, root, topics, dry_run):
    vectors = topic_vectors(topics)
    records = []
    reserved = set()
    for path in paths:
        try:
            topic = paper_topic(db, path, topics, vectors)
            folder = root / topic
            target = plan_target(path, folder, reserved)
            if not dry_run:
                move(db, path, target)
            reserved.add(target)
            records.append(dict(path=path, topic=topic, target=target))
        except (ValueError, OSError, pdfium.PdfiumError) as error:
            report_failure(path, error)
    return records
