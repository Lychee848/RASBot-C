#!/usr/bin/env python3
"""kb_inventory.py — Phase K.0: knowledge_base/ 文档盘点。

扫描 knowledge_base/ 下所有原始文档,生成 knowledge/kb_inventory.json:
- 按顶层子目录归类(category),按扩展名识别格式
- 每篇文档计算 sha256,与上一次盘点比对 → new / changed / unchanged
- 变更文档对应的已有事实卡标记 stale(K.1 需要重提)
- 对可文本化的格式(docx/latex/txt/md)生成文本缓存到 knowledge/extracted_text/,
  供 K.1 提取子代理直接阅读;pdf 由提取子代理用 Read 工具按页读取,不做缓存。

用法:
    python scripts/kb_inventory.py            # 盘点并写 kb_inventory.json
    python scripts/kb_inventory.py --check    # 只报告新旧变化,不写文件
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent
KB_DIR = SKILL_ROOT / "knowledge_base"
KNOWLEDGE_DIR = SKILL_ROOT / "knowledge"
TEXT_CACHE_DIR = KNOWLEDGE_DIR / "extracted_text"
INVENTORY_PATH = KNOWLEDGE_DIR / "kb_inventory.json"

TEXT_DIRECT = {".txt", ".md", ".tex", ".latex", ".bib"}   # 直接可读
TEXT_CONVERT = {".docx"}                                   # 需要转换
PDF_FORMATS = {".pdf"}                                     # Read 工具按页读
SUPPORTED = TEXT_DIRECT | TEXT_CONVERT | PDF_FORMATS


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def slugify(rel: Path) -> str:
    """knowledge_base/papers/foo bar.pdf → papers__foo-bar"""
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(rel.with_suffix("")))
    return stem.replace("/", "__")


def convert_docx(path: Path, out: Path) -> str | None:
    """docx → markdown 文本缓存。优先 pandoc,退化 python-docx。失败返回 None。"""
    try:
        r = subprocess.run(
            ["pandoc", "-t", "gfm", str(path), "-o", str(out)],
            capture_output=True, timeout=120,
        )
        if r.returncode == 0 and out.exists() and out.stat().st_size > 0:
            return "pandoc"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    try:
        import docx  # python-docx, 可选依赖
        doc = docx.Document(str(path))
        out.write_text("\n\n".join(p.text for p in doc.paragraphs if p.text.strip()),
                       encoding="utf-8")
        return "python-docx"
    except ImportError:
        return None


def build_text_cache(path: Path, rel: Path, fmt: str) -> tuple[str | None, str]:
    """返回 (缓存相对路径或 None, 提取方式说明)。"""
    if fmt in PDF_FORMATS:
        return None, "read-via-Read-tool-pages"
    if fmt in TEXT_DIRECT:
        return str(rel), "read-directly"
    TEXT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = TEXT_CACHE_DIR / f"{slugify(rel)}.md"
    if fmt in TEXT_CONVERT:
        method = convert_docx(path, out)
        if method:
            return str(out.relative_to(SKILL_ROOT)), method
        return None, "CONVERSION-FAILED(install pandoc or python-docx)"
    return None, "unsupported"


def scan() -> dict:
    previous = {}
    if INVENTORY_PATH.exists():
        previous = {d["path"]: d for d in
                    json.loads(INVENTORY_PATH.read_text(encoding="utf-8")).get("docs", [])}

    docs, skipped = [], []
    for path in sorted(KB_DIR.rglob("*")):
        if not path.is_file() or path.name in {"README.md", ".gitkeep"}:
            continue
        rel = path.relative_to(SKILL_ROOT)
        fmt = path.suffix.lower()
        if fmt not in SUPPORTED:
            skipped.append({"path": str(rel), "reason": f"unsupported format {fmt!r}"})
            continue
        digest = sha256_of(path)
        category = path.relative_to(KB_DIR).parts[0]
        old = previous.get(str(rel))
        if old is None:
            status = "new"
        elif old["sha256"] != digest:
            status = "changed"
        else:
            status = "unchanged"
        text_cache, extract_method = build_text_cache(path, rel, fmt)
        docs.append({
            "path": str(rel),
            "category": category,
            "format": fmt.lstrip("."),
            "size_bytes": path.stat().st_size,
            "sha256": digest,
            "status": status,
            "text_cache": text_cache,
            "extract_method": extract_method,
            # K.1 提取后由流水线回填;changed 文档的旧事实卡视为 stale 需重提
            "facts_file": old.get("facts_file") if old else None,
            "facts_stale": status == "changed" and bool(old and old.get("facts_file")),
        })

    # 上次盘点中存在、本次消失的文档 → removed(其事实卡应标记来源缺失)
    current_paths = {d["path"] for d in docs}
    removed = [p for p in previous if p not in current_paths]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kb_root": str(KB_DIR.relative_to(SKILL_ROOT)),
        "doc_count": len(docs),
        "docs": docs,
        "removed": removed,
        "skipped": skipped,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="只打印变化摘要,不写文件")
    args = ap.parse_args()

    inv = scan()
    new = [d for d in inv["docs"] if d["status"] == "new"]
    changed = [d for d in inv["docs"] if d["status"] == "changed"]
    stale = [d for d in inv["docs"] if d["facts_stale"]]

    print(f"knowledge_base/: {inv['doc_count']} docs "
          f"(new={len(new)}, changed={len(changed)}, "
          f"unchanged={inv['doc_count'] - len(new) - len(changed)}, "
          f"removed={len(inv['removed'])}, skipped={len(inv['skipped'])})")
    for d in new + changed:
        print(f"  [{d['status']:9s}] {d['path']}  ({d['format']}, {d['extract_method']})")
    for d in stale:
        print(f"  [stale    ] facts of {d['path']} → {d['facts_file']} (re-extract)")
    for p in inv["removed"]:
        print(f"  [removed  ] {p} (mark its fact cards as source-missing)")
    for s in inv["skipped"]:
        print(f"  [skipped  ] {s['path']}: {s['reason']}")

    if not args.check:
        KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
        INVENTORY_PATH.write_text(json.dumps(inv, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        print(f"\nWrote {INVENTORY_PATH.relative_to(SKILL_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
