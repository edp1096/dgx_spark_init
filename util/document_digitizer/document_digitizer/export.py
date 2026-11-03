"""Streaming exports: only one page of recognized content is held at a time."""
import html
import json
import os
from pathlib import Path
import tempfile
import zipfile


def table_html(data):
    rows=[[] for _ in range(data['num_rows'])]
    for cell in sorted(data['table_cells'],key=lambda c:(c['start_row_offset_idx'],c['start_col_offset_idx'])):
        tag='th' if cell.get('column_header') else 'td'
        rows[cell['start_row_offset_idx']].append(f'<{tag} rowspan="{cell["row_span"]}" colspan="{cell["col_span"]}">'+html.escape(cell.get('text',''))+f'</{tag}>')
    return '<table>'+''.join('<tr>'+''.join(row)+'</tr>' for row in rows)+'</table>'


def export_document(store, manifest):
    names = ("document.md", "document.html", "document.json")
    temporaries = {}
    streams = {}
    try:
        for name in names:
            fd, temporary = tempfile.mkstemp(dir=store.root, prefix=".export-")
            temporaries[name] = temporary
            streams[name] = os.fdopen(fd, "w", encoding="utf-8")
        md, ht, js = (streams[name] for name in names)
        title = manifest["source"]["original_name"]
        notice = "Extraction requires review against the original pages. Recognized text may contain omissions or errors."
        md.write(f"# {title}\n\n{notice}\n\n")
        ht.write('<!doctype html><html><head><meta charset="utf-8"><title>' + html.escape(title) +
                 '</title><style>body{max-width:70em;margin:2em auto;padding:1em;font:18px/1.6 sans-serif}img{max-width:100%;height:auto}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:.3em}pre{white-space:pre-wrap}section{border-top:1px solid #aaa;margin-top:2em}</style></head><body>')
        ht.write('<h1>' + html.escape(title) + '</h1><p>' + notice + '</p>')
        # Structured JSON references the same portable relative assets.
        js.write('{"format":"sparktalk-digitized-document","schema_version":' + str(manifest["schema_version"]) + ',"source":')
        json.dump(manifest["source"], js, ensure_ascii=False)
        js.write(',"complete_source":' + json.dumps(manifest["complete_source"]) + ',"quality":"needs_review","pages":[')
        for index, number in enumerate(manifest["selected_pages"]):
            entry = manifest["pages"][str(number)]
            page = store.verify_page(entry)
            if index:
                js.write(',')
            json.dump(page, js, ensure_ascii=False, allow_nan=False)
            md.write(f"\n## Page {number}\n\n[Original page]({page['original_page']})\n\n")
            ht.write(f'<section id="page-{number}"><h2>Page {number}</h2><a href="{page["original_page"]}">Original page</a>')
            for warning in page["warnings"]:
                md.write('> ' + warning.replace('\n', ' ') + '\n\n')
                ht.write('<p>' + html.escape(warning) + '</p>')
            for block in page["ordered_blocks"]:
                kind, text = block["kind"], block.get("text", "")
                if kind in ("formula", "picture", "table"):
                    crop = block["original_crop"]
                    md.write(f"![{kind}]({crop})\n\n")
                    ht.write(f'<figure id="{block["stable_id"]}"><img src="{crop}" alt="{kind}"></figure>')
                if kind == "formula" and block.get("latex"):
                    md.write('$$\n' + block["latex"] + '\n$$\n\n')
                    # Offline HTML preserves the actual equation crop and editable
                    # LaTeX without depending on a CDN renderer.
                    ht.write('<details><summary>Recognized LaTeX</summary><pre>' + html.escape(block["latex"]) + '</pre></details>')
                elif kind == "table" and block.get("table_cells"):
                    rendered=table_html(block['table_cells'])
                    md.write(rendered+'\n\n');ht.write(rendered)
                elif kind == "heading" and text:
                    level=max(1,min(6,block.get('heading_level',1)))
                    md.write('#'*level+' '+text+'\n\n')
                    ht.write(f'<h{level}>'+html.escape(text)+f'</h{level}>')
                elif text:
                    md.write(text + '\n\n')
                    ht.write('<p>' + html.escape(text) + '</p>')
            ht.write('</section>')
        js.write(']}')
        ht.write('</body></html>')
        for stream in streams.values():
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
        for name, temporary in temporaries.items():
            os.replace(temporary, store.root / name)
        fd, temporary = tempfile.mkstemp(dir=store.root, prefix=".archive-")
        os.close(fd)
        try:
            with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
                for name in (*names, "manifest.json", "original.pdf"):
                    archive.write(store.root / name, name)
                # Include only referenced checkpoint files/assets, not stale files
                # from interrupted extraction attempts.
                included = set()
                for number in manifest["selected_pages"]:
                    entry = manifest["pages"][str(number)]
                    archive.write(store.root / entry["path"], entry["path"])
                    for asset in store.verify_page(entry)["assets"]:
                        if asset["path"] not in included:
                            archive.write(store.root / asset["path"], asset["path"])
                            included.add(asset["path"])
            os.replace(temporary, store.root / "document.zip")
        finally:
            Path(temporary).unlink(missing_ok=True)
    finally:
        for stream in streams.values():
            stream.close()
        for temporary in temporaries.values():
            Path(temporary).unlink(missing_ok=True)
