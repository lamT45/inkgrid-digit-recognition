from pathlib import Path

root = Path(__file__).resolve().parent
page = (root / "template.html").read_text(encoding="utf-8")
start = page.index("<!-- TEMPLATE_REDIRECT_START -->")
end = page.index("<!-- TEMPLATE_REDIRECT_END -->", start) + len("<!-- TEMPLATE_REDIRECT_END -->")
page = page[:start] + page[end:]
for name in ("letters-model", "model", "examples"):
    placeholder = name.upper().replace("-", "_") + "_PLACEHOLDER"
    page = page.replace(placeholder, (root / (name + ".json")).read_text(encoding="utf-8"))
(root / "demo.html").write_text(page, encoding="utf-8")
