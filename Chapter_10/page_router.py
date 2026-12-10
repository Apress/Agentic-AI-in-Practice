# page_router.py
import base64
import pymupdf

def route_pages(path: str, min_chars: int = 200,
                dpi: int = 150) -> list[dict]:
    """Return one record per page: text, or a PNG for vision."""
    pages = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            has_images = bool(page.get_images())
            if len(text) >= min_chars and not has_images:
                pages.append({"page": i + 1, "mode": "text",
                              "text": text})
                continue
            pix = page.get_pixmap(dpi=dpi)    # render the page
            png = base64.b64encode(pix.tobytes("png")).decode()
            pages.append({"page": i + 1, "mode": "vision",
                          "text": text,       # may be partial
                          "png_b64": png,
                          "size": (pix.width, pix.height)})
    return pages
