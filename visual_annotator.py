"""
visual_annotator.py  (v2 — Enhanced)
=======================================
Annotates AI-detected content for all supported types:

  annotate_image(path, detector) → PIL Image with overlay boxes + score banner
  annotate_video(path, detector, out_path) → MP4 with per-frame annotation
  annotate_text(text, detector) → HTML snippet with highlighted sentences
  annotate_pdf(path, detector) → Full HTML document (page-by-page)
  annotate_docx(path, detector) → Full HTML document
  annotate_pptx(path, detector) → Full HTML document (slide-by-slide)

All HTML outputs use a consistent dark-themed style matching TruthLens.
"""

import os
import re
import cv2
from PIL import Image, ImageDraw, ImageFont

# ── Thresholds ────────────────────────────────────────────────────
GRID_ROWS = 4
GRID_COLS = 4
TILE_AI_THRESHOLD        = 0.50
TILE_UNCERTAIN_THRESHOLD = 0.35

SENT_AI_THRESHOLD        = 0.55
SENT_UNCERTAIN_THRESHOLD = 0.35

BOX_COLOR_AI        = (255, 60, 90)
BOX_COLOR_UNCERTAIN = (245, 166, 35)
BOX_ALPHA           = 0.28
BOX_LINE_FRAC       = 0.004
BANNER_HEIGHT       = 52


# ── HTML Shared Styles ────────────────────────────────────────────

_HTML_BASE_STYLE = """
<style>
  body { font-family:'Segoe UI',sans-serif; background:#0e1117;
         color:#e8eaf0; margin:0; padding:24px; }
  h1 { color:#a78bfa; font-size:1.4rem; margin-bottom:18px; }
  .legend { display:flex; gap:18px; flex-wrap:wrap; margin-bottom:20px;
            background:#1a1d2e; border:1px solid rgba(255,255,255,0.08);
            border-radius:10px; padding:12px 18px; }
  .legend-item { display:flex; align-items:center; gap:8px;
                 font-size:0.83rem; color:#7b7f9e; }
  .swatch { width:16px; height:16px; border-radius:4px; }
  .sw-ai { background:rgba(255,60,90,0.3); border:2px solid #ff4d6d; }
  .sw-unc { background:rgba(245,166,35,0.25); border:2px dashed #f5a623; }
  .sw-ok { background:rgba(46,204,142,0.2); border:2px solid #2ecc8e; }

  .page-block { background:#12141f; border:1px solid rgba(255,255,255,0.08);
                border-radius:12px; padding:24px 28px; margin-bottom:20px; }
  .page-label { font-size:0.72rem; font-weight:700; text-transform:uppercase;
                letter-spacing:1.2px; color:#6c63ff; margin-bottom:10px;
                border-bottom:1px solid rgba(255,255,255,0.08);
                padding-bottom:8px; }
  .page-summary { font-size:0.82rem; margin-bottom:14px; padding:10px 14px;
                  border-radius:8px; background:#1a1d2e; color:#7b7f9e;
                  border:1px solid rgba(255,255,255,0.06); }
  .ai-span { background:rgba(255,60,90,0.18); border-bottom:2px solid #ff4d6d;
             border-radius:3px; padding:0 2px; }
  .unc-span { background:rgba(245,166,35,0.15); border-bottom:2px dashed #f5a623;
              border-radius:3px; padding:0 2px; }
  .ok-span { background:rgba(46,204,142,0.08); border-radius:3px; padding:0 2px; }
  p { line-height:1.85; margin:0 0 12px; font-size:0.93rem; }
</style>
"""

_LEGEND_HTML = """
<div class="legend">
  <div class="legend-item"><div class="swatch sw-ai"></div> AI-Generated (≥55%)</div>
  <div class="legend-item"><div class="swatch sw-unc"></div> Uncertain (35–55%)</div>
  <div class="legend-item"><div class="swatch sw-ok"></div> Likely Human (&lt;35%)</div>
</div>
"""


# ── Helpers ────────────────────────────────────────────────────────

def _split_sentences(text: str) -> list[str]:
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p for p in parts if len(p.split()) >= 4]


def _score_text(text: str, detector) -> float:
    sents = _split_sentences(text)
    if not sents or detector is None:
        return 0.0
    scores = []
    for s in sents[:40]:
        try:
            scores.append(float(detector.predict(s, content_type='text')))
        except Exception:
            pass
    return max(scores) if scores else 0.0


def _escape(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;")
             .replace(">", "&gt;").replace('"', "&quot;"))


def _guess_platform(text: str) -> str:
    """Lightweight platform guess without importing source_finder."""
    tl = text.lower()
    platform_map = [
        ("ChatGPT / OpenAI", ["chatgpt", "gpt-4", "gpt-3", "openai"]),
        ("Gemini",           ["gemini", "bard", "palm2"]),
        ("Claude",           ["claude", "anthropic"]),
        ("Copilot",          ["copilot", "bing chat"]),
        ("Perplexity",       ["perplexity", "pplx"]),
        ("Mistral",          ["mistral"]),
        ("LLaMA / Meta",     ["llama", "meta ai"]),
    ]
    for name, kws in platform_map:
        if any(k in tl for k in kws):
            return name
    return "Unknown"


def _annotate_sentences_html(text: str, detector) -> str:
    """
    Annotate text sentence-by-sentence.
    Returns an HTML string with colour-coded spans.
    """
    sents = _split_sentences(text)
    if not sents:
        return _escape(text)

    parts = []
    for sent in sents:
        try:
            score = float(detector.predict(sent, content_type='text'))
        except Exception:
            score = 0.0

        model = detector.identify_text_model(sent) if hasattr(detector, 'identify_text_model') else None

        if score >= SENT_AI_THRESHOLD:
            cls = "ai-span"
            label = f"🤖 {score*100:.0f}%"
            if model:
                label += f" · {model}"
            parts.append(
                f'<span class="{cls}" title="{label}">{_escape(sent)}</span> '
            )
        elif score >= SENT_UNCERTAIN_THRESHOLD:
            cls = "unc-span"
            label = f"⚠️ {score*100:.0f}%"
            if model:
                label += f" · {model}"
            parts.append(
                f'<span class="{cls}" title="{label}">{_escape(sent)}</span> '
            )
        else:
            parts.append(f'<span class="ok-span">{_escape(sent)}</span> ')

    return "<p>" + "".join(parts) + "</p>"


def _summary_bar(score: float, platform: str = "") -> str:
    if score >= SENT_AI_THRESHOLD:
        status, col = "AI-Generated", "#ff4d6d"
    elif score >= SENT_UNCERTAIN_THRESHOLD:
        status, col = "Uncertain", "#f5a623"
    else:
        status, col = "Likely Human", "#2ecc8e"

    plat_str = f" · Detected platform: <strong>{platform}</strong>" if platform and platform != "Unknown" else ""
    return (
        f'<div class="page-summary">'
        f'AI score: <strong style="color:{col}">{score*100:.1f}% — {status}</strong>'
        f'{plat_str}'
        f'</div>'
    )


def _full_html(title: str, body: str) -> str:
    return (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">'
        f'<title>{_escape(title)}</title>{_HTML_BASE_STYLE}</head>'
        f'<body><h1>📄 {_escape(title)}</h1>'
        f'{_LEGEND_HTML}{body}</body></html>'
    )


# ── Banner helper ─────────────────────────────────────────────────

def _draw_banner(pil_img: Image.Image, score: float) -> Image.Image:
    w, h = pil_img.size
    banner = Image.new("RGB", (w, BANNER_HEIGHT), (15, 15, 25))
    draw = ImageDraw.Draw(banner)

    if score >= TILE_AI_THRESHOLD:
        col, verdict = (255, 70, 100), "🤖 AI-GENERATED"
    elif score >= TILE_UNCERTAIN_THRESHOLD:
        col, verdict = (245, 166, 35), "⚠️  UNCERTAIN"
    else:
        col, verdict = (46, 200, 140), "✅ LIKELY REAL"

    label = f"{verdict}  —  AI Score: {score*100:.1f}%"
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
    except Exception:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), label, font=font)
    tx = (w - (bbox[2] - bbox[0])) // 2
    ty = (BANNER_HEIGHT - (bbox[3] - bbox[1])) // 2
    draw.text((tx, ty), label, fill=col, font=font)

    combined = Image.new("RGB", (w, h + BANNER_HEIGHT))
    combined.paste(banner, (0, 0))
    combined.paste(pil_img.convert("RGB"), (0, BANNER_HEIGHT))
    return combined


# ══════════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════════

def annotate_image(image_path: str, detector) -> Image.Image:
    """
    Open image, tile into GRID×GRID, score each tile, draw overlay boxes,
    and add overall-score banner. Returns annotated PIL Image.
    """
    import numpy as np

    pil_img = Image.open(image_path).convert("RGB")
    w, h = pil_img.size

    try:
        overall = float(detector.predict(pil_img, content_type='image'))
    except Exception:
        overall = 0.0

    tile_w = w // GRID_COLS
    tile_h = h // GRID_ROWS
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    lw = max(2, int(w * BOX_LINE_FRAC))

    try:
        fnt = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    except Exception:
        fnt = ImageFont.load_default()

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            x0 = col * tile_w
            y0 = row * tile_h
            x1 = (x0 + tile_w) if col < GRID_COLS - 1 else w
            y1 = (y0 + tile_h) if row < GRID_ROWS - 1 else h

            tile = pil_img.crop((x0, y0, x1, y1))
            try:
                score = float(detector.predict(tile, content_type='image'))
            except Exception:
                score = 0.0

            if score >= TILE_AI_THRESHOLD:
                r, g, b = BOX_COLOR_AI
                fill_a = int(BOX_ALPHA * 255)
                border_a = 230
            elif score >= TILE_UNCERTAIN_THRESHOLD:
                r, g, b = BOX_COLOR_UNCERTAIN
                fill_a = int(BOX_ALPHA * 0.55 * 255)
                border_a = 200
            else:
                continue

            draw.rectangle([x0, y0, x1, y1], fill=(r, g, b, fill_a))
            for t in range(lw):
                draw.rectangle([x0+t, y0+t, x1-t, y1-t],
                               outline=(r, g, b, border_a))
            draw.text((x0 + lw + 3, y0 + lw + 3),
                      f"{score*100:.0f}%", fill=(255, 255, 255, 255), font=fnt)

    annotated = Image.alpha_composite(
        pil_img.convert("RGBA"), overlay
    ).convert("RGB")
    return _draw_banner(annotated, overall)


def annotate_video(video_path: str, detector, out_path: str) -> str:
    """
    Annotate video frames with AI scores and write to out_path.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 24
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fw     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out    = cv2.VideoWriter(out_path, fourcc, fps,
                             (fw, fh + BANNER_HEIGHT))

    skip = max(1, total // 60)   # process up to 60 key frames, interpolate rest

    frame_idx = 0
    last_pil  = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % skip == 0 or last_pil is None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            annotated_pil = annotate_image.__wrapped__(pil, detector) \
                if hasattr(annotate_image, '__wrapped__') else _annotate_pil_frame(pil, detector)
            last_pil = annotated_pil

        cv_frame = cv2.cvtColor(
            _np(last_pil.resize((fw, fh + BANNER_HEIGHT))),
            cv2.COLOR_RGB2BGR
        )
        out.write(cv_frame)
        frame_idx += 1

    cap.release()
    out.release()
    return out_path


def _np(pil_img):
    import numpy as np
    return np.array(pil_img.convert("RGB"))


def _annotate_pil_frame(pil_img: Image.Image, detector) -> Image.Image:
    """Same as annotate_image but accepts PIL directly."""
    import numpy as np
    import tempfile, os

    tmp = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
    pil_img.save(tmp.name)
    tmp.close()
    result = annotate_image(tmp.name, detector)
    os.unlink(tmp.name)
    return result


def annotate_text(text: str, detector) -> str:
    """
    Score text sentence-by-sentence and return an HTML snippet
    (no <html>/<body> wrapper — safe to inject into templates).
    """
    return _annotate_sentences_html(text, detector)


def annotate_pdf(pdf_path: str, detector) -> str:
    """
    Extract text per PDF page, annotate each sentence, and return
    a complete dark-themed HTML document.
    """
    pages = []

    # Try multiple PDF backends
    for backend in ("fitz", "PyPDF2", "pdfplumber"):
        try:
            if backend == "fitz":
                import fitz
                doc = fitz.open(pdf_path)
                pages = [p.get_text() or "" for p in doc]
                doc.close()
            elif backend == "PyPDF2":
                import PyPDF2
                with open(pdf_path, "rb") as f:
                    reader = PyPDF2.PdfReader(f)
                    pages = [p.extract_text() or "" for p in reader.pages]
            elif backend == "pdfplumber":
                import pdfplumber
                with pdfplumber.open(pdf_path) as pdf:
                    pages = [p.extract_text() or "" for p in pdf.pages]
            if any(p.strip() for p in pages):
                break
        except Exception:
            pass

    if not pages:
        return _full_html("PDF Annotation", "<p>No extractable text found in this PDF.</p>")

    blocks = []
    for i, page_text in enumerate(pages, 1):
        if not page_text.strip():
            continue
        score = _score_text(page_text, detector)
        platform = _guess_platform(page_text)
        annotated = _annotate_sentences_html(page_text, detector)
        blocks.append(
            f'<div class="page-block">'
            f'<div class="page-label">Page {i} of {len(pages)}</div>'
            f'{_summary_bar(score, platform)}'
            f'{annotated}'
            f'</div>'
        )

    return _full_html("Annotated PDF — AI Detection", "\n".join(blocks))


def annotate_docx(docx_path: str, detector) -> str:
    """
    Extract text from DOCX paragraph-by-paragraph, annotate, and return HTML.
    """
    paragraphs = []

    try:
        from docx import Document
        doc = Document(docx_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    except ImportError:
        pass
    except Exception:
        pass

    if not paragraphs:
        # Fallback: treat the whole doc as one block
        try:
            from source_finder import _extract_docx_text
            text = _extract_docx_text(docx_path)
            if text.strip():
                paragraphs = [text]
        except Exception:
            pass

    if not paragraphs:
        return _full_html("DOCX Annotation", "<p>No extractable text found in this DOCX.</p>")

    blocks = []
    for i, para in enumerate(paragraphs[:120], 1):   # cap for performance
        score_p = float(detector.predict(para, content_type='text')) if len(para.split()) >= 4 else 0.0
        platform = _guess_platform(para)
        annotated = _annotate_sentences_html(para, detector)
        blocks.append(
            f'<div class="page-block">'
            f'<div class="page-label">Paragraph {i}</div>'
            f'{_summary_bar(score_p, platform)}'
            f'{annotated}'
            f'</div>'
        )

    return _full_html("Annotated DOCX — AI Detection", "\n".join(blocks))


def annotate_pptx(pptx_path: str, detector) -> str:
    """
    Extract text from PPTX slide-by-slide, annotate, and return HTML.
    """
    slides = []

    try:
        from pptx import Presentation
        prs = Presentation(pptx_path)
        for slide in prs.slides:
            texts = [sh.text for sh in slide.shapes if hasattr(sh, "text") and sh.text.strip()]
            if texts:
                slides.append("\n".join(texts))
    except ImportError:
        pass
    except Exception:
        pass

    if not slides:
        return _full_html("PPTX Annotation", "<p>No extractable text found in this PPTX.</p>")

    blocks = []
    for i, slide_text in enumerate(slides, 1):
        score = _score_text(slide_text, detector)
        platform = _guess_platform(slide_text)
        annotated = _annotate_sentences_html(slide_text, detector)
        blocks.append(
            f'<div class="page-block">'
            f'<div class="page-label">Slide {i} of {len(slides)}</div>'
            f'{_summary_bar(score, platform)}'
            f'{annotated}'
            f'</div>'
        )

    return _full_html("Annotated PPTX — AI Detection", "\n".join(blocks))
