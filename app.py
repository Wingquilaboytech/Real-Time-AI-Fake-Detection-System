
import os
import cv2
import torch
import json
from datetime import datetime
from flask import Flask, render_template, request, redirect, jsonify, send_file, send_from_directory
from PIL import Image
from pymongo import MongoClient, ReturnDocument
from werkzeug.utils import secure_filename
from universal_model import get_universal_detector
import tempfile
import io

from visual_annotator import annotate_image, annotate_video, annotate_text, annotate_pdf, annotate_docx, annotate_pptx
from source_finder import find_source, _extract_pdf_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, 'templates'))
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

MONGODB_URI      = os.environ.get('MONGODB_URI', 'mongodb://localhost:27017')
local_record_file = os.path.join(BASE_DIR, 'analysis_records.json')
use_mongodb = True
mongo_client = collection = counters = None


# ── DB init ────────────────────────────────────────────────────────

def init_db():
    global mongo_client, collection, counters, use_mongodb
    try:
        mongo_client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=3000)
        mongo_client.admin.command('ping')
        db = mongo_client['ai_detector_db']
        collection = db['analysis_records']
        counters   = db['counters']
        use_mongodb = True
        print('✅ MongoDB connected.')
    except Exception as e:
        use_mongodb = False
        print(f'⚠️  MongoDB unavailable, using local JSON: {e}')
        if not os.path.exists(local_record_file):
            with open(local_record_file, 'w') as f:
                json.dump({'serial': 0, 'records': []}, f, indent=2)


def get_next_serial():
    if use_mongodb:
        counter = counters.find_one_and_update(
            {'_id': 'analysis_serial'}, {'$inc': {'seq': 1}},
            upsert=True, return_document=ReturnDocument.AFTER)
        return counter['seq']
    with open(local_record_file, 'r+') as f:
        data = json.load(f)
        data['serial'] = data.get('serial', 0) + 1
        seq = data['serial']
        f.seek(0); json.dump(data, f, indent=2); f.truncate()
    return seq


def save_analysis_record(file_type, file_name, ai_percent, ai_presence):
    try:
        serial = get_next_serial()
        record = {
            'serial_number': serial,
            'file_type':     file_type,
            'file_name':     file_name,
            'ai_score':      ai_percent,
            'ai_presence':   ai_presence,
            'timestamp':     datetime.utcnow().isoformat() + 'Z',
        }
        if use_mongodb:
            collection.insert_one(record)
        else:
            with open(local_record_file, 'r+') as f:
                data = json.load(f)
                data.setdefault('records', []).append(record)
                f.seek(0); json.dump(data, f, indent=2); f.truncate()
        print(f"Saved record #{serial} for {file_name}")
    except Exception as e:
        print(f"Error saving record: {e}")


init_db()

device_id = 0 if torch.cuda.is_available() else -1
print(f"TruthLens detector device: {'GPU' if device_id == 0 else 'CPU'}")
detector = get_universal_detector(device_id)

MODEL_NAMES = {
    'text':            'RoBERTa (roberta-base-openai-detector) + Heuristic Ensemble',
    'image':           'ViT (umm-maybe/AI-image-detector)',
    'audio':           'Librosa Feature Analysis + SpeechBrain (optional)',
    'document_text':   'RoBERTa (roberta-base-openai-detector) + Heuristic Ensemble',
    'document_image':  'ViT (umm-maybe/AI-image-detector)',
}


def get_analysis_model(ctype, ext=None, used_image=False):
    if ctype == 'text':   return MODEL_NAMES['text']
    if ctype == 'audio':  return MODEL_NAMES['audio']
    if ctype == 'image':  return MODEL_NAMES['image']
    if ctype == 'document':
        return MODEL_NAMES['document_image'] if (ext == 'pdf' and used_image) \
               else MODEL_NAMES['document_text']
    return 'Universal AI Detector'


def allowed_file(filename):
    return '.' in filename


def extract_text_from_pdf(filepath):
    """Wrapper used by test scripts."""
    return _extract_pdf_text(filepath)


# ── Processing functions ───────────────────────────────────────────

def analyze_text_sentences(text: str) -> float:
    """Analyze text sentence-by-sentence; return ensemble max/avg score."""
    import re
    sentences = re.split(r'[.!?]+\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    if not sentences:
        return detector.predict(text, content_type='text')

    scores = []
    for sent in sentences[:30]:
        try:
            scores.append(float(detector.predict(sent, content_type='text')))
        except Exception:
            pass

    if not scores:
        return detector.predict(text, content_type='text')

    mx = max(scores)
    avg = sum(scores) / len(scores)
    if mx > 0.8 or avg > 0.6:
        return max(mx, avg)
    return mx if mx > 0.5 else avg


def process_document(filepath, ext):
    used_image = False
    if ext == 'pdf':
        text = _extract_pdf_text(filepath)
        if text.strip():
            return analyze_text_sentences(text), get_analysis_model('document', ext)
        # Scanned PDF → image analysis
        try:
            import fitz
            doc = fitz.open(filepath)
            pix = doc.load_page(0).get_pixmap()
            img = Image.open(io.BytesIO(pix.tobytes()))
            doc.close()
            score = detector.predict(img, content_type='image')
            used_image = True
            return score, get_analysis_model('document', ext, used_image=True)
        except Exception:
            return 0.5, get_analysis_model('document', ext)
    else:
        from source_finder import _extract_text
        text = _extract_text(filepath)
        if not text.strip():
            return 0.5, get_analysis_model('document', ext)
        return analyze_text_sentences(text), get_analysis_model('document', ext)


def process_video(filepath):
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        return 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release(); return 0.0
    skip = max(1, total // 15)
    scores = []
    fc = processed = 0
    while processed < 15:
        ret, frame = cap.read()
        if not ret: break
        if fc % skip == 0:
            try:
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                scores.append(float(detector.predict(img, content_type='image')))
                processed += 1
            except Exception:
                pass
        fc += 1
    cap.release()
    return max(scores) if scores else 0.0


def process_audio(filepath):
    return float(detector.predict(filepath, content_type='audio'))


def process_text(text):
    return float(detector.predict(text, content_type='text'))


def process_generic_file(filepath):
    try:
        with open(filepath, 'rb') as f:
            raw = f.read()
        text = raw.decode('utf-8')
        return process_text(text) if text.strip() else 0.5
    except Exception:
        return 0.5


# ── Routes ─────────────────────────────────────────────────────────

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        content_type_form = request.form.get('content_type', 'file')

        # ── Plain text ────────────────────────────────────────────
        if content_type_form == 'text':
            text = request.form.get('text_content', '').strip()
            if not text:
                return render_template('detector.html', error="Please enter some text.")
            try:
                ai_prob = process_text(text)
                ai_pct  = round(ai_prob * 100, 2)
                # Also try to identify the model
                detected_model = detector.identify_text_model(text)
                if ai_pct > 50:   label, cat = "AI GENERATED", "artificial"
                elif ai_pct < 25: label, cat = "REAL / HUMAN",  "real"
                else:             label, cat = "UNCERTAIN",      "uncertain"
                save_analysis_record('text', 'Text Input', ai_pct, cat)
                return render_template('detector.html',
                    label=label, percent=ai_pct, category=cat,
                    filename="Text Input", content_type="text",
                    analysis_model=get_analysis_model('text'),
                    source_result={'ai_model': detected_model} if detected_model else None)
            except Exception as e:
                return render_template('detector.html', error=f"Error: {e}")

        # ── File upload ───────────────────────────────────────────
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if not file or not file.filename or not allowed_file(file.filename):
            return redirect(request.url)

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
            analysis_model = 'Universal AI Detector'

            if ext in {'mp4', 'avi', 'mov', 'mkv'}:
                ai_prob = process_video(filepath)
                ct_result = "video"
                analysis_model = get_analysis_model('image')
            elif ext in {'wav', 'mp3', 'flac', 'm4a', 'aac'}:
                ai_prob = process_audio(filepath)
                ct_result = "audio"
                analysis_model = get_analysis_model('audio')
            elif ext in {'pdf', 'txt', 'docx', 'pptx', 'doc', 'md'}:
                ai_prob, analysis_model = process_document(filepath, ext)
                ct_result = "document"
            else:
                try:
                    img = Image.open(filepath).convert('RGB')
                    ai_prob = detector.predict(img, content_type='image')
                    ct_result = "image"
                    analysis_model = get_analysis_model('image')
                except Exception:
                    ai_prob = process_generic_file(filepath)
                    ct_result = "file"
                    analysis_model = get_analysis_model('text')

            ai_pct = round(float(ai_prob) * 100, 2)

            if ai_pct > 40:   label, cat = "AI GENERATED", "artificial"
            elif ai_pct < 25: label, cat = "REAL / HUMAN",  "real"
            else:             label, cat = "UNCERTAIN",      "uncertain"

            save_analysis_record(ct_result, filename, ai_pct, cat)

            # Source finder
            source_result = None
            if ct_result in {"image", "video", "document"}:
                try:
                    source_result = find_source(filepath)
                    # Also attempt model ID from text content
                    if ct_result == "document" and not source_result.get('ai_model'):
                        from source_finder import _extract_text
                        txt = _extract_text(filepath)
                        model_id = detector.identify_text_model(txt)
                        if model_id:
                            source_result['ai_model'] = model_id
                except Exception as e:
                    print(f"Source finder error: {e}")

            # Inline annotation for text documents
            annotated_html = None
            if ct_result == "document" and ext in {'txt', 'md'}:
                try:
                    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                        raw_txt = f.read()
                    annotated_html = annotate_text(raw_txt, detector)
                except Exception as e:
                    print(f"Inline annotation error: {e}")

            return render_template('detector.html',
                label=label, percent=ai_pct, category=cat,
                filename=file.filename, content_type=ct_result,
                saved_filename=filename,
                source_result=source_result,
                annotated_html=annotated_html,
                analysis_model=analysis_model)

        except Exception as e:
            import traceback; traceback.print_exc()
            return render_template('detector.html', error=f"Error processing file: {e}")

    return render_template('detector.html', label=None)


@app.route('/records')
def view_records():
    try:
        if use_mongodb:
            records = list(collection.find().sort('serial_number', -1))
        else:
            with open(local_record_file, 'r') as f:
                data = json.load(f)
            records = sorted(data.get('records', []),
                             key=lambda x: x.get('serial_number', 0), reverse=True)
        for r in records:
            if 'timestamp' in r:
                try:
                    dt = datetime.fromisoformat(r['timestamp'].replace('Z', '+00:00'))
                    r['formatted_timestamp'] = dt.strftime('%b %d, %Y · %I:%M %p UTC')
                except Exception:
                    r['formatted_timestamp'] = r['timestamp']
        return render_template('records.html', records=records)
    except Exception as e:
        return render_template('records.html', records=[], error=str(e))


@app.route('/annotate', methods=['POST'])
def annotate():
    if request.form.get('content_type') == 'text':
        text = request.form.get('text_content', '').strip()
        if not text:
            return jsonify({"error": "No text"}), 400
        return render_template('annotate_result.html',
            content_type='text', annotated_html=annotate_text(text, detector),
            filename='Text Input')

    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files['file']
    if not file or not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''

    try:
        if ext in {'jpg', 'jpeg', 'png', 'webp', 'gif', 'bmp'}:
            ann = annotate_image(filepath, detector)
            out = os.path.join(app.config['UPLOAD_FOLDER'], f"annotated_{filename.rsplit('.',1)[0]}.png")
            ann.save(out, format="PNG")
            return send_file(out, mimetype='image/png', download_name=f"annotated_{filename}.png")

        elif ext in {'mp4', 'avi', 'mov'}:
            out = os.path.join(app.config['UPLOAD_FOLDER'], f"annotated_{filename.rsplit('.',1)[0]}.mp4")
            annotate_video(filepath, detector, out)
            return send_file(out, mimetype='video/mp4', as_attachment=True)

        elif ext == 'pdf':
            html_doc = annotate_pdf(filepath, detector)
            return render_template('annotate_result.html',
                content_type='pdf', annotated_html=html_doc, filename=filename)

        elif ext == 'docx':
            html_doc = annotate_docx(filepath, detector)
            return render_template('annotate_result.html',
                content_type='document', annotated_html=html_doc, filename=filename)

        elif ext == 'pptx':
            html_doc = annotate_pptx(filepath, detector)
            return render_template('annotate_result.html',
                content_type='document', annotated_html=html_doc, filename=filename)

        elif ext in {'txt', 'md', 'csv'}:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
            return render_template('annotate_result.html',
                content_type='text', annotated_html=annotate_text(text, detector),
                filename=filename)

        else:
            return render_template('annotate_result.html',
                content_type='unsupported', annotated_html='',
                filename=filename,
                error=f"Annotation not supported for .{ext} files.")

    except Exception as e:
        return render_template('annotate_result.html',
            content_type='error', annotated_html='', filename=filename, error=str(e))


@app.route('/annotate_saved', methods=['POST'])
def annotate_saved():
    saved = request.form.get('saved_filename', '')
    if not saved: return "No filename", 400
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved)
    if not os.path.exists(filepath): return f"File not found: {saved}", 404
    ext = saved.rsplit('.', 1)[-1].lower() if '.' in saved else ''
    try:
        if ext in {'jpg', 'jpeg', 'png', 'webp', 'gif', 'bmp'}:
            ann = annotate_image(filepath, detector)
            out = os.path.join(app.config['UPLOAD_FOLDER'], f"annotated_{saved.rsplit('.',1)[0]}.png")
            ann.save(out, "PNG")
            return send_file(out, mimetype='image/png')
        elif ext in {'mp4', 'avi', 'mov'}:
            out = os.path.join(app.config['UPLOAD_FOLDER'], f"annotated_{saved.rsplit('.',1)[0]}.mp4")
            annotate_video(filepath, detector, out)
            return send_file(out, mimetype='video/mp4', as_attachment=True)
        elif ext == 'pdf':
            return render_template('annotate_result.html',
                content_type='pdf', annotated_html=annotate_pdf(filepath, detector), filename=saved)
        elif ext == 'docx':
            return render_template('annotate_result.html',
                content_type='document', annotated_html=annotate_docx(filepath, detector), filename=saved)
        elif ext == 'pptx':
            return render_template('annotate_result.html',
                content_type='document', annotated_html=annotate_pptx(filepath, detector), filename=saved)
        elif ext in {'txt', 'md'}:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
            return render_template('annotate_result.html',
                content_type='text', annotated_html=annotate_text(text, detector), filename=saved)
        else:
            return render_template('annotate_result.html',
                content_type='unsupported', annotated_html='', filename=saved,
                error=f"Annotation not supported for .{ext}.")
    except Exception as e:
        return render_template('annotate_result.html',
            content_type='error', annotated_html='', filename=saved, error=str(e))


@app.route('/source', methods=['GET', 'POST'])
def source():
    if request.method == 'GET':
        return render_template('source_result.html', filename=None, result=None)
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files['file']
    if not file or not file.filename:
        return jsonify({"error": "Empty filename"}), 400
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    try:
        result = find_source(filepath)
        return render_template('source_result.html', filename=filename, result=result)
    except Exception as e:
        return render_template('source_result.html', filename=filename,
            result={"found": False, "sources": [], "line_sources": [],
                    "hash": "", "strategy": "error", "message": str(e), "ai_model": None})


@app.route('/source_saved', methods=['GET', 'POST'])
def source_saved():
    saved = request.form.get('saved_filename') or request.args.get('saved_filename', '')
    if not saved: return "No filename", 400
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved)
    if not os.path.exists(filepath): return f"File not found: {saved}", 404
    try:
        result = find_source(filepath)
        return render_template('source_result.html', filename=saved, result=result)
    except Exception as e:
        return render_template('source_result.html', filename=saved,
            result={"found": False, "sources": [], "line_sources": [],
                    "hash": "", "strategy": "error", "message": str(e), "ai_model": None})


@app.route('/map', methods=['POST'])
def map_view():
    saved = request.form.get('saved_filename', '')
    if not saved: return "No filename", 400
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved)
    if not os.path.exists(filepath): return f"File not found: {saved}", 404
    try:
        result = find_source(filepath)
        # Fallback mock data so map always renders
        if not result.get('line_sources'):
            result['line_sources'] = [
                {'platform': 'ChatGPT / OpenAI',
                 'geo': {'lat': 37.7749, 'lng': -122.4194, 'city': 'San Francisco, CA'},
                 'line_text': 'No specific segment matched — showing known AI platform locations.',
                 'sources': []},
                {'platform': 'Gemini',
                 'geo': {'lat': 37.3861, 'lng': -122.0840, 'city': 'Mountain View, CA'},
                 'line_text': 'Example: Google Gemini platform location.',
                 'sources': []},
            ]
        colors = ['#FF6B6B','#4ECDC4','#45B7D1','#96CEB4','#FFEAA7','#DDA0DD']
        platforms, ci = {}, 0
        for s in result.get('line_sources', []):
            p = s.get('platform')
            if p and p != 'Unknown' and s.get('geo'):
                if p not in platforms:
                    platforms[p] = {'color': colors[ci % len(colors)],
                                    'city': s['geo'].get('city', '')}
                    ci += 1
        return render_template('map_result.html', filename=saved, result=result, platforms=platforms)
    except Exception as e:
        return render_template('map_result.html', filename=saved,
            result={"found": False, "sources": [], "line_sources": [],
                    "hash": "", "strategy": "error", "message": str(e)},
            platforms={})


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    try:
        return send_from_directory(app.config['UPLOAD_FOLDER'], filename)
    except Exception:
        return "", 404


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
