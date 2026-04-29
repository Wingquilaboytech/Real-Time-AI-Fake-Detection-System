"""
source_finder.py - Implementation for finding original sources of media on the internet.
"""

import os
import requests
from bs4 import BeautifulSoup
import base64
import hashlib
from PIL import Image
import cv2
import tempfile
from geo_locator import extract_media_geolocation

def _get_file_hash(filepath):
    """Get SHA256 hash of file."""
    hash_sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_sha256.update(chunk)
    return hash_sha256.hexdigest()

def _reverse_image_search_google(image_path):
    """Return reverse image search entry points for the given image."""
    # Actual source resolution requires a reverse image search API.
    # Without API access, provide the correct service landing pages instead of unrelated images.
    return [
        {
            'url': 'https://tineye.com/search',
            'title': 'TinEye Reverse Image Search',
            'engine': 'TinEye',
            'thumbnail': None,
            'note': 'Upload the image to TinEye to locate exact matches.',
            'confidence': 'medium'
        },
        {
            'url': 'https://images.google.com/',
            'title': 'Google Images Reverse Search',
            'engine': 'Google Images',
            'thumbnail': None,
            'note': 'Use the camera icon to search this image on Google.',
            'confidence': 'medium'
        },
        {
            'url': 'https://www.bing.com/images/search',
            'title': 'Bing Reverse Image Search',
            'engine': 'Bing Images',
            'thumbnail': None,
            'note': 'Upload the image to Bing Images for matching sources.',
            'confidence': 'medium'
        }
    ]

def _search_text_google(text):
    """Search for text on Google."""
    try:
        query = text[:100].replace(' ', '+')  # Shorten and encode
        url = f"https://www.google.com/search?q={query}&num=10"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')
            sources = []
            for div in soup.find_all('div', class_='g'):
                a = div.find('a')
                if a and a.get('href'):
                    link = a['href']
                    if link.startswith('/url?q='):
                        actual_url = link.split('/url?q=')[1].split('&')[0]
                        title_elem = div.find('h3')
                        title = title_elem.text if title_elem else 'Google Search Result'
                        sources.append({
                            'url': actual_url,
                            'title': title,
                            'engine': 'Google Search',
                            'thumbnail': None,
                            'note': 'Text content match',
                            'confidence': 'medium'
                        })
            if sources:
                return sources[:5]

    except Exception as e:
        print(f"Text search error: {e}")
    
    # Fallback mock
    return [
        {
            'url': f"https://www.google.com/search?q={text[:50].replace(' ', '+')}",
            'title': 'Google Search Results',
            'engine': 'Google Search',
            'thumbnail': None,
            'note': 'Fallback search link',
            'confidence': 'low'
        }
    ]

def find_source(filepath):
    """Find original sources on the internet."""
    if not os.path.exists(filepath):
        return {
            'found': False,
            'sources': [],
            'line_sources': [],
            'hash': '',
            'strategy': 'error',
            'message': 'File not found',
            'ai_model': None
        }

    file_hash = _get_file_hash(filepath)
    ext = os.path.splitext(filepath)[1].lower()

    if ext in ['.jpg', '.jpeg', '.png', '.webp', '.gif', '.bmp']:
        geo = extract_media_geolocation(filepath)
        sources = _reverse_image_search_google(filepath)
        line_sources = []
        if geo:
            line_sources.append({
                'platform': 'Embedded GPS metadata',
                'geo': geo,
                'line_text': 'Original coordinates extracted from embedded image metadata.',
                'sources': []
            })
        return {
            'found': False,
            'sources': sources,
            'line_sources': line_sources,
            'hash': file_hash,
            'strategy': 'reverse_image_search',
            'message': 'No direct match available. Use one of the reverse-image search services below.',
            'ai_model': None
        }

    elif ext in ['.mp4', '.avi', '.mov', '.mkv']:
        # Video: extract first frame and provide image search entry points.
        try:
            cap = cv2.VideoCapture(filepath)
            ret, frame = cap.read()
            cap.release()
            if ret:
                with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                    cv2.imwrite(tmp.name, frame)
                    sources = _reverse_image_search_google(tmp.name)
                    os.unlink(tmp.name)
                geo = extract_media_geolocation(filepath)
                line_sources = []
                if geo:
                    line_sources.append({
                        'platform': 'Embedded GPS metadata',
                        'geo': geo,
                        'line_text': 'Original coordinates extracted from embedded video metadata.',
                        'sources': []
                    })
                return {
                    'found': False,
                    'sources': sources,
                    'line_sources': line_sources,
                    'hash': file_hash,
                    'strategy': 'video_frame_search',
                    'message': 'No direct match available. Use one of the reverse-image search services below.',
                    'ai_model': None
                }
        except Exception:
            pass

    elif ext in ['.wav', '.mp3', '.flac', '.m4a', '.aac', '.ogg']:
        geo = extract_media_geolocation(filepath)
        line_sources = []
        if geo:
            line_sources.append({
                'platform': 'Embedded GPS metadata',
                'geo': geo,
                'line_text': 'Original coordinates extracted from embedded audio metadata.',
                'sources': []
            })
        return {
            'found': False,
            'sources': [],
            'line_sources': line_sources,
            'hash': file_hash,
            'strategy': 'audio_search',
            'message': 'Audio source search not implemented',
            'ai_model': None
        }

    else:
        # Document: extract text and search
        text = _extract_text(filepath)
        if text.strip():
            sources = _search_text_google(text[:500])  # Search first 500 chars
            found = len(sources) > 0
            return {
                'found': found,
                'sources': sources,
                'line_sources': [],
                'hash': file_hash,
                'strategy': 'text_search',
                'message': f"Found {len(sources)} potential sources from text" if found else "No sources found",
                'ai_model': None
            }

    return {
        'found': False,
        'sources': [],
        'line_sources': [],
        'hash': file_hash,
        'strategy': 'unsupported',
        'message': 'Unsupported file type for source search',
        'ai_model': None
    }

def _extract_pdf_text(filepath):
    """Extract text from PDF."""
    try:
        import fitz
        doc = fitz.open(filepath)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text
    except Exception:
        return ""

def _extract_text(filepath):
    """Extract text from file."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.pdf':
        return _extract_pdf_text(filepath)
    elif ext in ['.txt', '.md']:
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        except Exception:
            return ""
    elif ext == '.docx':
        return _extract_docx_text(filepath)
    else:
        # Try to read as text
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        except Exception:
            return ""

def _extract_docx_text(filepath):
    """Extract text from DOCX."""
    try:
        from docx import Document
        doc = Document(filepath)
        text = ""
        for para in doc.paragraphs:
            text += para.text + "\n"
        return text
    except Exception:
        return ""