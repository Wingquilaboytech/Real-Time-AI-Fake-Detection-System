import re
from pathlib import Path
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.gif', '.bmp', '.tiff'}
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
AUDIO_EXTENSIONS = {'.wav', '.mp3', '.flac', '.m4a', '.aac'}


def _ratio_to_float(value):
    if isinstance(value, tuple) and len(value) == 2:
        numerator, denominator = value
        if denominator == 0:
            return 0.0
        return float(numerator) / float(denominator)
    if hasattr(value, 'numerator') and hasattr(value, 'denominator'):
        return float(value.numerator) / float(value.denominator)
    try:
        return float(value)
    except Exception:
        return 0.0


def _gps_to_decimal(coord, ref):
    if not coord or not ref:
        return None
    try:
        degrees = _ratio_to_float(coord[0])
        minutes = _ratio_to_float(coord[1])
        seconds = _ratio_to_float(coord[2])
        decimal = degrees + minutes / 60.0 + seconds / 3600.0
        if str(ref).upper() in ['S', 'W']:
            decimal = -decimal
        return float(decimal)
    except Exception:
        return None


def _extract_image_gps(filepath):
    try:
        image = Image.open(filepath)
        exif_data = image._getexif() or image.getexif() or {}
    except Exception:
        return None

    gps_info = {}
    for tag, value in dict(exif_data).items():
        decoded = TAGS.get(tag, tag)
        if decoded == 'GPSInfo':
            for gps_tag, gps_value in value.items():
                gps_label = GPSTAGS.get(gps_tag, gps_tag)
                gps_info[gps_label] = gps_value

    if not gps_info:
        return None

    lat = _gps_to_decimal(gps_info.get('GPSLatitude'), gps_info.get('GPSLatitudeRef'))
    lon = _gps_to_decimal(gps_info.get('GPSLongitude'), gps_info.get('GPSLongitudeRef'))
    if lat is None or lon is None:
        return None

    return {
        'lat': lat,
        'lng': lon,
        'city': f'Embedded GPS ({lat:.6f}, {lon:.6f})',
        'source': 'EXIF metadata'
    }


def _parse_location_string(raw_text):
    if not raw_text:
        return None
    text = str(raw_text).strip()
    # ISO 6709 / QuickTime location strings: +37.7749-122.4194/
    m = re.search(r'([+-]\d{1,3}\.\d+)([+-]\d{1,3}\.\d+)', text)
    if m:
        return float(m.group(1)), float(m.group(2))

    # Latitude/longitude separated by comma or whitespace
    m = re.search(r'([+-]?\d{1,3}\.\d+)[,\s]+([+-]?\d{1,3}\.\d+)', text)
    if m:
        return float(m.group(1)), float(m.group(2))

    # DMS with cardinal directions
    m = re.search(r'([0-9]+(?:\.[0-9]+)?)[°\s]+([0-9]+(?:\.[0-9]+)?)[\'\"]?\s*([NS])[,\s]+([0-9]+(?:\.[0-9]+)?)[°\s]+([0-9]+(?:\.[0-9]+)?)[\'\"]?\s*([EW])', text, re.IGNORECASE)
    if m:
        lat = float(m.group(1)) + float(m.group(2)) / 60.0
        lon = float(m.group(4)) + float(m.group(5)) / 60.0
        if m.group(3).upper() == 'S':
            lat = -lat
        if m.group(6).upper() == 'W':
            lon = -lon
        return lat, lon

    return None


def _extract_media_gps_from_pymediainfo(filepath):
    try:
        from pymediainfo import MediaInfo
    except Exception:
        return None

    try:
        media_info = MediaInfo.parse(filepath)
    except Exception:
        return None

    for track in media_info.tracks:
        if getattr(track, 'location', None):
            coords = _parse_location_string(track.location)
            if coords:
                return coords
        if getattr(track, 'other_location', None):
            coords = _parse_location_string(track.other_location)
            if coords:
                return coords
        if getattr(track, 'com.apple.quicktime.location.ISO6709', None):
            coords = _parse_location_string(track.com.apple.quicktime.location.ISO6709)
            if coords:
                return coords

    return None


def _extract_media_gps_from_hachoir(filepath):
    try:
        from hachoir.parser import createParser
        from hachoir.metadata import extractMetadata
    except Exception:
        return None

    parser = createParser(str(filepath))
    if not parser:
        return None
    metadata = extractMetadata(parser)
    if not metadata:
        return None

    for line in metadata.exportPlaintext():
        coords = _parse_location_string(line)
        if coords:
            return coords
    return None


def extract_media_geolocation(filepath):
    ext = Path(filepath).suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return _extract_image_gps(filepath)

    if ext in VIDEO_EXTENSIONS or ext in AUDIO_EXTENSIONS:
        coords = _extract_media_gps_from_pymediainfo(filepath)
        if coords:
            return {
                'lat': coords[0],
                'lng': coords[1],
                'city': f'Embedded coordinates ({coords[0]:.6f}, {coords[1]:.6f})',
                'source': 'Media metadata'
            }
        coords = _extract_media_gps_from_hachoir(filepath)
        if coords:
            return {
                'lat': coords[0],
                'lng': coords[1],
                'city': f'Embedded coordinates ({coords[0]:.6f}, {coords[1]:.6f})',
                'source': 'Media metadata'
            }
    return None
