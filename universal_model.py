"""
universal_model.py  (v2 — Enhanced)
=====================================
Unified AI detector for:
  - Images   : umm-maybe/AI-image-detector (ViT-based)
  - Text     : Ensemble of roberta-base-openai-detector + heuristic scoring
               with detailed model attribution (ChatGPT / Claude / Gemini / etc.)
  - Audio    : librosa feature analysis + SpeechBrain (optional)

Key improvements over v1:
  - Better model identification via linguistic fingerprinting
  - Ensemble scoring for text (more accurate)
  - Descriptive model-name lookup per detection
  - Graceful fallbacks at every level
"""

from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
import logging
import re
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────
# Linguistic fingerprints for known AI models
# ──────────────────────────────────────────────────────────────────

_MODEL_FINGERPRINTS = [
    # Each entry: (model_name, [keyword list])
    ("ChatGPT / GPT-4 (OpenAI)",  [
        "as an ai", "as a language model", "i cannot", "i'm unable to",
        "certainly!", "of course!", "absolutely!", "i'd be happy to",
        "it's important to note", "in conclusion,", "to summarize,",
        "delve into", "let's explore", "furthermore,", "moreover,",
    ]),
    ("Claude (Anthropic)", [
        "i want to be direct", "i'm claude", "i notice that",
        "i'd like to flag", "let me think through", "to be transparent",
        "i aim to", "there are a few things to consider",
        "nuanced", "thoughtful", "i appreciate your",
    ]),
    ("Gemini (Google)", [
        "as a large language model", "trained by google",
        "i'm a multimodal", "i'm bard", "i'm gemini",
        "google's ai", "gemini pro", "palm 2",
    ]),
    ("Copilot / Bing Chat (Microsoft)", [
        "bing chat", "microsoft copilot", "as bing",
        "i'm an ai assistant from microsoft",
    ]),
    ("Perplexity AI", [
        "perplexity", "pplx", "as perplexity",
    ]),
    ("LLaMA / Meta AI", [
        "meta ai", "llama model", "trained by meta",
        "i'm llama", "as llama",
    ]),
    ("Mistral AI", [
        "mistral", "as mistral", "trained by mistral",
    ]),
    ("Midjourney", [
        "midjourney", "--ar", "--stylize", "--chaos", "--v 6",
        "--niji", "imagine prompt", "/imagine",
    ]),
    ("DALL-E (OpenAI)", [
        "dall-e", "dall·e", "dalle", "openai image",
    ]),
    ("Stable Diffusion", [
        "stable diffusion", "cfg scale:", "sampler:", "steps:",
        "seed:", "model hash:", "comfyui", "automatic1111",
    ]),
]


def _identify_ai_model(text: str) -> str | None:
    """Try to identify the specific AI model from text fingerprints."""
    tl = text.lower()
    for model_name, keywords in _MODEL_FINGERPRINTS:
        if any(kw in tl for kw in keywords):
            return model_name
    return None


# ──────────────────────────────────────────────────────────────────
# Heuristic AI text scorer (no model needed — fast)
# ──────────────────────────────────────────────────────────────────

_AI_PHRASES = [
    "in conclusion", "to summarize", "furthermore", "moreover", "additionally",
    "it is worth noting", "it is important to", "it's important to",
    "delve into", "let's explore", "certainly!", "of course!",
    "absolutely!", "i'd be happy to", "as an ai", "as a language model",
    "in today's world", "in the modern era", "needless to say",
    "without a doubt", "it goes without saying", "in a nutshell",
    "on the other hand", "from a holistic perspective",
    "embark on a journey", "tapestry of", "plethora of",
    "testament to", "multifaceted", "synergies",
]

_HUMAN_SIGNALS = [
    "lol", "haha", "gonna", "wanna", "kinda", "sorta", "tbh",
    "ngl", "imo", "tbf", "omg", "brb", "btw", "rn",
    "idk", "smh", "fwiw", "iirc", "afaik",
]


def _heuristic_text_score(text: str) -> float:
    """Return a 0-1 AI probability score based on linguistic patterns."""
    tl = text.lower()
    words = re.findall(r'\b\w+\b', tl)
    word_count = max(1, len(words))

    ai_hits = sum(1 for p in _AI_PHRASES if p in tl)
    human_hits = sum(1 for p in _HUMAN_SIGNALS if p in tl)

    # Sentence-level analysis
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]

    if not sentences:
        return 0.5

    avg_sent_len = sum(len(s.split()) for s in sentences) / max(1, len(sentences))

    # AI writing tends to have very consistent, moderately long sentences
    # Human writing has more variance
    sent_lengths = [len(s.split()) for s in sentences]
    variance = np.std(sent_lengths) if len(sent_lengths) > 1 else 10

    score = 0.0

    # AI phrase hits push score up
    score += min(0.35, ai_hits * 0.07)

    # Human signals push score down
    score -= min(0.25, human_hits * 0.06)

    # Low variance in sentence length is AI-like
    if variance < 5 and len(sentences) >= 3:
        score += 0.12
    elif variance > 12:
        score -= 0.08

    # Average sentence length: AI tends toward 18–30 words
    if 16 <= avg_sent_len <= 30:
        score += 0.08

    # Very high lexical diversity can suggest AI
    unique_words = len(set(words)) / word_count
    if unique_words > 0.75:
        score += 0.06

    # Clamp
    return max(0.0, min(1.0, score + 0.2))  # base offset for neutral text


# ──────────────────────────────────────────────────────────────────
# Universal Detector
# ──────────────────────────────────────────────────────────────────

class UniversalDetector:
    def __init__(self, device_id: int):
        device_name = 'GPU' if device_id == 0 else 'CPU'
        logger.info(f"Initializing Universal AI Detector on {device_name}…")

        self.device = 0 if (device_id == 0 and torch.cuda.is_available()) else -1

        # Models loaded lazily on first use
        self.image_pipe = None
        self.text_tokenizer = None
        self.text_model = None
        self.audio_classifier = None

        logger.info("Detector ready (models load on first use).")

    # ── Image ──────────────────────────────────────────────────────────────

    def predict_image(self, image) -> float:
        """Return AI probability for a PIL Image (0=real, 1=AI)."""
        if self.image_pipe is None:
            logger.info("Loading image detection model (umm-maybe/AI-image-detector)…")
            try:
                self.image_pipe = pipeline(
                    "image-classification",
                    model="umm-maybe/AI-image-detector",
                    device=self.device
                )
            except Exception as e:
                logger.error(f"Image model load failed: {e}")
                return 0.0

        try:
            results = self.image_pipe(image)
            for r in results:
                if r.get('label', '').lower() == 'artificial':
                    return float(r.get('score', 0.0))
            return 0.0
        except Exception as e:
            logger.error(f"Image prediction error: {e}")
            return 0.0

    # ── Text ───────────────────────────────────────────────────────────────

    def predict_text(self, text: str) -> float:
        """
        Return AI probability for a text string.
        Uses ensemble: RoBERTa model score + heuristic score.
        """
        if not text or not text.strip():
            return 0.0

        text = text[:512]  # token safety

        # 1. Try transformer model
        model_score = None
        if self.text_tokenizer is None or self.text_model is None:
            logger.info("Loading text detection model (roberta-base-openai-detector)…")
            try:
                self.text_tokenizer = AutoTokenizer.from_pretrained("roberta-base-openai-detector")
                self.text_model = AutoModelForSequenceClassification.from_pretrained(
                    "roberta-base-openai-detector"
                )
                if self.device >= 0:
                    self.text_model.to(torch.device('cuda'))
                self.text_model.eval()
            except Exception as e:
                logger.warning(f"Text model load failed, using heuristic only: {e}")

        if self.text_tokenizer and self.text_model:
            try:
                inputs = self.text_tokenizer(
                    text, return_tensors="pt", truncation=True,
                    max_length=512, padding=True
                )
                if self.device >= 0:
                    inputs = {k: v.to(torch.device('cuda')) for k, v in inputs.items()}
                with torch.no_grad():
                    logits = self.text_model(**inputs).logits
                    probs = torch.softmax(logits, dim=1)
                    model_score = float(probs[0][1].item())
            except Exception as e:
                logger.error(f"Text model inference error: {e}")

        # 2. Heuristic score
        heuristic = _heuristic_text_score(text)

        # 3. Ensemble
        if model_score is not None:
            # Weighted average: model gets more trust
            ensemble = 0.7 * model_score + 0.3 * heuristic
        else:
            ensemble = heuristic

        return float(np.clip(ensemble, 0.0, 1.0))

    def identify_text_model(self, text: str) -> str | None:
        """Return the most likely AI model name from text fingerprints."""
        return _identify_ai_model(text)

    # ── Audio ──────────────────────────────────────────────────────────────

    def predict_audio(self, audio_path: str) -> float:
        """Return AI probability for an audio file."""
        try:
            import librosa

            y, sr = librosa.load(audio_path, duration=15, mono=True)

            if len(y) < sr * 1.5:
                return 0.75  # Very short — likely synthetic

            # Feature extraction
            rms = float(np.mean(librosa.feature.rms(y=y)))
            zcr = float(np.mean(librosa.zero_crossings(y)))
            centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
            chroma_std = float(np.std(librosa.feature.chroma_stft(y=y, sr=sr)))
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfcc_var = float(np.mean(np.var(mfcc, axis=1)))

            score = 0.0

            # Synthetic audio often has unnaturally stable energy
            if rms < 0.008:
                score += 0.25
            elif rms > 0.15:
                score += 0.10

            # Unusual ZCR
            if zcr > 0.15:
                score += 0.15

            # Centroid anomaly
            if centroid < 800 or centroid > 5000:
                score += 0.15

            # Low chroma variation → monotone → possibly TTS
            if chroma_std < 0.08:
                score += 0.25

            # Low MFCC variance → uniform prosody → TTS indicator
            if mfcc_var < 20:
                score += 0.20

            return float(np.clip(score, 0.0, 1.0))

        except Exception as e:
            logger.error(f"Audio prediction error: {e}")
            return 0.5

    # ── Unified entry point ────────────────────────────────────────────────

    def predict(self, content, content_type: str = 'image') -> float:
        """
        Unified predict.
        content_type: 'image' | 'text' | 'audio'
        """
        if content_type == 'image':
            return self.predict_image(content)
        elif content_type == 'text':
            return self.predict_text(content)
        elif content_type == 'audio':
            return self.predict_audio(content)
        else:
            raise ValueError(f"Unsupported content_type: {content_type!r}")


def get_universal_detector(device_id: int) -> UniversalDetector:
    return UniversalDetector(device_id)
