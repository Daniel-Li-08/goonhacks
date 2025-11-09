"""Simple TTS helper for speaking detection summaries.

This module tries to use pyttsx3 (offline) and falls back to printing if
audio support isn't available. It exposes:
- speak_text(text): speak the provided text
- speak_detections(detections): generate a short natural sentence summarizing
  detections and speak it.

Enable in `app.py` by setting environment variable ENABLE_TTS=1
"""
from typing import List, Dict
import os
import random
import threading
import time

try:
    import pyttsx3
    _engine = None
    def _init_engine():
        global _engine
        if _engine is None:
            _engine = pyttsx3.init()
        return _engine
except Exception:
    pyttsx3 = None
    _engine = None


def speak_text(text: str) -> None:
    """Speak the given text using available TTS engine or print as fallback."""
    if pyttsx3:
        try:
            engine = _init_engine()
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            # Fallback to print
            print(f"TTS error: {e}. Text: {text}")
    else:
        print(f"TTS (no engine): {text}")


def _plural(label: str, count: int) -> str:
    # Very small plural helper (only adds 's')
    if count == 1:
        return label
    # naive plural for 'person' -> 'people'
    if label.lower() == 'person':
        return 'people'
    return label + 's'


def speak_detections(detections: List[Dict], max_labels: int = 5, image_width: int = 640) -> None:
    """Convert detections into a short human-friendly sentence and speak it.

    Expects detections as a list of dicts with keys: 'label', 'confidence', and optionally 'bbox'.
    If a bbox is present, the function will attempt to include a simple left/center/right
    position in the description for the top detection of each label.
    """
    try:
        if not detections:
            speak_text("I do not see anything right now.")
            return

        # Aggregate counts and best confidence per label
        counts = {}
        best_conf = {}
        for d in detections:
            label = d.get('label') or d.get('class') or str(d.get('class_id', 'object'))
            conf = float(d.get('confidence', d.get('confidence', 0) or 0))
            counts[label] = counts.get(label, 0) + 1
            best_conf[label] = max(best_conf.get(label, 0.0), conf)

        # Build phrases, sort by count desc
        items = sorted(counts.items(), key=lambda kv: (-kv[1], -best_conf.get(kv[0], 0)))
        phrases = []
        for i, (label, cnt) in enumerate(items[:max_labels]):
            conf_pct = int(best_conf.get(label, 0) * 100)
            label_word = _plural(label, cnt)

            # Find a representative detection for this label to get position if bbox exists
            rep = None
            for d in detections:
                dlabel = d.get('label') or d.get('class') or str(d.get('class_id', 'object'))
                if dlabel == label:
                    # prefer highest confidence
                    if rep is None or float(d.get('confidence', 0)) > float(rep.get('confidence', 0)):
                        rep = d

            pos_text = ''
            if rep and rep.get('bbox'):
                try:
                    bbox = rep.get('bbox')
                    cx = (bbox[0] + bbox[2]) / 2
                    if cx < image_width * 0.33:
                        pos_text = ' on the left'
                    elif cx > image_width * 0.66:
                        pos_text = ' on the right'
                    else:
                        pos_text = ' in the center'
                except Exception:
                    pos_text = ''

            if conf_pct:
                phrases.append(f"{cnt} {label_word}{pos_text} (top {conf_pct} percent)")
            else:
                phrases.append(f"{cnt} {label_word}{pos_text}")

        if len(items) > max_labels:
            phrases.append("and other objects")

        sentence = "I see " + ", ".join(phrases[:-1])
        if len(phrases) > 1:
            sentence += ", and " + phrases[-1]
        else:
            sentence = "I see " + phrases[0]

        # Optionally add a small hint about speaking mode
        speak_text(sentence)

    except Exception as e:
        print(f"Error in speak_detections: {e}")


# --------------------
# Periodic hinting helpers
# --------------------
DEFAULT_HINTS = [
    "Tip: try moving closer to objects for better detection accuracy.",
    "Hint: you can switch to a lighter model like yolov8n for faster inference.",
    "Tip: clean the camera lens to reduce false positives.",
    "Hint: enable TTS by setting ENABLE_TTS=1 in your environment.",
    "Tip: press the capture button in the web UI to get a fresh frame.",
    "Hint: use lower resolution on Raspberry Pi to increase frame rate.",
    "Tip: you can upload a custom image using the upload endpoint.",
]


def speak_one_hint(hints: List[str] = None) -> None:
    """Speak a single random hint from the provided list (or defaults)."""
    try:
        h = hints or DEFAULT_HINTS
        text = random.choice(h)
        speak_text(text)
    except Exception as e:
        print(f"Error in speak_one_hint: {e}")


def hint_loop(interval_seconds: int = 300, stop_event: threading.Event = None, hints: List[str] = None) -> None:
    """Background loop that speaks a hint every interval_seconds until stop_event is set.

    - interval_seconds: time between hints in seconds (default 300 = 5 minutes)
    - stop_event: threading.Event used to stop the loop; if None, loop runs until KeyboardInterrupt
    - hints: optional list of hint strings
    """
    if stop_event is None:
        stop_event = threading.Event()

    # speak one immediately, then wait
    try:
        while not stop_event.is_set():
            speak_one_hint(hints)
            # wait returns True if event is set during the wait
            stop_event.wait(interval_seconds)
    except KeyboardInterrupt:
        return
    except Exception as e:
        print(f"Error in hint_loop: {e}")