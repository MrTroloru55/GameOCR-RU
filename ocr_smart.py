import ctypes
import gc
import io
import os
import re
import threading
import time
import tkinter as tk
import wave

import cv2
import easyocr
import mouse
import mss
import numpy as np
import pygame
import requests
from symspellpy import SymSpell
import torch

# --- ВАЖНО: DPI awareness ДО импорта tkinter ---
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

# --- НАСТРОЙКИ ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "ocr_models")
SILERO_DIR = os.path.join(BASE_DIR, "silero_models")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SILERO_DIR, exist_ok=True)

LANGUAGES = ["en", "ru"]
CONFIDENCE_THRESHOLD = 0.48
SHORT_WORD_CONFIDENCE = 0.70
UPSCALE = 2.0
USE_GPU = torch.cuda.is_available()

# Порог слов для английского перевода: <= порога -> консоль, > порога -> озвучка
CONSOLE_WORD_LIMIT = 30

# Предобработка изображения: "auto", "gray", "clahe", "invert"
PREPROCESS_MODE = "auto"

# Кнопки мыши
REPEAT_BUTTON = "x"
SELECT_BUTTON = "x2"

# --- ПЕРЕВОД ---
TRANSLATOR_PRIMARY = "mymemory"  # "mymemory" или "google"
MYMEMORY_URL = "https://api.mymemory.translated.net/get"
MYMEMORY_LANGPAIR = "en|ru"
MYMEMORY_EMAIL = os.getenv("MYMEMORY_EMAIL", "").strip()

GOOGLE_TRANSLATE_URL = "https://translate.googleapis.com/translate_a/single"
SOURCE_LANG = "en"
TARGET_LANG = "ru"

# --- SILERO TTS ---
SILERO_SPEAKER = "xenia"  # baya, kseniya, aidar, xenia, eugene
SILERO_SAMPLE_RATE = 48000

EXCLAMATION_WORDS = {
    "fuck", "shit", "stop", "help", "hey", "run", "look", "listen",
    "wait", "no", "yes", "damn", "hell", "careful", "watch",
}

# --- Инициализация EasyOCR ---
print("🔄 Инициализация EasyOCR (en + ru)...")
reader = easyocr.Reader(LANGUAGES, gpu=USE_GPU, model_storage_directory=MODEL_DIR)
print("✅ EasyOCR готов!")

# --- Инициализация SymSpell ---
print("🔄 Инициализация корректора опечаток (symspellpy)...")
sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
try:
    import symspellpy

    dictionary_path = os.path.join(
        os.path.dirname(symspellpy.__file__),
        "frequency_dictionary_en_82_765.txt",
    )
    sym_spell.load_dictionary(dictionary_path, term_index=0, count_index=1)
    print("✅ Словарь symspellpy загружен!")
except Exception as e:
    print(f"⚠️ Ошибка загрузки словаря symspellpy: {e}")
    sym_spell = None

# --- Инициализация аудио и Silero TTS ---
pygame.mixer.init()
_tts_lock = threading.Lock()
_stop_flag = threading.Event()

print("🔄 Инициализация Silero TTS...")
silero_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.hub.set_dir(SILERO_DIR)

silero_model, _ = torch.hub.load(
    repo_or_dir="snakers4/silero-models",
    model="silero_tts",
    language="ru",
    speaker="v5_ru",
)
silero_model.to(silero_device)
print(f"✅ Silero TTS готов на устройстве: {silero_device}")


def detect_language(text: str) -> str:
    """Определяет язык ('ru' или 'en') по преобладающему алфавиту."""
    cyr_count = len(re.findall(r"[А-Яа-яЁё]", text))
    lat_count = len(re.findall(r"[A-Za-z]", text))
    if cyr_count > lat_count:
        return "ru"
    if lat_count > 0:
        return "en"
    return "unknown"


def spell_correct(text: str) -> str:
    if sym_spell is None:
        return text
    suggestions = sym_spell.lookup_compound(text, max_edit_distance=2)
    return suggestions[0].term if suggestions else text


def clean_en_text(text: str) -> str:
    """Очищает распознанный английский текст и исправляет опечатки."""
    text = re.sub(r"(?<=[a-zA-Z])0(?=[a-zA-Z])", "o", text)
    text = re.sub(r"(?<=\s)1(?=\s|[.,!?\s]|$)", "I", text)
    text = re.sub(r"(\w)\$(\w)", r"\1'\2", text)
    text = re.sub(r"\s*&\s*", " and ", text)
    text = text.replace("&", "and")
    text = re.sub(r'(\w)"(\w)', r"\1'\2", text)

    text = text.replace("|", "I")
    text = re.sub(r"(?<!\S)!(?!\S)", "I", text)
    text = re.sub(r"(?<!\S)/(?!\S)", "I", text)
    text = text.replace("@", "o")
    text = re.sub(r"\bi\b", "I", text)

    text = re.sub(r"\bI([a-zA-Z]{2,})", r"I \1", text)
    text = re.sub(r"\bI f\b", "If", text)
    text = re.sub(r"\bI n\b", "In", text)
    text = re.sub(r"\bI s\b", "Is", text)
    text = re.sub(r"\bI t\b", "It", text)

    text = re.sub(
        r"\b([a-z]{1,})([A-Z])\b",
        lambda m: m.group(1) + m.group(2).lower(),
        text,
    )

    def fix_trailing_l(match):
        word = match.group(1)
        return f"{word}!" if word.lower() in EXCLAMATION_WORDS else match.group(0)

    text = re.sub(r"\b([A-Za-z]{2,})l(?=\s|$|[.,;?])", fix_trailing_l, text)

    text = re.sub(r"\bcouldnt\b", "couldn't", text, flags=re.IGNORECASE)
    text = re.sub(r"\bdidnt\b", "didn't", text, flags=re.IGNORECASE)
    text = re.sub(r"\bdont\b", "don't", text, flags=re.IGNORECASE)
    text = re.sub(r"\bcant\b", "can't", text, flags=re.IGNORECASE)
    text = re.sub(r"\bwont\b", "won't", text, flags=re.IGNORECASE)
    text = re.sub(r"\bim\b", "I'm", text, flags=re.IGNORECASE)
    text = re.sub(r"\bits\b", "it's", text, flags=re.IGNORECASE)

    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text).strip()

    return spell_correct(text)


def clean_ru_text(text: str) -> str:
    """Очищает распознанный русский текст и склеивает переносы по строкам."""
    if not text:
        return ""
    text = re.sub(
        r"([А-Яа-яЁёA-Za-z]{2,})-\s*\n\s*([А-Яа-яЁёA-Za-z]{2,})",
        r"\1\2",
        text,
    )
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"(?<!\S)[|_~`]+(?!\S)", " ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text


def organize_text(results, scale=1.0) -> str:
    """Склеивает разрозненные блоки OCR в читаемые строки."""
    blocks = []
    for bbox, text, prob in results:
        clean_piece = text.strip()
        if not clean_piece:
            continue
        min_prob = SHORT_WORD_CONFIDENCE if len(clean_piece) <= 3 else CONFIDENCE_THRESHOLD
        if prob < min_prob:
            continue
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        blocks.append({
            "text": clean_piece,
            "x_min": min(xs) / scale,
            "x_max": max(xs) / scale,
            "y_min": min(ys) / scale,
            "y_max": max(ys) / scale,
            "cy": (min(ys) + max(ys)) / 2 / scale,
            "h": (max(ys) - min(ys)) / scale,
        })

    if not blocks:
        return ""

    blocks.sort(key=lambda b: b["cy"])
    lines = []
    current = [blocks[0]]
    for b in blocks[1:]:
        avg_h = np.mean([x["h"] for x in current])
        if abs(b["cy"] - current[-1]["cy"]) < avg_h * 0.6:
            current.append(b)
        else:
            lines.append(current)
            current = [b]
    lines.append(current)

    out_lines = []
    for line in lines:
        line.sort(key=lambda b: b["x_min"])
        joined = " ".join(b["text"] for b in line).replace("_", "").strip()
        if joined and len(joined.split()) == 1 and len(joined) == 1 and not joined.isalnum():
            continue
        out_lines.append(joined)

    return "\n".join(out_lines)


def preprocess_for_ocr(bgr_img):
    """Готовит кадр к OCR с учётом яркости и контраста фона."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    if PREPROCESS_MODE == "gray":
        processed = gray
    elif PREPROCESS_MODE == "clahe":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed = clahe.apply(gray)
    elif PREPROCESS_MODE == "invert":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed = cv2.bitwise_not(clahe.apply(gray))
    else:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        processed = cv2.bitwise_not(enhanced) if float(np.mean(enhanced)) > 165 else enhanced

    return cv2.resize(
        processed, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC
    )


def translate_via_mymemory(text: str) -> str:
    params = {"q": text, "langpair": MYMEMORY_LANGPAIR}
    if MYMEMORY_EMAIL:
        params["de"] = MYMEMORY_EMAIL

    response = requests.get(MYMEMORY_URL, params=params, timeout=8)
    response.raise_for_status()
    data = response.json()

    if data.get("responseStatus") != 200:
        raise RuntimeError(data.get("responseDetails", "Ошибка MyMemory API"))

    translated = data["responseData"]["translatedText"].strip()
    if not translated or "MYMEMORY WARNING" in translated.upper():
        raise RuntimeError("Превышен лимит MyMemory или пустой ответ")
    return translated


def translate_via_google(text: str) -> str:
    params = {
        "client": "gtx",
        "sl": SOURCE_LANG,
        "tl": TARGET_LANG,
        "dt": "t",
        "q": text,
    }
    response = requests.get(GOOGLE_TRANSLATE_URL, params=params, timeout=8)
    response.raise_for_status()
    data = response.json()

    translated = "".join(part[0] for part in data[0] if part and part[0]).strip()
    if not translated:
        raise RuntimeError("Пустой ответ от Google Translate")
    return translated


def translate_text(text: str) -> str:
    providers = [
        ("MyMemory", translate_via_mymemory),
        ("Google", translate_via_google),
    ]
    if TRANSLATOR_PRIMARY == "google":
        providers.reverse()

    errors = []
    for name, func in providers:
        try:
            result = func(text)
            if name != providers[0][0]:
                print(f"↪️ Использован резервный переводчик ({name})")
            return result
        except Exception as e:
            errors.append(f"{name}: {e}")

    return f"[Ошибка перевода | {' ; '.join(errors)}]"


def _synth_wav_bytes(text: str) -> bytes:
    with torch.inference_mode():
        audio = silero_model.apply_tts(
            text=text,
            speaker=SILERO_SPEAKER,
            sample_rate=SILERO_SAMPLE_RATE,
            put_accent=True,
            put_yo=True,
        )

    if isinstance(audio, torch.Tensor):
        audio_np = audio.detach().cpu().numpy().astype(np.float32)
    else:
        audio_np = np.asarray(audio, dtype=np.float32)

    audio_np = np.clip(audio_np, -1.0, 1.0)
    pcm_i16 = (audio_np * 32767.0).astype(np.int16)
    pcm_bytes = pcm_i16.tobytes()
    del audio, audio_np, pcm_i16

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SILERO_SAMPLE_RATE)
        wav_file.writeframes(pcm_bytes)

    del pcm_bytes
    return buf.getvalue()


def _normalize_text_for_tts(text: str) -> str:
    cleaned = text.replace(";", ",")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.!?:])", r"\1", cleaned)
    cleaned = re.sub(r"([,.!?:])([А-Яа-яЁёA-Za-z])", r"\1 \2", cleaned)
    return cleaned.strip()


def _split_long_piece(piece: str, max_len: int = 350) -> list[str]:
    piece = piece.strip()
    if len(piece) <= max_len:
        return [piece] if piece else []

    parts = []
    current = ""
    for word in piece.split(" "):
        if len(word) > max_len:
            if current:
                parts.append(current)
                current = ""
            for i in range(0, len(word), max_len):
                parts.append(word[i : i + max_len])
            continue

        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_len:
            current = candidate
        else:
            if current:
                parts.append(current)
            current = word

    if current:
        parts.append(current)
    return parts


def _split_for_tts(text: str, max_len: int = 350) -> list[str]:
    normalized = _normalize_text_for_tts(text)
    if not normalized:
        return []

    sentences = re.split(r"(?<=[.!?…])\s+", normalized)
    chunks = []
    current = ""

    for raw_sentence in sentences:
        for piece in _split_long_piece(raw_sentence, max_len=max_len):
            if not re.search(r"[А-Яа-яЁёA-Za-z0-9]", piece):
                continue
            candidate = f"{current} {piece}".strip()
            if len(candidate) <= max_len:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = piece

    if current:
        chunks.append(current)

    return chunks or [normalized]


def stop_speaking():
    _stop_flag.set()
    try:
        pygame.mixer.music.stop()
    except Exception:
        pass


def speak_ru(text: str):
    chunks = _split_for_tts(text)
    if not chunks:
        return

    stop_speaking()

    def _worker():
        with _tts_lock:
            _stop_flag.clear()
            try:
                for chunk in chunks:
                    if _stop_flag.is_set():
                        break
                    wav_bytes = _synth_wav_bytes(chunk)
                    if _stop_flag.is_set() or not wav_bytes:
                        break

                    wav_stream = io.BytesIO(wav_bytes)
                    pygame.mixer.music.load(wav_stream, "wav")
                    pygame.mixer.music.play()

                    clock = pygame.time.Clock()
                    while pygame.mixer.music.get_busy():
                        if _stop_flag.is_set():
                            pygame.mixer.music.stop()
                            break
                        clock.tick(25)

                    try:
                        pygame.mixer.music.unload()
                    except Exception:
                        pass
                    wav_stream.close()
                    del wav_stream, wav_bytes
            except Exception as e:
                print(f"[Ошибка озвучки Silero: {e}]")
            finally:
                gc.collect()
                if torch.cuda.is_available() and silero_device.type == "cuda":
                    torch.cuda.empty_cache()

    threading.Thread(target=_worker, daemon=True).start()


def select_region():
    with mss.MSS() as sct:
        monitor = sct.monitors[1]
        screenshot = sct.grab(monitor)

    screen_width, screen_height = screenshot.size

    root = tk.Tk()
    root.title("Выдели область текста")
    root.attributes("-topmost", True)
    root.overrideredirect(True)
    root.geometry(f"{screen_width}x{screen_height}+0+0")
    root.attributes("-alpha", 0.5)

    canvas = tk.Canvas(
        root,
        width=screen_width,
        height=screen_height,
        highlightthickness=0,
        cursor="cross",
    )
    canvas.pack()

    rect = [None]
    start = [None]
    result = [None]

    def on_press(event):
        start[0] = (event.x, event.y)
        if rect[0]:
            canvas.delete(rect[0])
        rect[0] = canvas.create_rectangle(
            event.x, event.y, event.x, event.y,
            outline="#00FF00", width=2, dash=(5, 3),
        )

    def on_drag(event):
        if start[0] and rect[0]:
            x1, y1 = start[0]
            canvas.coords(rect[0], x1, y1, event.x, event.y)

    def on_release(event):
        if start[0]:
            x1, y1 = start[0]
            x2, y2 = event.x, event.y
            rx1, rx2 = sorted([x1, x2])
            ry1, ry2 = sorted([y1, y2])
            if (rx2 - rx1) > 20 and (ry2 - ry1) > 20:
                result[0] = (rx1, ry1, rx2, ry2)
            root.destroy()

    def on_escape(event):
        result[0] = None
        root.destroy()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    root.bind("<Escape>", on_escape)

    canvas.create_text(
        screen_width // 2,
        40,
        text="Выдели мышкой область текста | Esc — отмена",
        fill="#00FF00",
        font=("Consolas", 14, "bold"),
    )

    root.mainloop()
    return result[0]


def process_region(region, sct):
    """Сканирует область, определяет язык и выбирает вывод в консоль или озвучку."""
    print()
    raw_grab = np.array(sct.grab(region))
    bgr_img = cv2.cvtColor(raw_grab, cv2.COLOR_BGRA2BGR)
    ocr_img = preprocess_for_ocr(bgr_img)

    results = reader.readtext(ocr_img, detail=1)
    raw_text = organize_text(results, scale=UPSCALE)
    if not raw_text:
        print("❌ Текст не найден в выделенной области")
        return

    lang = detect_language(raw_text)

    if lang == "ru":
        ru_text = clean_ru_text(raw_text)
        if not ru_text:
            print("❌ Текст не найден в выделенной области")
            return
        print(f"🇷🇺 RU: {ru_text}")
        print("🔊 Озвучка (Silero)...")
        speak_ru(ru_text)

    elif lang == "en":
        en_text = clean_en_text(raw_text)
        if not en_text:
            print("❌ Текст не найден в выделенной области")
            return
        print("🔄 Перевод (EN -> RU)...")
        ru_translation = translate_text(en_text)
        word_count = len(ru_translation.split())

        if word_count <= CONSOLE_WORD_LIMIT:
            print(f"🌐 RU ({word_count} слов): {ru_translation}")
        else:
            print(f"🌐 RU ({word_count} слов -> озвучка): {ru_translation}")
            speak_ru(ru_translation)

    else:
        print(f"❓ Не удалось уверенно определить язык: {raw_text}")

    print("-" * 40)


def main():
    print("\n" + "=" * 50)
    print("⚡ Умный OCR: перевод EN и озвучка RU")
    print("=" * 50)
    print(f"🖱️  {SELECT_BUTTON.upper()} — выделить область")
    print(f"🖱️  {REPEAT_BUTTON.upper()} — повторить захват последней области")
    print(f"📏 Порог слов для EN: <= {CONSOLE_WORD_LIMIT} в консоль, > {CONSOLE_WORD_LIMIT} озвучка")
    print("⌨️  Ctrl+C в консоли — выход")
    print("Ожидание нажатия кнопки...\n")

    last_region = None
    prev_select = False
    prev_repeat = False

    sct = mss.MSS()
    try:
        while True:
            select_pressed = mouse.is_pressed(SELECT_BUTTON)
            repeat_pressed = mouse.is_pressed(REPEAT_BUTTON)

            if select_pressed and not prev_select:
                stop_speaking()
                print("\n🎯 Режим выделения области...")
                region_coords = select_region()

                if region_coords is None:
                    print("❌ Выделение отменено")
                else:
                    x1, y1, x2, y2 = region_coords
                    last_region = {
                        "top": y1,
                        "left": x1,
                        "width": x2 - x1,
                        "height": y2 - y1,
                    }
                    process_region(last_region, sct)

                select_pressed = False
                repeat_pressed = mouse.is_pressed(REPEAT_BUTTON)

            elif repeat_pressed and not prev_repeat:
                if last_region is None:
                    print("⚠️ Область ещё не задана — сначала нажми кнопку выделения")
                else:
                    process_region(last_region, sct)

            prev_select = select_pressed
            prev_repeat = repeat_pressed
            time.sleep(0.03)

    except KeyboardInterrupt:
        print("\n🛑 Остановлено пользователем")
    finally:
        stop_speaking()
        sct.close()
        pygame.mixer.quit()


if __name__ == "__main__":
    main()
