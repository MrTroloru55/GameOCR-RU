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

# Доступные голоса Silero v5_ru: baya, kseniya, aidar, xenia, eugene
SILERO_SPEAKER = "baya"
SILERO_SAMPLE_RATE = 48000  # 8000, 24000 или 48000

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SILERO_DIR, exist_ok=True)

LANGUAGES = ["ru"]
CONFIDENCE_THRESHOLD = 0.45
SHORT_WORD_CONFIDENCE = 0.70
UPSCALE = 2.0
USE_GPU = torch.cuda.is_available()

# Предобработка изображения: "auto", "gray", "clahe", "invert"
PREPROCESS_MODE = "clahe"

# Кнопки мыши: "left", "right", "middle", "x", "x2"
REPEAT_BUTTON = "x"
SELECT_BUTTON = "x2"

# --- Инициализация EasyOCR ---
print("🔄 Инициализация EasyOCR (ru)...")
reader = easyocr.Reader(LANGUAGES, gpu=USE_GPU, model_storage_directory=MODEL_DIR)
print("✅ EasyOCR готов!")

# --- Инициализация аудио ---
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

available_speakers = getattr(silero_model, "speakers", None)
if available_speakers:
    print(f"🎙️ Доступные голоса Silero: {', '.join(available_speakers)}")
print(f"✅ Silero TTS готов на устройстве: {silero_device}")


def _synth_wav_bytes(text: str) -> bytes:
    """Синтезирует WAV-байты в памяти через Silero TTS."""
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
    """Смягчает типичные ошибки OCR в пунктуации перед синтезом речи."""
    cleaned = text.replace(";", ",")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.!?:])", r"\1", cleaned)
    cleaned = re.sub(r"([,.!?:])([А-Яа-яЁёA-Za-z])", r"\1 \2", cleaned)
    return cleaned.strip()


def _split_for_tts(text: str) -> list[str]:
    """Делит текст записки на фрагменты для быстрого старта озвучки."""
    normalized = _normalize_text_for_tts(text)
    if not normalized:
        return []
    parts = re.split(r"(?<=[.!?…])\s+", normalized)
    chunks = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part or not re.search(r"[А-Яа-яЁёA-Za-z0-9]", part):
            continue
        if len(current) + len(part) + 1 <= 260:
            current = f"{current} {part}".strip()
        else:
            if current:
                chunks.append(current)
            current = part
    if current:
        chunks.append(current)
    return chunks or [normalized]


def stop_speaking():
    """Останавливает текущую озвучку."""
    _stop_flag.set()
    try:
        pygame.mixer.music.stop()
    except Exception:
        pass


def speak_ru(text: str):
    """Озвучивает русский текст через Silero TTS в фоновом потоке."""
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
                        wav_bytes = None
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
        if float(np.mean(enhanced)) > 165:
            processed = cv2.bitwise_not(enhanced)
        else:
            processed = enhanced

    return cv2.resize(
        processed, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC
    )


def select_region():
    """Открывает полноэкранное оверлейное окно для выделения области."""
    with mss.MSS() as sct:
        monitor = sct.monitors[1]
        screenshot = sct.grab(monitor)

    screen_width, screen_height = screenshot.size

    root = tk.Tk()
    root.title("Выдели область записки")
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


def capture_and_speak(region, sct):
    """Делает снимок области, распознаёт русский текст и озвучивает."""
    print()

    raw_grab = np.array(sct.grab(region))
    bgr_img = cv2.cvtColor(raw_grab, cv2.COLOR_BGRA2BGR)
    ocr_img = preprocess_for_ocr(bgr_img)

    results = reader.readtext(ocr_img, detail=1)
    raw_text = organize_text(results, scale=UPSCALE)
    final_text = clean_ru_text(raw_text) if raw_text else ""

    if not final_text:
        print("❌ Текст не найден в выделенной области")
        return

    print(f"📖 RU: {final_text}")
    print("🔊 Озвучка (Silero)...")
    speak_ru(final_text)
    print("-" * 40)


def main():
    print("\n" + "=" * 50)
    print("📜 OCR-озвучка записок (RU / Silero TTS)")
    print("=" * 50)
    print(f"🖱️  {SELECT_BUTTON.upper()} — выделить область и озвучить")
    print(f"🖱️  {REPEAT_BUTTON.upper()} — повторить захват последней области")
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
                    capture_and_speak(last_region, sct)

                select_pressed = False
                repeat_pressed = mouse.is_pressed(REPEAT_BUTTON)

            elif repeat_pressed and not prev_repeat:
                if last_region is None:
                    print("⚠️ Область ещё не задана — сначала нажми кнопку выделения")
                else:
                    capture_and_speak(last_region, sct)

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