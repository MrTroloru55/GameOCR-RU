import mss
import cv2
import numpy as np
import easyocr
import time
import os
import re
import requests
"""import keyboard"""
import mouse
import tkinter as tk
from PIL import Image, ImageTk
import ctypes
from symspellpy import SymSpell, Verbosity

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
os.makedirs(MODEL_DIR, exist_ok=True)

LANGUAGES = ['en']
CONFIDENCE_THRESHOLD = 0.5
SHORT_WORD_CONFIDENCE = 0.72
UPSCALE = 2.0

# --- НАСТРОЙКИ ПЕРЕВОДА ---
TRANSLATOR_PRIMARY = "mymemory"  # "mymemory" или "google"

# MyMemory API
MYMEMORY_URL = "https://api.mymemory.translated.net/get"
MYMEMORY_LANGPAIR = "en|ru"
MYMEMORY_EMAIL = "famitry63@gmail.com"  # Укажи свой email для повышения лимита запросов (или оставь пустым)

# Google Translate (резервный бесплатный эндпоинт)
GOOGLE_TRANSLATE_URL = "https://translate.googleapis.com/translate_a/single"
SOURCE_LANG = "en"
TARGET_LANG = "ru"

# Предобработка изображения: "auto", "gray", "clahe", "invert"
PREPROCESS_MODE = "auto"

# Клавиши
"""REPEAT_KEY = 'f8'
SELECT_KEY = 'f9'
EXIT_KEY = 'esc'"""
REPEAT_BUTTON = 'x'       # повтор последней области
SELECT_BUTTON = 'x2'      # выделить новую область

# Частые слова с восклицательным знаком
EXCLAMATION_WORDS = {
    "fuck", "shit", "stop", "help", "hey", "run", "look", "listen",
    "wait", "no", "yes", "damn", "hell", "careful", "watch"
}

# --- Инициализация EasyOCR ---
print("🔄 Инициализация EasyOCR...")
reader = easyocr.Reader(LANGUAGES, gpu=True, model_storage_directory=MODEL_DIR)
print("✅ EasyOCR готов!")

# --- Инициализация Symspellpy (корректор опечаток) ---
print("🔄 Инициализация корректора опечаток (symspellpy)...")
sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
try:
    import symspellpy
    dictionary_path = os.path.join(
        os.path.dirname(symspellpy.__file__), 
        "frequency_dictionary_en_82_765.txt"
    )
    sym_spell.load_dictionary(dictionary_path, term_index=0, count_index=1)
    print("✅ Словарь symspellpy загружен!")
except Exception as e:
    print(f"⚠️ Ошибка загрузки словаря symspellpy: {e}")
    print("💡 Коррекция опечаток будет отключена")
    sym_spell = None

# Проверка MyMemory API
print("🔄 Проверка MyMemory API...")
try:
    test_response = requests.get(
        MYMEMORY_URL,
        params={"q": "Hello", "langpair": MYMEMORY_LANGPAIR},
        timeout=5
    )
    if test_response.status_code == 200:
        data = test_response.json()
        if data.get("responseStatus") == 200:
            print("✅ MyMemory API готов!")
        else:
            print(f"⚠️ MyMemory вернул ошибку: {data.get('responseDetails')}")
    else:
        print(f"⚠️ MyMemory вернул статус {test_response.status_code}")
except Exception as e:
    print(f"⚠️ Ошибка подключения к MyMemory: {e}")


def spell_correct(text):
    """
    Исправляет опечатки через symspellpy.
    Работает с целой фразой через lookup_compound.
    """
    if sym_spell is None:
        return text
    
    suggestions = sym_spell.lookup_compound(text, max_edit_distance=2)
    if suggestions:
        return suggestions[0].term
    return text


def clean_ocr_text(text):
    """Финальная умная очистка артефактов OCR + коррекция опечаток."""
    
    # === ЭТАП 1: Замена символов-артефактов внутри слов ===
    
    # Цифра 0 внутри слов → буква o (g0 → go, t0 → to, w0rk → work)
    text = re.sub(r'(?<=[a-zA-Z])0(?=[a-zA-Z])', 'o', text)
    
    # Цифра 1 внутри слов → буква i или l (по контексту сложно, оставим как есть)
    # Но одиночная 1 между пробелами → I
    text = re.sub(r'(?<=\s)1(?=\s|[.,!?\s]|$)', 'I', text)
    
    # $ внутри слов → апостроф (It'$ → It's, don'$ → don't)
    text = re.sub(r'(\w)\$(\w)', r"\1'\2", text)
    
    # & между словами → and (более безопасно, чем 'a')
    text = re.sub(r'\s*&\s*', ' and ', text)
    # Но если & стоит перед словом без пробела — тоже and
    text = text.replace('&', 'and')
    
    # Кавычки внутри слов → апострофы (don"t → don't)
    text = re.sub(r'(\w)"(\w)', r"\1'\2", text)
    
    # === ЭТАП 2: Визуальные артефакты на I ===
    text = text.replace('|', 'I')
    text = re.sub(r'(?<!\S)!(?!\S)', 'I', text)  # Одиночный ! → I
    text = re.sub(r'(?<!\S)/(?!\S)', 'I', text)  # Одиночный / → I
    text = text.replace('@', 'o')  # Подстраховка
    
    # Одиночная i → I (местоимение "я")
    text = re.sub(r'\bi\b', 'I', text)
    
    # === ЭТАП 3: Разлепление/склеивание слов ===
    # Разлепляем слипшиеся слова после I (Ithink → I think)
    text = re.sub(r'\bI([a-zA-Z]{2,})', r'I \1', text)
    
    # Склеиваем обратно частые ложные разрывы
    text = re.sub(r'\bI f\b', 'If', text)
    text = re.sub(r'\bI n\b', 'In', text)
    text = re.sub(r'\bI s\b', 'Is', text)
    text = re.sub(r'\bI t\b', 'It', text)
    
    # === ЭТАП 4: Случайная заглавная в конце слова ===
    text = re.sub(
        r'\b([a-z]{1,})([A-Z])\b',
        lambda m: m.group(1) + m.group(2).lower(),
        text
    )
    
    # === ЭТАП 5: 'l' в конце известных слов → '!' ===
    def fix_trailing_l(match):
        word = match.group(1)
        if word.lower() in EXCLAMATION_WORDS:
            return f"{word}!"
        return match.group(0)
    text = re.sub(r'\b([A-Za-z]{2,})l(?=\s|$|[.,;?])', fix_trailing_l, text)
    
    # === ЭТАП 6: Частые сокращения без апострофа ===
    text = re.sub(r'\bcouldnt\b', "couldn't", text, flags=re.IGNORECASE)
    text = re.sub(r'\bdidnt\b', "didn't", text, flags=re.IGNORECASE)
    text = re.sub(r'\bdont\b', "don't", text, flags=re.IGNORECASE)
    text = re.sub(r'\bcant\b', "can't", text, flags=re.IGNORECASE)
    text = re.sub(r'\bwont\b', "won't", text, flags=re.IGNORECASE)
    text = re.sub(r'\bim\b', "I'm", text, flags=re.IGNORECASE)
    text = re.sub(r'\bits\b', "it's", text, flags=re.IGNORECASE)
    
    # === ЭТАП 7: Лишние пробелы ===
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\s*\n\s*', ' ', text).strip()  # Переносы → пробелы для корректора
    
    # === ЭТАП 8: Коррекция опечаток через symspellpy ===
    text = spell_correct(text)
    
    return text


def organize_text(results, scale=1.0):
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
        if joined and len(joined.split()) == 1 and len(joined) <= 2:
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
    else:  # "auto"
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        # Если область в среднем светлая, инвертируем для выделения тёмного текста
        if float(np.mean(enhanced)) > 165:
            processed = cv2.bitwise_not(enhanced)
        else:
            processed = enhanced

    upscaled = cv2.resize(
        processed, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC
    )
    return upscaled


def translate_via_mymemory(text):
    """Переводит текст через MyMemory API. Выбрасывает исключение при ошибке."""
    params = {
        "q": text,
        "langpair": MYMEMORY_LANGPAIR,
    }
    if MYMEMORY_EMAIL.strip():
        params["de"] = MYMEMORY_EMAIL.strip()

    response = requests.get(MYMEMORY_URL, params=params, timeout=8)
    response.raise_for_status()
    data = response.json()

    if data.get("responseStatus") != 200:
        raise RuntimeError(data.get("responseDetails", "Ошибка MyMemory API"))

    translated = data["responseData"]["translatedText"].strip()
    if not translated or "MYMEMORY WARNING" in translated.upper():
        raise RuntimeError("Превышен лимит MyMemory или пустой ответ")

    return translated


def translate_via_google(text):
    """Резервный перевод через публичный эндпоинт Google Translate."""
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

    # Ответ приходит списком фрагментов предложения: [[[translated_part, orig_part, ...], ...], ...]
    translated = "".join(part[0] for part in data[0] if part and part[0]).strip()
    if not translated:
        raise RuntimeError("Пустой ответ от Google Translate")

    return translated


def translate_text(text):
    """Переводит текст через основной провайдер с автоматическим откатом на резервный."""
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


def select_region():
    """Открывает окно поверх всех окон со скриншотом экрана для выделения области."""
    with mss.MSS() as sct:
        monitor = sct.monitors[1]
        screenshot = sct.grab(monitor)
        img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")

    screen_width, screen_height = img.size

    root = tk.Tk()
    root.title("Выдели область для перевода")
    root.attributes("-topmost", True)
    root.overrideredirect(True)
    root.geometry(f"{screen_width}x{screen_height}+0+0")
    root.attributes("-alpha", 0.5)

    canvas = tk.Canvas(root, width=screen_width, height=screen_height,
                       highlightthickness=0, cursor="cross")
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
            outline="#00FF00", width=2, dash=(5, 3)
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
        screen_width // 2, 40,
        text="Выдели мышкой область для перевода | Esc — отмена",
        fill="#00FF00", font=("Consolas", 14, "bold")
    )

    root.mainloop()
    return result[0]


def capture_and_translate(region, sct):
    """Делает снимок области, распознаёт текст и переводит."""
    print()

    raw_grab = np.array(sct.grab(region))
    bgr_img = cv2.cvtColor(raw_grab, cv2.COLOR_BGRA2BGR)
    ocr_img = preprocess_for_ocr(bgr_img)

    results = reader.readtext(ocr_img, detail=1, blocklist='@')
    raw_text = organize_text(results, scale=UPSCALE)
    full_text = clean_ocr_text(raw_text) if raw_text else ""

    if not full_text:
        print("❌ Текст не найден в выделенной области")
        return

    """print(f"📝 EN: {full_text}")""" #Вывод английский субтитров
    print("🔄 Перевод...")
    translation = translate_via_mymemory(full_text)
    print(f"🌐 RU: {translation}")
    print("-" * 40)


def main():
    print("\n" + "=" * 50)
    print("🎮 OCR-переводчик субтитров")
    print("=" * 50)
    print(f"🖱️  {SELECT_BUTTON.upper()} — выделить область мышкой и перевести")
    print(f"🖱️  {REPEAT_BUTTON.upper()} — повторить перевод последней области")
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
                    capture_and_translate(last_region, sct)

                select_pressed = False
                repeat_pressed = mouse.is_pressed(REPEAT_BUTTON)

            elif repeat_pressed and not prev_repeat:
                if last_region is None:
                    print("⚠️ Область ещё не задана — сначала нажми кнопку выделения")
                else:
                    capture_and_translate(last_region, sct)

            # Выход можно оставить на Esc (если import keyboard всё же нужен) или убрать
            prev_select = select_pressed
            prev_repeat = repeat_pressed
            time.sleep(0.03)
    except KeyboardInterrupt:
        print("\n🛑 Остановлено пользователем")
    finally:
        sct.close()


if __name__ == "__main__":
    main()