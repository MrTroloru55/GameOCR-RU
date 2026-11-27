import mss
import cv2
import numpy as np
import easyocr
import time
import os
import re
import requests
import keyboard

# --- НАСТРОЙКИ ---
MODEL_DIR = os.path.join(os.path.dirname(__file__), "ocr_models")
os.makedirs(MODEL_DIR, exist_ok=True)

LANGUAGES = ['en']
ROI = [0, 0, 1920, 1080]
CONFIDENCE_THRESHOLD = 0.5
SHORT_WORD_CONFIDENCE = 0.72
UPSCALE = 2.0

# MyMemory API
MYMEMORY_URL = "https://api.mymemory.translated.net/get"
MYMEMORY_LANGPAIR = "en|ru"

# Клавиши
CAPTURE_KEY = 'f9'
EXIT_KEY = 'esc'

# Частые слова с восклицательным знаком
EXCLAMATION_WORDS = {
    "fuck", "shit", "stop", "help", "hey", "run", "look", "listen",
    "wait", "no", "yes", "damn", "hell", "careful", "watch"
}

print("🔄 Инициализация EasyOCR...")
reader = easyocr.Reader(LANGUAGES, gpu=True, model_storage_directory=MODEL_DIR)
print("✅ EasyOCR готов!")

# Проверка MyMemory API
print("🔄 Проверка MyMemory API...")
try:
    test_response = requests.get(
        MYMEMORY_URL,
        params={"q": "Hello", "langpair": MYMEMORY_LANGPAIR},
        timeout=5
    )
    if test_response.status_code == 200:
        print("✅ MyMemory API готов!")
    else:
        print(f"⚠️ MyMemory вернул статус {test_response.status_code}")
except Exception as e:
    print(f"⚠️ Ошибка подключения к MyMemory: {e}")

def clean_ocr_text(text):
    """Финальная умная очистка артефактов OCR."""
    # 1. Исправляем кавычки внутри слов на апострофы
    text = re.sub(r'(\w)"(\w)', r"\1'\2", text)
    
    # 2. Заменяем визуальные артефакты на I
    text = text.replace('|', 'I')
    text = re.sub(r'(?<!\S)!(?!\S)', 'I', text)
    text = re.sub(r'(?<!\S)/(?!\S)', 'I', text)
    
    # 3. Подстраховка от @
    text = text.replace('@', 'o')
    
    # 4. Цифра 1 -> I (местоимение)
    text = re.sub(r'(?<=\s)1(?=[.,!?\s]|$)', 'I', text)
    
    # 5. Одиночная i -> I
    text = re.sub(r'\bi\b', 'I', text)
    
    # 6. Разлепляем слипшиеся слова после I
    text = re.sub(r'\bI([a-zA-Z]{2,})', r'I \1', text)
    
    # 7. Склеиваем обратно частые ложные разрывы
    text = re.sub(r'\bI f\b', 'If', text)
    text = re.sub(r'\bI n\b', 'In', text)
    text = re.sub(r'\bI s\b', 'Is', text)
    text = re.sub(r'\bI t\b', 'It', text)
    
    # 8. Случайная заглавная буква в конце слова
    text = re.sub(
        r'\b([a-z]{1,})([A-Z])\b',
        lambda m: m.group(1) + m.group(2).lower(),
        text
    )
    
    # 9. Исправляем 'l' в конце известных слов на '!'
    def fix_trailing_l(match):
        word = match.group(1)
        if word.lower() in EXCLAMATION_WORDS:
            return f"{word}!"
        return match.group(0)
    text = re.sub(r'\b([A-Za-z]{2,})l(?=\s|$|[.,;?])', fix_trailing_l, text)
    
    # 10. Частые сокращения без апострофа
    text = re.sub(r'\bcouldnt\b', "couldn't", text, flags=re.IGNORECASE)
    text = re.sub(r'\bdidnt\b', "didn't", text, flags=re.IGNORECASE)
    text = re.sub(r'\bdont\b', "don't", text, flags=re.IGNORECASE)
    text = re.sub(r'\bcant\b', "can't", text, flags=re.IGNORECASE)
    text = re.sub(r'\bwont\b', "won't", text, flags=re.IGNORECASE)
    
    # 11. Лишние пробелы перед знаками препинания
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\s*\n\s*', '\n', text).strip()
    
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

def translate_via_mymemory(text):
    """Переводит текст через MyMemory API."""
    try:
        response = requests.get(
            MYMEMORY_URL,
            params={
                "q": text,
                "langpair": MYMEMORY_LANGPAIR
            },
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            if data["responseStatus"] == 200:
                return data["responseData"]["translatedText"]
            else:
                return f"[Ошибка API: {data.get('responseDetails', 'Неизвестно')}]"
        else:
            return f"[Ошибка HTTP: {response.status_code}]"
    except requests.exceptions.Timeout:
        return "[Таймаут перевода]"
    except Exception as e:
        return f"[Ошибка: {str(e)}]"

def capture_and_translate():
    """Делает снимок экрана, распознаёт текст и переводит."""
    print("\n📸 Захват экрана...")
    
    with mss.MSS() as sct:
        region = {"top": ROI[1], "left": ROI[0], "width": ROI[2], "height": ROI[3]}
        
        # Захват экрана
        img = np.array(sct.grab(region))
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_big = cv2.resize(img, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
        
        # Распознавание текста
        results = reader.readtext(img_big, detail=1, blocklist='@')
        raw_text = organize_text(results, scale=UPSCALE)
        full_text = clean_ocr_text(raw_text) if raw_text else ""
        
        if not full_text:
            print("❌ Текст не найден")
            return
        
        # Вывод оригинала
        print(f"\n[{time.strftime('%H:%M:%S')}] 📝 Оригинал:")
        print(full_text)
        
        # Перевод через MyMemory
        print("🔄 Перевод...")
        translation = translate_via_mymemory(full_text)
        print(f"🌐 Перевод: {translation}")
        print("-" * 40)

def main():
    print(f"\n🎯 Область захвата: {ROI}")
    print(f"⌨️  Нажми {CAPTURE_KEY.upper()} для захвата и перевода")
    print(f"⌨️  Нажми {EXIT_KEY.upper()} для выхода")
    print("Ожидание нажатия клавиши...\n")
    
    try:
        while True:
            if keyboard.is_pressed(CAPTURE_KEY):
                capture_and_translate()
                time.sleep(1)
            
            if keyboard.is_pressed(EXIT_KEY):
                print("\n🛑 Выход по нажатию Esc")
                break
            
            time.sleep(0.1)
            
    except KeyboardInterrupt:
        print("\n🛑 Остановлено пользователем")

if __name__ == "__main__":
    main()