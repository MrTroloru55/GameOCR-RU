import mss
import cv2
import numpy as np
import easyocr
import time
import os
from difflib import SequenceMatcher
from collections import deque
import re

# --- НАСТРОЙКИ ---
MODEL_DIR = os.path.join(os.path.dirname(__file__), "ocr_models")
os.makedirs(MODEL_DIR, exist_ok=True)

LANGUAGES = ['en']
# Возвращаем ROI, который идеально работал с "Narrator" и "Rebecca"
ROI = [512, 1180, 1536, 220] 
CONFIDENCE_THRESHOLD = 0.5
SCAN_INTERVAL = 0.8
UPSCALE = 2.0  # Возвращаем 2.0, 3.0 дает артефакты

# Настройки дедупликации
CACHE_SIZE = 5
SIMILARITY_THRESHOLD = 0.85
PREFIX_THRESHOLD = 0.60

print("🔄 Инициализация EasyOCR...")
reader = easyocr.Reader(LANGUAGES, gpu=True, model_storage_directory=MODEL_DIR)
print("✅ EasyOCR готов!")

def clean_ocr_text(text):
    """
    Финальная умная очистка артефактов OCR.
    """
    # 1. Исправляем кавычки внутри слов на апострофы (don"t -> don't, What"s -> What's)
    text = re.sub(r'(\w)"(\w)', r"\1'\2", text)

    # 2. Заменяем визуальные артефакты на I
    text = text.replace('|', 'I')
    text = re.sub(r'(?<!\S)!(?!\S)', 'I', text)  # Одиночный ! -> I
    text = re.sub(r'(?<!\S)/(?!\S)', 'I', text)  # Одиночный / -> I

    # 3. Подстраховка от @ (если blocklist не сработал). @ почти всегда означает 'o'
    text = text.replace('@', 'o')

    # 4. Цифра 1 -> I (только если это явно местоимение в конце/середине предложения)
    text = text.replace(' 1?', ' I?').replace(' 1.', ' I.').replace(' 1,', ' I,').replace(' 1 ', ' I ')

    # 5. Одиночная i -> I (местоимение "я")
    text = re.sub(r'\bi\b', 'I', text)

    # 6. Разлепляем слипшиеся слова после I (Ithink -> I think)
    # {2,} означает, что после I должно идти минимум 2 буквы, чтобы не ломать If, In, Is, It
    text = re.sub(r'\bI([a-zA-Z]{2,})', r'I \1', text)
    
    # 7. Склеиваем обратно частые ложные разрывы
    text = re.sub(r'\bI f\b', 'If', text)
    text = re.sub(r'\bI n\b', 'In', text)
    text = re.sub(r'\bI s\b', 'Is', text)
    text = re.sub(r'\bI t\b', 'It', text)

    # 8. Исправляем l на ! в конце слов (shopl -> shop!, fuckl -> fuck!)
    text = re.sub(r'(?<!l)l(?=\s|$)', '!', text)

    # 9. Базовые исправления частых ошибок без апострофа
    text = text.replace("couldnt", "couldn't")
    text = text.replace("didnt", "didn't")
    text = text.replace("dont", "don't")
    text = text.replace("cant", "can't")
    text = text.replace("wont", "won't")

    # 10. Убираем лишние пробелы и мусор
    text = re.sub(r'\s+', ' ', text).strip()

    return text

def normalize_text(text):
    """Приводит текст к единому виду для сравнения."""
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    text = text.rstrip('.,;:!?')
    return text

def is_duplicate(new_text, cache):
    """Проверяет, является ли new_text дубликатом или отрывочной версией."""
    normalized_new = normalize_text(new_text)
    
    for cached_text in cache:
        normalized_cached = normalize_text(cached_text)
        
        # Полное нечёткое совпадение
        similarity = SequenceMatcher(None, normalized_new, normalized_cached).ratio()
        if similarity >= SIMILARITY_THRESHOLD:
            return True
        
        # Проверка на "отрывочную фразу"
        if normalized_new.startswith(normalized_cached) or normalized_cached.startswith(normalized_new):
            shorter = min(len(normalized_new), len(normalized_cached))
            longer = max(len(normalized_new), len(normalized_cached))
            if longer > 0 and (shorter / longer) >= PREFIX_THRESHOLD:
                return True
    
    return False

def organize_text(results, scale=1.0):
    """Склеивает разрозненные блоки OCR в читаемые строки."""
    blocks = []
    for bbox, text, prob in results:
        if prob < CONFIDENCE_THRESHOLD or not text.strip():
            continue
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        blocks.append({
            "text": text.strip(),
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

def process_screen():
    with mss.MSS() as sct:
        region = {"top": ROI[1], "left": ROI[0], "width": ROI[2], "height": ROI[3]}
        last_text = ""
        recent_texts = deque(maxlen=CACHE_SIZE)
        
        print(f"\n🎯 Область: {region}")
        print(f"🧠 Дедупликация: кэш={CACHE_SIZE}, полное совпадение={SIMILARITY_THRESHOLD*100:.0f}%, отрывок={PREFIX_THRESHOLD*100:.0f}%")
        print("Ctrl+C для остановки.\n")
        
        try:
            while True:
                img = np.array(sct.grab(region))
                # Просто конвертируем в оттенки серого. БЕЗ бинаризации и контраста!
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                # Просто увеличиваем для лучшей читаемости мелких букв
                img_big = cv2.resize(img, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)

                results = reader.readtext(img_big, detail=1, blocklist='@')
                raw_text = organize_text(results, scale=UPSCALE)
                
                # Умная очистка
                full_text = clean_ocr_text(raw_text) if raw_text else ""

                if full_text and full_text != last_text:
                    if not is_duplicate(full_text, recent_texts):
                        print(f"[{time.strftime('%H:%M:%S')}] 📝")
                        print(full_text)
                        print("-" * 40)
                        recent_texts.append(full_text)
                    
                    last_text = full_text
                elif not full_text:
                    last_text = ""

                time.sleep(SCAN_INTERVAL)
        except KeyboardInterrupt:
            print("\n🛑 Остановлено.")

if __name__ == "__main__":
    process_screen()