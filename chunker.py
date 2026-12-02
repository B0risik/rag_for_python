import os
import re
import json

PROCESSED_DIR = "data/processed"
OUTPUT_FILE = "data/chunks.json"

# Максимальный размер чанка в символах для baseline
CHUNK_SIZE = 800 
CHUNK_OVERLAP = 150

def extract_sections(text):
    """Разбивает текст на секции по заголовкам (например, '9.2. Области видимости')"""
    # Заголовок: начинается с цифры, содержит точку, пробел и хотя бы 3 буквы
    # (?<!>>>) гарантирует, что это не строка из кода
    header_pattern = re.compile(r"^(?<!>>>)(\d+(\.\d+)*\.?\s+[А-Яа-яA-Za-z][^\n]{2,})$", re.MULTILINE)
    
    sections = []
    last_pos = 0
    current_header = "Введение"
    
    for match in header_pattern.finditer(text):
        if match.start() > last_pos:
            section_text = text[last_pos:match.start()].strip()
            if section_text:
                sections.append({"header": current_header, "text": section_text})
        
        current_header = match.group(1).strip()
        last_pos = match.start()
        
    if last_pos < len(text):
        sections.append({"header": current_header, "text": text[last_pos:].strip()})
        
    return sections

def chunk_text(text, header, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Режет текст на чанки с перекрытием (overlap)"""
    chunks = []
    
    # Чтобы не разрывать код, мы сначала делим текст по маркерам [CODE_END]
    # Это грубый, но рабочий способ сохранить код целым на базовом этапе.
    parts = re.split(r'(\[CODE_START\].*?\[CODE_END\])', text, flags=re.DOTALL)
    
    current_chunk = ""
    
    for part in parts:
        if not part.strip():
            continue
            
        # Если добавление части превышает размер чанка, сохраняем текущий
        if len(current_chunk) + len(part) > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            # Оставляем кусочек предыдущего текста для перекрытия (overlap)
            current_chunk = current_chunk[-overlap:] + "\n" + part
        else:
            current_chunk += "\n" + part
            
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
        
    # Формируем финальный вид чанка: Заголовок + Текст
    formatted_chunks = []
    for chunk in chunks:
        # Работа над метаданными: добавляем заголовок прямо в текст чанка
        enriched_text = f"Раздел: {header}\n\n{chunk}"
        formatted_chunks.append(enriched_text)
        
    return formatted_chunks

def main():
    all_chunks = []
    
    for filename in os.listdir(PROCESSED_DIR):
        if not filename.endswith(".txt"):
            continue
            
        file_path = os.path.join(PROCESSED_DIR, filename)
        print(f"Чанкинг файла: {filename}")
        
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
            
        sections = extract_sections(text)
        
        for sec in sections:
            chunks = chunk_text(sec["text"], sec["header"])
            for c in chunks:
                all_chunks.append({
                    "source": filename,
                    "header": sec["header"],
                    "text": c
                })
                
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
        
    print(f"Всего создано чанков: {len(all_chunks)}")
    print(f"Сохранено в: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()