import os
import re
import json

PROCESSED_DIR = "data/processed"
OUTPUT_FILE = "data/chunks.json"

# Максимальный размер чанка в символах для baseline
CHUNK_SIZE = 800 
CHUNK_OVERLAP = 150

def extract_sections(text):
    """Разбивает текст на секции по заголовкам."""
    # Паттерн 1: Обычные заголовки с цифрами (для Python Tutorial)
    header_pattern = re.compile(r"^(\d+(\.\d+)*\.?\s+[А-Яа-яA-Za-z][^\n]{2,})$", re.MULTILINE)
    
    # Паттерн 2: Заголовки из RST ( маркер '### ')
    rst_header_pattern = re.compile(r"^###\s+(.+)$", re.MULTILINE)
    
    sections = []
    
    # Так как регулярки разные, сделаем хитрый трюк: сначала найдем все совпадения в тексте, сохраним их позиции.
    
    matches = []
    for m in header_pattern.finditer(text):
        matches.append((m.start(), m.group(1).strip()))
    for m in rst_header_pattern.finditer(text):
        matches.append((m.start(), m.group(1).strip()))
        
    # Сортируем по позиции в тексте
    matches.sort(key=lambda x: x[0])
    
    last_pos = 0
    current_header = "Введение"
    
    for pos, header in matches:
        if pos > last_pos:
            section_text = text[last_pos:pos].strip()
            if section_text:
                # Убираем маркер '### ', если он попал в текст
                section_text = re.sub(r"^###\s+.*$", "", section_text, flags=re.MULTILINE).strip()
                if section_text:
                    sections.append({"header": current_header, "text": section_text})
        
        current_header = header
        last_pos = pos

    if last_pos < len(text):
        section_text = text[last_pos:].strip()
        section_text = re.sub(r"^###\s+.*$", "", section_text, flags=re.MULTILINE).strip()
        if section_text:
            sections.append({"header": current_header, "text": section_text})
        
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