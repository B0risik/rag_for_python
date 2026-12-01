import os
from bs4 import BeautifulSoup
from docutils.core import publish_string

DATA_DIR = "data"
OUTPUT_DIR = "data/processed"

def format_html_to_text(soup):
    """Вспомогательная функция для правильного извлечения текста из HTML."""
    
    # 1. Обрабатываем блоки кода
    for pre in soup.find_all("pre"):
        code_text = pre.get_text()
        pre.replace_with(f"\n[CODE_START]\n{code_text}\n[CODE_END]\n")

    # 2. Обрабатываем блочные элементы: добавляем перенос строки ДО и ПОСЛЕ них
    # Это избавит от необходимости использовать separator="\n" для всего текста
    for block in soup.find_all(["p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr"]):
        block.insert_before("\n")
        block.insert_after("\n")
        
    # 3. Извлекаем текст БЕЗ жесткого разделителя.
    # Теперь инлайн-теги (code, span) склеятся правильно.
    text = soup.get_text(separator="")
    
    # 4. Чистим лишние пробелы и пустые строки
    lines = [line.strip() for line in text.splitlines()]
    clean_lines = []
    for line in lines:
        if line == "" and clean_lines and clean_lines[-1] == "":
            continue
        clean_lines.append(line)
        
    return "\n".join(clean_lines).strip()

def parse_html(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")
    
    main_content = soup.find("div", role="main")
    if not main_content:
        return ""
        
    for nav in main_content.find_all(["div", "a"], class_=["related", "sphinxsidebar", "headerlink"]):
        nav.decompose()
        
    return format_html_to_text(main_content)

def parse_rst(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        rst_content = f.read()
    
    html_output = publish_string(rst_content, writer_name="html")
    soup = BeautifulSoup(html_output, "html.parser")
    
    return format_html_to_text(soup)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    for filename in os.listdir(DATA_DIR):
        file_path = os.path.join(DATA_DIR, filename)
        
        if not os.path.isfile(file_path):
            continue
            
        print(f"Обработка: {filename}...")
        
        if filename.endswith(".html"):
            clean_text = parse_html(file_path)
        elif filename.endswith(".rst"):
            clean_text = parse_rst(file_path)
        else:
            continue
            
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join(OUTPUT_DIR, f"{base_name}.txt")
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(clean_text)
            
        print(f"  -> Сохранено: {output_path}")

if __name__ == "__main__":
    main()