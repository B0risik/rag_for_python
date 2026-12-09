import os
from bs4 import BeautifulSoup
from docutils.core import publish_string

DATA_DIR = "data"
OUTPUT_DIR = "data/processed"

def format_html_to_text(soup, is_rst=False):
    """Вспомогательная функция для правильного извлечения текста из HTML."""
    
    # Если это RST (PEP 8), мы ищем заголовки в тегах h1, h2, h3 и заменяем их на спец-маркеры
    if is_rst:
        for h_tag in soup.find_all(['h1', 'h2', 'h3', 'h4']):
            header_text = h_tag.get_text().strip()
            # Заменяем тег заголовка на строку с маркером '### '
            h_tag.replace_with(f"\n### {header_text}\n")

    # 1. Обрабатываем блоки кода
    for pre in soup.find_all("pre"):
        code_text = pre.get_text()
        pre.replace_with(f"\n[CODE_START]\n{code_text}\n[CODE_END]\n")

    # 2. Обрабатываем блочные элементы
    for block in soup.find_all(["p", "div", "li", "tr"]): # Убрали h1-h6, так как для RST мы их уже обработали
        block.insert_before("\n")
        block.insert_after("\n")
        
    # 3. Извлекаем текст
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
    
    # Отключаем вывод системных ошибок docutils (ERROR/3, WARNING/2)
    html_output = publish_string(rst_content, writer_name="html", settings_overrides={'report_level': 5})
    soup = BeautifulSoup(html_output, "html.parser")
    
    # Передаем is_rst=True, чтобы сработала логика с h1-h4
    return format_html_to_text(soup, is_rst=True)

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