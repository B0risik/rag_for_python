import json
import re
import chromadb
from fastembed import TextEmbedding
from fastembed.common.model_description import PoolingType, ModelSource

DB_DIR = "data/chroma_db"
MODEL_NAME = "intfloat/multilingual-e5-small"
GOLDEN_SET = "eval/golden_set.json"

def get_model():
    supported = [m["model"] for m in TextEmbedding.list_supported_models()]
    if MODEL_NAME not in supported:
        TextEmbedding.add_custom_model(
            model=MODEL_NAME, pooling=PoolingType.MEAN, normalization=True,
            sources=ModelSource(hf="Xenova/multilingual-e5-small"), dim=384, model_file="onnx/model.onnx"
        )
    return TextEmbedding(model_name=MODEL_NAME)

def normalize_header(header):
    """Убирает лишние пробелы и приводит к нижнему регистру для честного сравнения."""
    if not header:
        return ""
    return re.sub(r'\s+', ' ', header.strip().lower())

def main():
    with open(GOLDEN_SET, "r", encoding="utf-8") as f:
        golden = json.load(f)
        
    model = get_model()
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection("python_docs")
    
    hits = 0
    total = len(golden)
    
    print(f"Оценка Baseline (Dense) на {total} вопросах (Recall@3 unique)...\n")
    
    for item in golden:
        query_text = f"query: {item['question']}"
        query_emb = list(model.embed([query_text]))[0].tolist()
        
        # 1. Получаем топ-20 чанков из ChromaDB (чтобы было из чего выбирать уникальные разделы)
        results = collection.query(query_embeddings=[query_emb], n_results=20)
        
        # 2. Формируем топ-3 УНИКАЛЬНЫХ заголовков
        unique_headers = []
        seen = set()
        for meta in results['metadatas'][0]:
            header = meta['header']
            norm_h = normalize_header(header)
            if norm_h not in seen:
                unique_headers.append(header)
                seen.add(norm_h)
            if len(unique_headers) == 3:
                break
                
        # 3. Проверка (нормализованное точное сравнение)
        expected_norm = normalize_header(item['expected_header'])
        found = False
        
        for header in unique_headers:
            if normalize_header(header) == expected_norm:
                found = True
                break
                
        if found:
            hits += 1
            print(f"[OK] {item['id']}: {item['question']}")
        else:
            print(f"[FAIL] {item['id']}: {item['question']} (Ожидался: {item['expected_header']})")
            print(f"       Итоговый топ-3 уникальных разделов: {unique_headers}")
            
    recall = hits / total * 100
    print(f"\nИтог Baseline (Dense): Recall@3 = {hits}/{total} ({recall:.1f}%)")

if __name__ == "__main__":
    main()