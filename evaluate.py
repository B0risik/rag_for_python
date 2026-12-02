import json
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

def main():
    with open(GOLDEN_SET, "r", encoding="utf-8") as f:
        golden = json.load(f)
        
    model = get_model()
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection("python_docs")
    
    hits = 0
    total = len(golden)
    
    print(f"Оценка на {total} вопросах (Recall@3)...\n")
    
    for item in golden:
        query_text = f"query: {item['question']}"
        query_emb = list(model.embed([query_text]))[0].tolist()
        
        results = collection.query(query_embeddings=[query_emb], n_results=3)
        
        # Проверяем, попал ли ожидаемый заголовок в топ-3 (по префиксу)
        found = False
        # Берем первые 4 символа (например, "9.2." или "4.9.")
        expected_prefix = item['expected_header'][:4].lower()
        
        for meta in results['metadatas'][0]:
            found_header = meta['header'].lower()
            # Если ожидаемый префикс есть в найденном заголовке — засчитываем
            if expected_prefix in found_header:
                found = True
                break
                
        if found:
            hits += 1
            print(f"{item['id']}: {item['question']}")
        else:
            print(f"{item['id']}: {item['question']} (Ожидался раздел: {item['expected_header']})")
            print(f"     Найдено: {[m['header'] for m in results['metadatas'][0]]}")
            
    recall = hits / total * 100
    print(f"\nИтог: Recall@3 = {hits}/{total} ({recall:.1f}%)")

if __name__ == "__main__":
    main()