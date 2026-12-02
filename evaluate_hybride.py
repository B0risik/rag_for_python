import json
import chromadb
from fastembed import TextEmbedding
from fastembed.common.model_description import PoolingType, ModelSource
from rank_bm25 import BM25Okapi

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
        
    # Загружаем чанки для BM25
    with open("data/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
        
    # Инициализируем BM25
    # Токенизация: разбиваем текст на слова в нижнем регистре
    tokenized_corpus = [c["text"].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    
    model = get_model()
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection("python_docs")
    
    hits = 0
    total = len(golden)
    
    print(f"Оценка Hybrid Search на {total} вопросах (Recall@3)...\n")
    
    for item in golden:
        # 1. Векторный поиск
        query_text = f"query: {item['question']}"
        query_emb = list(model.embed([query_text]))[0].tolist()
        dense_results = collection.query(query_embeddings=[query_emb], n_results=3)
        
        # 2. Поиск BM25
        tokenized_query = item['question'].lower().split()
        # Получаем индексы топ-3 чанков
        bm25_top_indices = bm25.get_top_n(tokenized_query, range(len(chunks)), n=3)
        
        # 3. Объединяем результаты (берем по 3 из каждого и ищем совпадения)
        found = False
        expected_prefix = item['expected_header'][:4].lower()
        
        # Проверяем результаты из ChromaDB
        for meta in dense_results['metadatas'][0]:
            if expected_prefix in meta['header'].lower():
                found = True
                break
                
        # Если не нашли в векторах, проверяем BM25
        if not found:
            for idx in bm25_top_indices:
                if expected_prefix in chunks[idx]['header'].lower():
                    found = True
                    break
                    
        if found:
            hits += 1
            print(f"{item['id']}: {item['question']}")
        else:
            print(f"{item['id']}: {item['question']}")
            
    recall = hits / total * 100
    print(f"\nИтог Hybrid (Dense + BM25): Recall@3 = {hits}/{total} ({recall:.1f}%)")

if __name__ == "__main__":
    main()