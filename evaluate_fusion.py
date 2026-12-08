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

def reciprocal_rank_fusion(dense_results, bm25_results, k=60):
    """
    Объединяет результаты двух поисковиков.
    dense_results: список метаданных из ChromaDB
    bm25_results: список индексов из BM25
    k: константа сглаживания (обычно 60)
    """
    scores = {}
    
    for rank, meta in enumerate(dense_results):
        # Используем заголовок как уникальный идентификатор
        doc_id = meta['header'] 
        # Формула RRF: 1 / (rank + k). rank начинается с 1
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank + 1 + k)
        
    # Нам нужны заголовки чанков по их индексам, поэтому передадим chunks
    for rank, idx in enumerate(bm25_results):
        doc_id = chunks[idx]['header']
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank + 1 + k)
        
    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, score in sorted_docs[:3]]

def main():
    global chunks # Делаем глобальным, чтобы использовать в RRF функции
    with open(GOLDEN_SET, "r", encoding="utf-8") as f:
        golden = json.load(f)
        
    with open("data/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
        
    model = get_model()
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection("python_docs")
    
    bm25 = BM25Okapi([c["text"].lower().split() for c in chunks])
    
    hits = 0
    total = len(golden)
    
    print(f"Оценка Fusion (RRF) на {total} вопросах (Recall@3)...\n")
    
    for item in golden:
        query_text = f"query: {item['question']}"
        query_emb = list(model.embed([query_text]))[0].tolist()
        # Берем топ-20 для слияния (чтобы было из чего выбирать)
        dense_res = collection.query(query_embeddings=[query_emb], n_results=20)
        dense_metas = dense_res['metadatas'][0]
        
        # 2. BM25
        tokenized_query = item['question'].lower().split()
        # Берем топ-20 для слияния
        bm25_top_indices = bm25.get_top_n(tokenized_query, range(len(chunks)), n=20)
        
        # 3. Fusion
        final_top3_headers = reciprocal_rank_fusion(dense_metas, bm25_top_indices)
        
        # 4. Проверка (только на итоговых 3!)
        found = False
        expected_prefix = item['expected_header'][:4].lower()
        
        for header in final_top3_headers:
            if expected_prefix in header.lower():
                found = True
                break
                
        if found:
            hits += 1
            print(f"[OK] {item['id']}: {item['question']}")
        else:
            print(f"[FAIL] {item['id']}: {item['question']} (Ожидался: {item['expected_header']})")
            print(f"       Итоговый топ-3: {final_top3_headers}")
            
    recall = hits / total * 100
    print(f"\nИтог Fusion RRF: Recall@3 = {hits}/{total} ({recall:.1f}%)")

if __name__ == "__main__":
    main()