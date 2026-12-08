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

def reciprocal_rank_fusion(dense_ids, dense_headers, bm25_indices, chunks, k=60, top_k=3):
    """
    Объединяет результаты двух поисковиков с помощью RRF.
    Возвращает список из top_k уникальных ЗАГОЛОВКОВ разделов.
    """
    scores = {}
    doc_headers = {} # Словарь для связи ID чанка с его заголовком
    
    # 1. Обрабатываем результаты Dense (ChromaDB)
    for rank, (chunk_id, header) in enumerate(zip(dense_ids, dense_headers)):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rank + 1 + k)
        doc_headers[chunk_id] = header
        
    # 2. Обрабатываем результаты BM25 (индексы из chunks)
    for rank, idx in enumerate(bm25_indices):
        chunk_id = str(idx) 
        header = chunks[idx]['header']
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rank + 1 + k)
        doc_headers[chunk_id] = header
        
    # 3. Сортируем чанки по RRF-баллу
    sorted_chunks = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    final_headers = []
    seen_headers = set()
    
    for chunk_id, _ in sorted_chunks:
        header = doc_headers[chunk_id]
        if header not in seen_headers:
            final_headers.append(header)
            seen_headers.add(header)
        if len(final_headers) == top_k:
            break
            
    return final_headers

def main():
    with open(GOLDEN_SET, "r", encoding="utf-8") as f:
        golden = json.load(f)
        
    with open("data/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
        
    model = get_model()
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection("python_docs")
    
    # Создаем словарь для быстрого поиска заголовка по ID чанка
    # (На случай, если ID в базе не совпадают с индексами в chunks.json)
    chunk_header_map = {str(i): c["header"] for i, c in enumerate(chunks)}
    
    bm25 = BM25Okapi([c["text"].lower().split() for c in chunks])
    
    hits = 0
    total = len(golden)
    
    print(f"Оценка Fusion (RRF) на {total} вопросах (Recall@3)...\n")
    
    for item in golden:
        #Dense
        query_text = f"query: {item['question']}"
        query_emb = list(model.embed([query_text]))[0].tolist()
        dense_res = collection.query(query_embeddings=[query_emb], n_results=20)
        
        dense_ids = dense_res['ids'][0]
        dense_headers = [meta['header'] for meta in dense_res['metadatas'][0]]
        
        #  BM25
        tokenized_query = item['question'].lower().split()
        bm25_top_indices = bm25.get_top_n(tokenized_query, range(len(chunks)), n=20)
        
        # Fusion (получаем 3 уникальных заголовка)
        final_top3_headers = reciprocal_rank_fusion(
            dense_ids, dense_headers, bm25_top_indices, chunks
        )
        
        found = False
        expected = item['expected_header'].lower()
        
        for header in final_top3_headers:
            # Проверяем, что ожидаемый заголовок содержится в найденном
            if expected in header.lower():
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