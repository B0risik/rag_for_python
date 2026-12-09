import json
import time
import chromadb
from fastembed import TextEmbedding
from fastembed.common.model_description import PoolingType, ModelSource
from rank_bm25 import BM25Okapi
from langchain_ollama import OllamaLLM

DB_DIR = "data/chroma_db"
MODEL_NAME = "intfloat/multilingual-e5-small"
CHUNKS_FILE = "data/chunks.json"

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
    doc_headers = {}
    
    for rank, (chunk_id, header) in enumerate(zip(dense_ids, dense_headers)):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rank + 1 + k)
        doc_headers[chunk_id] = header
        
    for rank, idx in enumerate(bm25_indices):
        chunk_id = str(idx) 
        header = chunks[idx]['header']
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rank + 1 + k)
        doc_headers[chunk_id] = header
        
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
    print("Загрузка моделей и базы данных...")
    model = get_model()
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection("python_docs")
    
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
        
    bm25 = BM25Okapi([c["text"].lower().split() for c in chunks])
    
    # Словарь для связи заголовка с его полным текстом (берем первый попавшийся чанк с таким заголовком)
    # В идеале надо брать тот чанк, который реально попал в топ, но для простоты берем первый по индексу
    header_to_text = {}
    for c in chunks:
        if c['header'] not in header_to_text:
            header_to_text[c['header']] = c['text']
    
    print("Подключение к Ollama (qwen2.5:7b)...")
    llm = OllamaLLM(model="qwen2.5:7b", temperature=0.1, num_predict=300, num_thread=4)
    
    print("\nRAG-система готова! Введите вопрос (или 'exit').\n")
    
    while True:
        query = input("Вопрос: ")
        if query.lower() in ['exit', 'quit', 'выход']:
            break
        if not query.strip():
            continue
            
        start_retrieval = time.time()
        
        # 1. Dense Retrieval (ChromaDB)
        query_text = f"query: {query}"
        query_emb = list(model.embed([query_text]))[0].tolist()
        # Берем 20 для RRF
        dense_res = collection.query(query_embeddings=[query_emb], n_results=20)
        dense_ids = dense_res['ids'][0]
        dense_headers = [meta['header'] for meta in dense_res['metadatas'][0]]
        
        # 2. Sparse Retrieval (BM25)
        tokenized_query = query.lower().split()
        # Берем 20 для RRF
        bm25_top_indices = bm25.get_top_n(tokenized_query, range(len(chunks)), n=20)
        
        # 3. Fusion (RRF)
        final_top3_headers = reciprocal_rank_fusion(
            dense_ids, dense_headers, bm25_top_indices, chunks
        )
        
        # 4. Собираем контекст (тексты для топ-3 заголовков)
        context_texts = []
        for header in final_top3_headers:
            text = header_to_text.get(header, "Текст не найден")
            context_texts.append(f"Источник: {header}\n{text}")
            
        context = "\n\n---\n\n".join(context_texts)
        
        end_retrieval = time.time()
        retrieval_time = end_retrieval - start_retrieval
        
        prompt = f"""Ты — ассистент по Python. Отвечай на вопрос, используя ТОЛЬКО предоставленный контекст.
Если в контексте нет ответа, скажи "Я не нашел ответа в документации". Не выдумывай.

Контекст:
{context}

Вопрос: {query}

Ответ:"""
        
        print("\nГенерация ответа...")
        start_generation = time.time()
        response = llm.invoke(prompt)
        end_generation = time.time()
        generation_time = end_generation - start_generation
        
        print("\n" + "="*50)
        print("ОТВЕТ:")
        print(response)
        print("="*50)
        print(f"Время поиска (Retrieval): {retrieval_time:.2f} сек.")
        print(f"Время генерации (LLM): {generation_time:.2f} сек.")
        print(f"Общее время: {retrieval_time + generation_time:.2f} сек.\n")

if __name__ == "__main__":
    main()