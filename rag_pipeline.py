import json
import chromadb
import time
from fastembed import TextEmbedding
from fastembed.common.model_description import PoolingType, ModelSource
from rank_bm25 import BM25Okapi
from langchain_ollama import OllamaLLM

DB_DIR = "data/chroma_db"
MODEL_NAME = "intfloat/multilingual-e5-small"

def get_model():
    supported = [m["model"] for m in TextEmbedding.list_supported_models()]
    if MODEL_NAME not in supported:
        TextEmbedding.add_custom_model(
            model=MODEL_NAME, pooling=PoolingType.MEAN, normalization=True,
            sources=ModelSource(hf="Xenova/multilingual-e5-small"), dim=384, model_file="onnx/model.onnx"
        )
    return TextEmbedding(model_name=MODEL_NAME)

def main():
    print("Загрузка моделей и базы данных...")
    model = get_model()
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection("python_docs")
    
    with open("data/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    bm25 = BM25Okapi([c["text"].lower().split() for c in chunks])
    
    # Инициализация LLM через Ollama
    print("Подключение к Ollama (qwen2.5:7b)...")
    llm = OllamaLLM(model="qwen2.5:7b" # или 3b, если хотите увеличить скорость
                    , temperature=0.1 # низкая температура = меньше креатива, больше фактов
                    , num_predict=300 # ограничить длину ответа
                    , num_thread=4    #  заменить на количество физических ядер
                    )
    print("\nRAG-система готова! Введите вопрос (или 'exit').\n")
    
    while True:
        query = input("Вопрос: ")
        if query.lower() in ['exit', 'quit', 'выход']:
            break
        if not query.strip():
            continue

        start_retrieval = time.time()


        # Гибридный поиск (Dense + BM25)
        query_text = f"query: {query}"
        query_emb = list(model.embed([query_text]))[0].tolist()
        dense_results = collection.query(query_embeddings=[query_emb], n_results=5)
        
        tokenized_query = query.lower().split()
        bm25_top_indices = bm25.get_top_n(tokenized_query, range(len(chunks)), n=5)
        
        # Собираем контекст
        context_texts = []
        seen_headers = set()
        for i in range(len(dense_results['documents'][0])):
            doc = dense_results['documents'][0][i]
            header = dense_results['metadatas'][0][i]['header']
            context_texts.append(f"Источник: {header}\n{doc}")
            seen_headers.add(header)
        for idx in bm25_top_indices:
            if chunks[idx]['header'] not in seen_headers:
                context_texts.append(f"Источник: {chunks[idx]['header']}\n{chunks[idx]['text']}")
        
        # Берем 4 лучших куска, чтобы не перегружать контекст
        context = "\n\n---\n\n".join(context_texts[:4])

        end_retrieval = time.time()
        retrieval_time = end_retrieval - start_retrieval
        
        # Промпт с защитой от галлюцинаций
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
        print("="*50 + "\n")
        
        print(f" Время поиска (Retrieval): {retrieval_time:.2f} сек.")
        print(f" Время генерации (LLM): {generation_time:.2f} сек.")
        print(f" Общее время: {retrieval_time + generation_time:.2f} сек.\n")

if __name__ == "__main__":
    main()