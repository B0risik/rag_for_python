import chromadb
from fastembed import TextEmbedding
from fastembed.common.model_description import PoolingType, ModelSource

DB_DIR = "data/chroma_db"
MODEL_NAME = "intfloat/multilingual-e5-small"

def get_embedding_model():
    """Загружаем ту же модель, что использовали при сборке базы"""
    supported = [m["model"] for m in TextEmbedding.list_supported_models()]
    if MODEL_NAME not in supported:
        TextEmbedding.add_custom_model(
            model=MODEL_NAME,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf="Xenova/multilingual-e5-small"),
            dim=384,
            model_file="onnx/model.onnx",
        )
    return TextEmbedding(model_name=MODEL_NAME)

def main():
    print("Загрузка модели и базы данных...")
    model = get_embedding_model()
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection("python_docs")
    
    print("\nСистема поиска готова! Введите вопрос (или 'exit' для выхода).\n")
    
    while True:
        query = input("Вопрос: ")
        if query.lower() in ['exit', 'quit', 'выход']:
            break
            
        if not query.strip():
            continue
            
        # Для запросов модель e5 требует префикса "query: " (в отличие от "passage: " для документов)
        query_text = f"query: {query}"
        
        # Получаем эмбеддинг запроса
        query_embedding = list(model.embed([query_text]))[0].tolist()
        
        # Ищем топ-3 самых похожих чанка
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=3
        )
        
        print("\n" + "="*50)
        for i in range(len(results['documents'][0])):
            doc = results['documents'][0][i]
            metadata = results['metadatas'][0][i]
            distance = results['distances'][0][i]
            
            print(f"--- Результат {i+1} (Дистанция: {distance:.4f}) ---")
            print(f"Источник: {metadata['source']} | Раздел: {metadata['header']}")
            
            # Выводим текст, обрезая его до 300 символов для читаемости
            preview = doc[:300].replace('\n', ' ')
            print(f"Текст: {preview}...\n")
        print("="*50 + "\n")

if __name__ == "__main__":
    main()