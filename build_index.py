import json
import chromadb
from fastembed import TextEmbedding
from fastembed.common.model_description import PoolingType, ModelSource
import os

CHUNKS_FILE = "data/chunks.json"
DB_DIR = "data/chroma_db" 

def main():
    if not os.path.exists(CHUNKS_FILE):
        print(f"Ошибка: Файл {CHUNKS_FILE} не найден. Сначала запустите chunker.py")
        return

    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
        
    print(f"Загружено {len(chunks)} чанков.")
    
    model_name = "intfloat/multilingual-e5-small"
    supported_models = [m["model"] for m in TextEmbedding.list_supported_models()]
    
    if model_name not in supported_models:
        print(f"Регистрация модели {model_name} через Xenova...")
        TextEmbedding.add_custom_model(
            model=model_name,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf="Xenova/multilingual-e5-small"),
            dim=384,
            model_file="onnx/model.onnx",
        )
    
    print("Загрузка модели эмбеддингов (fastembed)...")
    model = TextEmbedding(model_name=model_name)
    
    # ВАЖНО: Модель e5 требует префикса "passage: " для документов
    texts = [f"passage: {c['text']}" for c in chunks]
    
    print("Считаем эмбеддинги (это может занять минуту)...")
    embeddings = list(model.embed(texts))
    
    print("Сохранение в базу данных...")
    client = chromadb.PersistentClient(path=DB_DIR)
    
    try:
        client.delete_collection("python_docs")
    except Exception:
        pass
    
    collection = client.create_collection("python_docs")
    
    ids = [str(i) for i in range(len(chunks))]
    metadatas = [{"source": c["source"], "header": c["header"]} for c in chunks]
    documents = [c["text"] for c in chunks]
    
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        collection.add(
            embeddings=[emb.tolist() for emb in embeddings[i:i+batch_size]],
            documents=documents[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size],
            ids=ids[i:i+batch_size]
        )
        
    print(f"Готово! База данных создана в папке: {DB_DIR}")

if __name__ == "__main__":
    main()