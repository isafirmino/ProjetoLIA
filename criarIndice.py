import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os


def criarIndice(df, caminhoSaida):

    print("\nCarregando modelo de embedding")
    modeloEmbedding = SentenceTransformer('distiluse-base-multilingual-cased-v1')
    print("\nModelo carregado!")

    listaSumulas = df['enunciado'].tolist()

    print("Gerando embeddings. Isso pode levar alguns minutos.")
    embeddingSumulas = modeloEmbedding.encode(listaSumulas, show_progress_bar=True)
    print("\nEmbeddings gerados!")

    print(f"formato da matriz embeddings: {embeddingSumulas.shape}")

    #IMPLEMENTACAO FAISS
    embeddingSumulas = np.array(embeddingSumulas).astype('float32')

    dimensao = embeddingSumulas.shape[1]

    print("\nCriando índice Faiss.")
    indiceFaiss = faiss.IndexFlatL2(dimensao)

    print("\nAdicionando vetores ao índice.")
    indiceFaiss.add(embeddingSumulas)

    print(f"\nÍndice criado. Total de vetores no indice: {indiceFaiss.ntotal}")

    print(f"\nSalvando índice no arquivo {caminhoSaida}")
    faiss.write_index(indiceFaiss, caminhoSaida)

if __name__ == "__main__":
    caminhoParquet = os.path.join("data", "sumulas.parquet")
    caminhoIndex = os.path.join("data", "sumulas.index")
    
    if os.path.exists(caminhoParquet):
        dfLido = pd.read_parquet(caminhoParquet)
        criarIndice(dfLido, caminhoIndex)
    else:
        print(f"ERRO: Arquivo '{caminhoParquet}' não encontrado.")