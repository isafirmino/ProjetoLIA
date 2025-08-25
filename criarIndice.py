import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os


def criarIndice(df, caminhoSaida):

    print("\nCarregando modelo de embedding")
    modeloEmbedding = SentenceTransformer('neuralmind/bert-base-portuguese-cased')
    print("\nModelo carregado!")

    df['texto_para_embedding'] = df['titulo'] + ". " + df['enunciado']
    listaSumulas = df['texto_para_embedding'].tolist()

    print("Gerando embeddings. Isso pode levar alguns minutos.")
    embeddingSumulas = modeloEmbedding.encode(listaSumulas, show_progress_bar=True)
    print("\nEmbeddings gerados!")

    #IMPLEMENTACAO FAISS
    embeddingSumulas = embeddingSumulas.astype('float32')
    faiss.normalize_L2(embeddingSumulas)

    dimensao = embeddingSumulas.shape[1]

    print("\nCriando índice Faiss.")
    indiceFaiss = faiss.IndexFlatIP(dimensao)

    print("\nAdicionando vetores ao índice.")
    indiceFaiss.add(embeddingSumulas)

    print(f"\nÍndice criado. Total de vetores no indice: {indiceFaiss.ntotal}")

    print(f"\nSalvando índice no arquivo {caminhoSaida}\n")
    faiss.write_index(indiceFaiss, caminhoSaida)

if __name__ == "__main__":
    caminhoParquet = os.path.join("data", "sumulas.parquet")
    caminhoIndex = os.path.join("data", "sumulas.index")
    
    if os.path.exists(caminhoParquet):
        dfLido = pd.read_parquet(caminhoParquet)
        criarIndice(dfLido, caminhoIndex)
    else:
        print(f"ERRO: Arquivo '{caminhoParquet}' não encontrado.")