import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import os
from projeto import fazerScraping
from criarIndice import criarIndice
#from openai import OpenAI

dataDir = "data"
caminhoParquet = os.path.join(dataDir, "sumulas.parquet")
caminhoIndex = os.path.join(dataDir, "sumulas.index")

def construirDados():
    os.makedirs(dataDir, exist_ok=True)

    if not os.path.exists(caminhoParquet) or not os.path.exists(caminhoIndex):
        print("Banco de dados não encontrados. Iniciando construcao...")

        dfSumulas = fazerScraping(caminhoParquet)
        criarIndice(dfSumulas, caminhoIndex)

        print("Construcao concluida.\n")
    else:
        print("Banco de dados encontrados, pronto para prosseguir.")

def buscarSumulas(prompt, k, modeloEmbedding, indiceFaiss, dfSumula):
    embeddingPrompt = modeloEmbedding.encode([prompt])
    embeddingPrompt = np.array(embeddingPrompt).astype("float32")

    faiss.normalize_L2(embeddingPrompt)

    similaridade, idSumulas = indiceFaiss.search(embeddingPrompt, k)
    resultadoDf = dfSumula.iloc[idSumulas[0]]
    resultadoDf["similaridade"] = similaridade[0]

    return resultadoDf

#def analiseLLM(prompt, resultadoDf, cliente):
#     sumulasEncontradas = ""
#     for index, row in resultadoDf.iterrows():
#         sumulasEncontradas += f"Sumula {row["numero"]}: {row["titulo"]}\n{row["enunciado"]}\n"
    
#     promptLLM = f"""
# Você é um assistente jurídico altamente qualificado, especializado na jurisprudência do STJ.
# Sua tarefa é analisar uma ementa judicial e compará-la com uma lista de súmulas relevantes.

# **INSTRUÇÕES:**
# 1. Leia a ementa do usuário com atenção.
# 2. Leia as súmulas fornecidas no contexto.
# 3. Responda de forma clara e direta se a ementa está em consonância com alguma das súmulas.
# 4. Se houver consonância, cite o número da súmula e explique a relação.
# 5. Se não houver consonância direta, explique por que os temas são diferentes.
# 6. Baseie sua resposta ESTRITAMENTE nas informações fornecidas. Não use conhecimento externo.

# **CONTEXTO** (Sumulas encontradas pelo sistema de busca):
# {sumulasEncontradas}

# **EMENTA ENVIADA PELO USUÁRIO**:
# {prompt}

# **SUA ANÁLISE JURÍDICA**:
# """
    
#     resposta = cliente.chat.completions.create(
#         model="gpt-3.5-turbo",
#         messages = [
#             {"role":"system", "content": "Você é um assistente jurídico."}, #definir o comportamento
#             {"role":"user", "content": promptLLM}
#             ],
#         temperature=0.2 #menos criativo
#     )

#     respostaFinal = resposta.choices[0].message.content
#     return respostaFinal

def main():

    #chaveAPI = os.getenv("OPENAI_API_KEY")

    #if not chaveAPI:
    #    print("Chave API não encontrada.\nPor favor, configura a variável de ambiente OPENAI_API_KEY")
    #   exit()

    #cliente = OpenAI(api_key=chaveAPI)

    print("Inicializando sistema")
    construirDados()
    dfSumula = pd.read_parquet(caminhoParquet)

    indiceFaiss = faiss.read_index(caminhoIndex)

    modeloEmbedding = SentenceTransformer('neuralmind/bert-base-portuguese-cased')

    while True:

        print("Digite o nome do arquivo que você deseja verificar. (.txt)")
        print("Para sair do programa, digite: sair\n")

        prompt = input("> ")

        if prompt.lower() == "sair":
            print("\nEncerrando o programa")
            break

        try: 
            with open(prompt, "r", encoding='utf-8') as f:
                prompt = f.read()
            print(f"\nLendo ementa do usuário:\n\n{prompt}\n")

            resultadoDf = buscarSumulas(prompt, 5, modeloEmbedding, indiceFaiss, dfSumula)
            #analiseFinal = analiseLLM(prompt, resultadoDf, cliente)

            #print(f"\n{analiseFinal}")

            if resultadoDf.empty:
                print("\nNenhuma sumula relevante encontrada.")
            
            
            if resultadoDf.iloc[0]['similaridade'] < 0.65: 
                print("\nATENÇÃO!\nNenhuma súmula com alta relevância encontrada. Seguem as mais próximas:\n")
            else:
                print("\nForam encontradas súmulas relevantes!\n")
            
            resultadoDf = resultadoDf.sort_values(by="similaridade", ascending=False)

            for index, row in resultadoDf.iterrows():
                print(f"{row["numero"]}\n")
                print(f"Similaridade: {row["similaridade"]}")
                print(f"{row["titulo"]}")
                print(f"{row["enunciado"]}")
                print(f"{row["orgao"]}\n")

        except FileNotFoundError:
            print(f"\nERRO: Arquivo '{prompt}' não encontrado.")
        
        except Exception as e:
            print(f"\nOcorreu um erro ao ler o arquivo: {e}")

if __name__ == "__main__":
    main()
