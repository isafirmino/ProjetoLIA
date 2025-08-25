from bs4 import BeautifulSoup
import requests
import pandas as pd
import os

def fazerScraping(caminhoParquet):
    listaDados = []

    urlBase = "https://scon.stj.jus.br/SCON/pesquisar.jsp?b=SUMU&p=true&l=100&i={}"
    numeroPag = 1


    for i in range(1, 8):

        urlPagina = urlBase.format(numeroPag)
        page = requests.get(urlPagina)

        if page.status_code == 200:
            soup = BeautifulSoup(page.content, 'html.parser')

            dadosIniciais = soup.find_all('div', class_='gridSumula')

            for dado in dadosIniciais:
                numeroTag = dado.find('div', class_='blocoNumSumula')
                verbete = dado.find('div', class_='blocoVerbete')

                titulo = dado.find('span', class_='ramoSumula')
                enunciado = dado.find('span', class_='clsVerbete')
                orgao = dado.find('b', class_='clsOrgaoJulgador')
                
                numeroSumula = numeroTag.get_text(strip=True) if numeroTag else "N/A"
                tituloSumula = titulo.get_text(strip=True) if titulo else "N/A"
                enuncioadoSumula = enunciado.get_text(strip=True) if enunciado else "N/A"
                orgaoSumula = orgao.get_text(strip=True) if orgao else "N/A"
                textoCompleto = verbete.get_text(strip=True) if verbete else "N/A"


                dictSumula = {
                    "numero" : numeroSumula,
                    "verbete" : textoCompleto,
                    "titulo" : tituloSumula,
                    "enunciado" : enuncioadoSumula,
                    "orgao" : orgaoSumula,
                }

                listaDados.append(dictSumula)
            numeroPag += 100
        else:
            print("Erro")


    df = pd.DataFrame(listaDados)

    df.to_parquet(caminhoParquet, index=False)
    print(f"Sumulas armazenadas em {caminhoParquet}")
    return df

if __name__ == "__main__":
    caminhoParquet = os.path.join("data", "sumulas.parquet")
    os.makedirs("data", exist_ok=True)
    fazerScraping(caminhoParquet)