import pandas as pd
from sklearn.linear_model import LinearRegression
from datetime import date, timedelta
import os

file_path = 'historico_camiseta_preta_2025.csv'
print(f"Tentando carregar o arquivo: {file_path}\n")

def read_csv_robusto(path: str) -> pd.DataFrame:

    tentativas = [
        dict(sep=",", encoding="utf-8"),
        dict(sep=";", encoding="utf-8"),
        dict(sep=",", encoding="utf-8-sig"),
        dict(sep=";", encoding="utf-8-sig"),
        dict(sep=",", encoding="latin1"),
        dict(sep=";", encoding="latin1"),
    ]
    ultimo_erro = None
    for kw in tentativas:
        try:
            return pd.read_csv(path, **kw)
        except Exception as e:
            ultimo_erro = e
    raise ultimo_erro

def parse_data_flex(s):
    dt = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    if dt.isna().mean() > 0.5:
        dt = pd.to_datetime(s, dayfirst=True, errors="coerce")
    return dt

def to_bool01(x):
    s = str(x).strip().lower()
    mapa = {"sim": 1, "não": 0, "nao": 0, "true": 1, "false": 0, "1": 1, "0": 0}
    return mapa.get(s, 0)

try:
    dados_vendas_raw = read_csv_robusto(file_path)

    dados_vendas_raw.columns = [c.strip().lower() for c in dados_vendas_raw.columns]

    rename_map = {}
    if "data_da_venda" in dados_vendas_raw.columns:
        rename_map["data_da_venda"] = "data"
    if "data_venda" in dados_vendas_raw.columns:
        rename_map["data_venda"] = "data"
    if "unidades_vendidas" in dados_vendas_raw.columns:
        rename_map["unidades_vendidas"] = "vendas"
    dados_vendas = dados_vendas_raw.rename(columns=rename_map)

    required = {"data", "vendas"}
    faltantes = required - set(dados_vendas.columns)
    if faltantes:
        raise KeyError(f"Colunas faltantes no CSV: {faltantes}. "
                       f"Colunas encontradas: {list(dados_vendas.columns)}")

    dados_vendas["data"] = parse_data_flex(dados_vendas["data"])
    if dados_vendas["data"].isna().any():
        raise ValueError("Existem datas inválidas no CSV. Verifique o formato.")

    if "em_promocao" not in dados_vendas.columns:
        dados_vendas["em_promocao"] = 0
    dados_vendas["em_promocao"] = dados_vendas["em_promocao"].apply(to_bool01).astype(int)

    dados_vendas["vendas"] = pd.to_numeric(dados_vendas["vendas"], errors="coerce")
    if dados_vendas["vendas"].isna().any():
        dados_vendas["vendas"] = dados_vendas["vendas"].interpolate().fillna(method="bfill").fillna(method="ffill")

    print("--- Dados Reais Carregados com Sucesso ---")
    print(dados_vendas.head(), "\n")

    dados_vendas = dados_vendas.sort_values("data").reset_index(drop=True)
    dados_vendas["dia_da_semana"] = dados_vendas["data"].dt.weekday

    X_features = dados_vendas[["dia_da_semana", "em_promocao"]].astype(float)
    y_target = dados_vendas["vendas"].astype(float)

    print("--- Treinando o modelo de IA com os dados reais ---")
    modelo = LinearRegression()
    modelo.fit(X_features, y_target)
    print("Modelo treinado com sucesso!\n")

    print("--- Gerando a previsão para os próximos 7 dias ---")
    data_inicial_previsao = dados_vendas["data"].max().date() + timedelta(days=1)
    linhas = []
    for i in range(7):
        dia_atual = data_inicial_previsao + timedelta(days=i)
        dia_semana = dia_atual.weekday()
        promocao = 1 if dia_semana >= 5 else 0
        linhas.append({"dia_da_semana": dia_semana, "em_promocao": promocao})
    previsao_df = pd.DataFrame(linhas)
    vendas_previstas = modelo.predict(previsao_df)

    print("--- Previsão de Vendas para a Próxima Semana ---")
    for i, prev in enumerate(vendas_previstas):
        dia = data_inicial_previsao + timedelta(days=i)
        print(f"- {dia.strftime('%d/%m/%Y')} (Previsão: {max(0, int(round(prev)))} unidades)")

except FileNotFoundError:
    print(f"ERRO: O arquivo '{file_path}' não pôde ser encontrado no ambiente de execução.")
    print("Coloque o CSV na mesma pasta do script ou passe o caminho completo.")
except Exception as e:
    print(f"Ocorreu um erro inesperado: {e}")