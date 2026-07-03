import pandas as pd
import re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.metrics import classification_report

# Definimos os nomes das colunas manualmente para evitar que o Pandas se perca
colunas = ['twitter_id', 'theme', 'sentiment', 'tweet_text']

# Carregando com parâmetros extras de segurança:
# 1. names=colunas -> Forçamos os nomes das colunas
# 2. sep=',' -> Confirmamos que o separador é a vírgula
# 3. on_bad_lines='skip' -> Se uma linha estiver muito quebrada, ele pula em vez de dar erro
# 4. encoding='utf-8' ou 'latin-1' -> Evita erros de caracteres especiais
try:
    df = pd.read_csv('data/twitter_training.csv', names=colunas, sep=',', on_bad_lines='skip', encoding='utf-8')
except UnicodeDecodeError:
    df = pd.read_csv('data/twitter_training.csv', names=colunas, sep=',', on_bad_lines='skip', encoding='latin-1')

# Remover linhas que tenham valores nulos na mensagem (acontece muito no Twitter)
df = df.dropna(subset=['tweet_text'])

# 1. Inicializar o analisador VADER
analyzer = SentimentIntensityAnalyzer()

def categorizar_vader(texto):
    # O VADER retorna um dicionário com: neg, neu, pos e compound
    # O 'compound' é a métrica geral que vai de -1 a 1
    score = analyzer.polarity_scores(str(texto))['compound']
    
    if score >= 0.05:
        return 'Positive'
    elif score <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'
    
def limpar_leve(texto):
    texto = re.sub(r"http\S+|www\S+|https\S+", '', str(texto))
    texto = re.sub(r'\@\w+','', texto)
    return texto

# 2. Limpar dados
df['tweet_text_vader'] = df['tweet_text'].apply(limpar_leve)

# 3. Aplicar VADER
df['vader_result'] = df['tweet_text_vader'].apply(categorizar_vader)

# 4. Filtrando sentimento "Irrelevant"
df_comparacao = df[df['sentiment'].isin(['Positive', 'Negative', 'Neutral'])].copy()

print("\n--- RESULTADOS VADER ---")
print(classification_report(df_comparacao['sentiment'], df_comparacao['vader_result']))

# Testando com uma frase recebida na hora.
# frase = input()
# dataFrame = pd.DataFrame([frase], columns=["frases"])
# print(dataFrame.apply(categorizar_vader))