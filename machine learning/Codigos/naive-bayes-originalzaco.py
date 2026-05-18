# -*- coding: utf-8 -*-
"""
Created on Sun Sep  8 16:02:00 2019
@author: marco
"""

import pandas as pd
base = pd.read_csv('base_tratada.csv')

# =============================================================================
#                 Separando em base de testes e treinamento
# =============================================================================

# usando 25% para teste
from sklearn.model_selection import train_test_split

previsores_treinamento, previsores_teste, classe_treinamento, classe_teste = train_test_split(previsores, classe, test_size=0.25, random_state=0)



# =============================================================================
#                     Padronização dos dados
# =============================================================================

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()


previsores_treinamento = pd.DataFrame(
    scaler.fit_transform(previsores_treinamento),
    columns=previsores_treinamento.columns
)

previsores_teste = pd.DataFrame(
    scaler.transform(previsores_teste),
    columns=previsores_teste.columns
)







################## Classificação com Naive Bayes ################## 

from sklearn.naive_bayes import GaussianNB
classificador = GaussianNB()

# Treinamento (automaticamente o sklearn já faz a correção laplaciana)
classificador.fit(previsores_treinamento, classe_treinamento)

# Teste 
previsoes = classificador.predict(previsores_teste)

# Análise dos resultados (porcentagem de acertos e MATRIZ DE CONFUSÃO)
from sklearn.metrics import confusion_matrix, accuracy_score
acuracia_teste = accuracy_score(classe_teste, previsoes)
matriz_teste = confusion_matrix(classe_teste, previsoes)


# Resultados na base de treinamento, para verificar overfitting
# previsoes_treinamento = classificador.predict(previsores_treinamento)
# acuracia_treinamento = accuracy_score(classe_treinamento, previsoes_treinamento)
# matriz_treinamento = confusion_matrix(classe_treinamento, previsoes_treinamento)



