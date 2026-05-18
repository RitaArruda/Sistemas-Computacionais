# -*- coding: utf-8 -*-
"""
Created on Sun Sep  8 16:02:00 2019

@author: Ronald
"""


colunas_removidas = [
    "BounceRates",
    "ProductRelated"
]

previsores_teste = previsores_teste.drop(columns=colunas_removidas)
previsores_treinamento = previsores_treinamento.drop(columns=colunas_removidas)
previsores = previsores.drop(columns=colunas_removidas)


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