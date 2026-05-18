# -*- coding: utf-8 -*-
"""
Created on Mon Oct  7 16:20:03 2019

@author: marco
"""

from pre_processamento import previsores_treinamento, previsores_teste, classe_treinamento, classe_teste


# {'svc__kernel': 'linear', 'svc__gamma': 'scale', 'svc__C': 10}

import pandas as pd

################## Classificação com SVM ################## 

# Treinamento 

from sklearn.svm import SVC
# classificador = SVC(kernel = 'sigmoid', C = 0.9, gamma = 'auto', random_state = 1) valores originais
classificador = SVC(
    random_state = 1,
    kernel = 'linear',
    C = 8,
    gamma = 'scale'
    )

# possiveis valores de kernel: 'linear', 'poly', 'rbf', 'sigmoid', 'precomputed'
# possíveis valores de scale: 'scale', 'auto'


classificador.fit(previsores_treinamento, classe_treinamento)

# Teste 
previsoes = classificador.predict(previsores_teste)

# Análise dos resultados (porcentagem de acertos e MATRIZ DE CONFUSÃO)
from sklearn.metrics import confusion_matrix, accuracy_score
acuracia_teste = accuracy_score(classe_teste, previsoes)
matriz_teste = confusion_matrix(classe_teste, previsoes)

# Resultados na base de treinamento, para verificar overfitting
previsoes_treinamento = classificador.predict(previsores_treinamento)
acuracia_treinamento = accuracy_score(classe_treinamento, previsoes_treinamento)
matriz_treinamento = confusion_matrix(classe_treinamento, previsoes_treinamento)

#               DEFINIÇÕES DO SLIDE
#➢Kernel: escolher o tipo de kernel que será utilizado.
#➢ Gamma: determina a distância máxima que um elemento pode
#possuir a ponto de influenciar na construção dos kernels. Na prática,
#controla o tamanho dos kernels: quanto maior o valor de gamma,
#menor o raio do kernel. Se o gamma for muito baixo, a linha ou curva
#pode ser muito suave e pode acabar não separando bem as coisas. Se
#o gamma for muito alto, a separação pode ser muito "curvada" e
#acabar seguindo muito de perto os pontos de dados.
#➢ c: punição por classificação incorreta. Um valor alto procura fazer a
#separação com 100% de acerto. Uma valor mais baixo possui mais
#tolerância a erros, tornando a separação mais suave.
