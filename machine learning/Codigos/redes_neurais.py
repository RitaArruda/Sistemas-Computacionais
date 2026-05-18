# -*- coding: utf-8 -*-
"""
Created on Mon Oct  7 16:54:28 2019

@author: marco
"""


# colunas_removidas = [
#    "PageValues"
#]

#previsores_teste = previsores_teste.drop(columns=colunas_removidas)
#previsores_treinamento = previsores_treinamento.drop(columns=colunas_removidas)
#previsores = previsores.drop(columns=colunas_removidas)

import pandas as pd

# essa configuração ainda não foi executada
# falta rodar:
# sem pageValues
# sem padronização (menos importante)
# activation já testadas: relu, tanh

################## Classificação com Redes Neurais ################## 
# learning rate pode fazer uma boa diferença
# Treinamento 
from sklearn.neural_network import MLPClassifier
classificador = MLPClassifier(verbose = True,
max_iter=1000, 

tol = 0.000001, 

solver = 'adam',
hidden_layer_sizes=[10], 
activation='relu', 

random_state =1 
)
# activation possíveis valores: 'identity', 'logistic', 'tanh', 'relu'
# solver possíveis valores: 'lbfgs', 'sgd', 'adam'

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

# Plotagem do "Mapa de calor" de uma rede neural
import matplotlib.pyplot as plt
plt.imshow(classificador.coefs_[0], interpolation='none', cmap='viridis')
plt.yticks(range(len(cols_previsores)), cols_previsores)
plt.xlabel("Columns in weight matrix")
plt.ylabel("Input feature")
plt.colorbar()


