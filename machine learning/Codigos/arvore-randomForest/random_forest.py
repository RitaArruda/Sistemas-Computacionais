# -*- coding: utf-8 -*-
"""
Created on Thu Apr  2 20:02:00 2026

@author: Anna
"""

# Remoção de pageValues. Comentar ou descomentar se desejado


colunas_removidas = [
    "PageValues"
]

# exclusão do previsor PageValues
previsores_teste = previsores_teste.drop(columns=colunas_removidas)
previsores_treinamento = previsores_treinamento.drop(columns=colunas_removidas)
previsores = previsores.drop(columns=colunas_removidas)

# Configurações desejadas

number_estimators = 9
maximum_features = 7
maximum_depth = 14
criterion_choiced = 'entropy'
random_state = 0
# "gini", "entropy", "log_loss"





####### Configuração da árvore de decisão ##################
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

acuracias_treinamento = []
acuracias_teste = []




# testar varios valores de K
h = range(1,30)
for i in h:
    #construir o modelo
    classificador = RandomForestClassifier(criterion=criterion_choiced,
                                           max_depth=i,
                                           n_estimators=number_estimators,
                                           max_features=maximum_features,
                                           random_state=0)
    # treinar modelo
    classificador.fit(previsores_treinamento, classe_treinamento)
    acuracias_treinamento.append(classificador.score(previsores_treinamento,classe_treinamento))
    acuracias_teste.append(classificador.score(previsores_teste,classe_teste))
    
import matplotlib.pyplot as plt

plt.figure()

plt.plot(h, acuracias_treinamento, label="acuracia de treinamento")
plt.plot(h, acuracias_teste, label="acuracia de teste")
plt.ylabel("Acuracia")
plt.xlabel("Valor de altura")
plt.legend()
plt.show()

melhor_acuracia = max(acuracias_teste)
melhor_indice = acuracias_teste.index(melhor_acuracia)
melhor_depth = list(h)[melhor_indice]
print("Melhor max_depth:", melhor_depth)
############## Classificação com random forest ##########

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# gereção da árvore
classificador = RandomForestClassifier(criterion=criterion_choiced,
                                       max_depth=maximum_depth,
                                       n_estimators=number_estimators,
                                       max_features=maximum_features,
                                       random_state=0)

#  Treinamento
classificador.fit(previsores_treinamento, classe_treinamento)

# teste
previsoes = classificador.predict(previsores_teste)

#análise de resultados
from sklearn.metrics import confusion_matrix, accuracy_score
acuracia_teste = accuracy_score(classe_teste,previsoes)
matriz_teste = confusion_matrix(classe_teste,previsoes)



# Visualizando a importância das caracteristicas
import matplotlib.pyplot as plt
import numpy as np
n_features = previsores.columns.size
plt.barh(range(n_features), classificador.feature_importances_, align='center')
plt.yticks(np.arange(n_features), previsores.columns)
plt.xlabel("Feature importance")
plt.ylabel("Feature")













print(melhor_depth)
















