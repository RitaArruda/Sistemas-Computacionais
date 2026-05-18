# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-
"""
Created on Sun Sep  8 16:02:00 2019

@author: Ronald
"""


import pandas as pd
base = pd.read_csv('online_shoppers_intention.csv')
resumo = base.describe()


# =============================================================================
#                     Tratando valores inválidos
# =============================================================================

# Verificar valores inválidos

# VALOR FALTANTE
pd.isnull(base).any()

# Administrative             False
# Administrative_Duration    False
# Informational              False
# Informational_Duration     False
# ProductRelated             False
# ProductRelated_Duration    False
# BounceRates                False
# ExitRates                  False
# PageValues                 False
# SpecialDay                 False
# Month                      False
# OperatingSystems           False
# Browser                    False
# Region                     False
# TrafficType                False
# VisitorType                False
# Weekend                    False
# Revenue                    False
# dtype: bool

# TIPOS DE DADOS
base.dtypes

# NAO FOI ENCONTRADO VALORES NEGATIVOS

# Administrative               int64
# Administrative_Duration    float64
# Informational                int64
# Informational_Duration     float64
# ProductRelated               int64
# ProductRelated_Duration    float64
# BounceRates                float64
# ExitRates                  float64
# PageValues                 float64
# SpecialDay                 float64
# Month                       object
# OperatingSystems             int64
# Browser                      int64
# Region                       int64
# TrafficType                  int64
# VisitorType                 object
# Weekend                       bool
# Revenue                       bool
# dtype: object

# DUPLICADOS
print(base.duplicated().sum())
baseSemDuplicatas = base.drop_duplicates()

# MESES DO OBJETO
base['Month'].unique()

# array(['Feb', 'Mar', 'May', 'Oct', 'June', 'Jul', 'Aug', 'Nov', 'Sep',
#        'Dec'], dtype=object)

# =============================================================================
#                     Separando dados em previsores e classe
# =============================================================================

# Administrative,Administrative_Duration,Informational,Informational_Duration,ProductRelated,ProductRelated_Duration,BounceRates,ExitRates,PageValues,SpecialDay,Month,OperatingSystems,Browser,Region,TrafficType,VisitorType,Weekend,Revenue
cols_previsores = ['Administrative','Administrative_Duration','Informational','Informational_Duration','ProductRelated','ProductRelated_Duration','BounceRates','ExitRates','PageValues','SpecialDay','Month','OperatingSystems','Browser','Region','TrafficType','VisitorType','Weekend']
cols_classe = ['Revenue']

previsores = base[cols_previsores].copy()
classe = base[cols_classe].copy()

# =============================================================================
#      Transformar as variáveis categóricas (ordinais) em valores numéricos
# =============================================================================

from sklearn.preprocessing import LabelEncoder

# Instanciar LabelEncoder para cada variável categórica
labelencoder_visitorType = LabelEncoder()
labelencoder_weekend = LabelEncoder()
labelencoder_revenue = LabelEncoder()


# Codificação da variável 'visitorType' 
previsores.loc[:, 'VisitorType'] = labelencoder_visitorType.fit_transform(previsores.loc[:, 'VisitorType'])
previsores['VisitorType'] = previsores['VisitorType'].astype('int64')

# Codificação da variável 'visitorType' 
previsores.loc[:, 'Weekend'] = labelencoder_weekend.fit_transform(previsores.loc[:, 'Weekend'])
previsores['Weekend'] = previsores['Weekend'].astype('int64')


# Codificação da variável 'revenue' 
classe.loc[:, 'Revenue'] = labelencoder_revenue.fit_transform(classe.loc[:, 'Revenue'])
classe['Revenue'] = classe['Revenue'].astype('int64')



# =============================================================================
#      Transformar as variáveis categóricas (nominais) em variáveis dummy
# =============================================================================

from sklearn.preprocessing import LabelBinarizer
labelbinarizer = LabelBinarizer()

# Variavel Month
variaveis_dummy = labelbinarizer.fit_transform(previsores['Month'])
novas_variaveis_dummy = labelbinarizer.classes_
df_variaveis_dummy = pd.DataFrame(variaveis_dummy, columns=novas_variaveis_dummy)
previsores = previsores.join(df_variaveis_dummy)
previsores = previsores.drop('Month',axis=1)


cols_previsores = previsores.columns

# =============================================================================
#                     Balanceamento com Undersampling
# =============================================================================



revenue_count = base['Revenue'].value_counts()
print('Classe true:', revenue_count[True])
print('Classe false:', revenue_count[False])
print('Proportion:', round(revenue_count[True] / revenue_count[False], 2), ': 1')
revenue_count.plot(kind='bar', title='Count (target)',color = ['#1F77B4', '#FF7F0E']);

from imblearn.under_sampling import RandomUnderSampler
import pandas as pd

# Aplicando Undersampling
undersample = RandomUnderSampler(random_state=0)
previsores, classe = undersample.fit_resample(previsores, classe)

# Exibindo as novas distribuições das classes
print(classe.value_counts())

base_tratada = pd.concat([previsores, classe], axis=1)

# Tem que ver como exporta
# Exportar o DataFrame para um arquivo CSV
base_tratada .to_csv('base_tratada.csv', index=False)




# =============================================================================
#                 Separando em base de testes e treinamento
# =============================================================================

# usando 25% para teste
from sklearn.model_selection import train_test_split

previsores_treinamento, previsores_teste, classe_treinamento, classe_teste = train_test_split(previsores, classe, test_size=0.25, random_state=0)



# =============================================================================
#                     Padronização dos dados
# =============================================================================
#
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






