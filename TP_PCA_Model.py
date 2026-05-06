
#================= Analyse en Composantes Principales (ACP) ================


#=========================================================================#
# Projet : Sénégal (2008-2022) : Classer les Régions en groupes homogènes # 
#          selon leurs Caractéristiques Sanitaires.                       #
# Auteur : Abdel Said Chaihane                                            #
# Profil : Data scientist                                         # 
# Début  : 05/05/2025                                                     #
#=========================================================================#


# pip install scientisttools
# !pip install numpy pandas scikit-learn plotnine==0.10.1 mizani==0.8.1 matplotlib scipy plotnine

# pip install plotnine
# import plotnine
# print(plotnine.__version__) 

# pip uninstall  plotnine

# from scientisttools import fviz_screeplot
# 📦 LIBRARIES ------------------------------------------------------------

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import scipy.stats as sp
from sklearn.preprocessing import StandardScaler
from scientisttools import (
    PCA, summaryPCA, get_eig, 
    fviz_screeplot, fviz_pca_ind,
    fviz_pca_var, fviz_contrib, 
    fviz_pca_biplot 
    )

# # Alternatives -----------------------------------------------------------
# import plotnine as plt
# from scientisttools import fviz_screeplot
# import scientisttools
# from sklearn.decomposition import PCA 
# from sklearn.preprocessing import StandardScaler
# import matplotlib.pyplot as plt
# sns.pairplot(malaria)
# from scientisttools.visual import fviz_screeplot

# !pip install --upgrade pingouin


# 💾 LOAD DATA ------------------------------------------------------------

malaria = pd.read_pickle("data/Donnees_Paludisme_2008_2022.pkl")

# Affichage des données
malaria.head()
malaria.tail()

# Infos sur structure des variables
malaria.info()
malaria.dtypes

# Données manquantes
malaria.isnull().sum()
malaria.columns.tolist()


# 🧹 Data Cleaning ----------------------

# Fonction pour nettoyer les noms de colonnes (similaire à janitor::clean_names)
def clean_names(df):
    df.columns = (
        df.columns.str.strip()   # supprime les espaces à gauche et à droite
                  .str.lower()
                  .str.replace(" ", "_")
                  .str.replace(".", "_")
                  .str.replace("__", "_")
    )
    return df
 
# 🛠️ Applay cleaning function ------------
data = clean_names(malaria)

sns.pairplot(malaria)
malaria.columns.tolist()
malaria.iloc[:, :-1].values
malaria.iloc[:, -1]

# ⚙️ FEATURES ENGINEERING -------------------------------------------------

# Lister les colonnes
data.columns.to_list()   

# Selectionner les colonnes d'intérêt + Renommage + Recode des valeurs (Regions)
df = data[
    [
    'regions', 
    'annees', 
    'mois', 
    'nb_total_de_consultants_toutes_causes',
    'nb_de_cas_de_suspects_de_paludisme',
    'nombre_de_tests_(tdr_+_microscopie)_réalisés',
    'nb_de_cas_testés_positifs',
    'nb_total_patients_hospitalisés_toutes_causes',
    'nb_de_cas_patients_hospitalisés_pour_paludisme',
    'nb_de_cas_patients_hospitalisés_non_paludisme',
    'nb_total_de_décès_toutes_causes', 
    'décès_lié_au_paludisme',
    'décès_non_paludisme'  
    ]
] \
.rename(
    {
    'annees':'years', 
    'mois':'months', 
    'nb_total_de_consultants_toutes_causes':'total_consul',
    'nb_de_cas_de_suspects_de_paludisme':'suspect_malaria',
    'nombre_de_tests_(tdr_+_microscopie)_réalisés':'test_perform',
    'nb_de_cas_testés_positifs':'malaria_case',
    'nb_total_patients_hospitalisés_toutes_causes':'hospital_patient',
    'nb_de_cas_patients_hospitalisés_pour_paludisme':'hospital_malaria_patient',
    'nb_de_cas_patients_hospitalisés_non_paludisme':'hospital_no_malaria_patient',
    'nb_total_de_décès_toutes_causes':'total_deaths', 
    'décès_lié_au_paludisme':'malaria_deaths',
    'décès_non_paludisme':'no_malaria_deaths'
    }, 
    axis=1
) \
.assign(
    regions = lambda x: x['regions'].replace(
        [
        'Saint-Louis', 'Dakar','Diourbel', 
        'Fatick', 'Kaffrine', 'Kaolack', 
        'Kedougou', 'Kolda','Louga', 'Matam', 
        'Ziguinchor'
        ], 
        [
        'SAINT-LOUIS', 'DAKAR', 'DIOURBEL', 'FATICK',
        'KAFFRINE', 'KAOLACK', 'KEDOUGOU', 'KOLDA', 
        'LOUGA', 'MATAM', 'ZIGUINCHOR'
        ]
    )
)

df.info()
df.regions.unique()

# Analyse descriptive des variables ---------------------
sns.boxplot(data = df)
plt.xticks(rotation = 90)

# Analyse de normalité ------------------------------------
# H0 : Suit une loi normale
# H1 : Ne suis pas une loi normale
# Si p-value < 0.05, on rejette H0
for col in df.columns :
    plt.figure()
    sns.histplot(data = df, x = col)
    statistic, p_value = sp.normaltest(df.col)
    if p_value < 0.05 :
        print(f"La variable{col} ne suit pas une loi normale")
    else :
        print(f"La variable{col} suit une loi normale")

#  Analyse des variables quantitatives ------------------
for i in  df.select_dtypes(include = 'object').columns.tolist() :
    plt.figure()
    sns.countplot(data = df, x = i)
    
# Analyse bivariée ----------------------------------------
df.info()
df_quant = df \
    .drop(['years', 'months', 'regions'], axis = 1)
sns.pairplot(df)
matrix_corr = df_quant.corr()
sns.heatmap(data = matrix_corr, annot = True, cmap = 'YlGnBu')

sns.pairplot(df, hue = 'regions')

    
# ➕ Aggregation des Données (2008-2022) -----------------

df_region_agg = df \
    .drop(['years', 'months'], axis=1) \
    .groupby(['regions']) \
    .sum()

# regions = Index



# 🔗 CORRELATION OF VARIABLES ----------------------------------

# Matrice de corrélation
corr_matrix = df_region_agg.corr().round(3)

# Viz de la Matrice de Corrélation avec Seaborn
sns.heatmap(data = corr_matrix, annot = True)


   
   
# 🚀​ PRINCIPAL COMPONENT ANALYSIS (ACP) ---------------------------


# 🎯 Objectif / Principe ?
    

# 🔧 Normalisation des données 
mormalisation = StandardScaler()
norm_quali = mormalisation.fit_transform(df_quant)

# 🔧 Variables Supplémentaires (non active)

add_var = df_region_agg.filter(regex = "deaths", axis = 1).columns.tolist()

add_var_df = df_region_agg[add_var]

# 🔧 Variables Actives

active_var = [col for col in df_region_agg.columns if col not in add_var]

active_var_df = df_region_agg[active_var]
 



# 💻 Specification / Estimation du Modèle ACP sur les données actives -------

# Arguments de la fonction PCA() avec (help(PCA))

# ?PCA
"""
PCA(
    standardize=True,
    n_components=5,
    ind_weights=None,
    var_weights=None,
    ind_sup=None,
    quanti_sup=None,
    quali_sup=None,
    parallelize=False,
)
"""

# Specification du modèle ACP

PCA(df_region_agg)

res_pca = PCA()

# Entraînement du modèle (ACP sur les variables actives)

res_pca.fit(active_var_df)

# 💡 Critères pour choisir ?




# 👀 Affichage des valeurs propres (Inertie Totale) ----
res_pca.explained_variance_.tolist() # Alternative
print(res_pca.eig_)
# print(get_eig(res_pca))


# 📈 VIZ des Valeurs propres (Inertie Totale) -------

print(fviz_screeplot(res_pca, choice = "eigenvalue"))

# print(fviz_screeplot(res_pca, choice ="proportion")) # proportion
  

# 📝 Résumé (Sommaire) des résultats de l'ACP ----

summaryPCA(res_pca)


# 📢 INTERPRETATION DES RESULTATS --------------------------------------

# 📊 Representation Graphique : Nuage des Individus / Cercle de corrélation


# 📈 Nuage des Individus (Regions) ------------------

print(fviz_pca_ind(res_pca, repel = True))

# Les Individus les plus contributeurs sur l'axe 1 

print(fviz_contrib(res_pca, choice="ind", axis=0, top_contrib=10))

# Les Individus les plus contributeurs sur l'axe 2

print(fviz_contrib(res_pca, choice="ind", axis=1, top_contrib=10))



# 📈 Cercle de corrélation des Variables --------------

print(fviz_pca_var(res_pca))

# Les Variables les plus contributeurs sur l'axe 1 

print(fviz_contrib(res_pca, choice="var", axis=0, top_contrib=10))


# Les Variables les plus contributeurs sur l'axe 2

print(fviz_contrib(res_pca, choice="var", axis=1, top_contrib=10))



# 💻 ACP des Variables Supplémentaires ------------------


# Specification du modèle ACP (variables actives + supplémentaires)

res_pca_sup = PCA(
    quanti_sup = [7, 8, 9], # Indices des variables supplémentaires
)

# Entraînement du modèle ACP (variables actives + supplémentaires)

res_pca_sup.fit(
        pd.concat([active_var_df, add_var_df], axis=1)
)


# 📈 Cercle de Corrélation des Variables (avec Var Supp) ---------

print(fviz_pca_var(res_pca_sup))



# 🎯 Graphe biplot (Variables-Individus) avec les variables supplémentaires ----

fviz_pca_biplot(res_pca_sup, repel = True) # Biplot graph (Variables-Individuals) with additional variables





# --------------------------------- FIN -------------------------------------