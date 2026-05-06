
#=================== Analyse Factorielle des Correspondances (AFC) ==================


#=========================================================================#
# Projet : Sénégal (2008-2022) :                                          #
#          - Identifier des tendances saisonnières                        # 
#          - Regrouper les régions selon leur profil paludique            #
#          - Mettre en évidence les associations entre mois et régions    #
#          - Faciliter la prise de décision en santé publique             #
# Auteur : Abdel Said Chaihane,                                             #
# Profil : Data scientist                                        # 
# Début  : 28/05/2025                                                     #
#=========================================================================#



# 📦 LIBRARIES ------------------------------------------------------------------

import numpy as np
import pandas as pd
import scipy.stats as sp
import seaborn as sns
import matplotlib.pyplot as plt
from scientisttools import (
    CA, summaryCA, get_eig, 
    fviz_eig, fviz_ca_row, 
    fviz_ca_col, fviz_contrib, 
    fviz_cos2, fviz_ca_biplot 
    )

import warnings
warnings.filterwarnings("ignore")

# !pip install --upgrade pingouin


# 💾 LOAD DATA -----------------------------------------------------------------

malaria = pd.read_excel("data/Donnees_Paludisme_2008_2022.xlsx", 
                        na_values = ["ND", "n/a", "None", " "], keep_default_na = "NA")

# Affichage des données
malaria.head()
malaria.tail()

# Infos sur structure des variables
malaria.info()

# Données manquantes
malaria.isnull().sum()

# Lister les colonnes
malaria.columns.to_list()

# 🧹 Data Cleaning ----------------------

# Fonction pour nettoyer les noms de colonnes (similaire à janitor::clean_names)
def clean_names(df):
    df.columns = (
        df.columns.str.strip()  # Supprime les espaces à gauche et à droite
                  .str.lower()  # Colonnes en miniscule     
                  .str.replace(" ", "_")    # Remplacer les espcaes par des underscore
                  .str.replace(".", "_")    # Remplacer les points par des underscore
                  .str.replace("__", "_")   # Remplacer les doubles underscore par un seul underscore
    )
    return df
 
# 🛠️ Applay cleaning function ------------
data = clean_names(malaria)




# ⚙️ FEATURES ENGINEERING -------------------------------------------------------

# Lister les colonnes
data.columns.to_list()  

# Modalités de la colonne 'regions'
data.regions.unique()

# Modalités de la colonne 'mois'
data.mois.unique() 

# Selectionner les colonnes d'intérêt + Renommage + Recodage des valeurs (Regions)
df = data[
    [
    'regions', 
    'mois', 
    'nb_de_cas_testés_positifs'
    ]
] \
.rename(
    {
    'mois':'months', 
    'nb_de_cas_testés_positifs':'malaria_case'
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
    ), 
    months = lambda x: x['months'].str.strip()
)

df.info()

df.columns.tolist()

df.regions.unique()

df.months.unique()

# Analyse univariée ---------------------------------------------------

# Nombre de cas testés positifs au paludisme
df.describe(include = "int")

sns.histplot(data = df, bins = 25, x = 'malaria_case', color = '#138d75', edgecolor = "white")
plt.xlabel("Tests TDR Positfs")
plt.ylabel("Fréquence")
plt.title("Distribution du Nombre de Test TDR Positif")

# Nombre de cas testés positifs suivant les mois
df_test_mois = df[['months','malaria_case']] \
    .groupby(['months'], as_index = False) \
    .agg({'malaria_case' : 'sum'}) \
    .sort_values(ascending = False, by = 'malaria_case')
    
sns.barplot(data = df_test_mois, x = 'months', y = 'malaria_case', color = '#cb4335')
plt.xticks(rotation = 90)
plt.xlabel("Mois")
plt.ylabel("Nombre de cas")
plt.title("Répartition des cas par mois")

# Nombre de cas testés positifs suivant les regions
df_test_regions = df[['regions','malaria_case']] \
    .groupby(['regions'], as_index = False) \
    .agg({'malaria_case' : 'sum'}) \
    .sort_values(ascending = False, by = 'malaria_case')
    
sns.barplot(data = df_test_regions, x = 'regions', y = 'malaria_case', color = '#cb4335')
plt.xticks(rotation = 90)
plt.xlabel("Régions")
plt.ylabel("Nombre de cas")
plt.title("Répartition des cas par région")

# ➕ Aggregation des Données (2008-2022) ------------------------------
# 𝄜 Tableau de Contingence des Nbre de cas en fonction des Regions / Mois


df_region_months = df \
    .groupby(['regions', 'months'], as_index = False) \
    .agg({'malaria_case' : 'sum'}) \
    .pivot(index = 'regions', columns = 'months', values = 'malaria_case')
    

df_region_months.columns

# regions = Index



# 📅 TABLEAUX DE PROFIL LIGNE ET COLONNE -----------------------------------------


# 🔗 Tableau en % de Profil Ligne (Regions) avec les Mois comme colonnes

row_percent_profile = df_region_months.copy()
row_percent_profile.loc["TOTAL_MONTH", :] = df_region_months.sum(axis=0)
row_percent_profile = row_percent_profile.apply(lambda x : 100*x/np.sum(x), axis=1).round(3)
row_percent_profile.loc[:, "TOTAL_REGIONS"] = row_percent_profile.sum(axis=1).round()


# 🔗 Tableau en % de Profil colonne (Mois) avec les Regions comme lignes 

col_percent_profile = df_region_months.copy()
col_percent_profile.loc[:, "TOTAL_REGIONS"] = df_region_months.sum(axis=1)
col_percent_profile = col_percent_profile.apply(lambda x : 100*x/np.sum(x), axis=0).round(3)
col_percent_profile.loc["TOTAL_MONTH", :] = col_percent_profile.sum(axis=0).round()

"""
🎤 Commentaire : 



"""



# 🔎 TEST de CHI-DEUX (X2) D'INDEPENDANCE DES VARIABLES ------------------------------

"""
Principe :

"""


# ✅ Application le test du Chi-deux d'indépendance ----

stat, pvalue, dof, expected = sp.chi2_contingency(df_region_months)
chisq_test = pd.DataFrame({"Statistic":stat, "dof":dof, "p-value":pvalue},
index = ["chi2 - test"])
print(chisq_test)


# ➡️ Interprétation des résultats du test du Chi-deux -----

if pvalue < 0.05:
    print("Rejet de l'hypothèse nulle : Les variables sont dépendantes.")
else:
    print("Non rejet de l'hypothèse nulle : Les variables sont indépendantes.")
    




# 🚀​  CORRESPONDENCE ANALYSIS (CA) --------------------------------------------------

# 🔧 Variables Actives

df_region_months.columns.to_list()

# 💻 Specification / Estimation du Modèle AFC sur les données actives -------

# Arguments de la fonction CA() avec (help(CA))

# ?CA
"""
CA(
    n_components=5,
    row_weights=None,
    row_sup=None,
    col_sup=None,
    quanti_sup=None,
    quali_sup=None,
    parallelize=False,
)

"""

# Specification du modèle AFC

res_ca = CA()

# Entraînement du modèle (AFC sur les variables actives)

res_ca.fit(df_region_months)

# 👀 Affichage des valeurs propres (Inertie Totale) ----

print(res_ca.eig_)
# print(get_eig(res_ca))

# 📝 Résumé (Sommaire) des résultats de l'AFC ----

summaryCA(res_ca, nb_element = 15)

# 📈 VIZ des Valeurs propres (Inertie Totale) -------

print(fviz_eig(res_ca, choice = "eigenvalue"))

# print(fviz_screeplot(res_pca, choice ="proportion")) # proportion
  

# 📢 INTERPRETATION DES RESULTATS --------------------------------------

# 📊 Representation Graphique : Nuage des Variables en Lignes / Colonnes


# Caractérisation de l'Axe 1️⃣

# 📈 Nuage de Points des variables en Ligne sur l'Axe 1 ----------

print(fviz_ca_row(res_ca, repel = True)) 

# Les Variables en ligne les plus contributives sur l'Axe 1

print(fviz_contrib(res_ca, choice = "row", axis = 0))

# Les Variables en ligne les mieux Représentées sur l'Axe 1

print(fviz_cos2(res_ca, choice = "row", axis = 0))


# 📈 Nuage de Points des variables en Colonnes l'Axe 1 ----------

print(fviz_ca_col(res_ca, repel = True)) 

# Les Variables en Colonnes les plus contributives sur l'Axe 1

print(fviz_contrib(res_ca, choice = "col", axis = 0))

# Les Variables en Colonnes les mieux Représentées sur l'Axe 1

print(fviz_cos2(res_ca, choice = "col", axis = 0))


"""

"""


# Caractérisation de l'Axe 2️⃣

# 📈 Nuage de Points des variables en Ligne sur l'Axe 2 ----------

print(fviz_ca_row(res_ca, repel = True)) 

# Les Variables en ligne les plus contributives sur l'Axe 2

print(fviz_contrib(res_ca, choice = "row", axis = 1))

# Les Variables en ligne les mieux Représentées sur l'Axe 2
print(fviz_cos2(res_ca, choice = "row", axis = 1))


# 📈 Nuage de Points des variables en Colonnes l'Axe 2 ----------

print(fviz_ca_col(res_ca, repel = True)) 

# Les Variables en Colonnes les plus contributives sur l'Axe 2

print(fviz_contrib(res_ca, choice = "col", axis = 1))

# Les Variables en Colonnes les mieux Représentées sur l'Axe 2
print(fviz_cos2(res_ca, choice = "col", axis = 1))

# 🎯 Graphe biplot (Variables lignes / colonnes) ----------------

print(fviz_ca_biplot(res_ca))

# --------------------------------- FIN -----------------------------

