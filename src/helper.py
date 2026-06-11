import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

def vif_df(df, columnas_calculo):
    df_vif = pd.DataFrame(index=columnas_calculo)
    df_vif["VIF"] = [variance_inflation_factor(df[columnas_calculo].values, i) for i in range(len(df[columnas_calculo].columns))]
    return df_vif
