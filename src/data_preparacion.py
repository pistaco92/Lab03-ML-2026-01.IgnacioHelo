import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from sklearn.base import BaseEstimator, TransformerMixin


class VIFPearsonWrapper(BaseEstimator, TransformerMixin):
    """
    Wrapper iterativo de selección de características basado en Pearson y VIF.
    """

    def __init__(self, vif_threshold=20):
        self.vif_threshold = vif_threshold
        self.features_to_keep_ = []

    def _calculate_single_vif(self, df, feature_name):
        """
        Calcula el VIF de una sola variable contra el resto del dataframe.
        Se añade una constante para asegurar que el cálculo matemático sea correcto
        (statsmodels asume datos centrados si no hay constante).
        """
        X = add_constant(df)
        feature_idx = X.columns.get_loc(feature_name)
        # Manejo de errores por si la matriz es singular (multicolinealidad perfecta)
        try:
            vif = variance_inflation_factor(X.values, feature_idx)
        except np.linalg.LinAlgError:
            vif = float('inf')
        return vif

    def fit(self, X, y=None):
        # Asegurarnos de trabajar con un DataFrame de Pandas
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        df_temp = X.copy()

        while True:
            # 1. Calcular VIF para todas las variables actuales
            vifs = [self._calculate_single_vif(df_temp, col) for col in df_temp.columns]
            pdVif = pd.Series(vifs, index=df_temp.columns)
            
            max_vif_value = pdVif.max()

            if max_vif_value <= self.vif_threshold:
                break

            # 2. Identificar la variable con el VIF más alto
            feature_to_drop = pdVif.idxmax()

            # Eliminar la variable con mayor VIF e iterar
            df_temp = df_temp.drop(columns=[feature_to_drop])

        self.features_to_keep_ = df_temp.columns.tolist()
        return self

    def transform(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        # Retornar solo las columnas seleccionadas
        return X[self.features_to_keep_]