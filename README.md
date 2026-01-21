# Aprendizado-de-Maquina-com-Regressão-Linear
Análise de um dataset global usando Regressão Linear

import kagglehub
import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Baixar dataset
path = kagglehub.dataset_download("aliiihussain/daily-global-stock-market-indicators")
print("Path to dataset files:", path)

# Listar arquivos
print(os.listdir(path))

# Carregar dataset
df = pd.read_csv(os.path.join(path, "Daily_Global_Stock_Market_Indicators.csv"))

# Renomear colunas
df = df.rename(columns={
    "Open": "open_price",
    "High": "high_price",
    "Low": "low_price",
    "Close": "close_price",
    "Volume": "volume_traded",
    "Daily_Change_Percent": "daily_change_pct"
})

# Features e target
X = df[["open_price", "high_price", "low_price", "volume_traded", "daily_change_pct"]]
y = df["close_price"]

# Dividir em treino/teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalizar
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Treinar regressão linear
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Avaliar
y_pred = model.predict(X_test_scaled)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("MSE:", mse)
print("RMSE:", rmse)
print("R²:", r2_score(y_test, y_pred))
