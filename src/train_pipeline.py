import joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data' / 'processed'
MODEL_PATH = PROJECT_ROOT / 'models' / 'pipeline_k8.joblib'

FITUR = ['balance','balance_frequency','purchases_frequency','oneoff_purchases',
         'installments_purchases','cash_advance','credit_limit','payments',
         'prc_full_payment','tenure','payment_ratio','avg_purchase_per_trx']

LOG = ['payment_ratio','avg_purchase_per_trx','oneoff_purchases',
       'installments_purchases','payments','cash_advance','balance']


df = pd.read_csv(DATA_DIR / 'credit_card_fe.csv')

pipe = Pipeline([
    ('log', ColumnTransformer([('log1p', FunctionTransformer(np.log1p), LOG)],
                              remainder='passthrough')),
    ('scaler', StandardScaler()),
    ('kmeans', KMeans(n_clusters=8, n_init=10, random_state=42)),
])

pipe.fit(df[FITUR])
joblib.dump(pipe, MODEL_PATH)

# cek terhadap hasil cluster lama
lama = pd.read_csv(DATA_DIR / 'credit_card_clustered.csv')
baru = pipe.predict(df[FITUR])
print('Sama persis:', (baru == lama['cluster']).mean())
print(pd.crosstab(lama['cluster'], baru))
