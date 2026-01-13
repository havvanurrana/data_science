#VERİ BİLİMİ

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.decomposition import PCA
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, \
    classification_report
import warnings
feature_names = [
    'radius', 'texture', 'perimeter', 'area', 'smoothness',
    'compactness', 'concavity', 'concave points', 'symmetry', 'fractal_dimension'
]
column_names = ['ID', 'Diagnosis']
for name in feature_names: column_names.append(f'{name}_mean')
for name in feature_names: column_names.append(f'{name}_se')
for name in feature_names: column_names.append(f'{name}_worst')

file_path = 'wdbc.data'

try:
    df = pd.read_csv(
        file_path,
        header=None,
        sep=',',
        names=column_names,
        index_col=0
    )
except FileNotFoundError:
    print(f"HATA: Dosya '{file_path}' bulunamadı. Lütfen dosyanın, kodu çalıştırdığınız dizinde olduğundan emin olun.")
    raise

print("--- Ödev-1: VERİ YAPISI ANALİZİ VE İSTATİSTİKLER ---")
initial_rows = df.shape[0]
print(f"Başlangıç Gözlem Sayısı (Satır Sayısı): {initial_rows}")
print(f"Değişken Bilgisi (Sütun Sayısı): {df.shape[1]}")

initial_missing_count = df.isnull().sum().sum()

print("\n--- Sayısal Değişkenler İçin Betimsel İstatistikler (Silme Sonrası) ---")
numerical_stats = df.select_dtypes(include=np.number).describe().T
print(numerical_stats[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']].head(10))

print("\n--- Kategorik Değişken (Diagnosis) Sınıf Sayıları ve Frekansları ---")
print("Sınıf Sayıları:")
print(df['Diagnosis'].value_counts())
print("\nSınıf Frekansları (Yüzde):")
print((df['Diagnosis'].value_counts(normalize=True) * 100).round(2))

sns.set_style("whitegrid")
print("\n--- Ödev-2 Görselleştirme Başladı ---")

plt.figure(figsize=(6, 4))
sns.countplot(x='Diagnosis', data=df, palette='viridis')
plt.title('Kanser Teşhis Türlerinin Sayısal Dağılımı', fontsize=14)
plt.xlabel('Teşhis (B: İyi Huylu, M: Kötü Huylu)', fontsize=12)
plt.ylabel('Örnek Sayısı (Hasta)', fontsize=12)
plt.show()

selected_features = ['radius_mean', 'texture_mean', 'perimeter_mean']

plt.figure(figsize=(15, 5))
for i, feature in enumerate(selected_features):
    plt.subplot(1, 3, i + 1)
    sns.boxplot(x='Diagnosis', y=feature, data=df, palette='Set2')
    plt.title(f'{feature.replace("_", " ").title()} Dağılımı (Kanser Türüne Göre)', fontsize=12)
    plt.xlabel('Teşhis', fontsize=10)
    plt.ylabel(feature.title(), fontsize=10)

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
sns.scatterplot(
    x='radius_mean',
    y='area_mean',
    hue='Diagnosis',
    data=df,
    palette={'M': 'red', 'B': 'green'},
    s=50
)
plt.title('Ortalama Yarıçap ve Alan Arasındaki İlişki', fontsize=14)
plt.xlabel('Ortalama Yarıçap (radius_mean)', fontsize=12)
plt.ylabel('Ortalama Alan (area_mean)', fontsize=12)
plt.legend(title='Teşhis')
plt.show()

mean_cols = [col for col in df.columns if col.endswith('_mean')]
correlation_matrix = df[mean_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap='coolwarm',
    cbar=True,
    linewidths=.5,
)
plt.title('Ortalama Özellikler Arası Korelasyon Isı Haritası', fontsize=14)
plt.show()

#3
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

feature_names = [
    'radius', 'texture', 'perimeter', 'area', 'smoothness',
    'compactness', 'concavity', 'concave points', 'symmetry', 'fractal_dimension'
]
column_names = ['ID', 'Diagnosis']
for name in feature_names: column_names.append(f'{name}_mean')
for name in feature_names: column_names.append(f'{name}_se')
for name in feature_names: column_names.append(f'{name}_worst')

file_path = 'wdbc.data'
try:
    df = pd.read_csv(
        file_path,
        header=None,
        sep=',',
        names=column_names,
        index_col=0,
        na_values=['?', ' ']
    )
except:
    file_path_zip = 'breast+cancer+wisconsin+diagnostic.zip/wdbc.data'
    df = pd.read_csv(
        file_path_zip,
        header=None,
        sep=',',
        names=column_names,
        index_col=0,
        na_values=['?', ' ']
    )

initial_df_shape = df.shape
print("--- BAŞLANGIÇ VERİ YAPISI ---")
print(f"Gözlem Sayısı (Satır): {initial_df_shape[0]}")
print(f"Değişken Sayısı (Sütun): {initial_df_shape[1]}")
print(f"İlk 5 Satır Örnek Görüntüsü:\n{df.head()}")


def iqr_capper(df, col):
    """IQR yöntemine göre aykırı değerleri tespit eder ve baskılar (capping)."""
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers_to_correct = df[col].dropna()[(df[col] < lower_limit) | (df[col] > upper_limit)]
    outliers_count = outliers_to_correct.count()

    # Baskılama (Capping) işlemi
    df.loc[(df[col] < lower_limit), col] = lower_limit
    df.loc[(df[col] > upper_limit), col] = upper_limit

    return outliers_count


print("\n--- 1. AYKIRI DEĞER TESPİTİ VE DÜZELTME (IQR Baskılama) ---")
total_outliers_corrected = 0
numerical_cols = df.select_dtypes(include=np.number).columns
outlier_details = {}
for col in numerical_cols:
    count = iqr_capper(df, col)
    total_outliers_corrected += count
    if count > 0:
        outlier_details[col] = count

print("Aykırı Değerler Düzeltme Tablosu (Değişken Bazlı):")
for col, count in outlier_details.items():
    print(f"[{col:<25}] Düzeltilen Aykırı Sayısı: {count}")

print(f"\nTOPLAM Aykırı Değer Tespit Edildi ve Baskılandı: {total_outliers_corrected} adet")

print("\nDüzeltme Sonrası Sayısal Değişkenlerin Özet Bilgisi (İlk 5 Sütun):")
print(df[numerical_cols].describe().head())
print("\nDüzeltme Sonrası Satır/Özet Bilgisi (Satır Sayısı):")
print(f"Düzeltme Sonrası Gözlem Sayısı (Satır): {df.shape[0]} (Aykırı değerler satır silmediği için aynı kalır)")

aykiri_cozulmus_file = 'wdbc_aykiri_cozulmus.csv'
df.to_csv(aykiri_cozulmus_file, index=True)
print(f"\nVeri Seti: '{aykiri_cozulmus_file}' olarak KAYDEDİLMİŞTİR.")

print("\n--- 2. EKSİK VERİ TESPİTİ VE TEMİZLİĞİ (MANUEL OLUŞTURULAN) ---")
missing_data_count = df.isnull().sum()
missing_data_percent = (df.isnull().sum() / df.shape[0]) * 100

missing_df_table = pd.DataFrame({
    'Eksik Sayısı': missing_data_count,
    'Eksik Yüzdesi': missing_data_percent.round(2)
}).sort_values(by='Eksik Sayısı', ascending=False)

missing_df_filtered = missing_df_table[missing_df_table['Eksik Sayısı'] > 0]

print("\nEksik Veri Sayım Tablosu (PDF Çıktısı):")
if missing_df_filtered.empty:
    print("Veri setinde hiç eksik değer bulunmamaktadır. Temizlik adımı atlanacaktır.")
else:
    print(missing_df_filtered)

if not missing_df_filtered.empty:
    numeric_cols = df.select_dtypes(include=np.number).columns
    df_cleaned = df.fillna(df[numeric_cols].mean())
    df = df_cleaned
    final_missing_count = df.isnull().sum().sum()
    print(f"\nEksik Veri Temizliği Uygulandı (Ortalama ile Doldurma).")
    print(f"Doldurma Sonrası TOPLAM Eksik Veri Sayısı: {final_missing_count}")

else:
    print("\nEksik veri zaten temizlenmiş veya bulunamamıştır. Doldurma adımı atlanmıştır.")
eksik_cozulmus_file = 'wdbc_eksik_cozulmus.csv'
df.to_csv(eksik_cozulmus_file, index=True)
print(f"Veri Seti: '{eksik_cozulmus_file}' olarak KAYDEDİLMİŞTİR.")

print("\n--- 3. DEĞİŞKEN DÖNÜŞÜMLERİ ---")

print("A) Hedef Değişken Dönüşümü (Diagnosis - Label Encoding):")
print(f"Dönüşüm Öncesi Örnek Veri:\n{df['Diagnosis'].head()}")

df['Diagnosis'] = df['Diagnosis'].map({'M': 1, 'B': 0})

print(f"\nDönüşüm Sonrası Örnek Veri:\n{df['Diagnosis'].head()}")

print("\nB) Bağımsız Kategorik Değişken Dönüşümü (One-Hot Encoding):")

kategorik_cols = df.select_dtypes(include='object').columns.tolist()

if not kategorik_cols:
    print("Diagnosis haricinde kategorik bağımsız değişken bulunmamaktadır. One-Hot Encoding adımı atlanmıştır.")
    df_final = df.copy()
else:
    df_final = pd.get_dummies(df, c77olumns=kategorik_cols, drop_first=True)
    print(f"One-Hot Encoding uygulandı. Dönüşüm Öncesi Sütun Sayısı: {df.shape[1]}")
    print(f"Sonrası Sütun Sayısı: {df_final.shape[1]}")

print("\n--- NİHAİ VERİ SETİ ÖZETİ ---")
print(f"Dönüşüm Öncesi Sütun Sayısı: {initial_df_shape[1]}")
print(f"Dönüşüm Sonrası Sütun Sayısı: {df_final.shape[1]}")
print(f"Örnek Final Veri Seti Görüntüsü (İlk 3 Satır):\n{df_final.head(3)}")

nihai_file = 'wdbc_on_islenmis_final.csv'
df_final.to_csv(nihai_file, index=True)
print(f"\nVeri Seti, tüm Ön İşleme adımları tamamlanarak '{nihai_file}' olarak KAYDEDİLMİŞTİR.")

#4

# --- 1. VERİ YÜKLEME VE HAZIRLIK (Ödev 3'ten Sonraki Temiz Veri) ---

file_path = 'wdbc_on_islenmis_final.csv'
try:
    df = pd.read_csv(file_path, index_col=0)
except FileNotFoundError:
    print("HATA: 'wdbc_on_islenmis_final.csv' dosyası bulunamadı. Lütfen dosya yolunu kontrol edin.")
    raise

Y = df['Diagnosis']
X = df.drop('Diagnosis', axis=1)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.30, random_state=42, stratify=Y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

results_list = []

# --- 2. MODEL DEĞERLENDİRME FONKSİYONU ---

def evaluate_model(model, params, model_name, X_train_data, X_test_data, Y_train_data, Y_test_data):
    print(f"\n--- {model_name} Modeli Eğitiliyor ---")

    grid_search = GridSearchCV(model, params, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train_data, Y_train_data)

    best_model = grid_search.best_estimator_
    Y_pred = best_model.predict(X_test_data)

    accuracy = accuracy_score(Y_test_data, Y_pred)
    report = classification_report(Y_test_data, Y_pred, output_dict=True, zero_division=0)

    avg_precision = report['weighted avg']['precision']
    avg_recall = report['weighted avg']['recall']
    avg_f1_score = report['weighted avg']['f1-score']

    cm = confusion_matrix(Y_test_data, Y_pred)
    TN = cm[0, 0]
    FP = cm[0, 1]
    specificity = TN / (TN + FP) if (TN + FP) != 0 else 0.0

    recall_class_1 = report['1']['recall']

    # İSTENEN KOD ÇIKTILARI
    print(f"1. Model Adı: {model_name}")
    print(f"2. Seçilen En İyi Hiperparametreler: {grid_search.best_params_}")
    print(f"3. Test Veri Seti Doğruluğu (Accuracy): {accuracy:.4f}")
    print(f"4. Ortalama Precision (Kesinlik): {avg_precision:.4f}")
    print(f"   Ortalama Recall (Duyarlılık): {avg_recall:.4f}")
    print(f"   Ortalama F1-score: {avg_f1_score:.4f}")
    print(f"   Özgüllük (Specificity) [Sınıf 0 için]: {specificity:.4f}")
    print(f"   Duyarlılık (Sensitivity/Recall) [Sınıf 1 için]: {recall_class_1:.4f}")

    results_list.append({
        'Model Adı': model_name,
        'Accuracy': accuracy,
        'Precision': avg_precision,
        'Recall': avg_recall,
        'F1-score': avg_f1_score,
        'Specificity': specificity,
        'Recall (Malignant)': recall_class_1
    })


# --- 3. MODELLERİN EĞİTİMİ VE DEĞERLENDİRİLMESİ ---

# MODEL 1: LOJİSTİK REGRESYON (ÖLÇEKLENDİRİLMİŞ VERİ)
lr_params = {'C': [0.1, 1, 10], 'penalty': ['l2']}
lr_model = LogisticRegression(solver='liblinear', random_state=42)
evaluate_model(lr_model, lr_params, "Lojistik Regresyon", X_train_scaled, X_test_scaled, Y_train, Y_test)

# MODEL 2: KARAR AĞAÇLARI (ÖLÇEKLENDİRİLMEMİŞ VERİ)
dt_params = {'max_depth': [3, 5, 7], 'min_samples_split': [2, 5, 10]}
dt_model = DecisionTreeClassifier(random_state=42)
evaluate_model(dt_model, dt_params, "Karar Ağaçları", X_train, X_test, Y_train, Y_test)

# MODEL 3: YAPAY SİNİR AĞLARI (ÖLÇEKLENDİRİLMİŞ VERİ)
ysa_params = {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'alpha': [0.001, 0.01, 0.1], 'max_iter': [500]}
ysa_model = MLPClassifier(random_state=42, activation='relu')
evaluate_model(ysa_model, ysa_params, "Yapay Sinir Ağları", X_train_scaled, X_test_scaled, Y_train, Y_test)

# MODEL 4: RANDOM FOREST (ÖLÇEKLENDİRİLMEMİŞ VERİ)
rf_params = {'n_estimators': [50, 100], 'max_depth': [5, 10], 'min_samples_leaf': [1, 2]}
rf_model = RandomForestClassifier(random_state=42)
evaluate_model(rf_model, rf_params, "Random Forest", X_train, X_test, Y_train, Y_test)

# --- 4. SONUÇ TABLOSU VE DEĞERLENDİRME METNİ ---

results_df = pd.DataFrame(results_list)
results_df_table = results_df[['Model Adı', 'Accuracy', 'Precision', 'Recall', 'F1-score']]
results_df_table[['Accuracy', 'Precision', 'Recall', 'F1-score']] = (
            results_df_table[['Accuracy', 'Precision', 'Recall', 'F1-score']] * 100).round(2)

print("\n\n--- TÜM MODELLERİN TEST SONUÇLARI ÖZET TABLOSU ---")
print(results_df_table.to_markdown(index=False))
metric_cols = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'Recall (Malignant)', 'Specificity']
all_metrics_df = results_df[metric_cols]

best_model_row = results_df.loc[results_df['Accuracy'].idxmax()]
best_accuracy = best_model_row['Accuracy'] * 100
best_model_name = best_model_row['Model Adı']
best_recall_malignant = results_df['Recall (Malignant)'].max() * 100
best_specificity = results_df['Specificity'].max() * 100
max_value = all_metrics_df.values.max()
best_metric_col = all_metrics_df.max().idxmax()
best_model_for_metric = results_df.loc[results_df[best_metric_col].idxmax()]
best_model_name_overall = best_model_for_metric['Model Adı']
best_model_accuracy = best_model_for_metric['Accuracy'] * 100
best_recall_malignant = results_df['Recall (Malignant)'].max() * 100

print("\n\n--- GENEL DEĞERLENDİRME METNİ ---")

print(f" En başarılı model: {best_model_name_overall } modelidir.")

print(f" Hangi metrik açısından en iyi performansı gösterdiği: Analiz edilen tüm modeller arasında en yüksek tekil performans, {best_metric_col} ({max_value:.4f}) metriğinde gözlemlenmiştir.")
print(f"   (Ancak Makine Öğrenimi pratiğinde genel başarı için 'Accuracy', hayati risk için 'Duyarlılık/Recall' metrikleri birincil kabul edilir.)")
print(f"   Genel sınıflandırma başarısı (Accuracy) açısından en yüksek performans %{best_model_accuracy:.2f} ile **{best_model_name_overall}** modeline aittir.")
print(f" Bu performansın olası nedenleri: {best_model_name_overall} modelinin başarısının temel nedeni, Ödev 2'de görselleştirdiğimiz gibi, veri setindeki sınıfların (Malignant/Benign) uzayda lineer ve non-lineer modeller tarafından kolayca ayrılabilir olmasıdır. Lojistik Regresyon gibi basit lineer modellerin bile bu kadar yüksek doğruluk göstermesi, verinin bu net ayrımını kanıtlar.")


#5 - BOYUT AZALTMA
warnings.filterwarnings('ignore')

# 1. VERİYİ YÜKLEME VE SÜTUN İSİMLERİNİ TANIMLAMA
feature_names = [
    'radius', 'texture', 'perimeter', 'area', 'smoothness',
    'compactness', 'concavity', 'concave points', 'symmetry', 'fractal_dimension'
]
column_names = ['ID', 'Diagnosis']
for name in feature_names: column_names.append(f'{name}_mean')
for name in feature_names: column_names.append(f'{name}_se')
for name in feature_names: column_names.append(f'{name}_worst')

file_path = 'wdbc.data'
df = pd.read_csv(
    file_path,
    header=None,
    sep=',',
    names=column_names,
    index_col=0
)

# 2. ÖN İŞLEME (ÖDEV 3'ten): Diagnosis Label Encoding
# 'M' (Malignant) -> 1, 'B' (Benign) -> 0
df['Diagnosis'] = df['Diagnosis'].map({'M': 1, 'B': 0})
print("Ön İşleme: Diagnosis Label Encoding (M:1, B:0) tamamlandı.")

# 3. VERİ AYIRMA (TRAIN-TEST SPLIT)
X = df.drop('Diagnosis', axis=1)
Y = df['Diagnosis']

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.3,
    random_state=42,
    stratify=Y
)
print(f"Veri Ayırma (Train/Test) tamamlandı. Eğitim Seti Boyutu: {X_train.shape}")

# 4. ÖLÇEKLENDİRME (SCALING) - YSA ve PCA için Zorunlu
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

print(f"Veri Ölçeklendirme (StandardScaler) tamamlandı.")

# 5. METRİK HESAPLAMA FONKSİYONU
def get_metrics(Y_test, Y_pred, model_name):
    """Gerekli tüm metrikleri hesaplar ve bir sözlük (dictionary) olarak döndürür."""
    acc = accuracy_score(Y_test, Y_pred)
    prec_macro = precision_score(Y_test, Y_pred, average='macro')
    f1_macro = f1_score(Y_test, Y_pred, average='macro')

    # Sınıfa özel recall (duyarlılık) hesaplama (Confusion Matrix ile)
    cm = confusion_matrix(Y_test, Y_pred)

    # Recall (Sınıf 0: Benign - Özgüllük)
    recall_0 = cm[0, 0] / cm[0, :].sum() if cm[0, :].sum() > 0 else 0
    # Recall (Sınıf 1: Malignant - Duyarlılık/Sensitivity)
    recall_1 = cm[1, 1] / cm[1, :].sum() if cm[1, :].sum() > 0 else 0

    return {
        'Model': model_name,
        'Accuracy': acc,
        'Macro Precision': prec_macro,
        'Macro F1-score': f1_macro,
        'Recall (B)': recall_0,  # Benign (Özgüllük)
        'Recall (M)': recall_1  # Malignant (Duyarlılık)
    }


# 6. EN İYİ MODEL PARAMETRELERİ (Ödev 4'ten YSA)
BEST_MLP_PARAMS = {'alpha': 0.01, 'hidden_layer_sizes': (50, 50), 'max_iter': 500}
results = []

# --- A. ADIM 2: ORİJİNAL VERİ İLE MODELİN YENİDEN ÇALIŞTIRILMASI (BASELINE) ---
print("\n--- A. BASELINE MODELİ (Orijinal Boyut - 30 Özellik) Eğitiliyor ---")
mlp_original = MLPClassifier(random_state=42, **BEST_MLP_PARAMS)

# Eğitim (Ölçeklendirilmiş Orijinal Veri)
mlp_original.fit(X_train_scaled, Y_train)

# Tahmin
Y_pred_original = mlp_original.predict(X_test_scaled)

# Metrikler
metrics_original = get_metrics(Y_test, Y_pred_original, 'Orijinal Boyut (30 Özellik)')
results.append(metrics_original)
print(f"Orijinal Model Doğruluğu (Accuracy): {metrics_original['Accuracy']:.4f}")

# --- B. ADIM 3 & 4: BOYUT AZALTMA (PCA) VE YENİDEN EĞİTİM ---
print("\n--- B. BOYUT AZALTMA (PCA) Uygulanıyor (Değişken Projeksiyonu) ---")

# 1. PCA'nın SADECE EĞİTİM SETİNDE ÖĞRENİLMESİ (Data Leakage Önleme)
pca = PCA(n_components=0.95, random_state=42)
pca.fit(X_train_scaled)

n_components_pca = pca.n_components_
print(f"Varyansın %95'ini korumak için Seçilen Bileşen Sayısı: {n_components_pca}")
print(f"Boyutu Azaltılmış Veri Setinin Yeni Boyutu: ({X_train_scaled.shape[0]}, {n_components_pca})")

# 2. DÖNÜŞÜMÜN EĞİTİM VE TEST SETİNE UYGULANMASI
X_train_pca = pca.transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# 3. YSA MODELİNİN BOYUTU AZALTILMIŞ VERİ İLE YENİDEN EĞİTİLMESİ
print("\n--- C. PCA Model (Boyutu Azaltılmış) Eğitiliyor ---")
mlp_pca = MLPClassifier(random_state=42, **BEST_MLP_PARAMS)

# Eğitim (Boyutu Azaltılmış Veri Üzerinde)
mlp_pca.fit(X_train_pca, Y_train)

# Tahmin
Y_pred_pca = mlp_pca.predict(X_test_pca)

# Metrikler
metrics_pca = get_metrics(Y_test, Y_pred_pca, f'PCA Boyutu ({n_components_pca} Özellik)')
results.append(metrics_pca)
print(f"PCA Model Doğruluğu (Accuracy): {metrics_pca['Accuracy']:.4f}")

# 7. SONUÇLARIN KARŞILAŞTIRILMASI (ADIM 5)
results_df = pd.DataFrame(results).set_index('Model')
results_df = (results_df * 100).round(2)

print("\n\n--- ÖDEV 5: KARŞILAŞTIRMALI PERFORMANS SONUÇLARI (Yüzde %) ---")
print(results_df.to_markdown())
