import os, gc, time
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from catboost import CatBoostClassifier, Pool

# Настройки
SEED = 42
N_SPLITS = 5  # Увеличим количество фолдов
LR = 0.03  # Увеличим learning rate
DEPTH = 6  # Увеличим глубину
ITERATIONS = 1000  # Больше итераций
ES_ROUNDS = 50  # Больше терпения для early stopping
L2_REG = 3.0
RUN_NAME = "catboost_improved"

TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"

def set_seed(seed=SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)

set_seed()

def detect_columns(df: pd.DataFrame):
    """Определяем имя таргета и id-колонки, если есть."""
    target_candidates = ["target", "type", "label", "y"]
    id_candidates = ["object_id", "idx", "id"]
    target_col = next((c for c in target_candidates if c in df.columns), None)
    id_col = next((c for c in id_candidates if c in df.columns), None)
    if target_col is None:
        raise ValueError("Не найдена колонка с таргетом (ожидались: target/type/label/y).")
    return target_col, id_col

def get_feature_lists(df: pd.DataFrame, target_col: str, id_col: Optional[str]):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in [target_col, id_col]:
        if col and col in num_cols:
            num_cols.remove(col)
        if col and col in cat_cols:
            cat_cols.remove(col)
    return num_cols, cat_cols

print("Загрузка данных...")
df = pd.read_csv(TRAIN_PATH)
print(f"Train shape: {df.shape}")

target_col, id_col = detect_columns(df)
print(f"Target column: {target_col}, ID column: {id_col}")

# Анализ распределения классов
print("\nРаспределение классов:")
print(df[target_col].value_counts().sort_index())
print("\nПропорции классов:")
print(df[target_col].value_counts(normalize=True).sort_index())

num_cols, cat_cols = get_feature_lists(df, target_col, id_col)
print(f"\nЧисловые признаки: {len(num_cols)}")
print(f"Категориальные признаки: {len(cat_cols)} -> {cat_cols}")

for c in cat_cols:
    df[c] = df[c].astype("category")

# Разделяем фичи/цель
feature_cols = [c for c in df.columns if c not in {target_col, id_col}]
X = df[feature_cols].copy()
y = df[target_col].copy()

# Индексы категориальных признаков
cat_idx = [X.columns.get_loc(c) for c in cat_cols if c in X.columns]

print(f"\nФорма данных: X={X.shape}, y={y.shape}")

# Проверка на пропуски
print("\nПропуски в данных:")
missing = X.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
else:
    print("Пропусков нет")

# Кросс-валидация и обучение
print(f"\n{'='*60}")
print("НАЧАЛО КРОСС-ВАЛИДАЦИИ")
print(f"{'='*60}")

cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
oof_pred = np.empty(len(X), dtype=object)
oof_proba = np.zeros((len(X), len(np.unique(y))))  # Для вероятностей
fold_models: List[CatBoostClassifier] = []
fold_scores = []
start_time = time.time()

params = dict(
    loss_function="MultiClass",
    eval_metric="TotalF1:average=Macro",  # Используем Macro F1 для валидации
    learning_rate=LR,
    depth=DEPTH,
    l2_leaf_reg=L2_REG,
    random_strength=1.0,
    bagging_temperature=0.5,
    auto_class_weights="Balanced",
    border_count=254,  # Больше границ для числовых признаков
    iterations=ITERATIONS,
    early_stopping_rounds=ES_ROUNDS,
    allow_writing_files=False,
    thread_count=-1,
    random_state=SEED,
    verbose=100
)

for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y), 1):
    print(f"\n{'='*60}")
    print(f"Fold {fold}/{N_SPLITS}")
    print(f"{'='*60}")

    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

    print(f"Train size: {len(X_tr)}, Val size: {len(X_val)}")

    train_pool = Pool(X_tr, y_tr, cat_features=cat_idx)
    valid_pool = Pool(X_val, y_val, cat_features=cat_idx)

    model = CatBoostClassifier(**params)
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True)

    # Предсказания
    y_val_pred = model.predict(valid_pool).astype(object).ravel()
    y_val_proba = model.predict_proba(valid_pool)

    score = f1_score(y_val, y_val_pred, average="macro")
    fold_scores.append(score)
    oof_pred[val_idx] = y_val_pred
    oof_proba[val_idx] = y_val_proba
    fold_models.append(model)

    print(f"\nFold {fold} результаты:")
    print(f"Macro F1 = {score:.5f}")
    print(f"Best iteration: {model.get_best_iteration()}")

elapsed = time.time() - start_time
print(f"\n{'='*60}")
print("РЕЗУЛЬТАТЫ КРОСС-ВАЛИДАЦИИ")
print(f"{'='*60}")

oof_macro_f1 = f1_score(y, oof_pred, average="macro")
print(f"\nOOF Macro F1: {oof_macro_f1:.5f}")
print(f"Фолды: {[f'{s:.5f}' for s in fold_scores]}")
print(f"Среднее: {np.mean(fold_scores):.5f} ± {np.std(fold_scores):.5f}")
print(f"Время обучения: {elapsed:.1f} сек")

print("\nДетальный отчёт по классам (OOF):")
print(classification_report(y, oof_pred, digits=4))

labels_order = sorted(y.unique().tolist())
cm = pd.DataFrame(
    confusion_matrix(y, oof_pred, labels=labels_order),
    index=[f"true_{c}" for c in labels_order],
    columns=[f"pred_{c}" for c in labels_order]
)
print("\nConfusion matrix (OOF):")
print(cm)

# Финальная модель на всём train
print(f"\n{'='*60}")
print("ОБУЧЕНИЕ ФИНАЛЬНОЙ МОДЕЛИ")
print(f"{'='*60}")

best_iters = [m.get_best_iteration() or ITERATIONS for m in fold_models]
final_iters = int(np.clip(np.mean(best_iters), 100, ITERATIONS))
print(f"Используем {final_iters} итераций (среднее по фолдам)")

final_params = {**params, "iterations": final_iters, "early_stopping_rounds": None}
final_model = CatBoostClassifier(**final_params)
final_pool = Pool(X, y, cat_features=cat_idx)
final_model.fit(final_pool)

# Сохранение модели
model_path = f"{RUN_NAME}_model.cbm"
final_model.save_model(model_path)
print(f"\nМодель сохранена: {model_path}")

# Feature importance
feat_imp = pd.Series(
    final_model.get_feature_importance(prettified=False),
    index=feature_cols
).sort_values(ascending=False)

print("\nTop 15 важных признаков:")
print(feat_imp.head(15))

feat_imp.to_csv(f"{RUN_NAME}_feature_importance.csv")

# Загрузка тестовых данных и предсказание
print(f"\n{'='*60}")
print("ПРЕДСКАЗАНИЕ НА ТЕСТОВОМ НАБОРЕ")
print(f"{'='*60}")

df_test = pd.read_csv(TEST_PATH)
print(f"Test shape: {df_test.shape}")

# Сохраняем ID
test_ids = df_test[id_col].values

# Подготовка тестовых данных
for c in cat_cols:
    if c in df_test.columns:
        df_test[c] = df_test[c].astype("category")

X_test = df_test[feature_cols].copy()
test_pool = Pool(X_test, cat_features=cat_idx)

# Предсказания (усреднение по всем фолдам для стабильности)
print("Предсказания с использованием ансамбля из всех фолдов...")
test_proba_avg = np.zeros((len(X_test), len(labels_order)))

for i, model in enumerate(fold_models, 1):
    proba = model.predict_proba(test_pool)
    test_proba_avg += proba
    print(f"Фолд {i} обработан")

test_proba_avg /= len(fold_models)
test_pred = [labels_order[i] for i in np.argmax(test_proba_avg, axis=1)]

print(f"\nПредсказания распределение:")
pred_counts = pd.Series(test_pred).value_counts().sort_index()
print(pred_counts)

# Создание submission
print(f"\n{'='*60}")
print("СОЗДАНИЕ SUBMISSION FILE")
print(f"{'='*60}")

submission = pd.DataFrame()
submission[id_col] = test_ids

# Создаем one-hot encoding для каждого класса
for i, class_name in enumerate(labels_order):
    submission[class_name] = (np.array(test_pred) == class_name).astype(int)

print(f"\nSubmission shape: {submission.shape}")
print("\nПервые строки:")
print(submission.head(10))

# Проверка корректности
assert submission.shape[0] == len(X_test), "Неверное количество строк"
assert submission.shape[1] == len(labels_order) + 1, "Неверное количество колонок"
assert submission.iloc[:, 1:].sum(axis=1).eq(1).all(), "Каждая строка должна иметь ровно одну 1"

submission_path = "submission.csv"
submission.to_csv(submission_path, index=False)
print(f"\nSubmission сохранён: {submission_path}")

print(f"\n{'='*60}")
print("ГОТОВО!")
print(f"{'='*60}")
print(f"OOF Macro F1: {oof_macro_f1:.5f}")
print(f"Submission: {submission_path}")
