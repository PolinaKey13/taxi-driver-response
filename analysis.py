import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Настройка графиков
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 60)
print("АНАЛИЗ ДАННЫХ ТАКСИ")
print("=" * 60)

# =======================================
# ЗАГРУЗКА ДАННЫХ
# =======================================
print("\n" + "=" * 60)
print("ЗАГРУЗКА ДАННЫХ")
print("=" * 60)

df = pd.read_excel('dataset_taxi.xls')
print(f"\nДанные загружены. Размер: {df.shape}")
print(f"Колонки: {list(df.columns)}")

# =======================================
# ЦЕЛЕВАЯ ПЕРЕМЕННАЯ
# =======================================
print("\n" + "=" * 60)
print("ЦЕЛЕВАЯ ПЕРЕМЕННАЯ (driver_response)")
print("=" * 60)

print("\nРаспределение:")
print(df['driver_response'].value_counts())
acceptance_rate = df['driver_response'].mean()
print(f"\nДоля принятых заказов: {acceptance_rate:.2%}")

# График
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
counts = df['driver_response'].value_counts().sort_index()
plt.bar(['Отказ (0)', 'Принятие (1)'], counts.values, color=['#ff6b6b', '#4ecdc4'])
plt.title('Распределение отклика водителя')

plt.subplot(1, 2, 2)
plt.pie(counts.values, labels=['Отказ', 'Принятие'], autopct='%1.1f%%',
colors=['#ff6b6b', '#4ecdc4'])
plt.title('Доля отказов и принятий')
plt.tight_layout()
plt.savefig('target_distribution.png')
plt.show()

# =======================================
# АНАЛИЗ ОШИБОК (-1.0)
# =======================================
print("\n" + "=" * 60)
print("АНАЛИЗ ОШИБОК (-1.0)")
print("=" * 60)

invalid_dist = (df['distance_km'] == -1.0).sum()
invalid_dur = (df['duration_min'] == -1.0).sum()

print(f"\nЗаписей с distance_km = -1.0: {invalid_dist} ({invalid_dist/len(df):.2%})")
print(f"Записей с duration_min = -1.0: {invalid_dur} ({invalid_dur/len(df):.2%})")

# Создаем признак-маркер ошибки
df['route_error'] = ((df['distance_km'] == -1.0) | (df['duration_min'] == -1.0)).astype(int)

# =======================================
# ВРЕМЕННОЙ АНАЛИЗ
# =======================================
print("\n" + "=" * 60)
print("ВРЕМЕННОЙ АНАЛИЗ")
print("=" * 60)

# По часам
hourly_rate = df.groupby('hour_key')['driver_response'].mean()
print(f"\nЛучший час: {hourly_rate.idxmax()}:00 ({hourly_rate.max():.2%})")
print(f"Худший час: {hourly_rate.idxmin()}:00 ({hourly_rate.min():.2%})")

# График
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
df.groupby('weekday_key')['driver_response'].count().plot(kind='bar', color='skyblue')
plt.title('Количество заказов по дням недели')
plt.xlabel('День недели')

plt.subplot(1, 2, 2)
hourly_rate.plot(marker='o', linewidth=2, color='green')
plt.axhline(y=acceptance_rate, color='red', linestyle='--', label='Средний уровень')
plt.title('Acceptance Rate по часам')
plt.xlabel('Час')
plt.ylabel('Доля принятых')
plt.legend()
plt.tight_layout()
plt.savefig('temporal_analysis.png')
plt.show()

# =======================================
# АНАЛИЗ РАССТОЯНИЯ
# =======================================
print("\n" + "=" * 60)
print("АНАЛИЗ РАССТОЯНИЯ")
print("=" * 60)

# Только корректные поездки
df_ok = df[df['route_error'] == 0].copy()
print(f"\nПоездок с корректным расстоянием: {len(df_ok)}")

# Группировка по расстоянию
df_ok['distance_group'] = pd.cut(df_ok['distance_km'],
bins=[0, 2, 5, 10, 20, 50, 1000],
labels=['0-2 км', '2-5 км', '5-10 км', '10-20 км', '20-50 км', '50+ км'])

dist_stats = df_ok.groupby('distance_group', observed=True)['driver_response'].mean()
print("\nAcceptance Rate по расстоянию:")
print(dist_stats)

# График
plt.figure(figsize=(10, 5))
dist_stats.plot(kind='bar', color='skyblue', edgecolor='black')
plt.axhline(y=acceptance_rate, color='red', linestyle='--', label='Средний уровень')
plt.title('Acceptance Rate по расстоянию до клиента')
plt.xlabel('Расстояние')
plt.ylabel('Доля принятых заказов')
plt.legend()
plt.tight_layout()
plt.savefig('distance_analysis.png')
plt.show()

# =======================================
# АНАЛИЗ ТАРИФОВ
# =======================================
print("\n" + "=" * 60)
print("АНАЛИЗ ТАРИФОВ")
print("=" * 60)

print("\nПо классу тарифа:")
print(df.groupby('offer_class_group')['driver_response'].agg(['mean', 'count']))

print("\nПо типу поездки:")
print(df.groupby('ride_type_desc')['driver_response'].agg(['mean', 'count']))

# =======================================
# ПОДГОТОВКА ПРИЗНАКОВ
# =======================================
print("\n" + "=" * 60)
print("ПОДГОТОВКА ПРИЗНАКОВ ДЛЯ МОДЕЛИ")
print("=" * 60)

# Признаки
df['route_error'] = ((df['distance_km'] == -1.0) | (df['duration_min'] == -1.0)).astype(int)
df['hour_sin'] = np.sin(2 * np.pi * df['hour_key'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour_key'] / 24)
df['weekend'] = df['weekday_key'].isin([5, 6]).astype(int)

# Логарифм расстояния
df['log_distance'] = 0
mask = df['distance_km'] > 0
df.loc[mask, 'log_distance'] = np.log1p(df.loc[mask, 'distance_km'])

print(f"\nНовые признаки созданы. Размер: {df.shape}")

# Сохранение
df.to_csv('taxi_data_ready.csv', index=False)
print("\nДанные сохранены в файл 'taxi_data_ready.csv'")

# =======================================
# ВЫВОДЫ
# =======================================
print("\n" + "=" * 60)
print("ИТОГИ АНАЛИЗА")
print("=" * 60)

print(f"""
1. Доля принятых заказов: {acceptance_rate:.2%}
2. Ошибок в данных: {invalid_dist} записей с distance_km = -1.0
3. Лучшее время: {hourly_rate.idxmax()}:00
4. Худшее время: {hourly_rate.idxmin()}:00
5. Данные подготовлены и сохранены
""")
