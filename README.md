# SolarEnergyOptimizer

Интеллектуальная система управления микросетью (**Microgrid B2G Arbitrage EMS**) для частного дома с солнечной электростанцией (СЭС) и накопителем электроэнергии в Чехии. Оптимизирует работу инвертора на почасовом и 15-минутном спотовом рынке (OTE Day-Ahead Market).

> [!IMPORTANT]
> **Основной алгоритм проекта — Arbitrage V4:**
> * **Основная оффлайн-модель и бэктест-референс:** [src/optimizer_arbitrage_v4.py](src/optimizer_arbitrage_v4.py) (документация: [docs/OPTIMIZER_ARBITRAGE_V4.md](docs/OPTIMIZER_ARBITRAGE_V4.md), тесты: `pytest tests/test_optimizer_arbitrage_v4.py`)
> * **Боевая Real-Time система (Raspberry Pi + MQTT + HTML5 Canvas дашборд):** [real_time/README.md](real_time/README.md) (`pytest tests/test_realtime.py`) — работает по той же архитектуре под Deye `10 кВт / 30 кВт⋅ч`
> * **Бенчмарк V4 vs V3 vs Naive:** `python scripts/run_arbitrage_v4_benchmark.py --all-months --skip-rp` (`+78.82%` к Naive и `+12.64%` к V3 за 17 месяцев)

---

## Быстрый старт

### 1. Установка зависимостей
```bash
pip install -r requirements.txt
```

### 2. Интерактивный веб-дашборд
Запуск современного веб-интерфейса (Streamlit + Plotly) с показом графиков мощности, спотовых цен, финансового баланса и суточных KPI:
```bash
streamlit run visualizer_web.py
```

### 3. Запуск оптимизатора
Основной запуск закрытого цикла симуляции коммерческого арбитража:
```bash
# Актуальная коммерческая модель арбитража (Battery-to-Grid MPC):
python main.py

# Или с явными параметрами:
python -m src.optimizer_arbitrage --output trading_log_arbitrage.csv

# Запуск базовых версий для сравнения:
python main.py --version v2  # Базовая модель самопотребления
python main.py --version v3  # Модель V3
```

### 4. Запуск тестов
```bash
pytest
```

### 5. Генерация сравнительного помесячного бенчмарка
```bash
# Основной бенчмарк V4 vs V3 vs Naive (4 сезона / все 17 месяцев):
python scripts/run_arbitrage_v4_benchmark.py --skip-rp
python scripts/run_arbitrage_v4_benchmark.py --all-months --skip-rp

# Базовый 17-месячный бенчмарк B2G:
python scripts/run_arbitrage_benchmark.py
```

---

## Структура проекта

```
SolarEnergyOptimizer/
├── requirements.txt            # Список зависимостей проекта для pip
├── main.py                     # Главная точка входа для запуска оптимизатора
├── visualizer_web.py           # Веб-дашборд Streamlit для анализа графиков и логов
├── prepare_data.py             # Конвейер очистки телеметрии и объединения с ценами OTE
├── trading_log_arbitrage.csv   # Актуальный торговый лог симуляции арбитража
│
├── src/                        # Исходный код алгоритмов оптимизации
│   ├── optimizer_arbitrage_v4.py # Основной алгоритм Arbitrage V4 (логика real_time на Fox-ESS 10.24 кВт⋅ч)
│   ├── optimizer_arbitrage_v3.py # Предыдущая модель Arbitrage V3 (для сравнения в бенчмарках)
│   ├── optimizer_arbitrage.py  # Базовый B2G MPC с защитой от паразитного сброса и WACSE
│   ├── optimizer_v3.py         # Модель V3 (прогнозирование и тепловой бойлер)
│   ├── optimizer_v2.py         # Модель V2 (самопотребление без экспорта АКБ)
│   └── optimizer.py            # Первая версия эвристического оптимизатора
│
├── real_time/                  # Боевой автономный модуль для Raspberry Pi (MQTT + LP V3 + Canvas UI)
│   ├── README.md               # Подробная архитектура V3 и инструкция деплоя
│   ├── controller.py           # Закрытый контур диспетчеризации (15-мин MPC + бусты/стопы)
│   ├── lp_optimizer.py         # 24ч LP-оптимизатор V3 и ML-прогноз с лагами
│   ├── battery_sim.py          # Физическая модель АКБ/инвертора и чешские тарифы
│   ├── mqtt_service.py         # MQTT-демон с Watchdog (330с) и записью в SQLite
│   └── visualizer_realtime.py  # Веб-дашборд HTML5 Canvas на порту 8501
│
├── data/                       # Исторические данные и телеметрия
│   ├── combined_market_data.csv# Подготовленный объединенный датасет (11 686 часов)
│   ├── Maly.csv                # Реальная телеметрия домашнего энергопотребления по фазам
│   ├── ceny.csv                # Почасовые спотовые цены OTE (Чехия)
│   ├── predpoved.csv           # Метеопрогноз солнечной радиации и погоды
│   └── sun.csv                 # Астрономические углы солнца
│
├── benchmarks/                 # Сводные отчеты и результаты бенчмарков
│   ├── monthly_arbitrage_v4_benchmark.csv   # 17-месячное сравнение V4 vs V3 vs Naive
│   ├── monthly_arbitrage_v4_benchmark.xlsx  # Excel-отчет V4
│   ├── monthly_arbitrage_benchmark.csv      # Помесячная таблица B2G vs Naive vs V2
│   ├── monthly_arbitrage_benchmark.xlsx     # Оформленный Excel-отчет B2G
│   ├── monthly_benchmark_results.csv        # Архивные бенчмарки V3
│   └── monthly_benchmark_results.xlsx       # Архивный Excel-отчет V3
│
├── docs/                       # Документация и аналитические отчеты
│   ├── OPTIMIZER_ARBITRAGE_V4.md # Документация основного алгоритма Arbitrage V4
│   ├── OPTIMIZER_ARBITRAGE.md  # Базовая модель B2G арбитража и научное обоснование
│   ├── DATA_DESCRIPTION.md     # Описание структуры входных данных и столбцов
│   ├── OPTIMIZER.md            # Архитектура и математика базовой оптимизации
│   ├── OPTIMIZER_V2_ANALYSIS.md# Анализ узких мест и ограничений V2
│   └── README_VISUALIZER.md    # Описание системы визуализации
│
├── scripts/                    # Скрипты автоматизации и пакетных расчетов
│   ├── run_arbitrage_v4_benchmark.py # Бенчмарк основного алгоритма V4 vs V3 vs Naive
│   ├── run_arbitrage_v3_benchmark.py # Бенчмарк модели Arbitrage V3
│   ├── run_arbitrage_benchmark.py    # Скрипт 17-месячного бенчмаркинга базового B2G
│   └── plan_tomorrow.py              # CLI-расчёт плана на завтра/остаток дня
│
├── tests/                      # Модульные и интеграционные тесты
│   ├── test_realtime.py              # Тесты боевого контура real_time/
│   ├── test_optimizer_arbitrage_v4.py# Тесты основного алгоритма Arbitrage V4
│   ├── test_optimizer_arbitrage_v3.py# Тесты модели Arbitrage V3
│   ├── test_optimizer_arbitrage.py   # Тесты энергобаланса и логики B2G
│   ├── test_visualizer_web.py        # Тесты веб-дашборда
│   ├── test_forecast_model.py        # Тесты ML-модели прогнозирования
│   ├── test_optimizer_v2.py          # Тесты V2
│   └── test_optimizer_v3.py          # Тесты V3
│
└── legacy/                     # Устаревшие скрипты и архивные логи
    ├── visualizer.py           # Старый десктопный Tkinter-визуализатор
    ├── test_visualizer.py      # Тесты старого визуализатора
    ├── analyze_v1.py           # Ранний черновик анализа
    ├── check_data.py           # Скрипт первичной проверки данных
    ├── create_datasource.py    # Ранний генератор датасета
    ├── read_csv_files.py       # Вспомогательный инспектор CSV
    └── trading_logs/           # Архивные логи предыдущих версий (v1, v2, v3)
```

---

## Ключевые особенности алгоритма Arbitrage B2G

1. **Реальная аппаратная калибровка:** в исторических 17-месячных бэктестах используется Fox-ESS HV2600 HS10.4 (`10.24 кВт⋅ч` / `5.0 кВт`), а в боевом контуре [real_time/](real_time/README.md) по умолчанию — **Deye `10 кВт` / `30 кВт⋅ч` / `10 кВтp`** (`SoC 20%–100%`, КПД цикла ~`95.06%`, настраивается через `.env`).
2. **Коммерческий экспорт (Battery-to-Grid):** Разрешение разряда аккумулятора в сеть на мощности до 5.0 кВт во время экстремальных ценовых спайков спотового рынка.
3. **Защита от паразитного сброса (Real-Time Zero-Export Clamping):** Вне периодов коммерческого экспорта инвертор прижимает отдачу ровно к текущей нагрузке дома. Энергия не вытекает в сеть при ошибках ML-прогноза, а сохраняется в батарее на следующие сутки.
4. **Барьер себестоимости хранения (WACSE Hurdle Rate):** Экспорт из батареи разрешен только если цена продажи покрывает динамическую себестоимость закупки энергии в батарею с учетом КПД разряда и деградации аккумулятора (0.20 CZK/кВт⋅ч).
5. **Пофазный чешский учет (Fázové měření):** Честный расчет сальдо раздельно по фазам L1, L2, L3 без идеализированного суммирования.
6. **Динамический Zero-Export:** Автоматическое ограничение сброса излишков СЭС при отрицательных ценах продажи.
7. **Научная валидация:** Математическая модель полностью соответствует исследованиям в журналах *Applied Energy* и *IEEE Transactions on Smart Grid* (подробнее см. [docs/OPTIMIZER_ARBITRAGE.md](docs/OPTIMIZER_ARBITRAGE.md)).
