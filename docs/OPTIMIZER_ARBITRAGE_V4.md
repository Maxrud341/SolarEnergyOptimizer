# Optimizer Arbitrage V4 — Основной алгоритм управления микросетью (EMS)

## 1. Обзор и назначение

[src/optimizer_arbitrage_v4.py](file:///d:/Porgamming/Python/SolarEnergyOptimizer/src/optimizer_arbitrage_v4.py) — **основной алгоритм оптимизации** проекта, переносящий боевую логику реального времени ([real_time/](file:///d:/Porgamming/Python/SolarEnergyOptimizer/real_time/README.md)) на историческую конфигурацию оборудования **Fox-ESS HV2600 HS10.4** и 17-месячный датасет [data/combined_market_data.csv](file:///d:/Porgamming/Python/SolarEnergyOptimizer/data/combined_market_data.csv) для сквозного бэктестинга и валидации.

### Аппаратная и рыночная калибровка по умолчанию (`OptimizerArbitrageV4Config`)
* **Накопитель:** `10.24 кВт⋅ч` (`SoC` `20%–100%`, полезная ёмкость `8.192 кВт⋅ч`), мощность инвертора `5.0 кВт`.
* **КПД и ресурс:** $\eta_{\text{ch}} = \eta_{\text{dis}} = 0.975$ (круг $\approx 95.06\%$), стоимость деградации $C_{\text{deg}} = 0.20\text{ CZK/кВт⋅ч}$.
* **Лимит ввода от сети:** $P_{\text{grid}}^{\max} = 10.0\text{ кВт}$, 3-фазный асимметричный учёт (`asymmetric_metering = True`).
* **Тарифы спотового рынка OTE ČR:**
  * Покупка из сети: $P_{\text{buy}}(t) = (\text{spot}(t) + 1.80) \times 1.21$ (дистрибуция + 21% DPH).
  * Продажа в сеть: $P_{\text{sell}}(t) = \text{spot}(t) - 0.45$ (комиссия трейдера).
* **Горизонт планирования:** скользящее окно $H = 24$ часа (LP/MPC через PuLP/CBC), ежедневное переобучение ML-модели (`retrain_cadence_hours = 24`).

---

## 2. Ключевые отличия от Arbitrage V3 (что перенесено из `real_time`)

| Механизм | Arbitrage V3 (`optimizer_arbitrage_v3.py`) | Arbitrage V4 (`optimizer_arbitrage_v4.py`) |
|---|---|---|
| **Причинность лагов ML** | Лаги `lag_24/48/168`, `rolling_24` считались заранее по всему CSV до цикла | Строго причинный расчёт лагов через `update_history_context` и `_populate_missing_load_lags` только по прошлой истории (`< idx`) |
| **Буферы риска на прогнозы** | Отсутствуют (`1.0 / 1.0`) | `load_safety_factor = 1.15` (+15% к нагрузке), `pv_safety_factor = 0.80` (-20% к прогнозу FVE) |
| **Tie-breaker заряда** | `1e-4 * (t + 1) * ch_grid[t]` на всех слотах | Применяется только при отрицательных ценах (`spot[t] < 0`) |
| **Резерв пиков (`reserved_soc`)** | Только под будущий B2G-экспорт (`sell > pv`) | B2G-экспорт **+** защита энергии на плановом `STANDBY` перед более дорогими слотами `COVER_HOME` |
| **Управление зарядом от сети** | Простая подстановка `planned_ch` | Режимы `MAX` / `TARGET`, потолок волны `block_target_soc_kwh`, буст до остатка лимита сети и клэмп автомата $\le 10\text{ кВт}$ |

---

## 3. Архитектура алгоритма (2 уровня)

### Уровень 1: Причинный ML-прогноз (`ForecasterEngineArbitrageV4`)
1. Раз в 24 часа обучает `HistGradientBoostingRegressor` (с fallback на Ridge при малой выборке) на скользящем окне `168` часов истории:
   * **Нагрузка дома (`FEATURES_LOAD`):** циклические признаки часа, дня недели, месяца, `is_weekend`, метеопризнаки (`temperature_c`, `cloud_cover_pct`, `humidity_pct`, `wind_speed_ms`) и авторегрессионные лаги (`lag_24`, `lag_48`, `lag_168`, `rolling_24`).
   * **Генерация FVE (`FEATURES_PV`):** `pv_forecast_kwh`, облачность, температура, влажность, время суток.
2. Перед прогнозом на горизонт `window_df` вызывается `_populate_missing_load_lags`, который извлекает лаги строго из накопленной истории прошлого (исключая заглядывание в будущее).
3. Перед передачей в LP применяются асимметричные буферы безопасности:
   $$P_{\text{load}}^{\text{LP}}(t) = 1.15 \cdot \hat{P}_{\text{load}}(t), \qquad P_{\text{pv}}^{\text{LP}}(t) = 0.80 \cdot \hat{P}_{\text{pv}}(t)$$

### Уровень 2: 24-часовая LP-модель (`solve_mpc_step_v4`)
Для горизонта $t = 0, \dots, H - 1$ минимизируются суммарные затраты:
$$\min \sum_{t=0}^{H-1} \Big( b_t P_{\text{buy},t} - s_t P_{\text{sell},t} + C_{\text{deg}}(c_t + d_t) + 0.005\,\text{curt}_t + \mathbb{I}_{[\text{spot}_t < 0]}\cdot 10^{-4}(t+1)\,c_{\text{grid},t} \Big) - V_{\text{term}}\,\text{SoC}_{H-1}$$

Основные ограничения:
* **Энергобаланс:** $b_t + P_{\text{pv},t}^{\text{LP}} + d_t = P_{\text{load},t}^{\text{LP}} + s_t + c_t + \text{curt}_t$, где $c_t = c_{\text{pv},t} + c_{\text{grid},t}$, $c_{\text{pv},t} \le \max(0, P_{\text{pv},t}^{\text{LP}} - P_{\text{load},t}^{\text{LP}})$, $c_{\text{grid},t} \le b_t$.
* **Баланс батареи:** $\text{SoC}_t = \text{SoC}_{t-1} + \eta_{\text{ch}} c_t - d_t / \eta_{\text{dis}}$, $\text{SoC}_t \in [\text{SoC}_{\min}, \text{SoC}_{\max}]$.
* **Запрет экспорта при отрицательной цене:** если $P_{\text{sell},t} < 0$, то $s_t = 0$.
* **Dynamic Solar Headroom Reservation:** для каждого дневного слота с солнечным избытком резервируется место в АКБ под остаток солнечного блока (до наступления ночи `23..04`), не мешая ночному предзаряду перед утренним пиком.
* **Резерв пиков `reserved_soc` на шаге $t = 0$:**
  1. Для будущих слотов B2G-экспорта ($s_k > P_{\text{pv},k}^{\text{LP}} + 0.1$), если $P_{\text{sell},k}\eta_{\text{dis}} - C_{\text{deg}} > P_{\text{buy},0}$, резервируется требуемый запас $\text{SoC}$.
  2. Если LP запланировал на шаге $t = 0$ удержание (`STANDBY`: $c_{\text{grid},0}, c_0, d_0 \le 0.05$), резервируется энергия под будущие более дорогие слоты `COVER_HOME` ($P_{\text{buy},k} > P_{\text{buy},0} + 0.50$) вплоть до следующей волны заряда от сети.
* **Режим заряда (`MAX` / `TARGET`) и потолок волны (`block_target_soc_kwh`):**
  * `MAX` (`boost_max = True`), если в текущем слоте $b_0 \ge P_{\text{grid}}^{\max} - 0.15$, $c_0 \ge P_{\text{bat}}^{\max} - 0.15$ или $\text{spot}_0 < 0$.
  * `block_target_soc_kwh` вычисляется по всей волне заряда (до начала разряда или солнечного заряда): при упоре всей волны в лимит сети/инвертора без солнца впереди потолок открывается до `100% SoC`.

### Уровень 3: Закрытый контур диспетчеризации (`run_arbitrage_backtest_v4`)
* **Режим 1 (`CHARGE_GRID`):** в режиме `MAX` дозагружает батарею до свободного остатка лимита сети $P_{\text{grid}}^{\max} - P_{\text{home}} + P_{\text{pv}}$; в обоих режимах (`MAX` и `TARGET`) жёстко клэмпит мощность, чтобы суммарный импорт не превышал `grid_limit_kw` и заряд не переливался за `block_target_soc_kwh` / `SoC_max`.
* **Режим 2 (`DISCHARGE_GRID`):** экспорт B2G разрешён только при $P_{\text{sell}} \ge \frac{\text{WACSE}}{\eta_{\text{dis}}} + C_{\text{deg}}$; иначе батарея защищается и покрывает только домашнюю нагрузку.
* **Режим 3 (`AUTONOMOUS`):** избыток солнца заряжает АКБ (излишек при полной АКБ продаётся или срезается при $P_{\text{sell}} < 0$), а дефицит покрывается из батареи с учётом защищённого резерва `reserved_soc`.

---

## 4. Тесты, бенчмарк и связь с `real_time/`

### Команды запуска
```bash
# Юнит-тесты V4 (7 тестов)
pytest tests/test_optimizer_arbitrage_v4.py -v

# Сравнительный бенчмарк V4 vs V3 vs Naive на 4 сезонах (2025-11, 2026-01, 2026-04, 2026-06)
python scripts/run_arbitrage_v4_benchmark.py --skip-rp

# Полный 17-месячный бенчмарк на data/combined_market_data.csv (11 686 часов)
python scripts/run_arbitrage_v4_benchmark.py --all-months --skip-rp
```

### Итоги 17-месячного бенчмарка (`2025-05 → 2026-09`, Fox-ESS `10.24 кВт⋅ч / 5.0 кВт`)
Результаты сохранены в [monthly_arbitrage_v4_benchmark.csv](file:///d:/Porgamming/Python/SolarEnergyOptimizer/benchmarks/monthly_arbitrage_v4_benchmark.csv) и [monthly_arbitrage_v4_benchmark.xlsx](file:///d:/Porgamming/Python/SolarEnergyOptimizer/benchmarks/monthly_arbitrage_v4_benchmark.xlsx):
* **Naive (самопотребление):** `-8 516.56 CZK`
* **Arbitrage V3:** `-2 065.01 CZK` (`+75.75%` к Naive)
* **Arbitrage V4:** **`-1 803.94 CZK`** (**`+78.82%`** к Naive, **`+261.07 CZK` / `+12.64%`** к V3; преимущество над V3 в 14 из 17 месяцев)

### Связь с боевой системой
В продакшене на Raspberry Pi ([real_time/README.md](file:///d:/Porgamming/Python/SolarEnergyOptimizer/real_time/README.md)) работает та же математическая архитектура (дополненная 15-минутной сеткой OTE MTU, MQTT-демоном, SQLite и HTML5 Canvas дашбордом) под систему **Deye `10 кВт / 30 кВт⋅ч`**.
