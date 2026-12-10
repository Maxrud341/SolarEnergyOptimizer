# ⚡ Real-Time Microgrid & MQTT Control Subsystem (Arbitrage V4 / Production)

Автономный модуль реального времени (**Production Real-Time**) для оптимизации СЭС и АКБ на спотовом рынке OTE ČR через MQTT (Raspberry Pi).

> **Для нового чата / AI-ассистента (Architecture Handover):**  
> Боевой контур `real_time/` вырос из `Arbitrage V3` (`src/optimizer_arbitrage_v3.py`), а его актуальный оффлайн бэктест-референс со всеми улучшениями (причинные лаги ML, буферы `1.15 / 0.80`, режимы `MAX/TARGET`, резерв `STANDBY` перед пиками `COVER_HOME`) оформлен как основной алгоритм **Arbitrage V4** ([`src/optimizer_arbitrage_v4.py`](../src/optimizer_arbitrage_v4.py), документация: [`docs/OPTIMIZER_ARBITRAGE_V4.md`](../docs/OPTIMIZER_ARBITRAGE_V4.md)).  
> Перед правками прогоняйте `pytest tests/test_realtime.py` (быстро) и `pytest` (полный набор).

---

## 📁 Структура `real_time/` и назначение файлов

```text
real_time/
├── .env                  # Локальные настройки объекта (не коммитится! На RP свой топик, напр. FVE/Maryska_TX)
├── .env.example          # Шаблон .env с параметрами Deye 10 kW / 10 kWp / 30 kWh
├── config.py             # Центральные константы (читает .env; по умолчанию Deye 10 kW / 30 kWh / 10 kWp)
├── database.py           # SQLite (WAL, лимит 800 MB FIFO, индекс по date_str, миграция omezeno_w)
├── price_fetcher.py      # Спотовые цены OTE ČR (сегодня + завтра после ~13:15 CET) через Spotovky.cz / Energy-Charts
├── weather_fetcher.py    # Прогноз GHI/DNI/облачности/температуры Open-Meteo -> расчёт выработки FVE (кВт)
├── lp_optimizer.py       # Линейный MPC-оптимизатор V3 (PuLP/CBC) + ML-прогноз нагрузки (ForecasterEngineArbitrageV3)
├── controller.py         # Закрытый контур диспетчеризации (3 режима, MAX/TARGET boost, стопы, триггеры MPC)
├── battery_sim.py        # Физическая модель батареи/инвертора + чешские тарифы + трекинг omezeno_w
├── mqtt_service.py       # Демон MQTT (30с/2мин тики, динамический dt, Watchdog 330с, запись в SQLite)
├── visualizer_realtime.py# Лёгкий HTTP-сервер (ThreadingHTTPServer) + HTML5 Canvas (60 FPS) на порту 8501
├── plan_tomorrow.py      # CLI-скрипт расчёта 15-минутного плана на завтра (или остаток сегодня до 13:15)
├── start.sh / stop.sh / restart.sh  # Скрипты управления фоновыми сервисами на Raspberry Pi
└── data/
    └── telemetry.db      # Рабочая база SQLite (не затирать при обновлении по WinSCP!)
```

---

## ⚙️ Конфигурация оборудования (`config.py` + `.env`)

Все аппаратные константы в [config.py](config.py) читаются из `real_time/.env` с дефолтами под текущую систему **Deye 10 kW**:
* `SYSTEM_NAME`: `"Deye 10 kW | 30 kWh"`
* `BATTERY_CAPACITY_KWH`: `30.0` кВт⋅ч
* `BATTERY_POWER_MAX_KW`: `10.0` кВт (`BATTERY_POWER_MAX_W = 10000.0`)
* `PV_CAPACITY_KWP`: `10.0` кВтp (`PV_PERFORMANCE_RATIO = 0.82`)
* `GRID_LIMIT_KW`: `10.0` кВт (общий лимит подключения `buy[t] <= 10.0`, `sell[t] <= 10.0`)
* `SOC_MIN`: `0.20` (`20%`), `SOC_MAX`: `1.00` (`100%`)
* `EFFICIENCY_CHARGE = 0.975`, `EFFICIENCY_DISCHARGE = 0.975` (круг ~`95.06%`)
* `DEGRADATION_COST_CZK_PER_KWH = 0.20` CZK/кВт⋅ч
* `FORECAST_LOAD_SAFETY_FACTOR = 1.15`, `FORECAST_PV_SAFETY_FACTOR = 0.80` (буферы риска на прогнозы нагрузки `+15%` и PV `-20%` перед LP)

**Чешские тарифы (встроены и в LP, и в `battery_sim.py`):**
* **Покупка из сети:** $P_{\text{buy}} = (\text{spot} + 1.80) \times 1.21$ (дистрибуция + 21% DPH)
* **Продажа в сеть:** $P_{\text{sell}} = \text{spot} - 0.45$ (вычет комиссии трейдера)

---

## 🧠 Как устроен алгоритм (Архитектура в 2 уровня)

Система разделена на **Планировщик (15-мин сетка на 24ч вперед)** и **Быстрый контроллер реального времени (каждый тик MQTT, 30с / 2мин)**.

### Уровень 1: Прогноз + 24ч Линейный Оптимизатор (`lp_optimizer.py`)

1. **ML-прогноз нагрузки дома (`ForecasterEngineArbitrageV3`):**
   * Раз в 24 часа обучает `HistGradientBoostingRegressor` (с fallback на Ridge) на последних 168 часах из SQLite (`get_hourly_telemetry_history(168)` — неполные граничные/текущий часы с `dt_h < 0.75` автоматически исключаются при наличии полных часов).
   * Признаки (`FEATURES_LOAD`): циклические время суток/день недели/месяц, `is_weekend`, погода, лаги (`lag_24`, `lag_48`, `lag_168`, `rolling_24`). Движок кэширует почасовую историю (`update_history_context`) на каждом цикле MPC и автоматически подставляет реальные лаги при инференсе (`predict_load`).
   * Перед передачей в солвер (`controller.py` и `visualizer_realtime.py`) применяются коэффициенты безопасности: нагрузка умножается на `FORECAST_LOAD_SAFETY_FACTOR` (`1.15`), а прогноз FVE — на `FORECAST_PV_SAFETY_FACTOR` (`0.80`), чтобы батарея не садилась посреди вечернего пика.
   * **Важно:** `SpotPriceFetcher` до `13:15 CET` отдаёт слоты только до `23:45` текущих суток (~48 слотов), а `SolarWeatherFetcher` всегда отдаёт 24–36ч (96+ слотов). В `controller.py` и `visualizer_realtime.py` они всегда выравниваются через `pd.merge(prices_df, pv_df, on="start", how="inner")`.

2. **LP-модель (`LpArbitrageOptimizerRT.solve_horizon`, PuLP + CBC):**
   * Шаг планирования `dt_hours = 0.25` (15 минут, стандарт OTE MTU).
   * Целевая функция минимизирует: затраты на покупку − выручку от продажи + деградацию АКБ − терминальную стоимость остатка `SoC[end]` (чтобы не разряжать батарею в ноль перед полуночью) + маленький tie-breaker (`1e-4 * (t+1) * ch_grid[t]` при отрицательных ценах).
   * **Ключевые ограничения:**
     * Энергобаланс в каждом слоте: `buy[t] + pv[t] + dis[t] == load[t] + sell[t] + ch[t] + curt[t]`
     * `buy[t], sell[t] <= GRID_LIMIT_KW`, `ch[t], dis[t] <= BATTERY_POWER_MAX_KW`, `SOC_MIN <= soc[t] <= SOC_MAX`
     * Запрет экспорта при `p_sell < 0` (`sell[t] == 0`)
     * **Dynamic Solar Headroom Reservation:** если в дневном окне ожидается солнечный избыток `surplus_pv > 0.05` (до наступления ночи `23..04`), то `soc[t] - eta_ch * ch_pv[t] * dt <= max(cur_soc, soc_max - rem_solar)`. Это гарантирует место в батарее под бесплатное солнце, разрешая при этом ночной предзаряд до утреннего пика и дозаряд в дешёвые полуденные ямы.
   * **Оценка резерва под пики (`reserved_soc_kwh`):** рассчитывается индивидуально для **каждого 15-минутного слота `t`** горизонта и защищает энергию в АКБ как для будущего выгодного экспорта B2G (`sell > pv`), так и для более дорогих предстоящих слотов самопотребления `COVER_HOME` (когда LP явно запланировал `STANDBY` перед вечерним пиком, до следующей волны заряда от сети).

3. **Флаг 15-минутного слота (`MAX` vs `TARGET`) и потолок волны (`block_target_soc_kwh`):**
   Для каждого слота `CHARGE_GRID` солвер вычисляет:
   * **`boost_max = True` (`charge_mode = "MAX"`):** в слоте LP упёрся в потолок сети/инвертора (`buy >= GRID_LIMIT - 0.15` или `ch >= POWER_MAX - 0.15`) или цена `< 0`. Означает: *«в реальном времени можно разгонять заряд до полного свободного остатка лимита сети»*.
   * **`boost_max = False` (`charge_mode = "TARGET"`):** в слоте оставался свободный запас мощности, но LP взял ровно частичный объём (например, переходный слот перед более дешёвым соседним). Означает: *«держи ровно плановую мощность, не перекупай»*.
   * **Потолок волны `block_target_soc_kwh`:** идёт вперёд по текущей волне заряда до начала разряда или солнечного заряда (`ch_pv > 0.05`):
     * Если **все** слоты волны имеют `MAX` и впереди **нет** солнечного заряда → LP просто упёрся в лимит сети под прогнозом высокой нагрузки («не смог влезть»), поэтому `block_target_soc_kwh = soc_max_kwh` (`100%`).
     * Если хотя бы один слот в волне был `TARGET` **или** после волны начинается заряд от солнца (`ch_pv > 0.05`) → остановка была осознанной (экономика или резерв под солнце), `block_target_soc_kwh = max(soc)` волны.

---

### Уровень 2: Диспетчер реального времени (`controller.py`)

На каждом входящем MQTT-пакете вызывается `decide_tick_action(...)`:

1. **Пересчёт MPC (`update_daily_schedule_if_needed`):**
   * Запускается **раз в час** (`schedule_key = YYYY-MM-DD-HH`), **НО** при срабатывании триггеров пересчитывается **мгновенно/досрочно** от текущего 15-минутного слота (`slot_start`):
     * `_replan_needed = True` (достигнуто `100% SoC` или `block_target_soc_kwh` раньше плана), или
     * `_boosted_slot_key != current_slot_key` (закончился 15-минутный слот, где применялся буст → мгновенная синхронизация планового и реального `SoC`).

2. **Три режима диспетчеризации (`decide_tick_action`):**
   * **Режим 1 (`CHARGE_GRID` — Заряд из сети):**
     * **Буст / Клэмп автомата:**
       * Если `boost_max == True` → `target_ch = max(planned_ch, solar_surplus, grid_available_ch_w)`, где `grid_available_ch_w = max(0, GRID_LIMIT_W - p_home_w + p_pv_w)`.
       * Если `boost_max == False` (`TARGET`) → `target_ch = max(planned_ch, solar_surplus)`.
       * **Жёсткий клэмп вводного автомата для ОБОИХ режимов (`MAX` и `TARGET`):** `desired_ch_w = min(BATTERY_POWER_MAX_W, target_ch, grid_available_ch_w)`. Если дома внезапно включили нагрузку и `P_home` выросло, зарядка сама ужмётся, чтобы **суммарный импорт из сети (`Nákup síť`) не превысил `GRID_LIMIT_KW` (`10.0 kW`)**! (Дублируется также внутри `battery_sim.py`).
     * **Защита от перелива > `100%` и перелёта цели:**
       * Мощность сверху ограничена `min(max_ch_power_w, max_target_power_w)` с учётом точного `dt_h` тика: при приближении к потолку плавно снижается (`CHARGE_GRID_TAPER`), а при `SoC >= 99.8%` или `cur_soc >= block_target - 0.02 kWh` мгновенно останавливается (`STANDBY` + `_replan_needed = True`).
   * **Режим 2 (`DISCHARGE_GRID` — Коммерческий экспорт B2G):**
     * Разрешается только если текущая чистая цена выкупа $P_{\text{sell}} \ge \frac{\text{WACSE}}{\eta_{\text{dis}}} + C_{\text{deg}}$. Иначе (`B2G_BELOW_HURDLE`) защищает энергию и покрывает только свой дом (`COVER_HOME`).
   * **Режим 3 (`AUTONOMOUS` — Самопотребление):**
     * Если `p_pv_w > p_home_w`: заряжает батарею (`CHARGE_PV`), а когда батарея полная (`SoC >= 99.8%`) — при $P_{\text{sell}} \ge 0$ отдаёт излишки в сеть (`SELL_PV`, записывая их в **`omezeno_w`**), при $P_{\text{sell}} < 0$ — срезка перетоков (`NEG_PRICE_CURTAIL`).
     * Если `p_home_w > p_pv_w`: закрывает дефицит дома из батареи (`COVER_HOME`), не заходя ниже `SOC_MIN` (`20%`) и сохраняя `reserved_soc_kwh`, если он зарезервирован под дорогой пик (`PEAK_RESERVATION`).

3. **Учёт `omezeno_w`:**
   * В `battery_sim.py`, `controller.py` (`command_payload["omezeno_w"]`) и `telemetry_ticks.omezeno_w` записываются:
     1) солнечные излишки, проданные в сеть из-за заполненной на 100% батареи (`SELL_PV` / `SELL_SURPLUS`),
     2) излишки, срезанные при отрицательных ценах (`p_sell_eff < 0`) или сверх лимита сети.
   * В `visualizer_realtime.py` это отображается в карточке `☀️ Výroba FVE` (`Omezeno: X.XX kWh`), на графике (оранжевая кривая) и в таблице команд (для старых записей без колонки `omezeno_w` выполняется автоматический backfill по `command`/`reason`). Таймстемпы графиков формируются unit-независимо через миллисекунды (`pd.Timedelta(milliseconds=1)`, совместимо с `pandas 2.x/3.x`), а тики оси X выровнены по ровным календарным интервалам (`1m..6h`).

---

## 🔄 Деплой на Raspberry Pi (через WinSCP или Git)

При переносе через **WinSCP** в `/home/maxrud/real_time/` **НЕ перезаписывайте** `.env`, `data/` и `.venv/`.
```bash
cd ~/real_time
sed -i 's/\r$//' start.sh stop.sh restart.sh
chmod +x start.sh stop.sh restart.sh
./restart.sh
```
* Логи сервиса: `tail -f mqtt.log` / `tail -f visualizer.log`
* Веб-дашборд (HTML5 Canvas, порт `8501`): `http://<IP_малинки>:8501`
* Быстрая проверка 15-мин плана в терминале: `source .venv/bin/activate && python plan_tomorrow.py`

---

## 🛡️ Отказоустойчивость (`mqtt_service.py`)

1. **Динамический `dt_seconds`:** корректно интегрирует энергию при любом интервале пакетов (30с, 120с и т.д.; спам `<= 15с` отсекается).
2. **Watchdog (`330с`):** при потере телеметрии > 5.5 минут отправляет безопасный `COVER_HOME` (`0 W`), перезапускает MQTT-сокет и пишет событие в `system_events`.
3. **Холодный старт / восстановление (> 1ч):** выравнивает `sim_soc` по реальному `SoC` инвертора.
4. **Квота БД:** при превышении `800 MB` автоматически чистит старые 50 000 записей (FIFO).
