# Interactive demo / Интерактивное демо (`v4/src/demo_gui.py`)

## English
**Launch** (laptop, from the project root):
`.venv\Scripts\python.exe v4\src\demo_gui.py`  (add `--no-curves` to skip the 342 MB curves model; start-up ~1 s + imports, the ML curve appears ~9 s later).
Check without a display: `--selftest [--no-curves] [--selftest-dsmc]` writes `poster/figs/demo_gui_*.png`.

**30-second pitch**
1. Click **Intermediate** (already loaded): "Theory alone gives T_r ~ 3e-7, ML gives 1.5e-2 - ML (blue) follows the real physics, theory (orange) is off by 5 orders."
2. Click **Run DSMC check**: the grey DSMC curve appears after ~12 s (3 seeds in parallel); the panel prints "ML x0.77 of DSMC mean". Say: "DSMC takes ~12 s, ML ~0.1 s."
3. Click **Borderline**: yellow WARNING box and yellow frame: "the model knows when freezing is random and says so."
4. Drag a slider and release: the forecast updates in < 0.4 s. Try **Strong freezing**.

**If something fails**: no window / Tk error -> show pre-made figures `v4/figs/demo_v4_mid.png`, `demo_v4_borderline.png`, `demo_v4_weak.png`, `demo_v4.png`, or screenshots `poster/figs/demo_gui_*.png`. DSMC button hangs -> ignore it (forecast works alone) or use CLI: `python v4/src/demo_v4.py --Tt0 300 --theta0 0.2 --mu_k 0.012 --seeds 3`. Curves model missing -> only the star and theory are drawn, numbers are unaffected.

## Русский
**Запуск** (из корня проекта): `.venv\Scripts\python.exe v4\src\demo_gui.py` (`--no-curves` - без большой модели кривых; она подгружается в фоне ~9 с).
Проверка без экрана: `--selftest [--no-curves] [--selftest-dsmc]` сохраняет `poster/figs/demo_gui_*.png`.

**Сценарий на 30 секунд**
1. Кнопка **Intermediate**: "теория даёт T_r ~ 3e-7, ML - 1.5e-2; синяя ML-кривая повторяет физику, оранжевая теория ошибается на 5 порядков".
2. **Run DSMC check**: через ~12 с появится серая кривая DSMC (3 зерна параллельно), в панели "ML x0.77 of DSMC mean". "DSMC ~12 с, ML ~0.1 с."
3. **Borderline**: жёлтое предупреждение и жёлтая рамка - модель сама сообщает, что замораживание случайно.
4. Подвигайте ползунок и отпустите: прогноз обновится < 0.4 с. Затем **Strong freezing**.

**Если что-то сломалось**: нет окна/ошибка Tk - показать готовые картинки `v4/figs/demo_v4_mid.png`, `demo_v4_borderline.png`, `demo_v4_weak.png`, `demo_v4.png` или `poster/figs/demo_gui_*.png`. Зависла кнопка DSMC - не нажимать (прогноз работает сам) или CLI: `python v4/src/demo_v4.py --Tt0 300 --theta0 0.2 --mu_k 0.012 --seeds 3`. Нет модели кривых - рисуются теория и звезда, числа те же.
