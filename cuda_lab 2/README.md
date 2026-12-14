# CUDA lab: scalar products of corresponding rows

Здесь приведены два варианта решения:

- `dot_rows_slow.cu` — один поток считает одно скалярное произведение строки;
- `dot_rows_shared.cu` — один warp считает одну строку, чтения из глобальной памяти коалесцированы, а частичные суммы складываются через shared memory.

Обе программы:

- генерируют случайные входные данные на CPU (`std::mt19937`, seed задается параметром);
- автоматически строят CPU reference;
- измеряют среднее время kernel через CUDA Events;
- проверяют результат с допуском;
- печатают конфигурацию launch и расчетные GFLOP/s и GB/s.

## Сборка (Windows, cmd.exe)

Из каталога `cuda_lab 2`:

```bat
build.bat
```

`build.bat` вызывает `vcvars64.bat` и собирает:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
nvcc -O2 -lineinfo dot_rows_slow.cu   -o dot_rows_slow.exe
nvcc -O2 -lineinfo dot_rows_shared.cu -o dot_rows_shared.exe
```

Без `-arch` nvcc кладет `sm_75`, и RTX 5060 Ti запускает код через JIT. Для нативной сборки:

```bat
nvcc -O2 -lineinfo -arch=sm_120 dot_rows_shared.cu -o dot_rows_shared.exe
```

## Запуск

Аргументы: `rows cols iters seed`. Перед замером выполняется 50 warm-up запусков.

```bat
dot_rows_slow.exe   131072 512 101 12345
dot_rows_shared.exe 131072 512 101 12345
```

Для тайминга берите `iters=101`, для NCU — `iters=5`. Используйте одинаковые `rows`, `cols`, `seed` у обоих вариантов.

Пример вывода `dot_rows_shared.exe`:

```text
dot_rows_shared: rows=131072 cols=512 iters=5 seed=12345
launch: grid=32768 block=128
kernel time: median 1.2800 ms, mean 1.2829 ms, min 1.2646 ms
throughput: 104.86 GFLOP/s, 419.84 GB/s
check: max abs err = 3.8147e-06 (tol 0.008) -> PASSED
```

## Nsight Compute

`ncu` не входит в `PATH`:

```bat
set NCU="C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.3.0\ncu.bat"
```

Полный набор метрик, `131072 x 512`:

```bat
%NCU% --set full --launch-skip 50 --launch-count 1 -o shared_ncu_512x131072_run3 dot_rows_shared.exe 131072 512 5 12345
```

- `--launch-skip 50` пропускает warm-up;
- `--launch-count 1` профилирует одно ядро;
- при существующем файле нужно новое имя `-o` или `--force-overwrite`.

Медленный вариант:

```bat
%NCU% --set full --launch-skip 50 --launch-count 1 -o slow_ncu_512x131072 dot_rows_slow.exe 131072 512 5 12345
```

Просмотр отчета:

```bat
%NCU% --import shared_ncu_512x131072_run3.ncu-repz
%NCU% --import shared_ncu_512x131072_run3.ncu-repz --page source --print-source sass --csv
```

GUI:

```bat
"C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.3.0\ncu-ui.bat" shared_ncu_512x131072_run3.ncu-repz
```

Результат последней профилировки `dot_rows_shared.cu`, `131072 x 512`:

- файл отчета: `shared_ncu_512x131072_run3.ncu-repz`;
- kernel: `dotRowsShared`, launch `(32768, 1, 1)x(128, 1, 1)`, CC 12.0;
- `Duration`: 1.309152 ms;
- DRAM: 424.281391 GB/s, DRAM Throughput 96.16%;
- Compute (SM) Throughput 28.40%, L1/TEX 29.13%, L2 34.28%;
- Achieved Occupancy 94.99%, 24 регистра на поток;
- bank conflicts shared: 1816 для чтения, 216623 для записи.

Тайминги CUDA Events внутри NCU искажены replay-проходами: в этом запуске медиана 1.3582 ms. Время для отчета берите из отдельного запуска без профилировщика.

Точные имена метрик зависят от версии Nsight Compute и архитектуры GPU, поэтому окончательные числа в отчете нужно брать из интерфейса вашей лабораторной машины.

## Roofline

Для одной строки из `K` элементов выполняется примерно `2K` FLOP (умножение + сложение на элемент) и читаются `2K` чисел `float`, плюс запись одного результата. Поэтому алгоритмическая интенсивность:

`I(K) = 2K / (8K + 4) FLOP/byte`,

то есть при больших `K` она стремится к `0.25 FLOP/byte`.

Положение Roofline определяется как

`P <= min(P_peak_compute, I * BW_memory)`.

Низкая измеренная производительность простого ядра обычно объясняется не самой формулой Roofline, а тем, что оно не приближается к пиковой пропускной способности памяти: соседние потоки warp обращаются к элементам разных строк, поэтому глобальные загрузки плохо коалесцируются. Быстрый вариант меняет соответствие "поток -> данные": 32 соседних потока одного warp читают соседние элементы одной строки.

Важно: shared memory здесь не дает значительного повторного использования данных между строками. Ее основная роль — организовать редукцию частичных сумм внутри блока; главное ускорение ожидается от коалесцированных глобальных загрузок.
