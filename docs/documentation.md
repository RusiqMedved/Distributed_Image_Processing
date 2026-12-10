# Разпределена система за обработка на изображения и ML предобработка

**Дисциплина:** Мрежово програмиране, спец. КН, ФМИ, СУ „Св. Климент Охридски“

**Език / Технологии:** Python 3, FastAPI, Uvicorn, `httpx`, NumPy, SciPy, Pillow, Docker Compose

## 1. Обзор на проекта

**Distributed Image Processing** е контейнеризирана, асинхронна разпределена система с архитектура **Master-Worker** за паралелна компютърна обработка на изображения и предобработка на данни за машинно обучение (ML). Проектът обединява две ключови теми от заданието:

1. **Разпределена обработка на изображения (Distributed Image Processing):** Паралелно изпълнение на филтри, базирани на числена апроксимация на производни (Laplace, Sobel, Gaussian, Harris, Canny и др.), многостъпкови пайплайни и разпределено извличане на HOG и статистически признаци.

2. **Паралелен Load Balancer:** Thread-safe разпределение на заявките между множество (включително хетерогенни) worker възли с поддръжка на стратегиите `round_robin`, `least_connections` и адаптивната `weighted`.

Системата генерира три вида изходни данни:

* **Обработени 2D изображения или глобално нормализирани `float32` карти на признаци** (`jpeg`, `png`, `.npz`).

* **Многоканални 3D тензори** с размерност $(H, W, C)$ във формат `.npz`, готови за невронни мрежи (CNN, U-Net).

* **Компактни 1D вектори на признаци и** $(N, D)$ **матрици с данни** (`.npy`, `.npz`, `json`) за класически ML алгоритми.

## 2. Архитектура на системата

### 2.1 Архитектура Master-Worker и Reactor Pattern

Системата следва модела **Клиент** $\rightarrow$ **Gateway (Master)** $\rightarrow$ **Compute Workers**, съобразен с особеностите на паралелизма в Python:

* **Клиент (`client/client.py`):** CLI инструмент и Python библиотека за единични филтри, DAG пайплайни, извличане на признаци и пакетна обработка на директории с изображения. Използва connection pooling (`requests.Session`) и експоненциален backoff с jitter при повторни опити.

* **Gateway / Master (`server/gateway.py`):** Реализира **Reactor Pattern** чрез `asyncio` Event Loop на FastAPI/Uvicorn и споделен `httpx.AsyncClient` пул (`max_connections=200`, `max_keepalive_connections=50`). Gateway не извършва тежки SciPy изчисления — той валидира входа, декодира изображенията в отделни нишки (`asyncio.to_thread`), разделя матриците на хоризонтални ленти с припокриване, разпраща ги паралелно чрез `asyncio.gather` и сглобява резултатите.

* **Load Balancer (`server/load_balancer.py`):** Управлява състоянието на работните възли (`is_healthy`, `active_connections`, `avg_latency_ms`, `total_processed`) под защитата на `asyncio.Lock`. Фонова задача проверява `/health` на неактивните възли на всеки 15 секунди и ги възстановява автоматично.

* **Работни възли / Workers (`server/worker.py`):** Контейнеризирани FastAPI услуги, които изпълняват CPU-bound NumPy/SciPy конволюции в `ProcessPoolExecutor` (заобикаляйки Global Interpreter Lock в Python). Всеки worker поддържа ограничен по памет и време (TTL) локален кеш (`MAX_CACHE_ENTRIES=256`, `MAX_CACHE_BYTES=256 MB`, `TTL=60s`) за MapReduce бариерите.

### 2.2 Комуникационни протоколи

* **Клиент** $\leftrightarrow$ **Gateway:** HTTP/1.1 (`multipart/form-data` за качване; `image/jpeg`, `image/png`, `application/json` или `application/octet-stream` за `.npy`/`.npz` отговори).

* **Gateway** $\leftrightarrow$ **Workers (двоичен протокол без излишна сериализация):** Сурови C-буфери от паметта (`array.tobytes()` / `np.frombuffer()`) се предават като `application/octet-stream`, а метаданните за структурата (`X-Row-Count`, `X-Col-Count`, `X-Channel-Count`, `X-Feature-Dim`, `X-Dtype`, `X-Computation-Time-ms`) се изпращат в HTTP хедъри. Това елиминира нуждата от JSON или повторно JPEG кодиране между възлите.

### 2.3 Sequence диаграми

#### А. Бърз път (Stateless Scatter-Gather: `/process`, `/pipeline`, `/extract-features`)

```mermaid
sequenceDiagram
    participant C as Клиент
    participant G as Gateway (Reactor)
    participant LB as LoadBalancer
    participant W1 as Worker 1 (ProcessPool)
    participant W2 as Worker 2 (ProcessPool)

    C->>G: POST /process (изображение, filter="harris", chunks=2)
    G->>G: Валидация и декодиране до grayscale матрица (H, W)
    G->>G: Разделяне на 2 хоризонтални ленти с марж r=3

    par Асинхронно разпращане (asyncio.gather)
        G->>LB: get_worker(strategy)
        LB-->>G: Worker 1
        G->>W1: POST /compute-chunk (двоични данни + хедъри)
        W1->>W1: Конволюция в ProcessPoolExecutor
        W1-->>G: Обработена лента + X-Computation-Time-ms
        G->>LB: release_worker(W1, latency, work_units)
    and
        G->>LB: get_worker(strategy)
        LB-->>G: Worker 2
        G->>W2: POST /compute-chunk (двоични данни + хедъри)
        W2->>W2: Конволюция в ProcessPoolExecutor
        W2-->>G: Обработена лента + X-Computation-Time-ms
        G->>LB: release_worker(W2, latency, work_units)
    end

    G->>G: Премахване на маржовете и вертикално слепване
    G-->>C: 200 OK (JPEG / PNG / .npz)
```

#### Б. Разпределена MapReduce бариера (2-фазна и 3-фазна за Canny / Глобална нормализация)

```mermaid
sequenceDiagram
    participant C as Клиент
    participant G as Gateway (Master)
    participant W1 as Worker 1 (RAM кеш)
    participant W2 as Worker 2 (RAM кеш)

    C->>G: POST /process (filter="canny", normalize="z_score", format="npz")
    G->>G: Разделяне с марж r=5 и уникални chunk_id ключове

    Note over G,W2: Фаза 1 — Map, кеширане и локални статистики
    par
        G->>W1: POST /map-chunk (chunk_0)
        W1->>W1: Canny NMS -> кеш float32 -> локални (count, mean, m2, min, max)
        W1-->>G: JSON статистики (~150 B)
    and
        G->>W2: POST /map-chunk (chunk_1)
        W2->>W2: Canny NMS -> кеш float32 -> локални (count, mean, m2, min, max)
        W2-->>G: JSON статистики (~150 B)
    end

    G->>G: Бариера 1: Обединяване на global_max (алгоритъм на Chan)

    Note over G,W2: Фаза 2 — Sticky Canny Hysteresis (само при Canny + Normalize)
    par
        G->>W1: POST /canny-hysteresis-chunk (chunk_0, global_max)
        W1->>W1: Хистерезис -> обновяване на кеша -> статистики след ръбове
        W1-->>G: JSON статистики
    and
        G->>W2: POST /canny-hysteresis-chunk (chunk_1, global_max)
        W2->>W2: Хистерезис -> обновяване на кеша -> статистики след ръбове
        W2-->>G: JSON статистики
    end

    G->>G: Бариера 2: Точни global_mean и global_std

    Note over G,W2: Фаза 3 — Sticky финализация и освобождаване на кеша
    par
        G->>W1: POST /finalize-chunk (chunk_0, global_stats)
        W1->>W1: Z-score нормализация -> премахване от кеша
        W1-->>G: Финални float32 байтове
    and
        G->>W2: POST /finalize-chunk (chunk_1, global_stats)
        W2->>W2: Z-score нормализация -> премахване от кеша
        W2-->>G: Финални float32 байтове
    end

    G->>G: Премахване на маржовете, слепване, .npz компресия
    G-->>C: 200 OK (.npz тензор + глобални метаданни)
```

## 3. Използвани алгоритми и сложност

Нека входното изображение в нюанси на сивото има размерност $H \times W$ ($N = H \cdot W$ пиксела), разделено на $p$ части (chunks).

### 3.1 Математически оператори за обработка на изображения (`server/image_math.py`)

Всички пространствени филтри използват 2D дискретна конволюция (`scipy.signal.convolve2d`) със симетрично отражение по границите (`boundary="symm"`):

$$
(I * K)[y, x] = \sum_{u=-r}^{r} \sum_{v=-r}^{r} I[y-u, x-v] \cdot K[u, v]
$$

| Филтър | Кратко математическо обяснение | Ядро / Радиус ($r$) | Времева сложност (Общо / На парче) |
| :--- | :--- | :---: | :---: |
| `original` | Идентитет (или скалиране в $[0, 1]$ чрез $I / 255.0$ при `float32`). | $r = 0$ | $O(N)$ / $O(N/p)$ |
| `laplace` | Апроксимира 2-рата пространствена производна $\nabla^2 I$ чрез $3 \times 3$ ядро за откриване на резки промени в интензитета (фини ръбове и рязкост). | $3 \times 3$, $r = 1$ | $O(N)$ / $O(N/p)$ |
| `sobel` | Апроксимира 1-вите производни $G_x, G_y$ с две $3 \times 3$ ядра и изчислява магнитуда на градиента $M = \sqrt{G_x^2 + G_y^2}$. | $3 \times 3$, $r = 1$ | $O(N)$ / $O(N/p)$ |
| `sharpen` | Усилва централния пиксел и изважда 4-те му съседа за подчертаване на локалните детайли. | $3 \times 3$, $r = 1$ | $O(N)$ / $O(N/p)$ |
| `laplace_enhance` | Изважда лапласовата карта на ръбовете от оригинала ($I - \nabla^2 I$) за повишаване на локалния контраст. | $3 \times 3$, $r = 1$ | $O(N)$ / $O(N/p)$ |
| `emboss` | Подчертава диагоналните градиенти и добавя отместване $+128$ (средно сиво) за 3D релефен ефект. | $3 \times 3$, $r = 1$ | $O(N)$ / $O(N/p)$ |
| `sketch` | Изчислява Sobel магнитуд и прилага инвертиран бинарен праг ($M > 60 \rightarrow 0$, иначе $255$) за ефект на моливна скица. | $3 \times 3$, $r = 1$ | $O(N)$ / $O(N/p)$ |
| `gaussian` | Изглажда шума чрез нормализирана $5 \times 5$ биномна апроксимация на 2D Гаусово разпределение. | $5 \times 5$, $r = 2$ | $O(N)$ / $O(N/p)$ |
| `harris` | Изчислява Sobel градиенти $(I_x, I_y)$, изглажда структурния тензор $(I_x^2, I_y^2, I_x I_y)$ с $5 \times 5$ Гаусов прозорец и оценява ъглите чрез $R = \det(M) - k \cdot \text{tr}(M)^2$ ($k = 0.04$). | $3 \times 3 + 5 \times 5$, $r = 3$ | $O(N)$ / $O(N/p)$ |
| `canny` | Многоетапен детектор на ръбове: Гаусово заглаждане ($r=2$) $\rightarrow$ Sobel магнитуд и ъгъл ($r=1$) $\rightarrow$ Non-Maximum Suppression ($r=1$) $\rightarrow$ глобален двоен праг ($T_{\text{high}} = 0.15 \cdot Z_{\max}$, $T_{\text{low}} = 0.05 \cdot T_{\text{high}}$) и 1-стъпков 8-свързан хистерезис ($r=1$). | Общ $r = 5$ | $O(N)$ / $O(N/p)$ |

*Бележка за Canny хистерезиса:* Реализацията използва детерминистичен **1-стъпков локален хистерезис** (слабите ръбове се приемат, ако имат директен силен съсед в 8-околността), вместо неограничено рекурсивно обхождане. Това гарантира точна математическа инвариантност между 1 и $p$ парчета при фиксиран марж $r = 5$.

### 3.2 Разпределено нарязване, пайплайни, MapReduce и признаци

* **Нарязване с припокриване (`chunk_matrix_horizontally`):** Разделя $H$ реда на $p$ балансирани ленти и добавя `top_margin` и `bottom_margin` реда, равни на радиуса $r$ на оператора. След обработката маржовете се изрязват, елиминирайки видимите шевове между парчетата.
  * **Маржове при пайплайни (`calculate_pipeline_margin`):** За $k$ филтъра при последователно изпълнение (`sequential`) маржът е сумата $\sum_{i=1}^k r_i$, а при паралелно подреждане в канали (`stack`) — максимумът $\max_{i} r_i$.

* **Паралелен алгоритъм на Chan за дисперсия (`reduce_global_stats`):** Всеки worker изчислява $(n_k, \mu_k, M_{2,k}, \min_k, \max_k)$ само върху вътрешните пиксели (без маржовете), където $M_{2,k} = \sum (x - \mu_k)^2$. Gateway обединява двойките за време $O(p)$:

$$
\delta = \mu_b - \mu_a, \quad \mu_{ab} = \mu_a + \delta \cdot \frac{n_b}{n_a + n_b}, \quad M_{2,ab} = M_{2,a} + M_{2,b} + \delta^2 \cdot \frac{n_a n_b}{n_a + n_b}
$$

Това предотвратява числена загуба на точност (catastrophic cancellation) при масиви с големи стойности.

* **Глобална нормализация:**
  * **Z-Score:** $X_z = (X - \mu) / \sigma$ (връща точни `float32` нули при $\sigma \le 10^{-12}$).
  * **Min-Max:** $X_{\text{mm}} = (X - X_{\min}) / (X_{\max} - X_{\min})$ (връща нули при диапазон $\le 10^{-12}$).

* **Извличане на HOG и статистически признаци (`server/features.py`):** Изображенията се преоразмеряват до $S \times S$ ($S$ кратно на 16) и се режат по граници, кратни на 16 реда.
  * **HOG:** Изчислява градиенти, групира $8 \times 8$ клетки в 9 ориентационни кофи ($20^\circ$), обединява непресичащи се $2 \times 2$ блокове ($36$ стойности) и прилага L2 нормализация $\hat{\mathbf{v}} = \mathbf{v} / \sqrt{\Vert{}\mathbf{v}\Vert{}_2^2 + \epsilon^2}$. Сложност: $O(S^2 / p)$ на парче.
  * **Статистики (`stats`):** 8 дескриптора на лента (нормализирано средно, стандартно отклонение, асиметрия/skewness, среден градиент, плътност на ръбовете, логаритмична дисперсия на Laplace, плътност на Harris ъгли и 99-ти персентил на Harris отклика).

* **Балансиране на товара (`server/load_balancer.py`):**
  * `round_robin`: $O(1)$ цикличен избор измежду здравите възли.
  * `least_connections`: $O(W)$ избор, минимизиращ `(active_connections, total_processed)`.
  * `weighted`: $O(W)$ избор, който първо тества ненатоварени неизпробвани възли, а след това минимизира `(active_connections + 1) * avg_latency_ms`. Латентността се обновява чрез експоненциална пълзяща средна (EMA), нормализирана спрямо броя мегапиксели (`work_units`):

$$
L_{\text{new}} = 0.8 \cdot L_{\text{old}} + 0.2 \cdot \frac{L_{\text{measured}}}{\text{work\_units}}
$$

## 4. Сигурност, надеждност и синхронизация

1. **Валидация на входните данни и защита на ресурсите:**
   * Проверка на `image/*` MIME тип, лимит `MAX_FILE_SIZE = 10 MB`, `MAX_IMAGE_DIM = 4096` (плюс защита от decompression bombs чрез `Image.MAX_IMAGE_PIXELS`) и лимит `MAX_PIPELINE_TENSOR_BYTES = 256 MB`.
   * Работните възли валидират `ALLOWED_DTYPES`, `MAX_CHUNK_DIM`, `MAX_CHUNK_BYTES = 64 MB` и четат тялото на заявката поточно, за да блокират прекалено големи chunked-transfer заявки.
   * Клиентът зарежда `.npy`/`.npz` файлове с `allow_pickle=False` за защита от изпълнение на произволен код.

2. **Синхронизация и избягване на Race Conditions:**
   * Всички промени по състоянието на `LoadBalancer` са защитени с `asyncio.Lock`.
   * Кешът на работните възли (`_chunk_cache`, `_cache_bytes`) е защитен с `asyncio.Lock` и има фоново почистване по TTL (`CACHE_TTL_SECONDS = 60.0`).
   * Споделеното състояние е минимизирано: при бързия път работните възли са напълно stateless.

3. **Устойчивост на грешки и повторни опити (Retry & Failover):**
   * **Клиент:** `_post_with_retry` прилага експоненциален backoff с jitter при таймаути, мрежови грешки, `408`/`429` и `5xx`, и прекратява незабавно при клиентски `4xx` грешки.
   * **Gateway Failover:** При мрежова грешка или `5xx` възелът се маркира като нездрав и парчето автоматично се пренасочва към друг здрав worker. При `503` (препълнен кеш) заявката се пренасочва чрез `exclude` множество, без възелът да се изключва от клъстера.
   * **Освобождаване на кеша при частичен отказ:** При провал на фаза от MapReduce, Gateway извиква `/evict-chunk` вътре в `asyncio.shield(...)`, за да предотврати теч на памет.

## 5. Измерване на производителността и емпирични резултати

Всички експерименти са проведени чрез `experiments/benchmark.py` върху 4-възлов Docker Compose клъстер със синтетично високочестотно изображение (`synthetic_2048x2048.jpg`, 1789.3 KB), след загряване на клъстера (warm-up) и **усредняване върху 5 измервания** за всяка конфигурация.

Ускорението и ефективността се дефинират като:

$$
S_p = \frac{T_1}{T_p}, \qquad E_p = \frac{S_p}{p}
$$

Теоретичният лимит по закона на Амдал се апроксимира чрез метода на най-малките квадрати за паралелизируемия дял $\alpha \in [0, 1]$:

$$
S_p = \frac{1}{(1 - \alpha) + \frac{\alpha}{p}}, \qquad S_\infty = \frac{1}{1 - \alpha}
$$

### 5.1 Експеримент 1: Паралелно ускорение и закон на Амдал (хомогенен клъстер)

#### Harris Corner Detection (Бърз път, JPEG) — Апроксимирано $\alpha = 0.7736$, $S_\infty = 4.417\times$

| Брой парчета ($p$) | Средно време (s) | Ст. откл. (s) | Ускорение ($S_p$) | Ефективност ($E_p$) | Прогноза по Амдал $S_p$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.1454 | 0.0629 | 1.000x | 100.0% | 1.000x |
| 2 | 0.6496 | 0.0421 | 1.763x | 88.1% | 1.631x |
| 4 | 0.5400 | 0.0347 | 2.121x | 53.0% | 2.382x |
| 8 | 0.3494 | 0.0861 | 3.278x | 41.0% | 3.095x |

#### Canny Edge Detection (2-фазен MapReduce, JPEG) — Апроксимирано $\alpha = 0.8800$, $S_\infty = 8.334\times$

| Брой парчета ($p$) | Средно време (s) | Ст. откл. (s) | Ускорение ($S_p$) | Ефективност ($E_p$) | Прогноза по Амдал $S_p$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.1052 | 0.0413 | 1.000x | 100.0% | 1.000x |
| 2 | 0.5640 | 0.0180 | 1.960x | 98.0% | 1.786x |
| 4 | 0.3722 | 0.0188 | 2.970x | 74.2% | 2.941x |
| 8 | 0.2887 | 0.0188 | 3.829x | 47.9% | 4.348x |

#### 4-канален ML тензор (`/pipeline` `.npz`) — Апроксимирано $\alpha = 0.3232$, $S_\infty = 1.477\times$

| Брой парчета ($p$) | Средно време (s) | Ст. откл. (s) | Ускорение ($S_p$) | Ефективност ($E_p$) | Прогноза по Амдал $S_p$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 5.3486 | 0.1882 | 1.000x | 100.0% | 1.000x |
| 2 | 4.5818 | 0.2130 | 1.167x | 58.4% | 1.193x |
| 4 | 3.9928 | 0.1945 | 1.339x | 33.5% | 1.320x |
| 8 | 3.8314 | 0.0656 | 1.396x | 17.4% | 1.394x |

**Анализ на Експеримент 1:**

* **Отлично мащабиране при изчислително тежки филтри:** Canny достига **3.83x ускорение** при $p = 8$ ($\alpha = 0.88$), а Harris — **3.28x** ($\alpha = 0.77$). Двуфазната MapReduce бариера при Canny почти не забавя изпълнението, тъй като предава едва ~150 байта JSON статистики на парче.
* **Класически пример за закона на Амдал при `.npz` компресия:** При 4-каналния ML стек времето спада от 5.35s до 3.83s ($S_8 = 1.396\times$, съвпадащо с прогнозата по Амдал $1.394\times$). Тук $\alpha = 0.323$, защото Gateway трябва серийно да компресира (zlib) 64 MB суров `float32` тензор (`2048 x 2048 x 4 x 4` байта) в 41.2 MB `.npz` архив — сериен етап ($1 - \alpha \approx 0.68$), който теоретично ограничава ускорението до $1.48\times$.

### 5.2 Експеримент 2: Сравнение на Load Balancer стратегии (хетерогенен клъстер)

Тест при конкурентно натоварване (32 заявки, конкурентност = 4, chunks = 4, `filter=harris`) с ограничен по CPU `worker4` (`docker-compose.heterogeneous.yml`):

| Стратегия | Общо време (s) | Пропускателна способност (req/s) | Средна латентност (s) | P95 латентност (s) | Грешки | Разпределение по възли |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `round_robin` | 59.263 | 0.54 | 7.049 | 8.520 | 0 | worker1=32, worker2=32, worker3=32, worker4=32 |
| `least_connections` | 15.276 | 2.10 | 1.574 | 5.293 | 0 | worker1=40, worker2=40, worker3=39, worker4=9 |
| `weighted` | **6.960** | **4.60** | **0.840** | **1.018** | 0 | worker1=42, worker2=43, worker3=43, worker4=0 |

**Анализ на Експеримент 2:**

* `round_robin` изпраща поравно по 32 парчета към бавния `worker4`, което води до тежко забавяне (59.26s общо време, 8.52s P95 латентност).
* `least_connections` естествено пренасочва трафика далеч от забавения възел (само 9 парчета към `worker4`), увеличавайки пропускателната способност **3.9 пъти** (2.10 req/s).
* `weighted` използва EMA оценките за латентност и изпраща всички 128 парчета към трите бързи възела (`worker4=0`), постигайки **4.60 req/s** (**8.5 пъти по-бързо** от `round_robin`) и сваляйки P95 латентността от 8.52s на **1.02s** без нито една грешка.

### 5.3 Експеримент 3: ML Hub крайни точки и разходи за сериализация

| Конфигурация | Средно време (s) | Ст. откл. (s) | Размер на отговора (KB) |
| :--- | :---: | :---: | :---: |
| Fast Path: `/process` (`sobel`, `jpeg`) | 0.1960 | 0.0193 | 1648.0 |
| Fast Path: `/process` (`sobel`, `npz float32`) | 3.9834 | 0.0573 | 8750.6 |
| 2-Phase MapReduce: `/process` (`sobel` + `z_score`) | 4.0160 | 0.0537 | 8816.2 |
| 2-Phase MapReduce: `/process` (`canny`, `jpeg`) | 0.3602 | 0.0258 | 2135.2 |
| 3-Phase MapReduce: `/process` (`canny` + `z_score`) | 0.8182 | 0.0269 | 539.8 |
| Pipeline Sequential: `gaussian->sobel` (`jpeg`) | 0.2452 | 0.0260 | 833.5 |
| Pipeline Stack: 4-ch ML Tensor (`.npz`) | 3.9704 | 0.1230 | 41246.3 |
| Features: `/extract-features` (`combined`, `npy`) | 0.0763 | 0.0042 | 9.2 |
| Features: `/extract-features` (`combined`, `json`) | 0.0763 | 0.0105 | 44.7 |

**Ключови изводи:**

* Сравнението между `sobel` `.npz` (3.983s) и `sobel + z_score` (4.016s) показва, че **MapReduce бариерата добавя едва ~33 ms**, докато останалите ~3.8s са сериен разход за zlib компресия на `.npz`.
* Двоичният `.npy` формат намалява размера на вектора с признаци **4.9 пъти** спрямо JSON (9.2 KB срещу 44.7 KB) за един и същ вектор от 2,336 `float32` стойности.

## 6. Инструкции за инсталация, стартиране и тестване

### 6.1 Стартиране на клъстера с Docker Compose (препоръчително)

**Хомогенен клъстер с 4 worker-а (за Speedup и Endpoint тестове):**

```bash
docker compose up --build
```

**Хетерогенен клъстер (с ограничен по CPU `worker4` за Load Balancer тестове):**

```bash
docker compose -f docker-compose.heterogeneous.yml up --build
```

Проверка на статуса на клъстера:

```bash
curl http://127.0.0.1:8000/health
```

### 6.2 Локална Python среда (Клиент, тестове и бенчмаркове)

```bash
python -m venv .venv
source .venv/bin/activate        # За Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 6.3 Примери за използване на CLI клиента

```bash
# 1. Единичен филтър (Бърз път или MapReduce)
python -m client.client process --image tests/res/test.jpg --filter canny --chunks 4 --out canny.jpg

# 2. Многоканален ML тензор (/pipeline)
python -m client.client pipeline --image tests/res/test.jpg --filters original,sobel,laplace,harris --mode stack --format npz --out tensor.npz

# 3. Извличане на вектор с признаци (/extract-features)
python -m client.client features --image tests/res/test.jpg --feature-type combined --format npy --out features.npy

# 4. Пакетно генериране на ML датасет от папка с изображения
python -m client.client dataset --folder ./images --out dataset_features.npz --chunks 4
```

### 6.4 Стартиране на автоматизирани тестове и бенчмаркове

```bash
# Unit, математически, failover и ASGI интеграционни тестове
pytest -v

# Пълен набор от бенчмаркове (генерира Markdown, CSV, JSON и PNG графики в experiments/results/)
python experiments/benchmark.py --url http://127.0.0.1:8000 --runs 5
```