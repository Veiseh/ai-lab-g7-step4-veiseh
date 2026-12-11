# گام چهارم آزمایشگاه هوش مصنوعی — مدل پایه (Baseline) و ارزیابی اولیه

- **گروه:** ۶
- **موضوع پروژه:** تشخیص ژانر موسیقی (Music Genre Classification)
- **گام:** چهارم — مدل پایه (Baseline) + نتیجه اولیه (تحویل جلسه ۷)
- **پوشش این مخزن:** طراحی مدل پایه و معیار مقایسه، پیاده‌سازی استخراج ویژگی و مدل‌های پایه، اجرای ارزیابی اولیه بدون نشت داده، و ثبت نتایج و محدودیت‌ها

این مخزن به‌صورت مستقل و کامل همه بخش‌های گام چهارم را روی داده واقعی گروه (۱۴ فایل WAV از GTZAN و تقسیم آموزش/آزمون گام دوم) پیاده‌سازی و مستند می‌کند تا هم خط پایه قابل استناد برای گام پنجم آماده باشد و هم خروجی‌ها بدون نیاز به دانلود مجدد فایل‌های صوتی به‌سادگی بازتولید شوند.

## مخزن‌های مرتبط

| بخش | مخزن |
|---|---|
| گام اول — تعریف مسئله و PEAS | [Ho3einWave/ai-lab-g3-step1-baseri](https://github.com/Ho3einWave/ai-lab-g3-step1-baseri) |
| گام دوم — منبع و ساختار داده | [Ho3einWave/ai-lab-g4-step2-baseri](https://github.com/Ho3einWave/ai-lab-g4-step2-baseri) |
| گام سوم — کد و داده صوتی گروه | [Veiseh/ai-lab-g5-step3-veiseh](https://github.com/Veiseh/ai-lab-g5-step3-veiseh) |
| گام سوم — مستندات EDA | [Ho3einWave/ai-lab-g5-step3-baseri](https://github.com/Ho3einWave/ai-lab-g5-step3-baseri) |
| گام چهارم — مدل پایه و ارزیابی (همین مخزن) | [Ho3einWave/ai-lab-g7-step4-baseri](https://github.com/Ho3einWave/ai-lab-g7-step4-baseri) |

## خلاصه نتایج مدل پایه

- **معیار اصلی مقایسه:** `Macro-F1` (به دلیل عدم‌توازن ۵ به ۱ بین `hiphop` و `jazz`)
- **معیارهای مکمل:** `Accuracy`، `Macro Precision`، `Macro Recall`، ماتریس درهم‌ریختگی و زمان استنتاج
- **ویژگی‌های استخراج‌شده:** ۲۸ ویژگی صوتی (زمان، طیف STFT، نسبت انرژی ۳ زیرباند، ۱۳ ضریب MFCC) از ۱۴ فایل WAV واقعی گروه

| پروتکل ارزیابی | بهترین مدل پایه | Accuracy | Macro-F1 | مدل مرجع (ZeroR) |
|---|---|---:|---:|---|
| تقسیم رسمی گام دوم (۴ ویژگی پایه، ۴ آزمون) | Nearest Centroid / k-NN / GNB | ۷۵٫۰۰٪ (۳/۴) | ۶۶٫۶۷٪ | ۲۵٫۰۰٪ / ۱۰٫۰۰٪ |
| تقسیم رسمی گام دوم (۲۸ ویژگی کامل، ۴ آزمون) | **Nearest Centroid / 1-NN / 3-NN** | **۱۰۰٫۰۰٪ (۴/۴)** | **۱۰۰٫۰۰٪** | ۲۵٫۰۰٪ / ۱۰٫۰۰٪ |
| اعتبارسنجی LOOCV روی کل ۱۴ قطعه (۵ ژانر) | **Nearest Centroid** | **۷۱٫۴۳٪ (۱۰/۱۴)** | **۶۱٫۱۱٪** | ۳۵٫۷۱٪ / ۱۰٫۵۳٪ |
| اعتبارسنجی LOOCV روی ۱۳ قطعه (۴ ژانر بدون `jazz`) | **Nearest Centroid** | **۷۶٫۹۲٪ (۱۰/۱۳)** | **۷۸٫۱۷٪** | ۳۸٫۴۶٪ / ۱۳٫۸۹٪ |
| برش‌های ۳ ثانیه‌ای بدون نشت (۱۰۰ آموزش / ۴۰ آزمون) | **Gaussian Naive Bayes** | **۹۵٫۰۰٪ (۳۸/۴۰)** | **۹۵٫۰۰٪** | ۲۵٫۰۰٪ / ۱۰٫۰۰٪ |
| رأی‌گیری اکثریت برش‌ها در سطح قطعه (۴ قطعه آزمون) | همه مدل‌های واقعی | **۱۰۰٫۰۰٪ (۴/۴)** | **۱۰۰٫۰۰٪** | ۲۵٫۰۰٪ / ۱۰٫۰۰٪ |

![مقایسه مدل‌های پایه](reports/plots/baseline_comparison.png)

## یافته‌های کلیدی

1. **مدل‌های پایه واقعی اختلاف محسوسی با مدل بی‌هوش (ZeroR) دارند.** در LOOCV روی ۱۴ قطعه، `Nearest Centroid` به **۶۱٫۱۱٪ Macro-F1** در برابر **۱۰٫۵۳٪** مدل اکثریت می‌رسد.
2. **افزودن MFCC و ویژگی‌های طیفی عملکرد را ارتقا می‌دهد.** روی تقسیم رسمی گام دوم، افزایش ویژگی‌ها از ۴ به ۲۸ باعث رشد دقت از ۷۵٪ به ۱۰۰٪ در Nearest Centroid و k-NN شد.
3. **خطای اصلی مدل‌ها بین `blues` و `rock` است.** در مقابل، `classical` و `hiphop` تفکیک‌پذیری بسیار بالایی دارند.
4. **کلاس `jazz` تک‌نمونه است.** به‌دلیل وجود تنها ۱ فایل `jazz` در داده فعلی، این کلاس در تقسیم گام دوم اصلاً در آزمون نیست و در LOOCV هیچ نمونه آموزشی ندارد (F1 الزاماً صفر).
5. **نتیجه ۱۰۰٪ روی ۴ قطعه آزمون گمراه‌کننده است.** پروتکل LOOCV و ارزیابی برش‌های ۳ ثانیه‌ای نشان می‌دهند برای گام پنجم باید حجم داده و تعداد ژانرها افزایش یابد.

## مستندات و گزارش‌ها

| فایل | توضیح |
|---|---|
| [`docs/baseline_design.md`](docs/baseline_design.md) | **طراحی:** انتخاب مدل‌های پایه، ویژگی‌های صوتی، معیار مقایسه و پروتکل‌های بدون نشت |
| [`docs/evaluation_report.md`](docs/evaluation_report.md) | **ارزیابی و مستندات:** جداول کامل نتایج، ماتریس‌های درهم‌ریختگی، تحلیل خطا، محدودیت‌ها و پیشنهادهای گام ۵ |
| [`reports/baseline_results.json`](reports/baseline_results.json) | خروجی ماشینی کامل همه پروتکل‌ها و معیارها |
| [`reports/predictions_step2_split.csv`](reports/predictions_step2_split.csv) | پیش‌بینی تک‌تک قطعات روی تقسیم رسمی گام دوم |
| [`reports/predictions_loocv.csv`](reports/predictions_loocv.csv) | پیش‌بینی تک‌تک قطعات در LOOCV روی ۱۴ قطعه |
| [`reports/plots/`](reports/plots) | چهار نمودار مقایسه مدل‌ها، ماتریس‌های درهم‌ریختگی و پروفایل ویژگی‌ها |

## چک‌لیست گام چهارم

- [x] **طراحی:** انتخاب مدل‌های پایه (`ZeroR`، `Nearest Centroid`، `k-NN`، `Gaussian NB`) و معیار مقایسه (`Macro-F1` + معیارهای مکمل)
- [x] **کد:** پیاده‌سازی استخراج ۲۸ ویژگی صوتی (`src/extract_features.py`) و مدل‌های پایه (`src/baselines.py`) تنها با NumPy و کتابخانه استاندارد پایتون
- [x] **داده و ارزیابی:** اصلاح مسیرهای نسبی `metadata.csv`، اجرای ارزیابی اولیه در ۳ پروتکل بدون نشت داده (`src/evaluate.py`)
- [x] **مستندات:** ثبت نتایج، تحلیل خطاها، محدودیت‌ها و نقشه راه گام پنجم همراه با نمودارها

## ساختار مخزن

```text
.
├── README.md
├── requirements.txt
├── data/
│   └── processed/
│       ├── metadata.csv                 فهرست ۱۴ قطعه با مسیر نسبی قابل حمل
│       ├── train.csv                    تقسیم رسمی آموزش گام دوم (۱۰ قطعه)
│       ├── test.csv                     تقسیم رسمی آزمون گام دوم (۴ قطعه)
│       ├── features_30s.csv             ویژگی‌های صوتی استخراج‌شده از ۱۴ قطعه ۳۰ ثانیه‌ای
│       └── features_3s.csv              ویژگی‌های صوتی ۱۴۰ برش ۳ ثانیه‌ای بدون نشت
├── docs/
│   ├── baseline_design.md               طراحی baseline، ویژگی‌ها و معیار ارزیابی
│   └── evaluation_report.md             نتایج ارزیابی اولیه، تحلیل خطا و محدودیت‌ها
├── src/
│   ├── extract_features.py              استخراج ۲۸ ویژگی صوتی از WAV با wave + numpy
│   ├── baselines.py                     پیاده‌سازی مدل‌های پایه و معیارهای ارزیابی
│   └── evaluate.py                      اجرای کامل پروتکل‌های ارزیابی و تولید نمودارها
└── reports/
    ├── baseline_results.json            خروجی ماشینی نتایج
    ├── predictions_step2_split.csv      پیش‌بینی‌های تقسیم رسمی گام دوم
    ├── predictions_loocv.csv            پیش‌بینی‌های LOOCV
    ├── predictions_3s_segments.csv      پیش‌بینی‌های ۴۰ برش آزمون
    └── plots/
        ├── baseline_comparison.png
        ├── confusion_matrix_loocv.png
        ├── confusion_matrix_3s.png
        └── feature_profiles.png
```

## اجرا و بازتولید

### ۱. اجرای ارزیابی روی ویژگی‌های آماده (بدون نیاز به فایل‌های WAV)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/evaluate.py
```

### ۲. استخراج مجدد ویژگی‌ها از فایل‌های صوتی خام گروه

در صورتی که مخزن گام سوم گروه (`Veiseh/ai-lab-g5-step3-veiseh`) را کنار این مخزن کلون کرده باشید:

```bash
python3 src/extract_features.py \
  --audio-root ../ai-lab-g5-step3-veiseh/data/genres_original
python3 src/evaluate.py
```
