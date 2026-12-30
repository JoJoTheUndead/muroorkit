# دليل مستخدم مروركيت (MuroorKit) 🚦

أدوات حسابية لهندسة المرور مصممة للسياق السعودي والخليجي: المشاكل
التي لا تغطيها برامج هندسة المرور القياسية (مثل HCM) ولا توجد لها
معدلات رحلات جاهزة (مثل ITE) — الدورانات الوسطية (Median U-Turn)،
وذروة صلاة الجمعة ومواقف المساجد، وحشود الحج والعمرة، ومشي المشاة
وعبورهم في الحر الشديد، وغيرها كثير. مروركيت هو الرفيق المروري
لمكتبة CivilKit.

> ⚠️ **تنبيه الافتراضات — اقرأه قبل أي استخدام:** كل نموذج في هذه
> الحزمة حساب فحص أولي (screening) تعليمي بافتراضات معلنة، وليس
> معيار تصميم ولا اعتماداً رسمياً. النتائج لتقدير مرتبة الحجم
> ومقارنة البدائل وتحديد أين يستحق جمع البيانات الميدانية، ولا
> تُبنى عليها قرارات تصميم أو سلامة حشود دون تحقق ميداني ومراجعة
> المعايير الحاكمة والجهات المسؤولة. التفاصيل في
> [القسم ٧](#٧-الافتراضات-والمعايرة) وملف `ASSUMPTIONS.md` في جذر
> المشروع.

**المحتويات**

1. [التثبيت](#١-التثبيت)
2. [البدء السريع (بايثون)](#٢-البدء-السريع-بايثون)
3. [واجهة سطر الأوامر والخيار `--ar`](#٣-واجهة-سطر-الأوامر-والخيار---ar)
4. [اتفاقيات: الوحدات والقيم المرجعة والأخطاء](#٤-اتفاقيات-الوحدات-والقيم-المرجعة-والأخطاء)
5. [وحدات «الفجوة» بالتفصيل](#٥-وحدات-الفجوة-بالتفصيل)
6. [سيناريوهات عملية متكاملة](#٦-سيناريوهات-عملية-متكاملة)
7. [الافتراضات والمعايرة](#٧-الافتراضات-والمعايرة)
8. [حل المشكلات](#٨-حل-المشكلات)

> كل المخرجات المعروضة في هذا الدليل ناتجة عن تشغيل فعلي للكود
> (الإصدار `0.3.0`)، لا أرقام منقولة من وثائق أخرى.

---

## ١. التثبيت

مروركيت حالياً **محلي فقط** وغير منشور على PyPI، فلا يعمل
`pip install muroorkit`. من مجلد المشروع (المجلد الذي يحتوي ملف
`pyproject.toml`):

```bash
pip install .
```

وللتطوير، بحيث تنعكس تعديلات الكود مباشرة دون إعادة تثبيت:

```bash
pip install -e .
```

المتطلبات (من `pyproject.toml`):

| البند | القيمة |
|---|---|
| بايثون | `>= 3.9` |
| مكتبات خارجية | لا شيء — الحزمة الأساسية مكتبة قياسية خالصة |
| أمر سطر الأوامر | `muroorkit` (يُثبَّت مع الحزمة، نقطة الدخول `muroorkit.cli:main`) |
| الإصدار | `0.3.0` (`muroorkit.__version__`) |
| الرخصة | MIT |

استثناء اختياري واحد: مساعدات تقارير HTML ورسوم الحساسية في
`muroorkit.report` تستطيع استخدام `matplotlib` إن كانت مثبّتة،
ولا شيء آخر يحتاجها.

**دون تثبيت إطلاقاً؟** سكربت العرض يضيف جذر المشروع إلى `sys.path`
بنفسه، فيعمل مباشرة من نسخة المشروع:

```bash
python examples/full_demo.py
```

ولسكربتاتك الخاصة دون تثبيت: شغّلها من جذر المشروع (حتى يكون مجلد
`muroorkit/` قابلاً للاستيراد) أو اضبط `PYTHONPATH` على جذر المشروع.
وبالمثل تعمل واجهة سطر الأوامر قبل التثبيت بصيغة
`python -m muroorkit.cli ...` من جذر المشروع.

التحقق من التثبيت:

```bash
python -c "import muroorkit; print(muroorkit.__version__)"   # 0.3.0
muroorkit --help
```

---

## ٢. البدء السريع (بايثون)

كل وحدة تُستورَد عبر الحزمة، والدوال تُستدعى دائماً عبر وحدتها
(`mosque.friday_peak(...)`) حتى لا تتصادم الأسماء المتشابهة بين
الوحدات:

```python
import muroorkit
from muroorkit import uturn, mosque, hajj, pedestrian

print(muroorkit.__version__)                     # '0.3.0'
print(uturn.compare(main_flow=2400, left_flow=400))
print(mosque.friday_peak(capacity_worshippers=1000))
```

المخرجات الفعلية:

```python
{'signal': {'delay_s': 17.5, 'los': 'B'},
 'roundabout': {'delay_s': 70.2, 'los': 'E'},
 'median_uturn': {'delay_s': 7.2, 'los': 'A'},
 'recommended': 'median_uturn'}
{'cars': 341, 'parking_spaces_needed': 341,
 'arrival_rate_veh_h': 682, 'departure_rate_veh_h': 1364}
```

الجولة الإرشادية الكاملة — قسم لكل وحدة فجوة مع طباعة نتائجها — هي:

```bash
python examples/full_demo.py
```

وفي مجلد `examples/` تطبيقات جاهزة أخرى (مثل
`intersection_report.py` و`campus_gate_app.py`
و`mosque_parking_app.py` وتطبيقات موضوعية كثيرة). هي سكربتات
توضيحية، وليست جزءاً من الحزمة المثبّتة.

لاكتشاف ما هو متاح:

```python
import muroorkit
print(muroorkit.__all__)      # أسماء كل الوحدات المصدَّرة (أكثر من مئة وحدة)
help(muroorkit.mosque)        # التوثيق والتوقيعات
```

---

## ٣. واجهة سطر الأوامر والخيار `--ar`

بعد التثبيت يتوفر أمر `muroorkit`. يطبع النتائج بصيغة JSON
(UTF-8، بمسافات بادئة)، فيسهل تمريرها إلى `jq` أو ملف أو سكربت آخر:

```bash
muroorkit uturn --main 2400 --left 400
muroorkit mosque --capacity 1000
muroorkit mosque --capacity 1000 --spaces 250
muroorkit gate --vehicles 2000 --gates 2
muroorkit --ar mosque --capacity 1000
```

### ٣.١ الأوامر الفرعية

| الأمر | الخيارات الإلزامية | الخيارات الاختيارية (الافتراضي) | يستدعي |
|---|---|---|---|
| `uturn` | `--main`، `--left` (مركبة/ساعة) | — | `uturn.compare(main, left)` |
| `mosque` | `--capacity` (مصلٍّ) | `--spaces` (بدون) | `mosque.friday_peak(capacity)`، ويُدمج معه `mosque.parking_shortfall(capacity, spaces)` عند إعطاء `--spaces` |
| `gate` | `--vehicles` | `--gates` (2) | `demand.gate_bottleneck(vehicles, gates)` |
| `gate-sim` | `--vehicles` | — | `simulate.gate_scenarios(vehicles)` (محاكاة ببذرة ثابتة) |
| `signal` | `--green` (ثانية)، `--volume` (مركبة/ساعة) | `--cycle` (90 ثانية)، `--lanes` (1) | `signals.total_delay(cycle, green, volume, lanes=lanes)` |
| `roundabout` | `--entry`، `--circulating` (مركبة/ساعة) | — | `roundabout.entry_delay(entry, circulating)` |
| `warrant` | `--major`، `--minor` (مركبة/ساعة) | — | `warrants.warrant1(major, minor)` |
| `incident` | `--demand`، `--capacity` (مركبة/ساعة) | `--hours` (1) | `incidents.bottleneck_delay(demand, capacity, hours)` |
| `park-ride` | `--riders` (يومياً) | — | `saudi.park_and_ride(riders)` |
| `event` | `--attendance` | — | `saudi.event_traffic(attendance)` |

### ٣.٢ العناوين العربية: `--ar`

الخيار `--ar` **عام** ويجب أن يأتي *قبل* الأمر الفرعي:

```bash
muroorkit --ar mosque --capacity 1000     # صحيح
muroorkit mosque --capacity 1000 --ar     # خطأ: unrecognized arguments: --ar
```

يطبع العنوان العربي `نتائج مروركيت (تقدير أولي):` قبل JSON. مفاتيح
JSON نفسها تبقى إنجليزية، فلا تتأثر السكربتات التي تقرأ المخرجات
إلا بهذا السطر الأول — احذف `--ar` عند التمرير إلى محلل JSON.

### ٣.٣ جلسة مثال (مخرجات فعلية)

```bash
$ muroorkit --ar mosque --capacity 1000
نتائج مروركيت (تقدير أولي):
{
  "cars": 341,
  "parking_spaces_needed": 341,
  "arrival_rate_veh_h": 682,
  "departure_rate_veh_h": 1364
}

$ muroorkit uturn --main 2400 --left 400
{
  "signal": {"delay_s": 17.5, "los": "B"},
  "roundabout": {"delay_s": 70.2, "los": "E"},
  "median_uturn": {"delay_s": 7.2, "los": "A"},
  "recommended": "median_uturn"
}

$ muroorkit mosque --capacity 1000 --spaces 250
{
  "cars": 341,
  "parking_spaces_needed": 341,
  "arrival_rate_veh_h": 682,
  "departure_rate_veh_h": 1364,
  "needed": 341,
  "provided": 250,
  "shortfall": 91,
  "spillover_street_spaces": 91
}

$ muroorkit gate --vehicles 2000 --gates 2
{
  "capacity_veh_h": 1200,
  "demand_veh_h": 2000,
  "vc_ratio": 1.67,
  "queue_at_end": 800
}
```

---

## ٤. اتفاقيات: الوحدات والقيم المرجعة والأخطاء

- **الوحدة في اسم المعامل.** `_veh_h` = مركبة/ساعة، `_s` = ثانية،
  `_min` = دقيقة، `_m` = متر، `_kmh` = كم/ساعة، `_c` = درجة مئوية،
  `_pct` = نسبة مئوية (0–100 لا كسر). أما الحصص مثل
  `car_share=0.75` فهي كسور (0–1).
- **أغلب الدوال ترجع `dict` عادياً** بمفاتيح واصفة لذاتها، جاهزاً
  لـ `json.dumps`. وبعضها يرجع رقماً واحداً (مثل
  `hajj.clearance_time` ← دقائق) أو حرف مستوى خدمة
  (`hajj.pedestrian_los`).
- **التقريب يختلف من دالة لأخرى.** مخرجات الفحص تُقرَّب عادة إلى
  مركبات/ثوانٍ صحيحة، وبعض القيم الخام تمر دون تقريب (مثل
  `hajj.clearance_time(100000, 20)` ← `83.33333333333333`).
  قرّب عند العرض إن أردت مخرجات مرتبة، ولا تقرّب في منتصف الحساب.
- **الطوابير غير المستقرة تُعلَن ولا تُخفى.** دوال الطوابير إما
  ترجع `{"stable": False, ...}` مع السعة الإضافية المطلوبة، أو
  ترفع `ValueError` حيث لا جواب منتهياً رياضياً (مثل
  `flow.queue_mm1` عند وصول ≥ خدمة، و`flow.webster_cycle` عند
  مجموع نسب التدفق ≥ 1). التقط `ValueError` إن كنت تمسح مدخلات
  برمجياً.
- **القيم الافتراضية افتراضات لا معايير.** كل قيمة افتراضية تقريباً
  (حصة السيارة، الإشغال، النوافذ الزمنية، السعات) معامل بكلمة
  مفتاحية — استبدلها بقيمتك الميدانية. القسم ٧ يسردها.

---

## ٥. وحدات «الفجوة» بالتفصيل

وحدات الفجوة هي سبب وجود مروركيت أصلاً: مشاكل مرورية سعودية/خليجية
لا معدل ITE لها ولا إجراء HCM. كل قسم فرعي يعرض السؤال الذي تجيب
عنه الوحدة، ودوالها، ومثالاً محسوباً بمخرجات فعلية.

### ٥.١ `muroorkit.uturn` — الدوران الوسطي (Median U-Turn)

تعتمد الشرايين السعودية على الدوران الوسطي بدل الانعطاف اليساري
المباشر، وأدوات HCM لا تصممه. هذه الوحدة تفحص التأخير والإزاحة
والنسج (weaving) وطول التخزين.

| الدالة | تجيب عن |
|---|---|
| `compare(main_flow, left_flow, cycle_s=90, lanes=3)` | تأخير الإشارة مقابل الدوار مقابل الدوران الوسطي (ثانية/مركبة) + مستوى الخدمة + التوصية |
| `mut_delay(main_flow, uturn_flow, offset_m, speed_kmh=60)` | زمن السفر الإضافي ذهاباً وإياباً + تأخير الاندماج (بسقف 60 ثانية) |
| `recommended_offset(speed_kmh, weaving_lanes=1)` | إزاحة تقريبية: `80 + 0.7×السرعة + 30×(حارات النسج−1)` متر |
| `weaving_length(flow_veh_h, speed_kmh)` | فحص طول النسج (متر) |
| `weaving_capacity(weaving_length_m, lanes=3, truck_pct=0)` | فحص سعة مقطع النسج (مركبة ركاب/ساعة)، الشاحنات بمعامل PCE قدره 2.0 |
| `storage_length(queue_veh, truck_pct=0, veh_length_m=6.0)` | طول جيب تخزين الدوران شاملاً 15 متراً للانتقال (taper) |
| `design_check(main_flow, left_flow, offset_m, lanes=3, truck_pct=0)` | كل ما سبق في قاموس حكم واحد |
| `sensitivity_table(main_flows, left_flow)` | التوصية عبر مستويات تدفق رئيسي مختلفة |
| `breakeven_left_flow(main_flow)` | تدفق اليسار الذي عنده يتوقف الدوران الوسطي عن التفوق على الإشارة (`None` إن لم يحدث في المدى) |

مثال محسوب — طريق رئيسي 2400 مركبة/ساعة وطلب انعطاف يساري 400
مركبة/ساعة:

```python
>>> from muroorkit import uturn
>>> uturn.compare(2400, 400)
{'signal': {'delay_s': 17.5, 'los': 'B'}, 'roundabout': {'delay_s': 70.2, 'los': 'E'},
 'median_uturn': {'delay_s': 7.2, 'los': 'A'}, 'recommended': 'median_uturn'}
>>> uturn.recommended_offset(60)
122
>>> uturn.design_check(2400, 400, offset_m=150)
{'weaving_length_needed_m': 120, 'weaving_capacity_pc_h': 3825, 'demand_pc_h': 2800,
 'storage_needed_m': 45, 'offset_ok': True, 'capacity_ok': True,
 'delay': {'extra_travel_s': 18.0, 'merge_delay_s': 6.0, 'total_delay_s': 24.0}}
>>> uturn.sensitivity_table([1200, 2400, 3600], 400)
[{'main_flow': 1200, 'recommended': 'median_uturn', 'signal_delay': 15.6,
  'roundabout_delay': 43.6, 'uturn_delay': 6.2},
 {'main_flow': 2400, 'recommended': 'median_uturn', 'signal_delay': 17.5,
  'roundabout_delay': 70.2, 'uturn_delay': 7.2},
 {'main_flow': 3600, 'recommended': 'signal', 'signal_delay': 19.9,
  'roundabout_delay': 96.9, 'uturn_delay': 26.1}]
```

قراءة النتيجة: عند هذا الحجم يتدهور نموذج الدوار بسرعة (مستوى E)،
والإشارة مقبولة (B)، والدوران الوسطي يفوز (A) — *بشرط* أن تنجح
الإزاحة (150 متراً ≥ 122 متراً موصى بها) وسعة النسج
(3825 ≥ 2800 مركبة ركاب/ساعة)، وهو ما يؤكده `design_check`، مع
45 متراً لتخزين طابور الدوران. انتبه أن رقمي التأخير يقيسان شيئين
مختلفين: `compare` يعرض تأخيراً بمنزلة متوسط الشبكة لكل مركبة،
بينما `design_check["delay"]` هو زمن حركة الدوران نفسها (سفر
إضافي + اندماج = 24 ثانية). ولاحظ من جدول الحساسية أن التوصية
تنقلب إلى الإشارة عند تدفق رئيسي 3600 مركبة/ساعة — فلا تعمّم
التوصية على أحجام أخرى دون `sensitivity_table` أو
`breakeven_left_flow`.

### ٥.٢ `muroorkit.mosque` — ذروة الجمعة وأوقات الصلاة

لا يوجد معدل ITE للمساجد، فهذا نموذج شفاف قائم على افتراضات:
`السيارات = المصلون × حصة السيارة ÷ إشغال السيارة`، تصل خلال
30 دقيقة وتغادر خلال 15 دقيقة يوم الجمعة (الافتراضيان:
`car_share=0.75` و`occupancy=2.2`).

| الدالة | تجيب عن |
|---|---|
| `friday_peak(capacity_worshippers, car_share=0.75, occupancy=2.2, arrival_window_min=30)` | السيارات والمواقف المطلوبة ومعدلا الوصول والمغادرة |
| `parking_shortfall(capacity_worshippers, provided_spaces, **kw)` | النقص = الفيض على الشوارع المحيطة |
| `prayer_pulse(capacity_worshippers, prayers=5, daily_share=0.35)` | سيارات كل صلاة يومية (نبضات أصغر متكررة) |
| `ramadan_iftar_peak(capacity_worshippers, sunset_window_min=20)` | زحمة الإفطار: وصول مضغوط قبل المغرب |
| `turnover_parking(capacity_worshippers, provided_spaces, turnover=1.0)` | العرض الفعّال إن دارت المواقف بين الصلوات |
| `shared_with_retail(mosque_spaces, retail_spaces, retail_friday_factor=0.6)` | وفر المشاركة مع مواقف تجارية مقابل التوفير المنفصل |
| `ped_crossing_surge(capacity_worshippers, crossing_width_m=4, window_min=10)` | تدفق المشاة ومستوى الخدمة وزمن الإخلاء عند خروج المصلين |

مثال محسوب — مسجد سعته 1000 مصلٍّ:

```python
>>> from muroorkit import mosque
>>> mosque.friday_peak(1000)
{'cars': 341, 'parking_spaces_needed': 341,
 'arrival_rate_veh_h': 682, 'departure_rate_veh_h': 1364}
>>> mosque.parking_shortfall(1000, provided_spaces=250)
{'needed': 341, 'provided': 250, 'shortfall': 91, 'spillover_street_spaces': 91}
>>> mosque.prayer_pulse(1000)
{'daily_prayer_cars_each': 119, 'pulses_per_day': 5}
>>> mosque.ramadan_iftar_peak(1000)
{'cars': 341, 'parking_spaces_needed': 341, 'arrival_rate_veh_h': 1023,
 'departure_rate_veh_h': 1364,
 'note': 'Iftar surge: arrivals compressed before Maghrib'}
>>> mosque.ped_crossing_surge(1000)
{'flow_ped_min_m': 25.0, 'los': 'C', 'clearance_min': 4.2}
```

قراءة النتيجة: الحدث الحاكم تصميمياً هو **المغادرة** — 1364
مركبة/ساعة تخرج في نحو 15 دقيقة، ضعف معدل الوصول — فعادة ما تحكم
سعةُ المخارج واندفاعُ المشاة عند المعبر، لا حجم الموقف وحده. ومع
250 موقفاً توقّع فيض نحو 91 سيارة على الشوارع المجاورة. المدخلان
الأكثر حساسية هما `car_share` و`occupancy`: مسجد حيّ قابل للمشي
ومسجد على طريق سريع بالسعة نفسها يحتاجان مواقف مختلفة جداً.
مثال: بحصة سيارة 0.5 وإشغال 3.0 تنخفض السيارات من 341 إلى 167:

```python
>>> mosque.friday_peak(1000, car_share=0.5, occupancy=3.0)
{'cars': 167, 'parking_spaces_needed': 167,
 'arrival_rate_veh_h': 333, 'departure_rate_veh_h': 667}
```

قِسهما ميدانياً؛ لا تثق بـ 0.75/2.2.

### ٥.٣ `muroorkit.hajj` — حشود الحج والعمرة وحافلات الحجاج

نماذج مشاة Fruin/Weidmann إضافة إلى حسابات أسطول الحافلات
للحركات الجماعية.

| الدالة | تجيب عن |
|---|---|
| `pedestrian_los(flow_ped_min_m)` | مستوى خدمة A–F بالتدفق الوحدوي (A ≤ 16 … E ≤ 75 مشاة/دقيقة/متر) |
| `density_los(density_ped_m2)` | مستوى خدمة A–F بالكثافة (A ≤ 0.3 … E ≤ 2.0 مشاة/م²) |
| `fruin_speed(density_ped_m2, free_speed=1.34)` | سرعة–كثافة Weidmann، كثافة الازدحام التام 5.4 مشاة/م² |
| `fruin_flow(density_ped_m2)` | التدفق الوحدوي = الكثافة × السرعة × 60 (مشاة/دقيقة/متر) |
| `bottleneck_capacity(width_m, unit_flow=75)` | مشاة/دقيقة عبر اختناق |
| `clearance_time(people, width_m, unit_flow=60)` | دقائق إخلاء حشد عبر عرض معين |
| `counterflow_capacity(width_m, opposing_share=0.3)` | عقوبة سعة التدفق ثنائي الاتجاه |
| `bus_fleet(pilgrims, bus_capacity=50, cycle_min=90, window_min=360)` | الحافلات المطلوبة + مجموع الرحلات |
| `convoy_headway(buses, window_min)` | الثواني بين الحافلات |

مثال محسوب — إخلاء 100,000 شخص عبر اختناق عرضه 20 متراً:

```python
>>> from muroorkit import hajj
>>> hajj.clearance_time(100000, 20)
83.33333333333333          # دقيقة، عند الافتراضي 60 مشاة/دقيقة/متر
>>> round(hajj.clearance_time(100000, 20), 1)
83.3
>>> hajj.pedestrian_los(40)
'D'
>>> hajj.density_los(1.0)
'D'
>>> hajj.fruin_speed(1.0)
1.058                      # متر/ثانية عند كثافة 1.0 مشاة/م²
>>> hajj.fruin_flow(1.0)
63.5                       # مشاة/دقيقة/متر
>>> hajj.bottleneck_capacity(20)
1500                       # مشاة/دقيقة
>>> hajj.counterflow_capacity(20)
1311                       # مع تدفق معاكس بحصة افتراضية 0.3
>>> hajj.bus_fleet(12345)
{'buses_needed': 62, 'trips_total': 247}
```

لاحظ أن افتراضيي التدفق الوحدوي مختلفان قصداً:
`bottleneck_capacity` يستخدم أقصى Fruin (نحو 75 مشاة/دقيقة/متر)،
بينما `clearance_time` يفترض 60 الأكثر استدامة. وفي أعمال الحشود
الحساسة للسلامة هذه أرقام فحص فقط — التخطيط الحقيقي يحتاج كثافات
مرصودة وحساب التدفق المعاكس ومعايير الجهات المسؤولة.

### ٥.٤ `muroorkit.pedestrian` — المشي والعبور في الحر الشديد

الحر يغيّر سلوك المشاة: عبور فعّال أبطأ، وانتظار محتمل أقصر،
وجسور مشاة لا يصعدها الناس.

| الدالة | تجيب عن |
|---|---|
| `crossing_time(width_m, walk_speed=1.2, temp_c=25)` | زمن عبور معدّل بالحر (ثانية)؛ حد أدنى للسرعة 0.6 متر/ثانية |
| `heat_exposure(wait_s, temp_c, shaded=False)` | مؤشر تعرّض وخطر الانتظار عند معبر |
| `footbridge_usage(detour_m, temp_c=40, escalator=False)` | نسبة تقريبية ممن يستخدمون الجسر بدل العبور على السطح |
| `wbgt(temp_c, humidity_pct, solar=True)` | WBGT خارجي مبسّط (تقريب Stull لدرجة الحرارة الرطبة) |
| `heat_walk_limit(temp_c, humidity_pct, shaded=False)` | أقصى دقائق مشي مريحة حسب نطاق WBGT |

مثال محسوب — 46°م ورطوبة نسبية 25٪:

```python
>>> from muroorkit import pedestrian
>>> pedestrian.heat_walk_limit(46, 25)
{'wbgt_c': 35.5, 'max_walk_min': 5, 'risk': 'extreme'}
>>> pedestrian.heat_walk_limit(46, 25, shaded=True)
{'wbgt_c': 34.3, 'max_walk_min': 5, 'risk': 'extreme'}
>>> round(pedestrian.crossing_time(24, temp_c=46), 1)
21.4                       # ثانية لعبور عرضه 24 متراً
>>> pedestrian.heat_exposure(90, 46)
{'exposure_index': 144.0, 'risk': 'high'}
>>> pedestrian.heat_exposure(90, 46, shaded=True)
{'exposure_index': 57.6, 'risk': 'moderate'}
>>> pedestrian.footbridge_usage(80, temp_c=46, escalator=True)
53                         # ٪ متوقع استخدامهم الجسر
>>> pedestrian.footbridge_usage(80, temp_c=46)
38                         # دون سلّم متحرك
```

قراءة النتيجة: عند WBGT قدره 35.5°م يسمح النموذج بنحو 5 دقائق مشي
فقط — فمحطة مترو على بعد 800 متر ليست «قابلة للمشي» فعلياً ظهراً
في الصيف مهما قال المخطط. الظل (`shaded=True`) وقصر انتظار الإشارة
والسلالم المتحركة تحرّك هذه الأرقام مادياً (التعرّض لانتظار
90 ثانية ينخفض من 144 إلى 57.6 بالظل)؛ والالتفافات الطويلة إلى
جسر مشاة تقتل استخدامه حتى مع سلّم متحرك.

### ٥.٥ بقية وحدات الفجوة (باختصار)

الوحدات الأربع أعلاه هي قلب «الفجوة»، وترافقها وحدات فجوة أخرى
بالاتفاقيات نفسها (قواميس خارجة، افتراضات كمعاملات مفتاحية):
`school` (طوابير إنزال الطلاب وأثر حافلات المدارس)، و`environment`
(سيول الأودية، السرعة الآمنة في العواصف الرملية، انفجار الإطارات
بالحر، معابر الإبل)، و`safety` (كاميرات ساهر، نقاط التفحيط، الدخول
عكس الاتجاه، عمال التوصيل)، و`demand` (قاعات الأفراح، الدرايف ثرو،
بوابات الجامعات، خروج الملاعب، الحدود، شحن المركبات الكهربائية)،
و`desert` (مسافة رؤية التجاوز في الطرق الصحراوية)، و`flow`/`counts`
(أساسيات التدفق ومعالجة العدّات الميدانية)، إضافة إلى وحدات الجولة
الثانية `uturn2` و`mosque2` و`hajj2` و`heat2`، ومساعدات سعودية في
`saudi` (خطط إشارات وقت الصلاة، مواقف المترو park-and-ride، حركة
الفعاليات) و`cities_saudi`. فهرس الوحدات الكامل في `MODULES.md`
والشرح الإنجليزي المفصّل في `docs/USER_GUIDE.md`؛ وكلما ابتعدت
وحدة عن هذا القسم كانت أقرب إلى «رسم فحص» لهيكلة السؤال وتقدير
مرتبة الحجم، لا بديلاً عن معيار التخصص — راجع توثيق الوحدة
(docstring) لأساسها المعلن قبل اقتباس أي رقم.

---

## ٦. سيناريوهات عملية متكاملة

### ٦.١ «إشارة أم دوار أم دوران وسطي لهذا التقاطع؟»

```python
from muroorkit import uturn

for main in (1200, 2400, 3600):
    print(main, uturn.compare(main, left_flow=400)["recommended"])
# 1200 median_uturn
# 2400 median_uturn
# 3600 signal
print(uturn.design_check(2400, 400, offset_m=150))
```

استخدم `compare` للعنوان الرئيسي، و`design_check` للتأكد أن هندسة
الدوران الوسطي (الإزاحة، سعة النسج، التخزين) تناسب الموقع فعلاً،
ومساعدَي الحساسية والتعادل لترى متانة الجواب أمام النمو. إن كان
`offset_ok` أو `capacity_ok` بقيمة `False` فميزة التأخير غير
قابلة للتحقق كما هي مرسومة.

### ٦.٢ «كم موقفاً وسعة خروج يحتاج هذا المسجد؟»

```python
from muroorkit import mosque

cap, provided = 1000, 250
print(mosque.friday_peak(cap))                    # 341 سيارة، 1364 مركبة/ساعة خروجاً
print(mosque.parking_shortfall(cap, provided))    # 91 تفيض على الشوارع
print(mosque.shared_with_retail(341, 200))        # هل تشارك التجارة؟
# {'shared_demand': 461, 'separate_demand': 541, 'saving': 80}
print(mosque.ped_crossing_surge(cap))             # المعبر بعد الصلاة
# {'flow_ped_min_m': 25.0, 'los': 'C', 'clearance_min': 4.2}
```

ثم أعد التشغيل بـ `car_share`/`occupancy` مقيسين للحي الفعلي —
هذان المدخلان يهيمنان على كل شيء آخر.

### ٦.٣ «إخلاء حشد وحافلاته»

```python
from muroorkit import hajj

print(round(hajj.clearance_time(100000, 20), 1))  # 83.3 دقيقة
print(hajj.bus_fleet(12345))                      # {'buses_needed': 62, 'trips_total': 247}
print(hajj.pedestrian_los(40))                    # 'D'
```

افحص دائماً حساسية زمن الإخلاء لـ `unit_flow`: الافتراضي 60
مشاة/دقيقة/متر؛ ورفعه إلى أقصى Fruin (75) يختصر الزمن على الورق
لكنه يفترض تدفقاً عند الحد الأقصى طوال الإخلاء.

### ٦.٤ «هل يستطيع الناس المشي إلى المحطة ظهراً في أغسطس؟»

```python
from muroorkit import pedestrian

print(pedestrian.heat_walk_limit(46, 25))               # 5 دقائق، خطر شديد
print(pedestrian.heat_walk_limit(46, 25, shaded=True))  # الظل يساعد قليلاً هنا
print(pedestrian.heat_exposure(90, 46))                 # الانتظار للعبور
```

حوّل حد المشي إلى نطاق خدمة بسرعة مشي واقعية (نحو 80 متراً/دقيقة)
وقارنه بتباعد المحطات قبل ادعاء نطاق قابل للمشي على مخطط.

---

## ٧. الافتراضات والمعايرة

> ⚠️ **هذا القسم هو التحذير الأساسي في الدليل.** سجل الافتراضات
> الكامل في `ASSUMPTIONS.md`، وأكثر الافتراضات أثراً في الأجوبة:

| المجال | الافتراضات الأساسية |
|---|---|
| الدوران الوسطي | الإزاحة `80 + 0.7×السرعة` متر؛ فحص سعة نسج؛ تأخير اندماج بسقف 60 ثانية؛ تشبّع 1900 مركبة ركاب/ساعة/حارة |
| المسجد | حصة سيارة 0.75، إشغال 2.2، وصول الجمعة خلال 30 دقيقة والمغادرة خلال 15 دقيقة؛ حصة الصلاة اليومية 0.35 |
| حشود الحج | سرعة–كثافة Weidmann، كثافة ازدحام تام 5.4 مشاة/م²، اختناق 75 مشاة/دقيقة/متر كحد أقصى (60 للإخلاء) |
| مشاة الحر | WBGT بتقريب Stull لدرجة الحرارة الرطبة، حرارة الكرة ≈ الهواء +8°م في الشمس / +2°م في الظل؛ حدود مشي حسب نطاق WBGT (60/40/25/12/5 دقائق) |
| إشارات الصلاة | أخضر مشاة إضافي = السعة/100 ثانية، بسقف 30 ثانية |
| مواقف المترو | إشغال 1.3، دوران 1.1، 30 م²/موقف شاملاً الحركة |
| الفعاليات | حصة سيارة 0.55، إشغال 2.8 |
| الإشارات | تأخير HCM المنتظم + التزايدي، تشبّع 1900 مركبة ركاب/ساعة/حارة |
| الدوار | سعة دخول بقبول الفجوة، فجوة حرجة 6.5 ثانية |

**كيف تعاير:** كل افتراض أعلاه معامل بكلمة مفتاحية. استبدله بقيمة
معدودة (عدّات 15 دقيقة عبر `muroorkit.counts` أو ملفات CSV عبر
`muroorkit.io_counts`، والقوالب في `data_templates/`)، وأعد
التشغيل، واذكر الافتراض بجانب النتيجة. رقم من مروركيت يُقتبس دون
افتراضات حصة السيارة/الإشغال/النافذة الزمنية رقم غير قابل لإعادة
الإنتاج.

**ما ليست عليه هذه النماذج:** محاكاة مجهرية (microscopic)، أو
تحليل سعة متوافق مع HCM، أو اعتماد سلامة حشود، أو تصميم هيدروليكي.
هي لفحص البدائل، وتقدير الأحجام الأولية، والتعليم، وتقرير أين
يستحق جمع البيانات الحقيقية أن يُدفع ثمنه. وفي أعمال الحشود
والسلامة تحديداً: لا تعتمد رقماً من هنا دون معايير الجهة المسؤولة
وبيانات مرصودة.

---

## ٨. حل المشكلات

| العرَض | السبب / الحل |
|---|---|
| `ModuleNotFoundError: No module named 'muroorkit'` | غير مثبّتة ولا تعمل من جذر المشروع. `pip install .` من الجذر، أو شغّل من الجذر / اضبط `PYTHONPATH`. سكربت `examples/full_demo.py` يعالج هذا بنفسه. |
| `muroorkit: command not found` | أمر سطر الأوامر يُثبَّت مع الحزمة — `pip install .` أولاً، وتأكد أن مجلد `bin`/`Scripts` للبيئة على `PATH`. بديل: `python -m muroorkit.cli ...` يشغّل الواجهة نفسها من حزمة مثبّتة أو من جذر المشروع. |
| `error: unrecognized arguments: --ar` | الخيار `--ar` عام: ضعه قبل الأمر الفرعي (`muroorkit --ar mosque ...`). |
| `ValueError` عن طابور غير مستقر / تشبّع زائد | الطلب يتجاوز ما تستطيع أي سعة/دورة خدمته. أضف سعة أو خفّض الطلب، أو استخدم دالة بأسلوب `stable: False` تعرض النقص. |
| النتيجة `{'stable': False, ...}` | يعمل كما هو مقصود: الطلب يتجاوز الخدمة، والقاموس يبين السعة الإضافية المطلوبة. |
| الأرقام مستديرة جداً / غير مقرّبة | التقريب يختلف من دالة لأخرى (القسم ٤). قرّب للعرض؛ لا تقرّب في منتصف الحساب. |
| الجواب يتغير كثيراً عند تعديل افتراض | متوقع — حصة السيارة والإشغال وطول النافذة تهيمن على نماذج الذروة. هذه الحساسية *هي* النتيجة؛ قِس تلك المدخلات. |

---

*انظر أيضاً: `README.ar.md` (نظرة عربية عامة)، و`README.md`،
و`docs/USER_GUIDE.md` (الدليل الإنجليزي الكامل)، و`MODULES.md`
(فهرس الوحدات)، و`ASSUMPTIONS.md` (سجل الافتراضات)،
و`WORKED_EXAMPLES.md` (مخرجات أمثلة مسجلة)،
و`examples/full_demo.py` (الجولة الإرشادية).*
