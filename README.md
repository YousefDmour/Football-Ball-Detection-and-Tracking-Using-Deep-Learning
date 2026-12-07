# Football Ball Detection and Tracking Using Deep Learning

مشروع مستقل لمادة الشبكات العصبونية. السؤال الرئيسي هو كيف يؤثر تخصيص شبكة YOLOv8n لكرة القدم، ثم استخدام حركة الكرة بين الإطارات، على تحديد موقعها في فيديو المباراة؟

## النسخة العامة على GitHub

![Training and validation curves](results/training_curves.png)

| الطريقة | مراكز صحيحة من 600 إطار |
|---|---:|
| YOLOv8n العام | 265 |
| بعد التدريب | 331 |
| بعد التدريب مع التتبّع | 351 |

النتائج من مقطعين للمباراة نفسها. معيار النجاح هو وقوع المركز ضمن 20 بكسل من المرجع. يتضمن المستودع الكود والتقرير وسجلات التدريب والرسوم. تبقى الأوزان وبيانات المباريات والفيديوهات محلية بسبب قيود إعادة التوزيع.

### تجربة فيديو خاص بك

ثبّت المتطلبات كما هو موضح أسفل الصفحة. نزّل أوزان YOLOv8n العامة من [Ultralytics](https://docs.ultralytics.com/models/yolov8/) واحفظها في `models/yolov8n.pt`. استخدم أوزانًا موثوقة فقط.

```powershell
.\.venv\Scripts\python.exe project.py demo --coco --video "match.mp4" --frames 300
```

لتدريب نموذجك، جهّز صورك في `dataset/images/train` و`dataset/images/val` والتسميات المناظرة في `dataset/labels/train` و`dataset/labels/val` بصيغة YOLO وفئة واحدة رقمها صفر. يمكنك بدء التدريب مباشرة من الأوزان العامة.

```powershell
.\.venv\Scripts\python.exe project.py train --initial models/yolov8n.pt --output runs/custom
.\.venv\Scripts\python.exe project.py demo --weights runs/custom/weights/best.pt --video "match.mp4"
```

## النسخة المحلية الكاملة

التعليمات التالية عن المقاطع الأصلية والدفتر والأرشيف تخص النسخة المحلية المزودة بالبيانات. تعرض صفحة البداية ملخص النتائج عند غياب ملفات الفيديو.

افتح **START_HERE.html** في Chrome أو Edge. العرض يعمل محليًا دون إنترنت أو تشغيل Python. جرّب المقطع 192 أولًا ثم 194. يمكنك إيقاف الفيديو وتبديل الطريقة وإظهار الموقع المرجعي. النتائج المعروضة محسوبة مسبقًا.

- [التقرير العلمي بالإنجليزية](docs/course_report.md)
- [دفتر شرح تفاعلي اختياري](Walkthrough.ipynb) لعرض صورة تدريب وبنية الشبكة وتشغيل الكشف خطوة بخطوة. افتحه من جذر المشروع في Jupyter أو VS Code مع نواة Python مناسبة ومكتبات المشروع. تشغيل الصفحة والأوامر العادية لا يحتاج Jupyter.
- [خطة العرض وأسئلة المناقشة](docs/oral_exam.md)
- [مصادر البيانات وحدود الاستخدام](docs/data.md)
- [منحنيات التدريب](results/training_curves.png)
- [نتائج التحقق](results/validation/metrics.json)
- [نتائج المقطع 192](results/comparison/192/summary.json) و[نتائج المقطع 194](results/comparison/194/summary.json)

## تشغيل الكود

افتح PowerShell داخل هذا المجلد. البيئة المحلية جاهزة على الجهاز الحالي. لمعالجة فيديو خاص بك يمكنك أيضًا سحب ملف الفيديو فوق Run_Video.cmd.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py project.py demo --video ".\samples\192.mp4" --frames 300
& $py project.py validate
& $py project.py compare
& $py -m unittest discover -s tests -v
```

ينشئ كل تشغيل مجلدًا جديدًا داخل runs. يحفظ تحليل الفيديو tracking.webm وtracks.csv وsummary.json. عدم وجود إحداثيات يعني أن النظام امتنع عن تحديد الموقع. احذف خيار frames لمعالجة الفيديو كاملًا في وضع demo. استخدم --device cpu عند الحاجة.

## إعادة التدريب

للتجربة من نقطة بداية المرحلة الثانية المحفوظة استخدم train مباشرة. لإعادة المرحلتين بالتتابع شغّل الأوامر التالية مرة واحدة بأسماء مخرجات جديدة.

```powershell
& $py project.py stage-one --output runs/first
& $py project.py train --initial runs/first/weights/best.pt --output runs/second
& $py project.py validate --weights runs/second/weights/best.pt
& $py project.py compare --weights runs/second/weights/best.pt
```

المرحلة الأولى تبدأ من YOLOv8n العام. الثانية توسّع بيانات التدريب. الملفات داخل results/original_training توثّق التجارب الأصلية. مجلدا training_check وstage_one_check محليان لاختبار سلامة التنفيذ على عينات صغيرة فقط. قد تختلف نتائج إعادة التدريب حسب الجهاز وإصدارات البرامج. يولّد project.py إعداد البيانات بمسارات الجهاز الحالي. يعيد prepare_demo.py فحص البيانات وتجهيز العرض من ملفات المقارنة الأصلية المحفوظة في results/comparison.

## النقل لجهاز آخر

استخرج Football_Course_Portable.zip كاملًا ثم افتح START_HERE.html داخل FootballCourse. يتضمن الأرشيف بيانات محلية، فاحتفظ به للاستخدام المسموح. لإعداد نسخة جديدة بعد التعديل انقل الأرشيف السابق لمكان آخر ثم شغّل package_course.py.

انقل ملفات المشروع دون .venv و.runtime وruns. العرض يعمل مباشرة إذا بقي مجلد results مع الصفحة. لتشغيل Python أنشئ بيئة جديدة. اختُبر المشروع على Windows وPython 3.14.6 وRTX 4060 Ti. ثبّت إصدار PyTorch المناسب لجهازك إذا احتجت تشغيل CUDA.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

المشروع مشتق من تجارب مشروع التخرج. التتبّع هنا نسخة تعليمية مبسطة مستقلة. لا توجد حاجة لتشغيل لوحة المدرب. راجع سياسة المقرر بشأن إعادة استخدام عمل سابق واذكر مساهمتك ومصادر البيانات بوضوح.
