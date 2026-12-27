"""English and Persian (Farsi) UI strings and medical terminology dictionaries."""

from __future__ import annotations

SUPPORTED_LANGS = ("en", "fa")

CLASS_DISPLAY: dict[str, dict[str, str]] = {
    "en": {
        "akiec": "Actinic keratoses",
        "bcc": "Basal cell carcinoma",
        "bkl": "Benign keratosis",
        "df": "Dermatofibroma",
        "mel": "Melanoma",
        "nv": "Melanocytic nevi",
        "vasc": "Vascular lesions",
    },
    "fa": {
        "akiec": "کراتوز آکتینیک (پیش‌سرطانی)",
        "bcc": "کارسینوم سلول بازال",
        "bkl": "کراتوز خوش‌خیم",
        "df": "درماتوفیبروما",
        "mel": "ملانوما",
        "nv": "خال ملانوسیتیک",
        "vasc": "ضایعه عروقی",
    },
}

SEX_DISPLAY: dict[str, dict[str, str]] = {
    "en": {
        "male": "Male",
        "female": "Female",
        "unknown": "Unknown",
    },
    "fa": {
        "male": "مرد",
        "female": "زن",
        "unknown": "نامشخص",
    },
}

LOCALIZATION_DISPLAY: dict[str, dict[str, str]] = {
    "en": {
        "abdomen": "Abdomen",
        "acral": "Acral (palms / soles)",
        "back": "Back",
        "chest": "Chest",
        "ear": "Ear",
        "face": "Face",
        "foot": "Foot",
        "genital": "Genital",
        "hand": "Hand",
        "lower extremity": "Lower extremity (leg)",
        "neck": "Neck",
        "scalp": "Scalp",
        "trunk": "Trunk",
        "unknown": "Unknown",
        "upper extremity": "Upper extremity (arm)",
    },
    "fa": {
        "abdomen": "شکم",
        "acral": "کف دست و پا (آکرال)",
        "back": "پشت / کمر",
        "chest": "قفسه سینه",
        "ear": "گوش",
        "face": "صورت",
        "foot": "پا",
        "genital": "ناحیه تناسلی",
        "hand": "دست",
        "lower extremity": "اندام تحتانی (پا و ساق)",
        "neck": "گردن",
        "scalp": "پوست سر",
        "trunk": "تنه",
        "unknown": "نامشخص",
        "upper extremity": "اندام فوقانی (بازو و ساعد)",
    },
}

UI_TEXT: dict[str, dict[str, str]] = {
    "en": {
        "page_title": "Multimodal Skin Lesion Triage & XAI",
        "title": "Multimodal skin lesion triage & explainable AI",
        "subtitle": (
            "Fusing **EfficientNet-B0** dermoscopy embeddings with patient clinical metadata "
            "(age, sex, anatomical site) and **Grad-CAM** visual explanations."
        ),
        "lang_btn": "فارسی",
        "lang_help": "Switch interface language to Persian (فارسی)",
        "disclaimer_title": "Medical and research disclaimer",
        "disclaimer_body": (
            "This application is an educational and portfolio demonstration trained on the "
            "public HAM10000 benchmark. It is **not** a certified medical device and must "
            "**not** be used for clinical diagnosis or treatment decisions. Always consult "
            "a qualified dermatologist."
        ),
        "sidebar_case": "1. Case input",
        "input_source_label": "Input source",
        "source_samples": "Test set samples",
        "source_upload": "Upload image",
        "select_sample_label": "Select unseen test lesion",
        "upload_label": "Upload dermoscopic image (JPG / PNG)",
        "sidebar_meta": "2. Patient clinical metadata",
        "age_label": "Age (years)",
        "sex_label": "Sex",
        "site_label": "Anatomical site",
        "sidebar_xai": "3. Grad-CAM explainability",
        "gradcam_target_label": "Target class for Grad-CAM heatmap",
        "gradcam_auto": "Top predicted class (auto)",
        "backbone_caption": "Backbone: `{backbone}` (epoch {epoch}) · Runtime device: `{device}`",
        "upload_prompt": "Upload a dermoscopic image in the sidebar to run inference and Grad-CAM.",
        "spinner_load": "Loading multimodal EfficientNet-B0 checkpoint...",
        "spinner_infer": "Running multimodal inference and computing Grad-CAM...",
        "load_error_title": "Model artifacts could not be loaded",
        "load_error_body": (
            "Missing artifact: `{error}`. Run `python -m src.train_dl` first to generate "
            "`best_multimodal_model.pt` and `tabular_preprocessor.joblib`."
        ),
        "active_case_test": "**Active case:** held-out test image `{image_id}` (lesion `{lesion_id}`)",
        "active_case_upload": "**Active case:** uploaded file `{filename}`",
        "ground_truth_line": "**Ground truth label (test split):** {label} — `{status}`",
        "match": "MATCH",
        "mismatch": "MISMATCH",
        "metric_pred": "Predicted diagnosis",
        "metric_conf": "Confidence",
        "metric_risk": "Clinical risk tier",
        "metric_mel": "Melanoma probability",
        "risk_high": "High risk",
        "risk_low": "Low risk",
        "risk_high_full": "High risk (malignant / pre-malignant)",
        "risk_low_full": "Low risk (benign)",
        "mel_alert_title": "Melanoma triage alert",
        "mel_alert_body": (
            "Estimated melanoma probability is **{prob:.1f}%** (threshold >= 20%). "
            "In a clinical workflow, this warrants urgent specialist dermoscopic review."
        ),
        "xai_header": "Visual explanation — Grad-CAM target: {name} ({code})",
        "cap_orig": "1. Original dermoscopy (224x224)",
        "cap_heat": "2. Raw Grad-CAM activation (0–1)",
        "cap_over": "3. Explainable overlay ({code})",
        "alt_orig": "Resized 224 by 224 dermoscopic image of the selected skin lesion",
        "alt_heat": "Grad-CAM grayscale activation heatmap highlighting image regions influencing the {code} score",
        "alt_over": "Dermoscopic image overlaid with Grad-CAM heatmap showing attention on the lesion for {name}",
        "chart_header": "Diagnostic class probabilities",
        "chart_subtitle": "Class risk tier is shown in each label (High risk vs. Benign) as well as bar color.",
        "chart_x_label": "Probability (%)",
        "tag_high_risk": "High risk",
        "tag_benign": "Benign",
        "chart_alt": "Horizontal bar chart of predicted probabilities across 7 skin lesion classes; highest is {top_name} at {top_prob:.1f}%",
        "methodology_title": "Methodology and held-out validation benchmark",
        "methodology_md": (
            "- **Dataset:** HAM10000 (`10,015` dermoscopic images, `7,470` unique lesions, `7` diagnostic classes).\n"
            "- **Leakage prevention:**\n"
            "  - Grouped split via **`StratifiedGroupKFold`** on `lesion_id` (`0` overlapping lesions across train / val / test).\n"
            "  - Excluded post-diagnostic `dx_type` confirmation method to eliminate severe target leakage.\n"
            "  - Tabular preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) fit **strictly on train**.\n"
            "- **Class imbalance handling:** Class-weighted cross-entropy loss with random geometric and color augmentations on train.\n"
            "- **Architecture:** `EfficientNet-B0` image encoder (`1280-D`) concatenated with a 2-layer clinical metadata MLP (`64-D`)."
        ),
        "bench_alt": "Held-out test set benchmark comparing classical baselines and multimodal EfficientNet-B0",
        "samples_source_note": "Showing bundled cloud demo samples (1 unseen test case per class).",
        "local_source_note": "Showing held-out test cases directly from the local HAM10000 split.",
        "footer_copyright": "© 2026 Abouie (@Abouie2006) — All Rights Reserved. Evaluation & portfolio viewing only; unauthorized copying or redistribution is prohibited.",
    },
    "fa": {
        "page_title": "تریاژ هوشمند ضایعات پوستی و توضیح‌پذیری بصری",
        "title": "تریاژ چندوجهی ضایعات پوستی و هوش مصنوعی توضیح‌پذیر",
        "subtitle": (
            "ترکیب بردار ویژگی تصاویر درموسکوپی (**EfficientNet-B0**) با اطلاعات بالینی بیمار "
            "(سن، جنسیت، محل ضایعه) و نقشه حرارتی توضیح‌پذیر (**Grad-CAM**)."
        ),
        "lang_btn": "English",
        "lang_help": "تغییر زبان رابط کاربری به انگلیسی (English)",
        "disclaimer_title": "سلب مسئولیت پزشکی و پژوهشی",
        "disclaimer_body": (
            "این اپلیکیشن صرفاً یک دموی آموزشی و پژوهشی روی دیتاست عمومی HAM10000 است. "
            "این سیستم **ابزار پزشکی تاییدشده نیست** و **نباید** برای تشخیص یا تصمیم‌گیری درمانی "
            "استفاده شود. برای ارزیابی واقعی حتماً به متخصص پوست مراجعه کنید."
        ),
        "sidebar_case": "۱. انتخاب تصویر ضایعه",
        "input_source_label": "منبع تصویر",
        "source_samples": "نمونه‌های تست دیتاست",
        "source_upload": "آپلود تصویر جدید",
        "select_sample_label": "انتخاب نمونه دیده‌نشده از مجموعه تست",
        "upload_label": "آپلود تصویر درموسکوپی (JPG / PNG)",
        "sidebar_meta": "۲. مشخصات بالینی بیمار",
        "age_label": "سن (سال)",
        "sex_label": "جنسیت",
        "site_label": "محل ضایعه روی بدن",
        "sidebar_xai": "۳. توضیح‌پذیری بصری (Grad-CAM)",
        "gradcam_target_label": "کلاس هدف برای رسم نقشه حرارتی",
        "gradcam_auto": "کلاس پیش‌بینی‌شده اصلی (خودکار)",
        "backbone_caption": "معماری: `{backbone}` (ایپاک {epoch}) · پردازنده اجرایی: `{device}`",
        "upload_prompt": "برای اجرا و نمایش نقشه Grad-CAM، یک تصویر درموسکوپی در منوی کناری آپلود کنید.",
        "spinner_load": "در حال بارگذاری مدل چندوجهی EfficientNet-B0...",
        "spinner_infer": "در حال تحلیل تصویر و محاسبه نقشه Grad-CAM...",
        "load_error_title": "فایل‌های مدل پیدا نشد",
        "load_error_body": (
            "خطا: `{error}`. ابتدا دستور `python -m src.train_dl` را اجرا کنید تا فایل‌های "
            "`best_multimodal_model.pt` و `tabular_preprocessor.joblib` ساخته شوند."
        ),
        "active_case_test": "**پرونده فعال:** تصویر تست دیده‌نشده `{image_id}` (ضایعه `{lesion_id}`)",
        "active_case_upload": "**پرونده فعال:** فایل آپلودشده `{filename}`",
        "ground_truth_line": "**برچسب واقعی (مجموعه تست):** {label} — `{status}`",
        "match": "تطابق با تشخیص واقعی",
        "mismatch": "عدم تطابق با تشخیص واقعی",
        "metric_pred": "تشخیص پیش‌بینی‌شده",
        "metric_conf": "میزان اطمینان مدل",
        "metric_risk": "سطح ریسک بالینی",
        "metric_mel": "احتمال ملانوما",
        "risk_high": "ریسک بالا",
        "risk_low": "ریسک پایین",
        "risk_high_full": "ریسک بالا (بدخیم / پیش‌سرطانی)",
        "risk_low_full": "ریسک پایین (خوش‌خیم)",
        "mel_alert_title": "هشدار تریاژ ملانوما",
        "mel_alert_body": (
            "احتمال برآوردشده برای ملانوما **{prob:.1f}٪** است (آستانه هشدار ۲۰٪ یا بیشتر). "
            "در یک فرایند بالینی واقعی، این مورد نیازمند بررسی فوری توسط متخصص پوست است."
        ),
        "xai_header": "توضیح بصری مدل — کلاس هدف Grad-CAM: {name} ({code})",
        "cap_orig": "۱. تصویر اصلی درموسکوپی (224x224)",
        "cap_heat": "۲. نقشه خام توجه Grad-CAM (۰ تا ۱)",
        "cap_over": "۳. همپوشانی توضیح‌پذیر ({code})",
        "alt_orig": "تصویر درموسکوپی تغییر اندازه داده شده به ۲۲۴ در ۲۲۴ از ضایعه پوستی انتخاب‌شده",
        "alt_heat": "نقشه حرارتی Grad-CAM نشان‌دهنده نواحی موثر بر امتیاز کلاس {code}",
        "alt_over": "همپوشانی نقشه حرارتی Grad-CAM روی تصویر ضایعه برای نمایش تمرکز مدل روی {name}",
        "chart_header": "توزیع احتمال ۷ کلاس تشخیصی",
        "chart_subtitle": "سطح ریسک هر کلاس علاوه بر رنگ، به صورت متن (ریسک بالا / خوش‌خیم) در برچسب نمایش داده شده است.",
        "chart_x_label": "احتمال (درصد)",
        "tag_high_risk": "ریسک بالا",
        "tag_benign": "خوش‌خیم",
        "chart_alt": "نمودار احتمال پیش‌بینی‌شده برای ۷ کلاس ضایعه پوستی؛ بالاترین احتمال مربوط به {top_name} با {top_prob:.1f} درصد",
        "methodology_title": "روش‌شناسی علمی و نتایج بنچمارک روی دیتای تست",
        "methodology_md": (
            "- **دیتاست:** HAM10000 (`۱۰,۰۱۵` تصویر درموسکوپی، `۷,۴۷۰` ضایعه یکتا در `۷` کلاس بیماری).\n"
            "- **جلوگیری از نشت داده (Data Leakage):**\n"
            "  - تقسیم‌بندی گروه‌بندی‌شده با **`StratifiedGroupKFold`** روی `lesion_id` (`۰` همپوشانی بین train / val / test).\n"
            "  - حذف کامل ستون پساتشخیصی `dx_type` جهت جلوگیری از تقلب ناخواسته مدل.\n"
            "  - آموزش پیش‌پردازنده داده‌های جدولی (`SimpleImputer`، `StandardScaler`، `OneHotEncoder`) **فقط روی train**.\n"
            "- **مدیریت عدم توازن کلاس‌ها:** تابع هزینه Cross-Entropy وزن‌دار + افزایش داده (Augmentation) روی تصاویر آموزش.\n"
            "- **معماری مدل:** رمزگذار تصویری `EfficientNet-B0` (`۱۲۸۰` بعدی) ترکیب‌شده با شبکه MLP متادیتای بالینی (`۶۴` بعدی)."
        ),
        "bench_alt": "جدول مقایسه مدل‌های پایه کلاسیک با مدل عمیق چندوجهی EfficientNet-B0 روی دیتای تست مستقل",
        "samples_source_note": "در حال نمایش نمونه‌های دموی ابری (۱ تصویر تست دیده‌نشده از هر کلاس).",
        "local_source_note": "در حال نمایش نمونه‌های تست واقعی از دیتاست محلی HAM10000.",
        "footer_copyright": "© ۲۰۲۶ کلیه حقوق مادی و معنوی این پروژه متعلق به Abouie (@Abouie2006) است — صرفاً جهت مشاهده و ارزیابی تخصصی؛ هرگونه کپی‌برداری یا بازنشر بدون اجازه کتبی ممنوع است.",
    },
}


def get_text(lang: str) -> dict[str, str]:
    """Return UI string mapping for the given language code ('en' or 'fa')."""
    return UI_TEXT[lang if lang in SUPPORTED_LANGS else "en"]


def get_class_name(code: str, lang: str) -> str:
    """Return localized display name for a HAM10000 lesion class code."""
    bucket = CLASS_DISPLAY[lang if lang in SUPPORTED_LANGS else "en"]
    return bucket.get(code, code)


def get_sex_name(sex: str, lang: str) -> str:
    """Return localized display label for patient sex."""
    bucket = SEX_DISPLAY[lang if lang in SUPPORTED_LANGS else "en"]
    return bucket.get(sex, sex)


def get_localization_name(site: str, lang: str) -> str:
    """Return localized display label for anatomical localization."""
    bucket = LOCALIZATION_DISPLAY[lang if lang in SUPPORTED_LANGS else "en"]
    return bucket.get(site, site)
