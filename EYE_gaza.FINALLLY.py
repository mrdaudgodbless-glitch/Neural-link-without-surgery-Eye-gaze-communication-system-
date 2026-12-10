"""
NEURAL LINK WITHOUT SURGERY
Eye-gaze communication system for paralysed patients
GenHacks 2026 - Healthcare track
Built with OpenCV + MediaPipe (Face Landmarker, iris tracking, blink detection)

Run:   python eye_gaze_final.py            (webcam 0)
       python eye_gaze_final.py video.mp4  (test with a video file)
Needs: face_landmarker.task in the same folder
Keys:  C calibrate | M mouse test | T voice test | 1-0 language | H home | F fullscreen | + / - dwell | Q quit
Install:  pip install opencv-python mediapipe numpy pillow edge-tts pygame   (edge-tts + pygame = natural voice)
"""
import asyncio
import collections
import glob
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from functools import lru_cache

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

try:                                      # Pillow draws accents, Chinese, Hindi, Arabic... text
    from PIL import Image, ImageDraw, ImageFont, features
    PIL_OK, RAQM_OK = True, features.check("raqm")
    FRIBIDI_OK = features.check("fribidi")
except ImportError:
    PIL_OK, RAQM_OK, FRIBIDI_OK = False, False, False
try:                                      # only needed if Pillow cannot do right-to-left text by itself
    import arabic_reshaper
    from bidi.algorithm import get_display
    BIDI_OK = True
except ImportError:
    BIDI_OK = False

# ===================================================================== settings
MODEL_PATH = "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
SOURCE = 0
if len(sys.argv) > 1:
    SOURCE = int(sys.argv[1]) if sys.argv[1].isdigit() else sys.argv[1]

W, H = 1280, 720
WIN = "Neural Link - Eye Gaze Communication"
DWELL_DEFAULT = 1.2      # seconds of steady gaze to press a key
GRACE = 0.30             # tolerated gaze loss before the timer resets
COOLDOWN = 0.9           # pause after each key press
SMOOTH = 0.22            # gaze smoothing (lower = smoother)
BLINK_ON = 0.50          # blink score treated as "eyes closed"
BLINK_FREEZE = 0.35      # freeze the cursor while blinking
BLINK_HOLD = 1.5         # seconds of closed eyes = emergency alert
MAX_LEN = 120

# ===================================================================== palette (BGR)
BG_TOP, BG_BOT = (44, 30, 22), (22, 14, 10)
PANEL = (64, 46, 34)
PANEL_DARK = (38, 26, 18)
SHADOW = (18, 12, 9)
HOVER = (98, 74, 54)
TEXT = (246, 241, 236)
MUTED = (176, 156, 136)
TEAL = (191, 212, 45)
AMBER = (36, 191, 251)
GREEN = (128, 222, 74)
RED = (113, 113, 248)
BLUE = (250, 165, 96)
VIOLET = (250, 140, 167)
AA = cv2.LINE_AA
FONT = cv2.FONT_HERSHEY_DUPLEX

# ===================================================================== languages
# The 10 most spoken languages in the world by total speakers (rankings differ a little between
# sources): English, Mandarin Chinese, Hindi, Spanish, Arabic, French, Bengali, Portuguese,
# Russian, Urdu.  Edit LANGUAGES / LANG_ORDER to add or swap a language.
#   phrases : 8 quick keys  (short label on the key, full natural sentence that is spoken)
#   extra   : 18 more phrases (shown instead of letters when there is no letter keyboard)
#   letters : 3 rows x 9 typing keys, or None for phrase-only languages
#   tts     : natural neural voice (edge-tts)      espeak : offline fallback voice
#   rtl     : right-to-left language
# NOTE: have a native speaker / clinician check the sentences before any real clinical use.
PHRASE_COLORS = [GREEN, RED, BLUE, RED, RED, AMBER, VIOLET, TEAL]

LANGUAGES = {
    "en": {
        "name": "English", "native": "English", "tts": "en-US-AriaNeural", "espeak": "en-us",
        "script": "latin",
        "ui": {"speak": "SPEAK", "delete": "DELETE", "clear": "CLEAR", "lang": "LANGUAGE",
               "space": "SPACE", "repeat": "REPEAT", "phrases": "PHRASES", "abc": "ABC",
               "hint": "Look at a key and hold your gaze to type..."},
        "phrases": [("YES", "Yes."), ("NO", "No."), ("WATER", "I would like some water, please."),
                    ("HELP", "Please help me."), ("PAIN", "I am in pain."), ("FOOD", "I am hungry."),
                    ("FAMILY", "Please call my family."), ("DOCTOR", "Please call the doctor.")],
        "letters": ["ABCDEFGHI", "JKLMNOPQR", "STUVWXYZ."],
        "extra": [("THANKS", "Thank you."), ("COLD", "I am cold."), ("HOT", "I am hot."),
                  ("TIRED", "I am tired."), ("SLEEP", "I want to sleep."),
                  ("TOILET", "I need the toilet."), ("MOVE ME", "Please change my position."),
                  ("BREATHING", "I have difficulty breathing."), ("NURSE", "Please call the nurse."),
                  ("STAY", "Please stay with me."), ("SCARED", "I am scared."), ("LOVE", "I love you."),
                  ("LIGHT ON", "Please turn on the light."), ("LIGHT OFF", "Please turn off the light."),
                  ("BED UP", "Please raise my bed a little."), ("BED DOWN", "Please lower my bed a little."),
                  ("WINDOW", "Please open the window."), ("AGAIN", "Could you say that again, please?")],
        "emergency": "Emergency! The patient needs help immediately.",
        "test": "Voice test. Eye gaze communication is ready.",
    },
    "zh": {
        "name": "Chinese", "native": "中文", "tts": "zh-CN-XiaoxiaoNeural", "espeak": "cmn",
        "script": "cjk",
        "ui": {"speak": "朗读", "delete": "删除", "clear": "清空", "lang": "语言",
               "space": "空格", "repeat": "重复", "hint": "注视一个按键并保持不动即可选择…"},
        "phrases": [("是", "是的。"), ("不是", "不是。"), ("水", "我想喝水。"), ("帮助", "请帮帮我。"),
                    ("疼痛", "我很疼。"), ("饿", "我饿了。"), ("家人", "请叫我的家人。"),
                    ("医生", "请叫医生。")],
        "letters": None,
        "extra": [("谢谢", "谢谢你。"), ("冷", "我觉得冷。"), ("热", "我觉得热。"), ("累", "我很累。"),
                  ("想睡", "我想睡觉。"), ("厕所", "我要上厕所。"), ("翻身", "请帮我换个姿势。"),
                  ("呼吸", "我呼吸困难。"), ("护士", "请叫护士。"), ("陪我", "请陪着我。"),
                  ("害怕", "我很害怕。"), ("爱你", "我爱你。"), ("开灯", "请开灯。"),
                  ("关灯", "请关灯。"), ("升床", "请把床头摇高一点。"), ("降床", "请把床头放低一点。"),
                  ("开窗", "请开一下窗户。"), ("再说", "请再说一遍。")],
        "emergency": "紧急情况！病人需要立即帮助。",
        "test": "语音测试。眼动交流系统已准备就绪。",
    },
    "hi": {
        "name": "Hindi", "native": "हिन्दी", "tts": "hi-IN-SwaraNeural", "espeak": "hi",
        "script": "devanagari",
        "ui": {"speak": "बोलें", "delete": "मिटाएँ", "clear": "साफ़ करें", "lang": "भाषा",
               "space": "स्पेस", "repeat": "दोहराएँ", "hint": "किसी बटन को देखें और नज़र टिकाए रखें..."},
        "phrases": [("हाँ", "हाँ।"), ("नहीं", "नहीं।"), ("पानी", "मुझे पानी चाहिए।"),
                    ("मदद", "कृपया मेरी मदद कीजिए।"), ("दर्द", "मुझे दर्द हो रहा है।"),
                    ("भूख", "मुझे भूख लगी है।"), ("परिवार", "कृपया मेरे परिवार को बुलाइए।"),
                    ("डॉक्टर", "कृपया डॉक्टर को बुलाइए।")],
        "letters": None,
        "extra": [("धन्यवाद", "धन्यवाद।"), ("ठंड", "मुझे ठंड लग रही है।"),
                  ("गर्मी", "मुझे गर्मी लग रही है।"), ("थकान", "मुझे थकान हो रही है।"),
                  ("नींद", "मुझे नींद आ रही है।"), ("शौचालय", "मुझे शौचालय जाना है।"),
                  ("करवट", "कृपया मेरी स्थिति बदल दीजिए।"), ("साँस", "मुझे साँस लेने में तकलीफ़ है।"),
                  ("नर्स", "कृपया नर्स को बुलाइए।"), ("साथ रहें", "कृपया मेरे साथ रहिए।"),
                  ("डर", "मुझे डर लग रहा है।"), ("प्यार", "मुझे आपसे बहुत प्यार है।"),
                  ("बत्ती चालू", "कृपया बत्ती जलाइए।"), ("बत्ती बंद", "कृपया बत्ती बंद कीजिए।"),
                  ("बिस्तर ऊपर", "कृपया बिस्तर थोड़ा ऊपर कीजिए।"),
                  ("बिस्तर नीचे", "कृपया बिस्तर थोड़ा नीचे कीजिए।"),
                  ("खिड़की", "कृपया खिड़की खोल दीजिए।"), ("दोबारा", "कृपया दोबारा कहिए।")],
        "emergency": "आपातकाल! मरीज़ को तुरंत मदद की ज़रूरत है।",
        "test": "आवाज़ का परीक्षण। आँखों से संवाद तैयार है।",
    },
    "es": {
        "name": "Spanish", "native": "Español", "tts": "es-ES-ElviraNeural", "espeak": "es",
        "script": "latin",
        "ui": {"speak": "HABLAR", "delete": "BORRAR", "clear": "LIMPIAR", "lang": "IDIOMA",
               "space": "ESPACIO", "repeat": "REPETIR", "phrases": "FRASES", "abc": "ABC",
               "hint": "Mira una tecla y mantén la mirada para escribir..."},
        "phrases": [("SÍ", "Sí."), ("NO", "No."), ("AGUA", "Quisiera un poco de agua, por favor."),
                    ("AYUDA", "Por favor, ayúdame."), ("DOLOR", "Siento dolor."),
                    ("COMIDA", "Tengo hambre."), ("FAMILIA", "Por favor, llama a mi familia."),
                    ("MÉDICO", "Por favor, llama al médico.")],
        "letters": ["ABCDEFGHI", "JKLMNÑOPQ", "RSTUVWXYZ"],
        "extra": [("GRACIAS", "Gracias."), ("FRÍO", "Tengo frío."), ("CALOR", "Tengo calor."),
                  ("CANSANCIO", "Tengo mucho cansancio."), ("DORMIR", "Quiero dormir."),
                  ("BAÑO", "Necesito ir al baño."), ("POSICIÓN", "Por favor, cámbiame de posición."),
                  ("RESPIRAR", "Me cuesta respirar."), ("ENFERMERA", "Por favor, llama a la enfermera."),
                  ("QUÉDATE", "Por favor, quédate conmigo."), ("MIEDO", "Tengo miedo."),
                  ("TE QUIERO", "Te quiero."), ("ENCENDER LUZ", "Por favor, enciende la luz."),
                  ("APAGAR LUZ", "Por favor, apaga la luz."), ("SUBIR CAMA", "Por favor, sube un poco la cama."),
                  ("BAJAR CAMA", "Por favor, baja un poco la cama."),
                  ("VENTANA", "Por favor, abre la ventana."), ("OTRA VEZ", "¿Puedes repetirlo, por favor?")],
        "emergency": "¡Emergencia! El paciente necesita ayuda de inmediato.",
        "test": "Prueba de voz. La comunicación por la mirada está lista.",
    },
    "ar": {
        "name": "Arabic", "native": "العربية", "tts": "ar-SA-ZariyahNeural", "espeak": "ar",
        "script": "arabic", "rtl": True,
        "ui": {"speak": "تحدّث", "delete": "حذف", "clear": "مسح", "lang": "اللغة",
               "space": "مسافة", "repeat": "إعادة", "hint": "انظر إلى زر واستمر في النظر لاختياره…"},
        "phrases": [("نعم", "نعم."), ("لا", "لا."), ("ماء", "أريد بعض الماء، من فضلكم."),
                    ("مساعدة", "من فضلكم، ساعدوني."), ("ألم", "أشعر بألم."), ("جوع", "أشعر بالجوع."),
                    ("العائلة", "من فضلكم، اتصلوا بعائلتي."), ("الطبيب", "من فضلكم، استدعوا الطبيب.")],
        "letters": None,
        "extra": [("شكرًا", "شكرًا لكم."), ("برد", "أشعر بالبرد."), ("حر", "أشعر بالحر."),
                  ("تعب", "أشعر بالتعب."), ("نوم", "أريد أن أنام."),
                  ("الحمّام", "أحتاج إلى الذهاب إلى الحمّام."), ("وضعيتي", "من فضلكم، غيّروا وضعيتي."),
                  ("تنفّس", "أجد صعوبة في التنفس."), ("الممرضة", "من فضلكم، استدعوا الممرضة."),
                  ("ابقوا", "من فضلكم، ابقوا معي."), ("خوف", "أشعر بالخوف."), ("أحبكم", "أحبّكم."),
                  ("أضيئوا", "من فضلكم، أضيئوا النور."), ("أطفئوا", "من فضلكم، أطفئوا النور."),
                  ("ارفعوا السرير", "من فضلكم، ارفعوا السرير قليلًا."),
                  ("اخفضوا السرير", "من فضلكم، اخفضوا السرير قليلًا."),
                  ("النافذة", "من فضلكم، افتحوا النافذة."), ("أعيدوا", "هل يمكنكم أن تعيدوا ما قلتم؟")],
        "emergency": "طوارئ! المريض بحاجة إلى مساعدة فورية.",
        "test": "اختبار الصوت. نظام التواصل بالعينين جاهز.",
    },
    "fr": {
        "name": "French", "native": "Français", "tts": "fr-FR-DeniseNeural", "espeak": "fr",
        "script": "latin",
        "ui": {"speak": "PARLER", "delete": "EFFACER", "clear": "VIDER", "lang": "LANGUE",
               "space": "ESPACE", "repeat": "RÉPÉTER", "phrases": "PHRASES", "abc": "ABC",
               "hint": "Regardez une touche et maintenez le regard pour écrire..."},
        "phrases": [("OUI", "Oui."), ("NON", "Non."), ("EAU", "Je voudrais de l'eau, s'il vous plaît."),
                    ("AIDE", "Aidez-moi, s'il vous plaît."), ("DOULEUR", "J'ai mal."),
                    ("FAIM", "J'ai faim."), ("FAMILLE", "Appelez ma famille, s'il vous plaît."),
                    ("MÉDECIN", "Appelez le médecin, s'il vous plaît.")],
        "letters": ["ABCDEFGHI", "JKLMNOPQR", "STUVWXYZÉ"],
        "extra": [("MERCI", "Merci."), ("FROID", "J'ai froid."), ("CHAUD", "J'ai chaud."),
                  ("FATIGUE", "Je suis fatigué."), ("DORMIR", "Je veux dormir."),
                  ("TOILETTES", "J'ai besoin d'aller aux toilettes."),
                  ("POSITION", "Changez ma position, s'il vous plaît."),
                  ("RESPIRER", "J'ai du mal à respirer."), ("INFIRMIÈRE", "Appelez l'infirmière, s'il vous plaît."),
                  ("RESTEZ", "Restez avec moi, s'il vous plaît."), ("PEUR", "J'ai peur."),
                  ("JE T'AIME", "Je t'aime."), ("ALLUMER", "Allumez la lumière, s'il vous plaît."),
                  ("ÉTEINDRE", "Éteignez la lumière, s'il vous plaît."),
                  ("LIT HAUT", "Relevez un peu mon lit, s'il vous plaît."),
                  ("LIT BAS", "Baissez un peu mon lit, s'il vous plaît."),
                  ("FENÊTRE", "Ouvrez la fenêtre, s'il vous plaît."),
                  ("RÉPÉTER", "Pouvez-vous répéter, s'il vous plaît ?")],
        "emergency": "Urgence ! Le patient a besoin d'aide immédiatement.",
        "test": "Test de la voix. La communication par le regard est prête.",
    },
    "bn": {
        "name": "Bengali", "native": "বাংলা", "tts": "bn-BD-NabanitaNeural", "espeak": "bn",
        "script": "bengali",
        "ui": {"speak": "বলুন", "delete": "মুছুন", "clear": "সব মুছুন", "lang": "ভাষা",
               "space": "স্পেস", "repeat": "আবার", "hint": "একটি বোতামের দিকে তাকিয়ে থাকুন…"},
        "phrases": [("হ্যাঁ", "হ্যাঁ।"), ("না", "না।"), ("পানি", "আমাকে একটু পানি দিন।"),
                    ("সাহায্য", "দয়া করে আমাকে সাহায্য করুন।"), ("ব্যথা", "আমার ব্যথা হচ্ছে।"),
                    ("খিদে", "আমার খিদে পেয়েছে।"), ("পরিবার", "দয়া করে আমার পরিবারকে ডাকুন।"),
                    ("ডাক্তার", "দয়া করে ডাক্তারকে ডাকুন।")],
        "letters": None,
        "extra": [("ধন্যবাদ", "ধন্যবাদ।"), ("ঠান্ডা", "আমার ঠান্ডা লাগছে।"), ("গরম", "আমার গরম লাগছে।"),
                  ("ক্লান্ত", "আমি ক্লান্ত।"), ("ঘুম", "আমি ঘুমাতে চাই।"),
                  ("টয়লেট", "আমার টয়লেটে যেতে হবে।"), ("অবস্থান", "দয়া করে আমার অবস্থান বদলে দিন।"),
                  ("শ্বাস", "আমার শ্বাস নিতে কষ্ট হচ্ছে।"), ("নার্স", "দয়া করে নার্সকে ডাকুন।"),
                  ("পাশে থাকুন", "দয়া করে আমার পাশে থাকুন।"), ("ভয়", "আমার ভয় লাগছে।"),
                  ("ভালোবাসি", "আমি তোমাদের ভালোবাসি।"), ("আলো জ্বালুন", "দয়া করে আলো জ্বালান।"),
                  ("আলো নিভান", "দয়া করে আলো নিভিয়ে দিন।"),
                  ("বিছানা উঁচু", "দয়া করে বিছানা একটু উঁচু করুন।"),
                  ("বিছানা নিচু", "দয়া করে বিছানা একটু নিচু করুন।"),
                  ("জানালা", "দয়া করে জানালা খুলে দিন।"), ("আবার বলুন", "দয়া করে আবার বলুন।")],
        "emergency": "জরুরি অবস্থা! রোগীর এখনই সাহায্য দরকার।",
        "test": "ভয়েস পরীক্ষা। চোখের মাধ্যমে যোগাযোগ ব্যবস্থা প্রস্তুত।",
    },
    "pt": {
        "name": "Portuguese", "native": "Português", "tts": "pt-BR-FranciscaNeural", "espeak": "pt-br",
        "script": "latin",
        "ui": {"speak": "FALAR", "delete": "APAGAR", "clear": "LIMPAR", "lang": "IDIOMA",
               "space": "ESPAÇO", "repeat": "REPETIR",
               "hint": "Olhe para uma tecla e mantenha o olhar para selecionar..."},
        "phrases": [("SIM", "Sim."), ("NÃO", "Não."), ("ÁGUA", "Eu gostaria de um pouco de água, por favor."),
                    ("AJUDA", "Por favor, me ajude."), ("DOR", "Estou com dor."),
                    ("FOME", "Estou com fome."), ("FAMÍLIA", "Por favor, chame a minha família."),
                    ("MÉDICO", "Por favor, chame o médico.")],
        "letters": None,
        "extra": [("AGRADEÇO", "Agradeço muito."), ("FRIO", "Estou com frio."), ("CALOR", "Estou com calor."),
                  ("CANSAÇO", "Estou com muito cansaço."), ("DORMIR", "Quero dormir."),
                  ("BANHEIRO", "Preciso ir ao banheiro."), ("POSIÇÃO", "Por favor, mude a minha posição."),
                  ("RESPIRAR", "Estou com dificuldade para respirar."),
                  ("ENFERMEIRA", "Por favor, chame a enfermeira."), ("FIQUE", "Por favor, fique comigo."),
                  ("MEDO", "Estou com medo."), ("AMO VOCÊ", "Eu amo você."),
                  ("ACENDER", "Por favor, acenda a luz."), ("DESLIGAR", "Por favor, apague a luz."),
                  ("SUBIR CAMA", "Por favor, levante um pouco a cama."),
                  ("BAIXAR CAMA", "Por favor, abaixe um pouco a cama."),
                  ("JANELA", "Por favor, abra a janela."), ("DE NOVO", "Pode repetir, por favor?")],
        "emergency": "Emergência! O paciente precisa de ajuda imediatamente.",
        "test": "Teste de voz. A comunicação pelo olhar está pronta.",
    },
    "ru": {
        "name": "Russian", "native": "Русский", "tts": "ru-RU-SvetlanaNeural", "espeak": "ru",
        "script": "latin",
        "ui": {"speak": "ГОВОРИТЬ", "delete": "УДАЛИТЬ", "clear": "ОЧИСТИТЬ", "lang": "ЯЗЫК",
               "space": "ПРОБЕЛ", "repeat": "ПОВТОР",
               "hint": "Посмотрите на кнопку и удерживайте взгляд, чтобы выбрать…"},
        "phrases": [("ДА", "Да."), ("НЕТ", "Нет."), ("ВОДА", "Я хочу воды, пожалуйста."),
                    ("ПОМОЩЬ", "Пожалуйста, помогите мне."), ("БОЛЬ", "Мне больно."),
                    ("ЕДА", "Я хочу есть."), ("СЕМЬЯ", "Пожалуйста, позвоните моей семье."),
                    ("ВРАЧ", "Пожалуйста, позовите врача.")],
        "letters": None,
        "extra": [("СПАСИБО", "Спасибо."), ("ХОЛОДНО", "Мне холодно."), ("ЖАРКО", "Мне жарко."),
                  ("УСТАЛОСТЬ", "Я чувствую сильную усталость."), ("СПАТЬ", "Я хочу спать."),
                  ("ТУАЛЕТ", "Мне нужно в туалет."), ("ПОЛОЖЕНИЕ", "Пожалуйста, измените моё положение."),
                  ("ДЫХАНИЕ", "Мне трудно дышать."), ("МЕДСЕСТРА", "Пожалуйста, позовите медсестру."),
                  ("ОСТАНЬТЕСЬ", "Пожалуйста, побудьте со мной."), ("СТРАШНО", "Мне страшно."),
                  ("ЛЮБЛЮ", "Я вас люблю."), ("СВЕТ ВКЛ", "Пожалуйста, включите свет."),
                  ("СВЕТ ВЫКЛ", "Пожалуйста, выключите свет."),
                  ("ПОДНЯТЬ КРОВАТЬ", "Пожалуйста, поднимите кровать повыше."),
                  ("ОПУСТИТЬ КРОВАТЬ", "Пожалуйста, опустите кровать пониже."),
                  ("ОКНО", "Пожалуйста, откройте окно."), ("ЕЩЁ РАЗ", "Пожалуйста, повторите.")],
        "emergency": "Тревога! Пациенту срочно нужна помощь.",
        "test": "Проверка голоса. Система общения взглядом готова.",
    },
    "ur": {
        "name": "Urdu", "native": "اردو", "tts": "ur-PK-UzmaNeural", "espeak": "ur",
        "script": "arabic", "rtl": True,
        "ui": {"speak": "بولیں", "delete": "مٹائیں", "clear": "سب مٹائیں", "lang": "زبان",
               "space": "خالی جگہ", "repeat": "دوبارہ", "hint": "کسی بٹن کو دیکھیں اور نظر جمائے رکھیں…"},
        "phrases": [("ہاں", "جی ہاں۔"), ("نہیں", "نہیں۔"), ("پانی", "مجھے پانی چاہیے۔"),
                    ("مدد", "براہِ کرم میری مدد کریں۔"), ("درد", "مجھے درد ہو رہا ہے۔"),
                    ("بھوک", "مجھے بھوک لگی ہے۔"), ("خاندان", "براہِ کرم میرے گھر والوں کو بلائیں۔"),
                    ("ڈاکٹر", "براہِ کرم ڈاکٹر کو بلائیں۔")],
        "letters": None,
        "extra": [("شکریہ", "شکریہ۔"), ("سردی", "مجھے سردی لگ رہی ہے۔"), ("گرمی", "مجھے گرمی لگ رہی ہے۔"),
                  ("تھکن", "مجھے تھکن محسوس ہو رہی ہے۔"), ("نیند", "مجھے نیند آ رہی ہے۔"),
                  ("بیت الخلا", "مجھے بیت الخلا جانا ہے۔"), ("پوزیشن", "براہِ کرم میری پوزیشن بدل دیں۔"),
                  ("سانس", "مجھے سانس لینے میں دشواری ہے۔"), ("نرس", "براہِ کرم نرس کو بلائیں۔"),
                  ("ساتھ رہیں", "براہِ کرم میرے پاس رہیں۔"), ("ڈر", "مجھے ڈر لگ رہا ہے۔"),
                  ("محبت", "مجھے آپ سے بہت محبت ہے۔"), ("روشنی آن", "براہِ کرم روشنی جلا دیں۔"),
                  ("روشنی بند", "براہِ کرم روشنی بند کر دیں۔"),
                  ("بستر اوپر", "براہِ کرم بستر تھوڑا اوپر کر دیں۔"),
                  ("بستر نیچے", "براہِ کرم بستر تھوڑا نیچے کر دیں۔"),
                  ("کھڑکی", "براہِ کرم کھڑکی کھول دیں۔"), ("دوبارہ کہیں", "براہِ کرم دوبارہ کہیں۔")],
        "emergency": "ایمرجنسی! مریض کو فوراً مدد کی ضرورت ہے۔",
        "test": "آواز کی جانچ۔ آنکھوں سے رابطے کا نظام تیار ہے۔",
    },
    "sw": {
        "name": "Swahili", "native": "Kiswahili", "tts": "sw-TZ-RehemaNeural", "espeak": "sw",
        "script": "latin",
        "ui": {"speak": "ONGEA", "delete": "FUTA", "clear": "SAFISHA", "lang": "LUGHA",
               "space": "NAFASI", "repeat": "RUDIA", "phrases": "FRASI", "abc": "ABC",
               "hint": "Tazama kitufe na uendelee kukitazama ili kuchagua..."},
        "phrases": [("NDIYO", "Ndiyo."), ("HAPANA", "Hapana."), ("MAJI", "Naomba maji, tafadhali."),
                    ("MSAADA", "Tafadhali nisaidie."), ("MAUMIVU", "Nina maumivu."),
                    ("NJAA", "Nina njaa."), ("FAMILIA", "Tafadhali piga simu kwa familia yangu."),
                    ("DAKTARI", "Tafadhali mwite daktari.")],
        "letters": ["ABCDEFGHI", "JKLMNOPQR", "STUVWXYZ."],
        "extra": [("ASANTE", "Asante."), ("BARIDI", "Nina baridi."), ("JOTO", "Nina joto."),
                  ("UCHOVU", "Nimechoka sana."), ("LALA", "Nataka kulala."),
                  ("CHOO", "Ninahitaji kwenda chooni."), ("MKAO", "Tafadhali nibadilishe mkao."),
                  ("KUPUMUA", "Nina shida ya kupumua."), ("MUUGUZI", "Tafadhali mwite muuguzi."),
                  ("KAA NAMI", "Tafadhali kaa nami."), ("HOFU", "Naogopa."), ("NAKUPENDA", "Nakupenda."),
                  ("WASHA TAA", "Tafadhali washa taa."), ("ZIMA TAA", "Tafadhali zima taa."),
                  ("KITANDA JUU", "Tafadhali inua kitanda kidogo."),
                  ("KITANDA CHINI", "Tafadhali shusha kitanda kidogo."),
                  ("DIRISHA", "Tafadhali fungua dirisha."), ("TENA", "Tafadhali rudia tena.")],
        "emergency": "Dharura! Mgonjwa anahitaji msaada mara moja.",
        "test": "Jaribio la sauti. Mfumo wa mawasiliano kwa macho uko tayari.",
    },
}
LANG_ORDER = ["en", "zh", "hi", "es", "ar", "fr", "bn", "pt", "ru", "ur", "sw"]   # keys 1-9 and 0, S = Swahili

KEYS = []


def build_keys(code, mode="letters"):
    """Keyboard for one language: 8 phrase keys, then letters or 18 more phrases, then control keys."""
    L, ui, keys = LANGUAGES[code], LANGUAGES[code]["ui"], []
    use_letters = bool(L["letters"]) and mode == "letters"

    def add(label, kind, rect, accent, text=None, alert=False):
        if L.get("rtl"):                                   # mirror left <-> right inside x = 24..952
            rect = (976 - rect[0] - rect[2], rect[1], rect[2], rect[3])
        keys.append({"label": label, "kind": kind, "rect": rect, "accent": accent,
                     "text": text, "alert": alert})

    for i, (lab, sentence) in enumerate(L["phrases"]):
        add(lab, "phrase", (24 + i * 117, 184, 109, 84), PHRASE_COLORS[i], sentence, alert=i in (3, 4))
    if use_letters:
        for r, row in enumerate(L["letters"]):
            for c, ch in enumerate(row):
                add(ch, "letter", (24 + c * 104, 284 + r * 86, 96, 78), TEAL)
    else:
        for n, (lab, sentence) in enumerate(L["extra"]):
            r, c = divmod(n, 6)
            add(lab, "phrase", (24 + c * 156, 284 + r * 86, 148, 78), TEAL, sentence)
    if L["letters"]:        # typing languages also get a PHRASES / ABC switch
        controls = [(ui["space"] if use_letters else ui["repeat"], "space" if use_letters else "repeat", 168, TEAL),
                    (ui["delete"], "delete", 132, AMBER), (ui["clear"], "clear", 132, MUTED),
                    (ui["phrases"] if use_letters else ui["abc"], "mode", 132, VIOLET),
                    (ui["lang"], "lang", 132, BLUE), (ui["speak"], "speak", 192, GREEN)]
    else:
        controls = [(ui["repeat"], "repeat", 216, TEAL), (ui["delete"], "delete", 152, AMBER),
                    (ui["clear"], "clear", 152, MUTED), (ui["lang"], "lang", 152, BLUE),
                    (ui["speak"], "speak", 224, GREEN)]
    x = 24
    for lab, kind, wd, col in controls:
        add(lab, kind, (x, 542, wd, 84), col)
        x += wd + 8
    return keys


KEYS[:] = build_keys("en")      # modified in place when the language changes

HOME_KEYS = [
    {"label": "START", "kind": "start", "rect": (72, 520, 300, 84), "accent": GREEN},
    {"label": "CALIBRATE", "kind": "calibrate", "rect": (388, 520, 300, 84), "accent": TEAL},
    {"label": "LANGUAGE", "kind": "languages", "rect": (72, 620, 616, 64), "accent": BLUE},
]
LANG_KEYS = [{"label": LANGUAGES[c]["native"], "alt": LANGUAGES[c]["name"], "kind": "lang:" + c,
              "rect": (28 + (i % 6) * 206, 150 + (i // 6) * 184, 190, 166), "accent": TEAL}
             for i, c in enumerate(LANG_ORDER)]
LANG_KEYS.append({"label": "BACK", "kind": "back", "rect": (28, 548, 300, 84), "accent": AMBER})
HOME_IMAGE = "home.jpg"
PUPIL = (0.823, 0.527)


# ===================================================================== drawing helpers
def mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def make_background():
    col = np.zeros((H, 1, 3), np.uint8)
    for y in range(H):
        col[y, 0] = mix(BG_TOP, BG_BOT, y / H)
    return np.repeat(col, W, axis=1)


BG = make_background()


def load_cover():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), HOME_IMAGE)
    img = cv2.imread(path)
    if img is None:
        print("Image not found - using plain background.")
        return None
    ih, iw = img.shape[:2]
    k = max(W / iw, H / ih)
    img = cv2.resize(img, (int(iw * k) + 1, int(ih * k) + 1), interpolation=cv2.INTER_CUBIC)
    y0, x0 = (img.shape[0] - H) // 2, (img.shape[1] - W) // 2
    return img[y0:y0 + H, x0:x0 + W].astype(np.float32)


_COVER = load_cover()
if _COVER is None:
    HOME_BG = APP_BG = BG.copy()
else:
    _home = _COVER * np.linspace(0.55, 1.0, W, dtype=np.float32)[None, :, None] * 0.95
    HOME_BG = np.clip(_home + np.array(BG_BOT, np.float32) * 0.35, 0, 255).astype(np.uint8)
    _soft = cv2.GaussianBlur(_COVER, (0, 0), 3) * 0.68
    APP_BG = np.clip(_soft + BG.astype(np.float32) * 0.38, 0, 255).astype(np.uint8)



def rrect(img, x, y, w, h, r, color):
    r = min(r, w // 2, h // 2)
    cv2.rectangle(img, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(img, (x, y + r), (x + w, y + h - r), color, -1)
    for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
        cv2.circle(img, (cx, cy), r, color, -1, AA)


def rrect_outline(img, x, y, w, h, r, color, t=2):
    cv2.line(img, (x + r, y), (x + w - r, y), color, t, AA)
    cv2.line(img, (x + r, y + h), (x + w - r, y + h), color, t, AA)
    cv2.line(img, (x, y + r), (x, y + h - r), color, t, AA)
    cv2.line(img, (x + w, y + r), (x + w, y + h - r), color, t, AA)
    cv2.ellipse(img, (x + r, y + r), (r, r), 180, 0, 90, color, t, AA)
    cv2.ellipse(img, (x + w - r, y + r), (r, r), 270, 0, 90, color, t, AA)
    cv2.ellipse(img, (x + w - r, y + h - r), (r, r), 0, 0, 90, color, t, AA)
    cv2.ellipse(img, (x + r, y + h - r), (r, r), 90, 0, 90, color, t, AA)


# ---- fonts: accents, Chinese and Hindi need a real font file (Windows and macOS have them built in)
_HERE = os.path.dirname(os.path.abspath(__file__))
FONT_PATTERNS = {
    "latin": [(_HERE + "/fonts/NotoSans-Regular.*", 0), ("C:/Windows/Fonts/segoeui.ttf", 0),
              ("C:/Windows/Fonts/arial.ttf", 0), ("/usr/share/fonts/**/NotoSans-Regular.*", 0),
              ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
              ("/usr/share/fonts/truetype/freefont/FreeSans.ttf", 0),
              ("/System/Library/Fonts/Supplemental/Arial.ttf", 0), ("/Library/Fonts/Arial.ttf", 0)],
    "cjk": [(_HERE + "/fonts/*CJK*Regular*", 2), (_HERE + "/fonts/NotoSansSC*", 0),
            ("C:/Windows/Fonts/msyh.ttc", 0), ("C:/Windows/Fonts/simhei.ttf", 0),
            ("/usr/share/fonts/**/NotoSansCJK-Regular.ttc", 2),
            ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
            ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0), ("/System/Library/Fonts/PingFang.ttc", 0)],
    "devanagari": [(_HERE + "/fonts/*Devanagari*", 0), ("C:/Windows/Fonts/Nirmala.ttf", 0),
                   ("C:/Windows/Fonts/Nirmala.ttc", 0), ("C:/Windows/Fonts/mangal.ttf", 0),
                   ("/usr/share/fonts/**/NotoSansDevanagari-Regular.*", 0),
                   ("/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf", 0),
                   ("/usr/share/fonts/truetype/freefont/FreeSans.ttf", 0),
                   ("/System/Library/Fonts/Supplemental/DevanagariSangamMN.ttc", 0),
                   ("/System/Library/Fonts/Kohinoor.ttc", 0)],
    "bengali": [(_HERE + "/fonts/*Bengali*", 0), ("C:/Windows/Fonts/Nirmala.ttf", 0),
                ("C:/Windows/Fonts/Nirmala.ttc", 0), ("C:/Windows/Fonts/vrinda.ttf", 0),
                ("/usr/share/fonts/**/NotoSansBengali-Regular.*", 0),
                ("/usr/share/fonts/truetype/lohit-bengali/Lohit-Bengali.ttf", 0),
                ("/usr/share/fonts/truetype/freefont/FreeSans.ttf", 0),
                ("/System/Library/Fonts/Supplemental/BanglaSangamMN.ttc", 0)],
    "arabic": [(_HERE + "/fonts/*Arabic*", 0), ("C:/Windows/Fonts/segoeui.ttf", 0),
               ("C:/Windows/Fonts/tahoma.ttf", 0), ("C:/Windows/Fonts/arial.ttf", 0),
               ("/usr/share/fonts/**/NotoSansArabic-Regular.*", 0),
               ("/usr/share/fonts/**/NotoNaskhArabic-Regular.*", 0),
               ("/usr/share/fonts/truetype/freefont/FreeSerif.ttf", 0),
               ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
               ("/System/Library/Fonts/Supplemental/Arial.ttf", 0), ("/Library/Fonts/Arial.ttf", 0)],
}


def probe_chars(script):
    """Every non-ASCII character the languages of this script use (so the chosen font must have them)."""
    out = set()
    for L in LANGUAGES.values():
        if L["script"] == script:
            texts = [L["native"], L["emergency"], L["test"]] + list(L["ui"].values())
            texts += [t for pair in L["phrases"] + L.get("extra", []) for t in pair]
            out.update(ch for t in texts for ch in t if ord(ch) > 127 and ch.isprintable() and not ch.isspace())
    return "".join(sorted(out)) or "a"


def font_coverage(path, index, chars):
    """(characters found, characters needed) or None when it cannot be checked (fontTools missing)."""
    try:
        from fontTools.ttLib import TTFont
        cmap = TTFont(path, fontNumber=index, lazy=True).getBestCmap()
        return sum(1 for ch in chars if ord(ch) in cmap), len(chars)
    except Exception:  # noqa: BLE001 - coverage check is optional
        return None


@lru_cache(maxsize=None)
def find_font(script):
    chars, best = probe_chars(script), None
    for pattern, index in FONT_PATTERNS[script]:
        for path in sorted(glob.glob(pattern, recursive=True))[:1]:
            cov = font_coverage(path, index, chars)
            if cov is None or cov[0] == cov[1]:
                return path, index
            if best is None or cov[0] > best[0]:
                best = (cov[0], path, index)
    return (best[1], best[2]) if best else None


def script_of(s):
    """Which font family a string needs (Latin and Cyrillic share the 'latin' fonts)."""
    codes = [ord(ch) for ch in s]
    if any(0x2E80 <= o <= 0x9FFF or 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF for o in codes):
        return "cjk"
    if any(0x0900 <= o <= 0x097F for o in codes):
        return "devanagari"
    if any(0x0980 <= o <= 0x09FF for o in codes):
        return "bengali"
    if any(0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB50 <= o <= 0xFEFF for o in codes):
        return "arabic"
    return "latin"


def font_ok(script):
    return script == "latin" and not PIL_OK or (PIL_OK and find_font(script) is not None)


@lru_cache(maxsize=96)
def get_font(script, px, basic=False):
    found = find_font(script)
    if not PIL_OK or not found:
        return None
    try:
        engine = ImageFont.Layout.RAQM if (RAQM_OK and not basic) else ImageFont.Layout.BASIC
        return ImageFont.truetype(found[0], px, index=found[1], layout_engine=engine)
    except OSError:
        return None


def _prepare(text, script, px):
    """(font, text) ready to draw. Arabic/Urdu: Pillow shapes it itself when raqm + fribidi exist,
    otherwise the optional arabic-reshaper + python-bidi packages do it."""
    if script == "arabic" and not (RAQM_OK and FRIBIDI_OK) and BIDI_OK:
        return get_font(script, px, True), get_display(arabic_reshaper.reshape(text))
    return get_font(script, px), text


@lru_cache(maxsize=1500)
def _mask(text, px, script, bold):
    font, text = _prepare(text, script, px)
    if font is None:
        return None
    sw = 1 if bold else 0
    left, top, right, bottom = font.getbbox(text, anchor="ls", stroke_width=sw)
    im = Image.new("L", (right - left + 6, bottom - top + 6), 0)
    ImageDraw.Draw(im).text((3 - left, 3 - top), text, font=font, fill=255, anchor="ls",
                            stroke_width=sw, stroke_fill=255)
    return np.asarray(im), left - 3, top - 3


def _px(scale, script):
    return max(10, int(scale * 31 * (1.0 if script == "latin" else 1.2)))


def _ascii(s):
    return s.encode("ascii", "replace").decode()


def text_size(s, scale=0.6, thick=1):
    if not s.isascii() and PIL_OK:
        script = script_of(s)
        px = _px(scale, script)
        font, shaped = _prepare(s, script, px)
        if font is not None:
            return int(font.getlength(shaped)) + (2 if thick >= 2 else 0), int(px * 0.72)
    (tw, th), _ = cv2.getTextSize(_ascii(s), FONT, scale, thick)
    return tw, th


def text_l(img, s, x, y, scale=0.6, color=TEXT, thick=1):
    if not s.isascii() and PIL_OK:
        script = script_of(s)
        m = _mask(s, _px(scale, script), script, thick >= 2)
        if m is not None:
            mask, ox, oy = m
            h, w = mask.shape
            x0, y0 = int(x) + ox, int(y) + oy
            xa, ya = max(x0, 0), max(y0, 0)
            xb, yb = min(x0 + w, img.shape[1]), min(y0 + h, img.shape[0])
            if xb > xa and yb > ya:
                a = mask[ya - y0:yb - y0, xa - x0:xb - x0, None].astype(np.float32) / 255.0
                roi = img[ya:yb, xa:xb].astype(np.float32)
                img[ya:yb, xa:xb] = (roi * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)
            return
    cv2.putText(img, _ascii(s), (int(x), int(y)), FONT, scale, color, thick, AA)


def text_c(img, s, cx, cy, scale=0.6, color=TEXT, thick=1):
    tw, th = text_size(s, scale, thick)
    text_l(img, s, cx - tw / 2, cy + th / 2, scale, color, thick)


def text_r(img, s, xr, y, scale=0.6, color=TEXT, thick=1):
    tw, _ = text_size(s, scale, thick)
    text_l(img, s, xr - tw, y, scale, color, thick)


def lang_label(code):
    """Native language name if its font exists, otherwise the English name."""
    native = LANGUAGES[code]["native"]
    return native if font_ok(script_of(native)) else LANGUAGES[code]["name"]


def font_report():
    seen = set()
    for code in LANG_ORDER:
        script = LANGUAGES[code]["script"]
        if script not in seen and not font_ok(script):
            seen.add(script)
            print(f"[fonts] No {script} font found ({LANGUAGES[code]['name']}). Linux: "
                  "sudo apt install fonts-noto-core fonts-noto-cjk   (or put a .ttf file in a 'fonts' folder)")
    for script in FONT_PATTERNS:
        found = find_font(script)
        cov = font_coverage(found[0], found[1], probe_chars(script)) if found else None
        if cov and cov[0] < cov[1]:
            print(f"[fonts] The {script} font misses {cov[1] - cov[0]} letters (shown as empty boxes). "
                  "Install Noto fonts or put a full .ttf in the 'fonts' folder.")
    if not PIL_OK:
        print("[fonts] Pillow is missing: pip install pillow  (needed for accents, Chinese, Hindi, Arabic...)")
    elif not RAQM_OK:
        print("[fonts] Hindi/Bengali/Arabic need text shaping: pip install --upgrade pillow  (Linux: sudo apt install libraqm0)")
    elif not FRIBIDI_OK and not BIDI_OK:
        print("[fonts] Arabic/Urdu need right-to-left support: pip install arabic-reshaper python-bidi")


def glass_panel(img, x, y, w, h, r=16, tint=(255, 255, 255), alpha=0.14, border_alpha=0.32, blur_sigma=11):
    H_img, W_img = img.shape[:2]
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(W_img, int(x + w)), min(H_img, int(y + h))
    if x2 <= x1 or y2 <= y1:
        return

    rw, rh = x2 - x1, y2 - y1
    roi = img[y1:y2, x1:x2]

    frosted = cv2.GaussianBlur(roi, (0, 0), blur_sigma)
    tint_layer = np.full_like(frosted, tint, dtype=np.uint8)
    blended = cv2.addWeighted(frosted, 1.0 - alpha, tint_layer, alpha, 0)

    sheen = np.linspace(22, -10, rh, dtype=np.float32)[:, None, None]
    blended = np.clip(blended.astype(np.float32) + sheen, 0, 255).astype(np.uint8)

    mask = np.zeros((rh, rw), dtype=np.uint8)
    rrect(mask, 0, 0, rw, rh, r, 255)
    mask_f = (mask.astype(np.float32) / 255.0)[:, :, None]

    img[y1:y2, x1:x2] = (roi.astype(np.float32) * (1.0 - mask_f) +
                         blended.astype(np.float32) * mask_f).astype(np.uint8)

    rim_col = mix((190, 190, 190), tint, 0.35)
    rim_col = tuple(min(255, int(c * (0.55 + border_alpha))) for c in rim_col)
    rrect_outline(img, x1, y1, rw, rh, r, rim_col, 1)
    if rw > 32:
        top_shine = tuple(min(255, int(c + 60)) for c in rim_col)
        cv2.line(img, (x1 + r, y1 + 1), (x2 - r, y1 + 1), top_shine, 1, AA)


def card(img, x, y, w, h, title=None):
    glass_panel(img, x, y, w, h, r=16, tint=(230, 225, 220), alpha=0.11, border_alpha=0.25, blur_sigma=12)
    if title:
        text_l(img, title, x + 16, y + 22, 0.45, MUTED)



# ===================================================================== speech (natural voice)
# 1) NATURAL: Microsoft neural voices through edge-tts (needs internet + pip install edge-tts pygame)
# 2) BASIC:   offline system voices (espeak-ng / pyttsx3), used automatically if the natural voice fails
ACTIVE = {"code": "en"}                                   # language currently spoken
_speak_lock = threading.Lock()
voice = {"state": "idle", "error": "", "mode": "", "retry": 0.0}   # state: idle | speaking | error
CACHE_DIR = os.path.join(tempfile.gettempdir(), "neural_link_voice")
os.makedirs(CACHE_DIR, exist_ok=True)
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
PLAYERS = ("ffplay", "mpg123", "afplay")


def _has_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


NEURAL_LIBS = _has_module("edge_tts") and (_has_module("pygame") or any(shutil.which(p) for p in PLAYERS))

QUESTION_WORDS = {"what", "where", "who", "when", "why", "how", "can", "could", "do", "does", "is",
                  "are", "will", "would", "may", "should"}
SENTENCE_END = ".!?。！？।۔؟"
STOPS = {"zh": "。", "hi": "।", "bn": "।", "ur": "۔"}
RATE = "-5%"                                               # a little slower than default = clearer


def polish_sentence(text, code):
    """Make typed text read like a person wrote it: tidy spaces, normal capitals, final punctuation."""
    t = " ".join(text.split())
    if not t:
        return ""
    if code in ("en", "es", "fr", "pt", "ru", "sw"):
        t = " ".join(w.lower() if (w.isupper() and len(w) > 1) else w for w in t.split(" "))
        if code == "en":
            t = re.sub(r"\bi\b", "I", t)
        t = re.sub(r"(^|[.!?]\s+)(\w)", lambda m: m.group(1) + m.group(2).upper(), t)
    if t[-1] not in SENTENCE_END:
        asks = code == "en" and t.split(" ")[0].lower() in QUESTION_WORDS
        t += STOPS.get(code, "?" if asks else ".")
    return t


def split_sentences(text):
    return [p.strip() for p in re.findall(r"[^.!?。！？।۔؟]+[.!?。！？।۔؟]*", text) if p.strip()]


def _cache_path(L, sentence):
    key = f"{L['tts']}|{L.get('rate', RATE)}|{sentence}"
    return os.path.join(CACHE_DIR, hashlib.md5(key.encode()).hexdigest() + ".mp3")


def _play_mp3(path):
    try:
        import pygame
        if not pygame.mixer.get_init():
            pygame.mixer.init()
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.05)
        return True
    except ImportError:
        pass
    for cmd in (["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path],
                ["mpg123", "-q", path], ["afplay", path]):
        if shutil.which(cmd[0]):
            subprocess.run(cmd, check=False)
            return True
    return False


def _synth(todo, L):
    """Download the sentences that are not cached yet, all at the same time."""
    import edge_tts

    async def one(sentence, path, gate):
        async with gate:
            await asyncio.wait_for(
                edge_tts.Communicate(sentence, L["tts"], rate=L.get("rate", RATE)).save(path + ".part"), 8)
        os.replace(path + ".part", path)

    async def go():
        gate = asyncio.Semaphore(4)
        return await asyncio.gather(*(one(sn, pa, gate) for sn, pa in todo), return_exceptions=True)

    return asyncio.run(go())


def _speak_neural(text, code):
    """Natural voice: every sentence is a separate clip, so there is a real breath between them."""
    if not NEURAL_LIBS or time.time() < voice["retry"]:
        return False
    L = LANGUAGES[code]
    parts = split_sentences(text) or [text]
    todo = [(p, _cache_path(L, p)) for p in parts if not os.path.exists(_cache_path(L, p))]
    if todo:
        errors = [r for r in _synth(todo, L) if isinstance(r, Exception)]
        if errors:
            voice["retry"] = time.time() + 60              # offline? skip the natural voice for a minute
            for _, path in todo:
                if os.path.exists(path + ".part"):
                    os.remove(path + ".part")
            raise errors[0]
    for i, p in enumerate(parts):
        if not _play_mp3(_cache_path(L, p)):
            return False
        if i < len(parts) - 1:
            time.sleep(0.28)
    return True


def prefetch(code):
    """Download the 8 quick phrases in the background so they play instantly."""
    if not NEURAL_LIBS or time.time() < voice["retry"]:
        return
    L = LANGUAGES[code]

    def run():
        todo = [(s, _cache_path(L, s)) for _, s in L["phrases"] if not os.path.exists(_cache_path(L, s))]
        if todo:
            try:
                _synth(todo, L)
            except Exception:  # noqa: BLE001 - prefetch is only an optimisation
                pass
    threading.Thread(target=run, daemon=True).start()


def _speak_cli(text, code):
    """Offline command-line voices (Linux: sudo apt install espeak-ng)."""
    v = LANGUAGES[code]["espeak"]
    for cmd in (["espeak-ng", "-v", v, "-s", "140", "-g", "6", text], ["espeak", "-v", v, "-s", "140", "-g", "6", text],
                ["spd-say", "-l", code, "-w", text], ["say", text]):
        if shutil.which(cmd[0]):
            subprocess.run(cmd, check=False)
            return True
    return False


def _speak_pyttsx3(text, code):
    import pyttsx3
    engine = pyttsx3.init()
    engine.setProperty("rate", 150)
    for v in engine.getProperty("voices"):
        if code in (str(v.id) + " " + " ".join(str(x) for x in getattr(v, "languages", []))).lower():
            engine.setProperty("voice", v.id)
            break
    engine.say(text)
    engine.runAndWait()
    return True


def speak(text, code=None):
    code = code or ACTIVE["code"]

    def run():
        with _speak_lock:
            voice["state"] = "speaking"
            print(f"SPEAKING [{code}]: {text}")
            offline = [("BASIC", _speak_cli), ("BASIC", _speak_pyttsx3)]
            if sys.platform.startswith("win"):
                offline.reverse()
            for mode, engine in [("NATURAL", _speak_neural)] + offline:
                try:
                    if engine(text, code):
                        voice["state"], voice["mode"], voice["error"] = "idle", mode, ""
                        return
                except Exception as e:  # noqa: BLE001 - speech must never crash the app
                    voice["error"] = str(e)
            voice["state"] = "error"
            print("No working voice engine. Natural: pip install edge-tts pygame (needs internet).")
            print("Offline (Linux): sudo apt install espeak-ng      Details:", voice["error"])
    threading.Thread(target=run, daemon=True).start()


def _voice_available():
    if any(shutil.which(x) for x in ("espeak-ng", "espeak", "spd-say", "say")):
        return True
    try:
        import pyttsx3  # noqa: F401
        return True
    except ImportError:
        return False


VOICE_OK = _voice_available()
# ===================================================================== AI Word Predictor & Remote SOS
import urllib.parse
import urllib.request

TELEGRAM_BOT_TOKEN ="9156897087:AAG1M_rR9jLLOL9n65V-yycdZn38wajJGHg"   # Optional: paste your Bot Token from @BotFather
TELEGRAM_CHAT_ID = "8603871662"     # Optional: paste your Chat ID from @userinfobot
sos_status = {"sent_at": 0.0, "msg": ""}

def send_caregiver_sos(reason="Emergency Blink / Help Key", message_text=""):
    """Sends an instant emergency alert to caregiver's phone in a background thread."""
    now = time.time()
    if now - sos_status["sent_at"] < 8.0:
        return  
    sos_status["sent_at"] = now
    sos_status["msg"] = "SOS ALERT SENT TO CAREGIVER"

    def _worker():
        alert_body = f"NEURAL LINK PATIENT SOS\nTrigger: {reason}"
        if message_text.strip():
            alert_body += f"\nPatient typed: {message_text.strip()}"
        print(f"\n[SOS DISPATCHED] {alert_body}\n")

        if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
            try:
                url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
                data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": alert_body}).encode()
                urllib.request.urlopen(url, data=data, timeout=5)
                sos_status["msg"] = "SOS DELIVERED TO PHONE"
            except Exception as e:
                print("[SOS Warning] Offline or invalid Telegram credentials:", e)
                sos_status["msg"] = "LOCAL SOS ACTIVE (OFFLINE)"
        else:
            sos_status["msg"] = "LOCAL SOS ACTIVE (SET BOT TOKEN)"

    threading.Thread(target=_worker, daemon=True).start()


PREDICT_DICT = {
    "en": [
        "I", "NEED", "WATER", "PLEASE", "HELP", "PAIN", "DOCTOR", "NURSE", "FAMILY", "CALL",
        "MY", "AM", "COLD", "HOT", "TIRED", "HUNGRY", "THIRSTY", "SLEEP", "TOILET", "YES", "NO",
        "THANK", "YOU", "LOVE", "SCARED", "BREATHING", "HEAD", "CHEST", "STOMACH", "BED", "UP",
        "DOWN", "LIGHT", "ON", "OFF", "WINDOW", "OPEN", "CLOSE", "MEDICINE", "NOW", "SOON"
    ],
    "sw": [
        "NAOMBA", "MAJI", "MSAADA", "DAKTARI", "MUUGUZI", "FAMILIA", "PIGA", "SIMU", "NINA",
        "MAUMIVU", "BARIDI", "JOTO", "UCHOVU", "NJAA", "KIU", "USINGIZI", "CHOO", "NDIO", "HAPANA",
        "ASANTE", "NAKUPENDA", "HOFU", "PUMUA", "KICHWA", "KIFUA", "TUMBO", "KITANDA", "JUU",
        "CHINI", "TAA", "WASHA", "ZIMA", "DIRISHA", "FUNGUA", "FUNGA", "DAWA", "SASA", "HARAKA"
    ]
}

NEXT_WORD_MAP = {
    "I": ["NEED", "AM", "WANT"],
    "NEED": ["WATER", "HELP", "DOCTOR"],
    "AM": ["IN PAIN", "COLD", "TIRED"],
    "PLEASE": ["HELP", "CALL", "OPEN"],
    "CALL": ["DOCTOR", "NURSE", "FAMILY"],
    "NAOMBA": ["MAJI", "MSAADA", "DAWA"],
    "NINA": ["MAUMIVU", "BARIDI", "NJAA"],
    "PIGA": ["SIMU", "HARAKA", "MSAADA"],
}

def get_predictions(message, lang_code="en"):
    """Returns 3 smart word completions or next-word predictions."""
    vocab = PREDICT_DICT.get(lang_code, PREDICT_DICT["en"])
    if not message or message.endswith(" "):
        last_word = message.strip().split(" ")[-1].upper() if message.strip() else ""
        if last_word in NEXT_WORD_MAP:
            return NEXT_WORD_MAP[last_word][:3]
        return vocab[:3]

    prefix = message.split(" ")[-1].upper()
    matches = [w for w in vocab if w.startswith(prefix) and w != prefix]
    while len(matches) < 3:
        for fallback in vocab:
            if fallback not in matches and fallback != prefix:
                matches.append(fallback)
                break
    return matches[:3]


def voice_mode():
    """What the voice will use now: NATURAL, BASIC or '' (nothing found)."""
    return voice["mode"] or ("NATURAL" if NEURAL_LIBS else ("BASIC" if VOICE_OK else ""))


# ===================================================================== gaze estimation
# (iris centre, image-left corner, image-right corner, upper lid, lower lid)
EYES = [{"iris": 468, "a": 33, "b": 133, "top": 159, "bot": 145},
        {"iris": 473, "a": 362, "b": 263, "top": 386, "bot": 374}]


def raw_gaze(lm):
    """Iris position inside the eye socket (head-turn independent), both eyes averaged."""
    xs, ys = [], []
    for e in EYES:
        width = (lm[e["b"]].x - lm[e["a"]].x) or 1e-6
        mid_y = (lm[e["top"]].y + lm[e["bot"]].y) / 2
        xs.append((lm[e["iris"]].x - lm[e["a"]].x) / width)
        ys.append((lm[e["iris"]].y - mid_y) / abs(width))
    return float(np.mean(xs)), float(np.mean(ys))


def get_blink(results):
    try:
        d = {c.category_name: c.score for c in results.face_blendshapes[0]}
        return (d.get("eyeBlinkLeft", 0.0) + d.get("eyeBlinkRight", 0.0)) / 2
    except (IndexError, TypeError, AttributeError):
        return 0.0


CAL_POINTS = [(0.1, 0.15), (0.9, 0.15), (0.9, 0.85), (0.1, 0.85), (0.5, 0.5)]
CAL_TIME, CAL_SKIP = 2.6, 1.0
cal = {"cx": None, "cy": None}


def to_screen(rx, ry):
    if cal["cx"] is not None:
        v = np.array([rx, ry, 1.0])
        sx, sy = float(cal["cx"] @ v), float(cal["cy"] @ v)
    else:                                   # rough default until calibrated
        sx = 0.1 + (rx - 0.38) / 0.24 * 0.8
        sy = 0.15 + (ry + 0.07) / 0.14 * 0.7
    return float(np.clip(sx, 0, 1) * W), float(np.clip(sy, 0, 1) * H)


def finish_calibration(data):
    if any(len(d) < 8 for d in data):
        print("Calibration failed: face not seen long enough.")
        return False
    med = [np.median(np.array(d), axis=0) for d in data]
    A = np.array([[m[0], m[1], 1.0] for m in med])
    cx = np.linalg.lstsq(A, np.array([p[0] for p in CAL_POINTS]), rcond=None)[0]
    cy = np.linalg.lstsq(A, np.array([p[1] for p in CAL_POINTS]), rcond=None)[0]
    if cx[0] > 1 and cy[1] > 1:             # sanity: right/down eye movement -> right/down cursor
        cal["cx"], cal["cy"] = cx, cy
        print("Calibration OK")
        return True
    print("Calibration rejected (eye movement too small). Try again.")
    return False


# ===================================================================== UI drawing
def draw_pill(c, S, now):
    if S["mouse_mode"]:
        label, col = "MOUSE TEST", AMBER
    elif S["face_ok"]:
        label, col = "LIVE TRACKING", GREEN
    else:
        label, col = "NO FACE", RED
    rrect(c, 1076, 20, 180, 32, 16, mix(PANEL_DARK, col, 0.22))
    pulse = 4 + int(2 * np.sin(now * 5)) if col == GREEN else 5
    cv2.circle(c, (1098, 36), pulse, col, -1, AA)
    text_l(c, label, 1114, 42, 0.5, col, 1)


def draw_header(c, S, now):
    glass_panel(c, 0, 0, W, 72, r=0, tint=(30, 25, 20), alpha=0.45, border_alpha=0.25, blur_sigma=14)
    cv2.line(c, (0, 72), (W, 72), mix(PANEL_DARK, TEAL, 0.55), 2, AA)
    cv2.circle(c, (40, 36), 17, TEAL, 2, AA)
    cv2.circle(c, (40, 36), 9, TEAL, -1, AA)
    cv2.circle(c, (40, 36), 4, PANEL_DARK, -1, AA)
    text_l(c, "NEURAL LINK WITHOUT SURGERY", 76, 34, 0.85, TEXT, 2)
    text_l(c, "Eye-gaze communication system for paralysed patients   |   GenHacks 2026 - Healthcare track",
           77, 58, 0.45, MUTED)
    mode = voice_mode()
    text_l(c, "LANGUAGE", 690, 30, 0.42, MUTED)
    text_l(c, lang_label(S.get("lang", "en")), 690, 56, 0.62, TEAL, 2)
    text_l(c, "VOICE", 850, 30, 0.42, MUTED)
    text_l(c, mode or "NONE", 850, 56, 0.55, GREEN if mode == "NATURAL" else (AMBER if mode else RED), 1)
    draw_pill(c, S, now)


def fit_tail(s, scale, thick, maxw):
    t, trimmed = s, False
    while t and text_size(("..." if trimmed else "") + t, scale, thick)[0] > maxw:
        t, trimmed = t[1:], True
    return ("..." if trimmed else "") + t


def fit_head(s, scale, thick, maxw):
    if text_size(s, scale, thick)[0] <= maxw:
        return s
    while s and text_size(s + "...", scale, thick)[0] > maxw:
        s = s[:-1]
    return s + "..."


def draw_message(c, S, now):
    x, y, w, h = 24, 88, 928, 80
    alert = now < S["alert_until"]
    if alert:
        k = 0.55 + 0.3 * np.sin(now * 10)
        rrect(c, x, y, w, h, 18, mix(PANEL, RED, k))
        text_c(c, "EMERGENCY ALERT ACTIVATED", x + w / 2, y + h / 2, 1.1, TEXT, 2)
        return
    card(c, x, y, w, h)
    rrect(c, x, y, 8, h, 4, TEAL)
    rtl = LANGUAGES[S.get("lang", "en")].get("rtl", False)
    count = f"{len(S['message'])}/{MAX_LEN}"
    if rtl:
        text_r(c, "MESSAGE", x + w - 28, y + 24, 0.45, MUTED)
        text_l(c, count, x + 28, y + 24, 0.45, MUTED)
    else:
        text_l(c, "MESSAGE", x + 28, y + 24, 0.45, MUTED)
        text_r(c, count, x + w - 18, y + 24, 0.45, MUTED)
    xr = x + w - (210 if voice["state"] != "idle" else 28)       # right edge for right-to-left text
    if S["message"]:
        caret = "|" if int(now * 2) % 2 == 0 else ""
        maxw = 700 if voice["state"] != "idle" else 860
        t = fit_tail(S["message"], 1.0, 2, maxw) + caret
        text_r(c, t, xr, y + 62, 1.0, TEXT, 2) if rtl else text_l(c, t, x + 28, y + 62, 1.0, TEXT, 2)
    else:
        t = LANGUAGES[S.get("lang", "en")]["ui"]["hint"]
        text_r(c, t, xr, y + 62, 0.8, MUTED) if rtl else text_l(c, t, x + 28, y + 62, 0.8, MUTED)
    if voice["state"] == "speaking":
        text_r(c, "SPEAKING", x + w - 18, y + 62, 0.6, GREEN, 1)
        for k in range(5):
            hh = 8 + int(16 * abs(np.sin(now * 9 + k * 1.3)))
            rrect(c, x + w - 185 + k * 10, y + 56 - hh // 2, 5, hh, 2, GREEN)
    elif voice["state"] == "error":
        text_r(c, "NO VOICE ENGINE - see terminal", x + w - 18, y + 24, 0.5, RED, 1)


def draw_key(c, i, S, now, keys=KEYS):
    b = keys[i]
    x, y, w, h = b["rect"]
    acc, kind = b["accent"], b["kind"]
    active = (S["hover"] == i)
    p = min(S["progress"], 1.0) if active else 0.0
    big = kind.startswith("lang:") and h > 100
    chosen = kind.startswith("lang:") and kind[5:] == S.get("lang")

    tint = (255, 255, 255)
    alpha = 0.13
    border_alpha = 0.28

    if b.get("alert"):
        tint, alpha = RED, 0.22
    elif kind in ("speak", "start"):
        tint, alpha = GREEN, 0.26
    elif kind in ("phrase", "delete", "clear", "mode", "lang", "calibrate", "languages", "back"):
        tint = mix((255, 255, 255), acc, 0.35)
        alpha = 0.18
    elif chosen:
        tint, alpha, border_alpha = TEAL, 0.30, 0.65

    if active:
        tint = mix(tint, acc, 0.65 + 0.35 * p)
        alpha = 0.25 + 0.24 * p
        border_alpha = 0.85

    glass_panel(c, x, y, w, h, r=14, tint=tint, alpha=alpha, border_alpha=border_alpha, blur_sigma=11)

    label = b["label"]
    if kind == "languages":
        label = "LANGUAGE:  " + lang_label(S.get("lang", "en"))
    elif not label.isascii() and not font_ok(script_of(label)):
        label = b.get("alt", _ascii(label))
    scale = {"letter": 1.0, "phrase": 0.62}.get(kind, 1.1 if big else 0.8)
    while scale > 0.3 and text_size(label, scale, 2)[0] > w - 18:
        scale *= 0.92
    dy = -8 if kind == "phrase" else (-14 if big else -4)

    text_c(c, label, x + w / 2 + 1, y + h / 2 + dy + 2, scale, (12, 10, 8), 2)
    text_c(c, label, x + w / 2, y + h / 2 + dy, scale, TEXT, 2)

    if big:
        text_c(c, b["alt"], x + w / 2, y + h * 0.74, 0.5, MUTED)
    if chosen and not active:
        rrect_outline(c, x, y, w, h, 14, TEAL, 2)

    bar_y, bar_w = y + h - 14, w - 28
    if active:
        rrect_outline(c, x, y, w, h, 14, acc, 3)
        rrect(c, x + 14, bar_y, bar_w, 5, 2, (25, 20, 18))
        if p > 0.03:
            rrect(c, x + 14, bar_y, max(6, int(bar_w * p)), 5, 2, acc)
    elif kind == "phrase":
        rrect(c, x + w // 2 - 14, bar_y, 28, 4, 2, acc)

    fl = S["flash"]
    if fl and fl[0] == i:
        a = 1 - (now - fl[1]) / 0.5
        if a > 0:
            rrect_outline(c, x - 3, y - 3, w + 6, h + 6, 16, mix(tint, TEXT, a), 4)


def draw_side(c, S, now):
    x, w = 976, 280
    # --- camera card
    card(c, x, 88, w, 184, "EYE TRACKER")
    if S["preview"] is not None:
        c[116:264, x + 8:x + 8 + 264] = S["preview"]
    else:
        rrect(c, x + 8, 116, 264, 148, 8, PANEL_DARK)
    rrect_outline(c, x + 8, 116, 264, 148, 8, mix(PANEL, TEAL, 0.5), 1)
    # --- status card
    y = 284
    card(c, x, y, w, 170, "SYSTEM STATUS")
    rows = [("Tracking", "FACE LOCKED" if S["face_ok"] else "NO FACE", GREEN if S["face_ok"] else RED),
            ("Input", "MOUSE TEST" if S["mouse_mode"] else "EYE GAZE", AMBER if S["mouse_mode"] else TEAL),
            ("Calibration", "DONE" if cal["cx"] is not None else "DEFAULT [C]",
             GREEN if cal["cx"] is not None else AMBER),
            ("Dwell time", f"{S['dwell']:.1f} s", TEXT),
            ("Blink", "", TEXT),
            ("Speed", f"{S['fps']:.0f} FPS", TEXT)]
    for k, (lab, val, col) in enumerate(rows):
        yy = y + 52 + k * 22
        text_l(c, lab, x + 16, yy, 0.5, MUTED)
        if lab == "Blink":
            bx = x + w - 16 - 110
            rrect(c, bx, yy - 9, 110, 8, 4, PANEL_DARK)
            fill = int(110 * min(1.0, S["blink"]))
            if fill > 4:
                rrect(c, bx, yy - 9, fill, 8, 4, AMBER if S["blink"] > BLINK_ON else TEAL)
        else:
            text_r(c, val, x + w - 16, yy, 0.5, col)
    # --- emergency card
    y = 464
    card(c, x, y, w, 88, "EMERGENCY BLINK")
        # --- emergency card
    y = 464
    card(c, x, y, w, 88, "EMERGENCY BLINK")
    sos_active = (time.time() - sos_status["sent_at"]) < 6.0
    sub_txt = sos_status["msg"] if sos_active else f"Close both eyes for {BLINK_HOLD:.1f} s"
    text_l(c, sub_txt, x + 16, y + 46, 0.46 if sos_active else 0.5, AMBER if sos_active else TEXT)

    rrect(c, x + 16, y + 62, w - 32, 10, 5, PANEL_DARK)
    pr = min(1.0, S["blink_hold"] / BLINK_HOLD)
    if pr > 0.02:
        rrect(c, x + 16, y + 62, max(8, int((w - 32) * pr)), 10, 5, RED)
    # --- history card
    y = 562
    card(c, x, y, w, 134, "SPOKEN HISTORY")
    if not S["history"]:
        text_l(c, "Nothing spoken yet", x + 16, y + 52, 0.5, MUTED)
    for k, line in enumerate(list(S["history"])[:4]):
        text_l(c, fit_head(line, 0.5, 1, 248), x + 16, y + 52 + k * 22, 0.5, TEXT if k == 0 else MUTED)


def draw_cursor(c, g, progress):
    px, py = int(g[0]), int(g[1])
    r = 60
    x0, y0, x1, y1 = max(px - r, 0), max(py - r, 0), min(px + r, W), min(py + r, H)
    roi = c[y0:y1, x0:x1]
    glow = roi.copy()
    cv2.circle(glow, (px - x0, py - y0), 44, TEAL, -1, AA)
    cv2.addWeighted(glow, 0.22, roi, 0.78, 0, roi)
    cv2.circle(c, (px, py), 22, TEAL, 2, AA)
    cv2.circle(c, (px, py), 6, TEXT, -1, AA)
    if progress > 0:
        cv2.ellipse(c, (px, py), (34, 34), -90, 0, 360 * min(progress, 1.0), AMBER, 5, AA)


def draw_ui(S, now):
    c = APP_BG.copy()
    draw_header(c, S, now)
    draw_message(c, S, now)
    for i in range(len(KEYS)):
        draw_key(c, i, S, now)
    draw_side(c, S, now)
    cv2.line(c, (24, 646), (952, 646), mix(BG_BOT, MUTED, 0.3), 1, AA)
    text_l(c, "C calibrate   M mouse   T voice test   1-0 language   F fullscreen   + / -  dwell   Q quit", 24, 672, 0.5, MUTED)
    if cal["cx"] is None and int(now * 1.5) % 2 == 0:
        text_l(c, "Press C to calibrate for best accuracy", 24, 700, 0.55, AMBER)
    else:
        text_l(c, "Hold both eyes closed to trigger an emergency alert", 24, 700, 0.55, mix(RED, TEXT, 0.2))
    if S["gaze"]:
        draw_cursor(c, S["gaze"], S["progress"])
    return c


def draw_system_check(c, S, now):
    x, y, w, h = 932, 72, 324, 170
    ov = c.copy()
    rrect(ov, x, y, w, h, 16, PANEL_DARK)
    cv2.addWeighted(ov, 0.82, c, 0.18, 0, c)
    rrect_outline(c, x, y, w, h, 16, mix(PANEL_DARK, TEAL, 0.5), 1)
    code = S.get("lang", "en")
    mode = voice_mode()
    voice_ok = bool(mode) and voice["state"] != "error"
    cam_ok = S["fps"] > 3
    cal_ok = cal["cx"] is not None
    lang_ok = font_ok(LANGUAGES[code]["script"])
    checks = [
        ("Camera", "ONLINE" if cam_ok else "NO SIGNAL", GREEN if cam_ok else RED, cam_ok),
        ("Face tracking", "LOCKED" if S["face_ok"] else "NO FACE", GREEN if S["face_ok"] else RED, S["face_ok"]),
        ("Calibration", "DONE" if cal_ok else "PRESS C", GREEN if cal_ok else AMBER, cal_ok),
        ("Voice", mode if voice_ok else "NOT FOUND",
         (GREEN if mode == "NATURAL" else AMBER) if voice_ok else RED, voice_ok),
        ("Language", LANGUAGES[code]["name"] if lang_ok else "NO FONT", GREEN if lang_ok else RED, lang_ok),
    ]
    n_ok = sum(1 for chk in checks if chk[3])
    all_ok = n_ok == len(checks)
    text_l(c, "SYSTEM CHECK", x + 16, y + 26, 0.5, MUTED)
    text_r(c, "ALL SYSTEMS READY" if all_ok else f"{n_ok} / {len(checks)} READY",
           x + w - 16, y + 26, 0.45, GREEN if all_ok else AMBER)
    for k, (lab, val, col, _) in enumerate(checks):
        yy = y + 56 + k * 24
        cv2.circle(c, (x + 22, yy - 5), 5, col, -1, AA)
        text_l(c, lab, x + 38, yy, 0.5, TEXT)
        text_r(c, val, x + w - 16, yy, 0.5, col)


def draw_home(S, now):
    c = HOME_BG.copy()
    if S["mouse_mode"]:
        label, col = "MOUSE TEST", AMBER
    elif S["face_ok"]:
        label, col = "LIVE TRACKING", GREEN
    else:
        label, col = "NO FACE", RED
    rrect(c, 1076, 20, 180, 32, 16, mix(PANEL_DARK, col, 0.22))
    cv2.circle(c, (1098, 36), 5, col, -1, AA)
    text_l(c, label, 1114, 42, 0.5, col, 1)
    draw_system_check(c, S, now)
    px, py = int(PUPIL[0] * W), int(PUPIL[1] * H)
    r = 96 + int(5 * np.sin(now * 2))
    cv2.circle(c, (px, py), r, TEAL, 1, AA)
    for k in range(4):
        cv2.ellipse(c, (px, py), (r + 14, r + 14), now * 40, k * 90 + 10, k * 90 + 50, TEAL, 2, AA)
    locked = S["face_ok"] or S["mouse_mode"]
    text_c(c, "IRIS LOCKED" if locked else "SEARCHING FOR FACE", px, py + r + 38, 0.45,
           TEAL if locked else AMBER)
    text_l(c, "GENHACKS 2026   |   HEALTHCARE TRACK", 74, 168, 0.5, TEAL)
    for n, (line, lc) in enumerate((("NEURAL LINK", TEXT), ("WITHOUT", TEXT), ("SURGERY", TEAL))):
        y = 245 + n * 66
        text_l(c, line, 75, y + 3, 1.7, SHADOW, 3)
        text_l(c, line, 72, y, 1.7, lc, 3)
    cv2.line(c, (74, 405), (154, 405), TEAL, 4, AA)
    text_l(c, "Speak with your eyes.", 72, 448, 0.95, TEXT, 1)
    text_l(c, "Communication for paralysed patients - only a webcam.", 72, 482, 0.55, MUTED)
    for i in range(len(HOME_KEYS)):
        draw_key(c, i, S, now, HOME_KEYS)
    text_l(c, "Look at START and hold your gaze    |    SPACE start    C calibrate    1-0 language    Q quit",
           72, 708, 0.5, MUTED)
    if S["gaze"]:
        draw_cursor(c, S["gaze"], S["progress"])
    return c


def draw_languages(S, now):
    c = APP_BG.copy()
    draw_pill(c, S, now)
    text_l(c, "SELECT LANGUAGE", 28, 78, 1.2, TEXT, 2)
    text_l(c, "Look at a language and hold your gaze    |    keys 1-9 and 0 also work    |    S = Swahili", 28, 112, 0.5, MUTED)
    for i in range(len(LANG_KEYS)):
        draw_key(c, i, S, now, LANG_KEYS)
    text_l(c, "Natural neural voice when online, offline voice otherwise", 360, 596, 0.5, MUTED)
    if S["gaze"]:
        draw_cursor(c, S["gaze"], S["progress"])
    return c


def draw_calibration(S, idx, t, now):
    c = APP_BG.copy()
    text_c(c, "CALIBRATION", W / 2, 80, 1.3, TEXT, 2)
    text_c(c, "Keep your head still and follow the dot with your eyes only", W / 2, 130, 0.7, MUTED)
    text_c(c, f"Point {idx + 1} of {len(CAL_POINTS)}", W / 2, 168, 0.6, TEAL)
    px, py = int(CAL_POINTS[idx][0] * W), int(CAL_POINTS[idx][1] * H)
    pulse = 18 + int(6 * np.sin(now * 6))
    cv2.circle(c, (px, py), pulse + 16, mix(BG_BOT, TEAL, 0.28), -1, AA)
    cv2.circle(c, (px, py), pulse, TEAL, -1, AA)
    cv2.circle(c, (px, py), 5, PANEL_DARK, -1, AA)
    cv2.ellipse(c, (px, py), (pulse + 24, pulse + 24), -90, 0, 360 * min(t / CAL_TIME, 1), AMBER, 4, AA)
    if S["preview"] is not None:
        c[H - 168:H - 20, W - 288:W - 24] = S["preview"]
        rrect_outline(c, W - 288, H - 168, 264, 148, 8, mix(PANEL, TEAL, 0.5), 1)
    text_l(c, "ESC cancel", 24, H - 24, 0.5, MUTED)
    return c


# ===================================================================== main
mouse_pos = (W // 2, H // 2)


def on_mouse(event, x, y, flags, param):
    global mouse_pos
    mouse_pos = (x, y)


def pick(gaze, prev, keys=KEYS):
    """Key under the gaze point; sticky on the previous key to stop flicker."""
    def inside(rect, m):
        x, y, w, h = rect
        return x - m <= gaze[0] <= x + w + m and y - m <= gaze[1] <= y + h + m
    if prev is not None and inside(keys[prev]["rect"], 22):
        return prev
    for i, b in enumerate(keys):
        if inside(b["rect"], 0):
            return i
    return None


def set_language(S, code):
    S["lang"] = code
    ACTIVE["code"] = code
    S["kbmode"] = "letters" if LANGUAGES[code]["letters"] else "phrases"
    KEYS[:] = build_keys(code, S["kbmode"])
    S["message"], S["stack"], S["hover"] = "", [], None
    prefetch(code)
    print(f"Language: {LANGUAGES[code]['name']}")


def _append(S, chunk):
    if len(S["message"]) + len(chunk) <= MAX_LEN:
        S["message"] += chunk
        S["stack"].append(len(chunk))


def activate(b, S):
    k = b["kind"]
    if k == "start":
        S["screen"] = "keyboard"
        return
    if k == "calibrate":
        S["want_cal"] = True
        return
    if k in ("languages", "lang"):                         # open the language screen
        S["back"] = "home" if k == "languages" else "keyboard"
        S["screen"] = "language"
        return
    if k == "back":
        S["screen"] = S["back"]
        return
    if k.startswith("lang:"):
        set_language(S, k[5:])
        S["screen"] = S["back"]
        return
    if k == "mode":                                        # letters <-> phrases
        S["kbmode"] = "phrases" if S["kbmode"] == "letters" else "letters"
        KEYS[:] = build_keys(S["lang"], S["kbmode"])
        S["hover"] = None
        return
    if k == "phrase":
        _append(S, b["text"] + " ")
    elif k == "letter":
        _append(S, b["label"])
    elif k == "space":
        _append(S, " ")
    elif k == "delete":
        n = S["stack"].pop() if S["stack"] else 0          # removes one letter or one whole phrase
        S["message"] = S["message"][:len(S["message"]) - n]
    elif k == "clear":
        S["message"], S["stack"] = "", []
    elif k == "speak":
        text = polish_sentence(S["message"], S["lang"])
        if text:
            speak(text)
            S["history"].appendleft(text)
            S["message"], S["stack"] = "", []
    elif k == "repeat" and S["history"]:
        speak(S["history"][0])


def make_preview(frame):
    fh, fw = frame.shape[:2]
    ch = min(fh, int(fw * 9 / 16))
    y0 = (fh - ch) // 2
    return cv2.resize(frame[y0:y0 + ch], (264, 148))


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Missing {MODEL_PATH}. Download it from:\n{MODEL_URL}")
        return
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5, output_face_blendshapes=True)
    landmarker = vision.FaceLandmarker.create_from_options(options)

    is_file = isinstance(SOURCE, str)
    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened() and not is_file and os.path.exists("video.mp4"):
        print("Camera not found - using video.mp4 instead")
        cap, is_file = cv2.VideoCapture("video.mp4"), True
    if not cap.isOpened():
        print("Cannot open video source:", SOURCE)
        return
    if not is_file:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, W, H)
    cv2.setMouseCallback(WIN, on_mouse)

    S = {"message": "", "hover": None, "progress": 0.0, "flash": None, "gaze": None,
         "face_ok": False, "mouse_mode": False, "dwell": DWELL_DEFAULT, "blink": 0.0,
         "blink_hold": 0.0, "fps": 0.0, "history": collections.deque(maxlen=4),
         "alert_until": 0.0, "preview": None, "screen": "home", "want_cal": False,
         "lang": "en", "stack": [], "kbmode": "letters", "back": "home"}
    font_report()
    prefetch("en")
    t0, last_ts, last_frame = time.monotonic(), -1, time.time()
    last_seen, hover_start, lock_until, alert_cooldown = 0.0, 0.0, 0.0, 0.0
    blink_since = None
    fullscreen = False
    cal_idx, cal_start, cal_data = -1, 0.0, []

    while True:
        ok, frame = cap.read()
        if not ok:
            if is_file:                       # loop test videos
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            print("Failed to access the camera.")
            break
        frame = cv2.flip(frame, 1)
        now = time.time()
        S["fps"] = 0.9 * S["fps"] + 0.1 / max(now - last_frame, 1e-3)
        last_frame = now

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = max(int((time.monotonic() - t0) * 1000), last_ts + 1)
        last_ts = ts
        results = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

        face = bool(results.face_landmarks)
        raw, blink = None, 0.0
        if face:
            lm = results.face_landmarks[0]
            raw = raw_gaze(lm)
            blink = get_blink(results)
            fh, fw = frame.shape[:2]
            for e in EYES:
                p = (int(lm[e["iris"]].x * fw), int(lm[e["iris"]].y * fh))
                cv2.circle(frame, p, 9, (191, 212, 45), 2, AA)
                cv2.circle(frame, p, 2, (255, 255, 255), -1, AA)
        S["face_ok"], S["blink"] = face, blink
        S["preview"] = make_preview(frame)

        # ------------------------------------------------ calibration screen
        if cal_idx >= 0:
            t = now - cal_start
            if raw and blink < BLINK_FREEZE and t > CAL_SKIP:
                cal_data[cal_idx].append(raw)
            cv2.imshow(WIN, draw_calibration(S, cal_idx, t, now))
            if t > CAL_TIME:
                cal_idx += 1
                cal_start = now
                if cal_idx >= len(CAL_POINTS):
                    finish_calibration(cal_data)
                    cal_idx = -1
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                cal_idx = -1
            elif key == ord("q"):
                break
            continue

        # ------------------------------------------------ blink / emergency
        if face and blink > BLINK_ON:
            blink_since = blink_since or now
        else:
            blink_since = None
        S["blink_hold"] = (now - blink_since) if blink_since else 0.0
        if S["blink_hold"] >= BLINK_HOLD and now > alert_cooldown:
          speak(LANGUAGES[ACTIVE["code"]]["emergency"])
          send_caregiver_sos("1.5s Emergency Eye Blink", S["message"])
          S["history"].appendleft("EMERGENCY ALERT")
          S["alert_until"], alert_cooldown = now + 5.0, now + 8.0

        # ------------------------------------------------ gaze point
        if S["mouse_mode"]:
            S["gaze"] = mouse_pos
        elif raw:
            if blink < BLINK_FREEZE:          # freeze the cursor during blinks
                g = to_screen(*raw)
                old = S["gaze"]
                S["gaze"] = g if old is None else (old[0] + (g[0] - old[0]) * SMOOTH,
                                                   old[1] + (g[1] - old[1]) * SMOOTH)
        else:
            S["gaze"] = None

        # ------------------------------------------------ dwell selection
        keys = {"home": HOME_KEYS, "language": LANG_KEYS}.get(S["screen"], KEYS)
        cur = pick(S["gaze"], S["hover"], keys) if S["gaze"] else None
        if cur is not None:
            last_seen = now
            if cur != S["hover"]:
                S["hover"], hover_start = cur, now
        elif now - last_seen > GRACE:
            S["hover"] = None

        S["progress"] = 0.0
        if S["hover"] is not None:
            if now < lock_until or S["blink_hold"] > 0.8:
                hover_start = now
            else:
                S["progress"] = (now - hover_start) / S["dwell"]
        if S["progress"] >= 1.0:
            before = S["screen"]
            pressed, kind = S["hover"], keys[S["hover"]]["kind"]
            if keys[pressed].get("alert"):
             send_caregiver_sos(f"Patient selected {keys[pressed]['label']}", S["message"])

            activate(keys[pressed], S)
            S["flash"] = None if (kind.startswith("lang") or kind == "mode") else (pressed, now)
            if S["screen"] != before:
                S["flash"], S["hover"] = None, None
            lock_until, hover_start, S["progress"] = now + COOLDOWN, now, 0.0

        # ------------------------------------------------ render
        screen = S["screen"]
        cv2.imshow(WIN, draw_home(S, now) if screen == "home" else
                   draw_languages(S, now) if screen == "language" else draw_ui(S, now))
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        elif key == ord("m"):
            S["mouse_mode"] = not S["mouse_mode"]
        elif key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        elif key in (ord("+"), ord("=")):
            S["dwell"] = min(3.0, round(S["dwell"] + 0.1, 1))
        elif key == ord("-"):
            S["dwell"] = max(0.6, round(S["dwell"] - 0.1, 1))
        elif key == ord("t"):
            speak(LANGUAGES[ACTIVE["code"]]["test"])
        elif key in (32, 13) and S["screen"] == "home":
            S["screen"], S["hover"] = "keyboard", None
        elif chr(key) in "1234567890":
            set_language(S, LANG_ORDER[(int(chr(key)) - 1) % 10])
        elif key == ord("s"):
            set_language(S, "sw")
        elif key == ord("h"):
            S["screen"], S["hover"] = "home", None
        elif key == ord("c"):
            S["want_cal"] = True
        if S["want_cal"]:
            S["want_cal"], S["mouse_mode"] = False, False
            cal_idx, cal_start = 0, time.time()
            cal_data = [[] for _ in CAL_POINTS]

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
