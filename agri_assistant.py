"""
Built-in Offline Agronomy AI Assistant ("AgriBot")
Provides conversational diagnosis explanations, symptom search, differential guidance,
and multilingual responses (en, hi, bn, es, fr, ta, te, mr) without external API keys.
"""

import math
import re
from collections import Counter

SUPPORTED_LANGUAGES = ("en", "hi", "bn", "es", "fr", "ta", "te", "mr")

# Multilingual aliases for crops and common agronomy keywords -> canonical English tokens
MULTILINGUAL_ALIASES = {
    # Hindi / Roman Hindi
    "आम": "mango", "aam": "mango", "धान": "rice", "dhan": "rice", "chawal": "rice",
    "गेहूं": "wheat", "गेहूँ": "wheat", "gehun": "wheat", "कपास": "cotton", "kapas": "cotton",
    "केला": "banana", "kela": "banana", "टमाटर": "tomato", "tamatar": "tomato",
    "आलू": "potato", "aloo": "potato", "सेब": "apple", "seb": "apple",
    "मक्का": "corn", "makka": "corn", "अंगूर": "grape", "angoor": "grape",
    "मिर्च": "chili", "mirch": "chili", "गन्ना": "sugarcane", "ganna": "sugarcane",
    "प्याज": "onion", "pyaz": "onion", "सरसों": "mustard", "चाय": "tea",
    "इलाज": "treatment", "दवा": "treatment", "बचाव": "prevention", "लक्षण": "symptoms",
    "रोग": "disease", "पत्ती": "leaf", "पीला": "yellow", "धब्बा": "spot", "सफेद": "white",
    # Bengali
    "আম": "mango", "ধান": "rice", "গম": "wheat", "তুলা": "cotton", "কলা": "banana",
    "টমেটো": "tomato", "আলু": "potato", "আপেল": "apple", "ভুট্টা": "corn",
    "আঙ্গুর": "grape", "লঙ্কা": "chili", "মরিচ": "chili", "আখ": "sugarcane",
    "পেঁয়াজ": "onion", "সরিষা": "mustard", "চা": "tea", "চিকিৎসা": "treatment",
    "প্রতিরোধ": "prevention", "লক্ষণ": "symptoms", "পাতা": "leaf", "হলুদ": "yellow", "দাগ": "spot",
    # Spanish
    "mango": "mango", "arroz": "rice", "trigo": "wheat", "algodon": "cotton", "algodón": "cotton",
    "platano": "banana", "plátano": "banana", "banano": "banana", "tomate": "tomato",
    "papa": "potato", "patata": "potato", "manzana": "apple", "maiz": "corn", "maíz": "corn",
    "uva": "grape", "tratamiento": "treatment", "prevencion": "prevention", "síntomas": "symptoms",
    "sintomas": "symptoms", "hoja": "leaf", "amarillo": "yellow", "mancha": "spot",
    # French
    "mangue": "mango", "riz": "rice", "blé": "wheat", "ble": "wheat", "coton": "cotton",
    "banane": "banana", "pomme": "apple", "maïs": "corn", "raisin": "grape",
    "traitement": "treatment", "prévention": "prevention", "symptômes": "symptoms",
    "feuille": "leaf", "jaune": "yellow", "tache": "spot",
    # Tamil
    "மா": "mango", "நெல்": "rice", "கோதுமை": "wheat", "பருத்தி": "cotton", "வாழை": "banana",
    "தக்காளி": "tomato", "உருளைக்கிழங்கு": "potato", "சிகிச்சை": "treatment", "அறிகுறி": "symptoms",
    # Telugu
    "మామిడి": "mango", "వరి": "rice", "గోధుమ": "wheat", "పత్తి": "cotton", "అరటి": "banana",
    "టమాటా": "tomato", "బంగాళాదుంప": "potato", "చికిత్స": "treatment", "లక్షణాలు": "symptoms",
    # Marathi
    "आंबा": "mango", "भात": "rice", "गहू": "wheat", "कापूस": "cotton", "केळी": "banana",
    "टोमॅटो": "tomato", "बटाटा": "potato", "उपचार": "treatment", "लक्षणे": "symptoms",
}

UI_PHRASES = {
    "en": {
        "greeting": "Hello! I am AgriBot, your offline crop health assistant. Upload or scan a leaf—or ask me about symptoms, organic sprays, prevention, or any of the 80 crop conditions in our database.",
        "diagnosis_header": "Diagnosis Overview",
        "cause_header": "Causal Agent & Spread",
        "treatment_header": "Recommended Treatment",
        "organic_header": "Organic & Safe Management",
        "prevention_header": "Prevention Plan",
        "symptoms_header": "Key Symptoms",
        "urgency_header": "Urgency & Spread Risk",
        "compare_header": "Look-alike Comparison",
        "confidence_header": "Why This Prediction & Confidence",
        "crops_header": "Supported Crops & Database",
        "no_context": "No leaf scan is active right now, so here is what I found in our 80-disease agronomy database:",
        "not_found": "I could not find an exact match in the database. Try naming the crop (for example: Tomato, Rice, Wheat, Mango, Cotton, Banana, Potato) and a symptom like yellow spots, white powder, rust, or curl.",
        "suggestions": ["What is the best treatment?", "Organic options?", "How to prevent spread?", "Compare look-alikes"],
        "confidence_note": "Model confidence is {pct}% ({level}).{uncertain_hint}",
        "uncertain_txt": " Because this is borderline, compare leaf undersides and try a clearer photo or select the plant type manually.",
        "healthy_txt": "Your scanned leaf looks healthy! No chemical treatment is needed—focus on balanced nutrition, airflow, and regular scouting.",
        "urgency_labels": {"High": "High (Act within 24-48h)", "Medium": "Medium (Treat promptly)", "Low": "Low (Monitor closely)", "None": "Healthy (Routine care)"},
    },
    "hi": {
        "greeting": "नमस्ते! मैं AgriBot हूँ, आपका ऑफलाइन फसल स्वास्थ्य सहायक। पत्ती की फोटो स्कैन करें या लक्षण, जैविक उपचार, रोकथाम, या डेटाबेस के 80 रोगों के बारे में पूछें।",
        "diagnosis_header": "रोग निदान सारांश",
        "cause_header": "रोगकारक और फैलाव",
        "treatment_header": "सुझाया गया उपचार",
        "organic_header": "जैविक और सुरक्षित प्रबंधन",
        "prevention_header": "रोकथाम के उपाय",
        "symptoms_header": "मुख्य लक्षण",
        "urgency_header": "तात्कालिकता और जोखिम",
        "compare_header": "मिलते-जुलते रोगों से तुलना",
        "confidence_header": "मॉडल का विश्वास और कारण",
        "crops_header": "समर्थित फसलें और डेटाबेस",
        "no_context": "अभी कोई स्कैन सक्रिय नहीं है। हमारे 80-रोग कृषि डेटाबेस से मिली जानकारी यहाँ है:",
        "not_found": "सटीक मिलान नहीं मिला। कृपया फसल का नाम (जैसे टमाटर, धान, गेहूँ, आम, कपास, केला) और लक्षण लिखें।",
        "suggestions": ["सबसे अच्छा इलाज क्या है?", "जैविक उपाय बताएं", "फैलने से कैसे रोकें?", "मिलते-जुलते रोग दिखाएं"],
        "confidence_note": "मॉडल का विश्वास {pct}% ({level}) है।{uncertain_hint}",
        "uncertain_txt": " विश्वास कम होने के कारण साफ रोशनी में नज़दीकी फोटो लें या ऊपर फसल का नाम चुनें।",
        "healthy_txt": "आपकी पत्ती स्वस्थ दिखती है! किसी रासायनिक छिड़काव की आवश्यकता नहीं है—संतुलित पोषण और नियमित निगरानी जारी रखें।",
        "urgency_labels": {"High": "उच्च (24-48 घंटे में कार्रवाई करें)", "Medium": "मध्यम (जल्द उपचार करें)", "Low": "कम (निगरानी रखें)", "None": "स्वस्थ (नियमित देखभाल)"},
    },
    "bn": {
        "greeting": "নমস্কার! আমি AgriBot, আপনার অফলাইন ফসল স্বাস্থ্য সহায়ক। পাতার ছবি স্ক্যান করুন অথবা লক্ষণ, জৈব চিকিৎসা, প্রতিরোধ বা ডেটাবেসের ৮০টি রোগ সম্পর্কে জিজ্ঞাসা করুন।",
        "diagnosis_header": "রোগ নির্ণয় সারাংশ",
        "cause_header": "রোগের কারণ ও বিস্তার",
        "treatment_header": "প্রস্তাবিত চিকিৎসা",
        "organic_header": "জৈব ও নিরাপদ ব্যবস্থাপনা",
        "prevention_header": "প্রতিরোধের উপায়",
        "symptoms_header": "প্রধান লক্ষণসমূহ",
        "urgency_header": "জরুরি মাত্রা ও ঝুঁকি",
        "compare_header": "সাদৃশ্যপূর্ণ রোগের তুলনা",
        "confidence_header": "মডেলের আত্মবিশ্বাস ও কারণ",
        "crops_header": "সমর্থিত ফসল ও ডেটাবেস",
        "no_context": "এখন কোনো স্ক্যান সক্রিয় নেই। আমাদের ৮০-রোগ কৃষি ডেটাবেস থেকে পাওয়া তথ্য নিচে দেওয়া হলো:",
        "not_found": "সঠিক মিল পাওয়া যায়নি। অনুগ্রহ করে ফসলের নাম (যেমন টমেটো, ধান, গম, আম, তুলা, কলা) এবং লক্ষণ লিখুন।",
        "suggestions": ["সেরা চিকিৎসা কী?", "জৈব উপায় কী?", "ছড়ানো কীভাবে থামাব?", "কাছাকাছি রোগ তুলনা করুন"],
        "confidence_note": "মডেলের আত্মবিশ্বাস {pct}% ({level})।{uncertain_hint}",
        "uncertain_txt": " নিশ্চিততা কম হওয়ায় পরিষ্কার আলোতে কাছ থেকে ছবি তুলুন অথবা ফসলের নাম নির্বাচন করুন।",
        "healthy_txt": "আপনার পাতাটি সুস্থ দেখাচ্ছে! কোনো রাসায়নিক স্প্রে প্রয়োজন নেই—সুষম সার ও নিয়মিত পর্যবেক্ষণ চালিয়ে যান।",
        "urgency_labels": {"High": "উচ্চ (২৪-৪৮ ঘণ্টার মধ্যে ব্যবস্থা নিন)", "Medium": "মাঝারি (দ্রুত চিকিৎসা করুন)", "Low": "কম (পর্যবেক্ষণ করুন)", "None": "সুস্থ (নিয়মিত যত্ন)"},
    },
    "es": {
        "greeting": "¡Hola! Soy AgriBot, tu asistente agrícola sin conexión. Sube o escanea una hoja, o pregúntame sobre síntomas, control orgánico, prevención o cualquiera de las 80 enfermedades de nuestra base de datos.",
        "diagnosis_header": "Resumen del Diagnóstico",
        "cause_header": "Agente Causal y Propagación",
        "treatment_header": "Tratamiento Recomendado",
        "organic_header": "Manejo Orgánico y Seguro",
        "prevention_header": "Plan de Prevención",
        "symptoms_header": "Síntomas Clave",
        "urgency_header": "Urgencia y Riesgo",
        "compare_header": "Comparación con Similares",
        "confidence_header": "Confianza del Modelo",
        "crops_header": "Cultivos Soportados y Base de Datos",
        "no_context": "No hay un escaneo activo ahora; esto encontré en nuestra base de 80 enfermedades:",
        "not_found": "No encontré coincidencia exacta. Indica el cultivo (Tomate, Arroz, Trigo, Mango, Algodón, Banana) y un síntoma.",
        "suggestions": ["¿Cuál es el mejor tratamiento?", "¿Opciones orgánicas?", "¿Cómo prevenir el contagio?", "Comparar similares"],
        "confidence_note": "La confianza del modelo es {pct}% ({level}).{uncertain_hint}",
        "uncertain_txt": " Como es dudoso, toma una foto más nítida con luz natural o selecciona el cultivo manualmente.",
        "healthy_txt": "¡Tu hoja se ve sana! No necesita tratamiento químico; mantén nutrición equilibrada, ventilación y monitoreo.",
        "urgency_labels": {"High": "Alta (Actuar en 24-48 h)", "Medium": "Media (Tratar pronto)", "Low": "Baja (Vigilar)", "None": "Sana (Cuidado rutinario)"},
    },
    "fr": {
        "greeting": "Bonjour ! Je suis AgriBot, votre assistant agronome hors ligne. Analysez une feuille ou posez vos questions sur les symptômes, traitements biologiques, la prévention ou nos 80 fiches de maladies.",
        "diagnosis_header": "Résumé du Diagnostic",
        "cause_header": "Agent Causal et Propagation",
        "treatment_header": "Traitement Recommandé",
        "organic_header": "Gestion Biologique et Sûre",
        "prevention_header": "Plan de Prévention",
        "symptoms_header": "Symptômes Clés",
        "urgency_header": "Urgence et Risque",
        "compare_header": "Comparaison des Maladies Proches",
        "confidence_header": "Confiance du Modèle",
        "crops_header": "Cultures Prises en Charge",
        "no_context": "Aucune analyse active ; voici ce que j'ai trouvé dans notre base de 80 maladies :",
        "not_found": "Aucune correspondance exacte. Précisez la culture (Tomate, Riz, Blé, Mangue, Coton, Banane) et le symptôme.",
        "suggestions": ["Quel traitement recommandez-vous ?", "Options biologiques ?", "Comment prévenir ?", "Comparer les maladies proches"],
        "confidence_note": "Confiance du modèle : {pct}% ({level}).{uncertain_hint}",
        "uncertain_txt": " Prenez une photo plus nette à la lumière du jour ou indiquez manuellement la plante.",
        "healthy_txt": "Votre feuille semble saine ! Aucun traitement chimique requis—poursuivez l'entretien normal et la surveillance.",
        "urgency_labels": {"High": "Élevée (Agir sous 24-48 h)", "Medium": "Moyenne (Traiter rapidement)", "Low": "Faible (Surveiller)", "None": "Saine (Entretien courant)"},
    },
    "ta": {
        "greeting": "வணக்கம்! நான் AgriBot, உங்கள் ஆஃப்லைன் பயிர் நல உதவியாளர். இலைப் படத்தைச் சோதிக்கவும் அல்லது அறிகுறிகள், இயற்கை முறைகள், தடுப்பு மற்றும் 80 நோய்கள் பற்றி கேளுங்கள்.",
        "diagnosis_header": "நோய் கண்டறிதல் சுருக்கம்",
        "cause_header": "நோய்க்காரணி மற்றும் பரவல்",
        "treatment_header": "பரிந்துரைக்கப்பட்ட சிகிச்சை",
        "organic_header": "இயற்கை மற்றும் பாதுகாப்பான மேலாண்மை",
        "prevention_header": "தடுப்பு முறைகள்",
        "symptoms_header": "முக்கிய அறிகுறிகள்",
        "urgency_header": "அவசர நிலை மற்றும் ஆபத்து",
        "compare_header": "ஒத்த நோய்களுடன் ஒப்பீடு",
        "confidence_header": "மாதிரி நம்பகத்தன்மை",
        "crops_header": "ஆதரிக்கப்படும் பயிர்கள்",
        "no_context": "தற்போது படம் எதுவும் தேர்ந்தெடுக்கப்படவில்லை. 80-நோய் தரவுத்தளத்தில் கிடைத்த தகவல்:",
        "not_found": "துல்லியமான பொருத்தம் இல்லை. பயிர் பெயரையும் (தக்காளி, நெல், கோதுமை, மா, பருத்தி, வாழை) அறிகுறியையும் குறிப்பிடவும்.",
        "suggestions": ["சிறந்த சிகிச்சை என்ன?", "இயற்கை வழிமுறைகள்?", "பரவுவதை எப்படி தடுப்பது?", "ஒத்த நோய்களை ஒப்பிடு"],
        "confidence_note": "மாதிரி நம்பகத்தன்மை {pct}% ({level}).{uncertain_hint}",
        "uncertain_txt": " தெளிவான வெளிச்சத்தில் அருகில் படம் எடுத்து அல்லது பயிர் பெயரைத் தேர்ந்தெடுத்து மீண்டும் முயற்சிக்கவும்.",
        "healthy_txt": "உங்கள் இலை ஆரோக்கியமாக உள்ளது! இரசாயனத் தெளிப்பு தேவையில்லை—சீரான ஊட்டச்சத்தும் கண்காணிப்பும் தொடரவும்.",
        "urgency_labels": {"High": "அதிகம் (24-48 மணிக்குள் நடவடிக்கை)", "Medium": "நடுத்தரம் (விரைவில் சிகிச்சை)", "Low": "குறைவு (கண்காணிக்கவும்)", "None": "ஆரோக்கியம் (வழக்கமான பராமரிப்பு)"},
    },
    "te": {
        "greeting": "నమస్కారం! నేను AgriBot, మీ ఆఫ్‌లైన్ పంట ఆరోగ్య సహాయకుడిని. ఆకు ఫోటోను స్కాన్ చేయండి లేదా లక్షణాలు, సేంద్రీయ చికిత్స, నివారణ మరియు 80 పంట వ్యాధుల గురించి అడగండి.",
        "diagnosis_header": "వ్యాధి నిర్ధారణ సారాంశం",
        "cause_header": "వ్యాధి కారకం & వ్యాప్తి",
        "treatment_header": "సిఫార్సు చేసిన చికిత్స",
        "organic_header": "సేంద్రీయ & సురక్షిత నియంత్రణ",
        "prevention_header": "నివారణ చర్యలు",
        "symptoms_header": "ప్రధాన లక్షణాలు",
        "urgency_header": "తక్షణ అవసరం & ప్రమాదం",
        "compare_header": "పోలిక ఉన్న వ్యాధులు",
        "confidence_header": "మోడల్ విశ్వసనీయత",
        "crops_header": "సపోర్ట్ చేయబడిన పంటలు",
        "no_context": "ప్రస్తుతం ఆకు స్కాన్ యాక్టివ్‌గా లేదు. మా 80-వ్యాధుల డేటాబేస్ నుండి లభించిన సమాచారం:",
        "not_found": "సరిపోయే వివరాలు కనబడలేదు. దయచేసి పంట పేరు (టమాటా, వరి, గోధుమ, మామిడి, పత్తి, అరటి) మరియు లక్షణాలు రాయండి.",
        "suggestions": ["ఉత్తమ చికిత్స ఏమిటి?", "సేంద్రీయ పద్ధతులు?", "వ్యాప్తి ఎలా ఆపాలి?", "పోలిన వ్యాధులను చూపించు"],
        "confidence_note": "మోడల్ విశ్వసనీయత {pct}% ({level}).{uncertain_hint}",
        "uncertain_txt": " మరింత స్పష్టమైన వెలుతురులో ఫోటో తీసి లేదా పంట పేరు ఎంచుకుని మళ్ళీ ప్రయత్నించండి.",
        "healthy_txt": "మీ ఆకు ఆరోగ్యంగా ఉంది! రసాయన మందులు అవసరం లేదు—సమతుల్య పోషణ మరియు నిరంతర పరిశీలన కొనసాగించండి.",
        "urgency_labels": {"High": "ఎక్కువ (24-48 గంటల్లో చర్య)", "Medium": "మధ్యస్థం (వెంటనే చికిత్స)", "Low": "తక్కువ (గమనించండి)", "None": "ఆరోగ్యంగా ఉంది (సాధారణ సంరక్షణ)"},
    },
    "mr": {
        "greeting": "नमस्कार! मी AgriBot, तुमचा ऑफलाइन पीक आरोग्य मदतनीस आहे. पानाचा फोटो स्कॅन करा किंवा लक्षणे, सेंद्रिय उपाय, प्रतिबंध किंवा डेटाबेसमधील 80 रोगांबद्दल विचारा.",
        "diagnosis_header": "निदान सारांश",
        "cause_header": "रोगकारक व प्रसार",
        "treatment_header": "शिफारस केलेले उपचार",
        "organic_header": "सेंद्रिय व सुरक्षित व्यवस्थापन",
        "prevention_header": "प्रतिबंधात्मक उपाय",
        "symptoms_header": "मुख्य लक्षणे",
        "urgency_header": "तातडी व धोका",
        "compare_header": "समान रोगांशी तुलना",
        "confidence_header": "मॉडेलची अचूकता",
        "crops_header": "समर्थित पिके व डेटाबेस",
        "no_context": "सध्या कोणतेही पान स्कॅन केलेले नाही. आमच्या 80-रोग डेटाबेसमधून मिळालेली माहिती:",
        "not_found": "अचूक जुळणी सापडली नाही. कृपया पिकाचे नाव (टोमॅटो, भात, गहू, आंबा, कापूस, केळी) आणि लक्षणे लिहा.",
        "suggestions": ["सर्वोत्तम उपचार काय?", "सेंद्रिय उपाय सांगा", "प्रसार कसा रोखावा?", "समान रोग दाखवा"],
        "confidence_note": "मॉडेलचा विश्वास {pct}% ({level}) आहे.{uncertain_hint}",
        "uncertain_txt": " स्पष्ट प्रकाशात जवळून फोटो घ्या किंवा वर पिकाचे नाव निवडा.",
        "healthy_txt": "तुमचे पान निरोगी दिसत आहे! रासायनिक फवारणीची गरज नाही—संतुलित खत व नियमित निरीक्षण सुरू ठेवा.",
        "urgency_labels": {"High": "उच्च (24-48 तासांत कृती करा)", "Medium": "मध्यम (लवकर उपचार करा)", "Low": "कमी (निरीक्षण ठेवा)", "None": "निरोगी (नियमित काळजी)"},
    },
}


def _tokenize(text: str):
    if not text:
        return []
    lowered = text.lower()
    # Expand known multilingual tokens to English canonical terms alongside original tokens
    raw_tokens = re.findall(r"[\w\u0900-\u097F\u0980-\u09FF\u0B80-\u0BFF\u0C00-\u0C7F]+", lowered)
    expanded = []
    for tok in raw_tokens:
        expanded.append(tok)
        if tok in MULTILINGUAL_ALIASES:
            expanded.append(MULTILINGUAL_ALIASES[tok])
    return expanded


class AgriAssistant:
    """Offline retrieval + context-aware agronomy assistant."""

    def __init__(self, knowledge_source: dict, trained_crops: list):
        self.knowledge = knowledge_source or {}
        self.trained_crops = sorted(set(trained_crops or []))
        self.docs = {}
        self.idf = {}
        self.rebuild_index(self.knowledge, self.trained_crops)

    def rebuild_index(self, knowledge_source: dict, trained_crops: list = None):
        self.knowledge = knowledge_source or {}
        if trained_crops is not None:
            self.trained_crops = sorted(set(trained_crops))
        self.docs = {}
        df = Counter()
        valid_entries = {
            k: v for k, v in self.knowledge.items()
            if isinstance(v, dict) and not k.startswith("_") and not v.get("_alias_of")
        }
        for key, info in valid_entries.items():
            crop = key.split("___")[0].replace("_", " ") if "___" in key else info.get("crop_type", "")
            parts = [
                key.replace("___", " ").replace("_", " "),
                crop,
                str(info.get("name", "")),
                str(info.get("description", "")),
                str(info.get("causal_agent", "")),
                " ".join(info.get("symptoms", []) or []),
                " ".join(info.get("treatment", []) or []),
                " ".join(info.get("organic_management", []) or []),
                " ".join(info.get("prevention", []) or []),
                " ".join(info.get("differential_clues", []) or []),
            ]
            tokens = _tokenize(" ".join(parts))
            tf = Counter(tokens)
            self.docs[key] = tf
            for term in set(tokens):
                df[term] += 1
        n_docs = max(1, len(self.docs))
        self.idf = {t: math.log((n_docs + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    def search(self, query: str, crop_filter: str = None, top_k: int = 5):
        q_tokens = _tokenize(query)
        if not q_tokens and not crop_filter:
            return []
        q_counts = Counter(q_tokens)
        scored = []
        cf_norm = crop_filter.strip().lower() if crop_filter else None
        for key, tf in self.docs.items():
            info = self.knowledge.get(key, {})
            crop_name = key.split("___")[0].replace("_", " ") if "___" in key else info.get("crop_type", "")
            if cf_norm and cf_norm not in ("all", "") and cf_norm not in crop_name.lower():
                continue
            score = 0.0
            for term, q_cnt in q_counts.items():
                if term in tf:
                    weight = self.idf.get(term, 1.0)
                    # Boost exact crop/name matches
                    if term in (info.get("name", "").lower() + " " + crop_name.lower()):
                        weight *= 2.4
                    score += q_cnt * (1.0 + math.log1p(tf[term])) * weight
            if not q_tokens and cf_norm:
                score = 1.0
            if score > 0:
                scored.append((score, key, info))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

    def _detect_intent(self, message: str, tokens: list) -> str:
        tset = set(tokens)
        low = message.lower()
        if any(w in low for w in ("hello", "hi ", "hey", "namaste", "hola", "bonjour", "வணக்கம்", "నమస్కారం", "नमस्ते", "नमो", "নমস্কার")) or low.strip() in ("hi", "hello", "hey"):
            return "greeting"
        if tset & {"organic", "organically", "natural", "neem", "bio", "biocontrol", "जैविक", "জৈব", "organico", "orgánico", "organique", "biologique", "இயற்கை", "సేంద్రీయ", "सेंद्रिय"}:
            return "organic"
        if tset & {"treat", "treatment", "cure", "spray", "medicine", "fungicide", "control", "remedy", "fix", "इलाज", "उपचार", "दवा", "চিকিৎসা", "tratamiento", "traitement", "சிகிச்சை", "చికిత్స"}:
            return "treatment"
        if tset & {"prevent", "prevention", "avoid", "stop", "future", "रोकथाम", "बचाव", "প্রতিরোধ", "prevencion", "prevención", "prévention", "தடுப்பு", "నివారణ", "प्रतिबंध"}:
            return "prevention"
        if tset & {"symptom", "symptoms", "sign", "signs", "look", "looks", "spot", "spots", "लक्षण", "লক্ষণ", "sintomas", "síntomas", "symptômes", "அறிகுறி", "లక్షణాలు", "लक्षणे"}:
            return "symptoms"
        if tset & {"cause", "causes", "why", "pathogen", "fungus", "bacteria", "virus", "pest", "spread", "कारण", "ফেলাव", "কারণ", "causa", "spread"}:
            return "cause"
        if tset & {"urgent", "urgency", "danger", "serious", "severe", "risk", "safe", "eat", "harvest"}:
            return "urgency"
        if tset & {"compare", "similar", "difference", "different", "other", "confused", "lookalike", "instead", "top"}:
            return "compare"
        if tset & {"confidence", "sure", "accurate", "accuracy", "uncertain", "score", "telemetry", "health"}:
            return "confidence"
        if tset & {"crops", "plants", "supported", "database", "which", "list", "many", "how"} and ("crop" in low or "plant" in low or "disease" in low or "database" in low or "support" in low):
            return "crops"
        return "overview"

    def _format_bullets(self, items, max_items=4):
        clean = [str(x).strip() for x in (items or []) if str(x).strip()]
        return "\n".join(f"- {item}" for item in clean[:max_items])

    def reply(self, message: str, lang: str = "en", context: dict = None) -> dict:
        lang = lang if lang in SUPPORTED_LANGUAGES else "en"
        ph = UI_PHRASES[lang]
        msg = (message or "").strip()
        if not msg:
            return {
                "reply": ph["greeting"],
                "language": lang,
                "intent": "greeting",
                "matched_diseases": [],
                "suggested_followups": ph["suggestions"],
            }

        tokens = _tokenize(msg)
        intent = self._detect_intent(msg, tokens)
        context = context if isinstance(context, dict) else {}

        if intent == "greeting" and len(tokens) <= 3:
            extra = ""
            ctx_cls = context.get("predicted_class")
            if ctx_cls and ctx_cls in self.knowledge:
                cname = self.knowledge[ctx_cls].get("name", ctx_cls)
                extra = f"\n\nActive scan: **{cname}**."
            return {
                "reply": ph["greeting"] + extra,
                "language": lang,
                "intent": "greeting",
                "matched_diseases": [],
                "suggested_followups": ph["suggestions"],
            }

        if intent == "crops":
            all_crops = sorted({
                k.split("___")[0].replace("_", " ")
                for k in self.knowledge
                if "___" in k and not k.startswith("_")
            })
            trained_str = ", ".join(self.trained_crops)
            db_only = [c for c in all_crops if c not in self.trained_crops]
            text = (
                f"**{ph['crops_header']}**\n"
                f"- **CNN Leaf Scanner ({len(self.trained_crops)} crops)**: {trained_str}\n"
                f"- **Extended Reference Database ({len(self.docs)} total disease guides)**: also includes {', '.join(db_only)}\n"
                "- Ask about any crop or symptom (e.g., *Rice blast*, *Wheat yellow rust*, *Mango anthracnose*, *Cotton blight*, or *Tomato early blight*)."
            )
            return {
                "reply": text,
                "language": lang,
                "intent": "crops",
                "matched_diseases": [],
                "suggested_followups": ph["suggestions"],
            }

        # Check whether user query matches a specific disease in DB or refers to current scanned prediction
        ctx_cls = context.get("predicted_class")
        ctx_valid = bool(ctx_cls and ctx_cls in self.knowledge and ctx_cls != "Unknown___Needs_Review")
        search_hits = self.search(msg, top_k=3)

        target_key = None
        target_info = None
        used_context = False

        # If search finds an explicitly named crop/disease that differs from active context, switch to it;
        # otherwise keep answering about the user's active scan.
        if search_hits:
            _top_score, top_key, top_info = search_hits[0]
            ctx_crop = ctx_cls.split("___")[0].lower() if ctx_cls and "___" in ctx_cls else ""
            top_crop = top_key.split("___")[0].lower() if "___" in top_key else ""
            top_title_tokens = set(_tokenize(top_info.get("name", ""))) - {"disease", "leaf", "plant", "healthy"}
            ctx_title_tokens = set(_tokenize(self.knowledge.get(ctx_cls, {}).get("name", ""))) if ctx_valid else set()
            explicit_title_hit = bool((set(tokens) & top_title_tokens) - ctx_title_tokens)
            mentions_other_crop = any(t == top_crop or (len(t) > 3 and t in top_crop) for t in tokens) and (not ctx_crop or ctx_crop not in top_crop)
            if not ctx_valid or mentions_other_crop or explicit_title_hit:
                target_key, target_info = top_key, top_info

        if target_info is None and ctx_valid:
            target_key = ctx_cls
            target_info = self.knowledge[ctx_cls]
            used_context = True

        if target_info is None:
            return {
                "reply": ph["not_found"],
                "language": lang,
                "intent": "not_found",
                "matched_diseases": [],
                "suggested_followups": ph["suggestions"],
            }

        display_name = target_info.get("name", target_key.replace("___", " - ").replace("_", " "))
        is_healthy = "healthy" in target_key.lower()
        urgency_raw = str(target_info.get("urgency", "Medium"))
        urgency_disp = ph["urgency_labels"].get(urgency_raw, urgency_raw)

        lines = []
        if not used_context and not ctx_valid and intent == "overview":
            lines.append(ph["no_context"])

        if is_healthy and intent in ("overview", "treatment", "organic", "urgency"):
            lines.append(f"**{display_name}**")
            lines.append(ph["healthy_txt"])
            prev_bullets = self._format_bullets(target_info.get("prevention"))
            if prev_bullets:
                lines.append(f"\n**{ph['prevention_header']}**\n{prev_bullets}")
        elif intent == "treatment":
            lines.append(f"**{display_name} — {ph['treatment_header']}**")
            t_bullets = self._format_bullets(target_info.get("targeted_control") or target_info.get("treatment"))
            if t_bullets:
                lines.append(t_bullets)
            o_bullets = self._format_bullets(target_info.get("organic_management"), max_items=2)
            if o_bullets:
                lines.append(f"\n**{ph['organic_header']}**\n{o_bullets}")
        elif intent == "organic":
            lines.append(f"**{display_name} — {ph['organic_header']}**")
            o_bullets = self._format_bullets(target_info.get("organic_management") or target_info.get("treatment"))
            if o_bullets:
                lines.append(o_bullets)
        elif intent == "prevention":
            lines.append(f"**{display_name} — {ph['prevention_header']}**")
            p_bullets = self._format_bullets(target_info.get("prevention"))
            if p_bullets:
                lines.append(p_bullets)
        elif intent == "symptoms":
            lines.append(f"**{display_name} — {ph['symptoms_header']}**")
            s_bullets = self._format_bullets(target_info.get("symptoms"))
            if s_bullets:
                lines.append(s_bullets)
            clues = self._format_bullets(target_info.get("differential_clues"), max_items=2)
            if clues:
                lines.append(f"\n**{ph['compare_header']}**\n{clues}")
        elif intent == "cause":
            lines.append(f"**{display_name} — {ph['cause_header']}**")
            if target_info.get("causal_agent"):
                lines.append(f"- **Agent:** {target_info['causal_agent']}")
            if target_info.get("spread"):
                lines.append(f"- **Spread:** {target_info['spread']}")
            fav = self._format_bullets(target_info.get("favorable_conditions"), max_items=3)
            if fav:
                lines.append(fav)
        elif intent == "urgency":
            lines.append(f"**{display_name} — {ph['urgency_header']}**")
            lines.append(f"- **Urgency:** {urgency_disp} | **Severity:** {target_info.get('severity', 'Medium')}")
            if target_info.get("spread"):
                lines.append(f"- {target_info['spread']}")
            qa = self._format_bullets(target_info.get("quick_actions"), max_items=3)
            if qa:
                lines.append(qa)
        elif intent == "compare":
            lines.append(f"**{display_name} — {ph['compare_header']}**")
            clues = self._format_bullets(target_info.get("differential_clues"))
            if clues:
                lines.append(clues)
            top3 = context.get("top3_predictions") or []
            if len(top3) > 1:
                lines.append("\nTop model candidates on your scan:")
                for item in top3[:3]:
                    cname = item.get("display_name") or item.get("class", "")
                    pct = item.get("confidence_percent") or round(float(item.get("confidence", 0)) * 100, 1)
                    lines.append(f"- {cname}: {pct}%")
        elif intent == "confidence":
            conf = float(context.get("confidence") or 0.0)
            pct = round(conf * 100, 1)
            level = "High" if conf >= 0.8 else ("Moderate" if conf >= 0.55 else "Low")
            unc_hint = ph["uncertain_txt"] if (conf < 0.7 or context.get("is_uncertain")) else ""
            lines.append(f"**{display_name} — {ph['confidence_header']}**")
            lines.append(ph["confidence_note"].format(pct=pct, level=level, uncertain_hint=unc_hint))
            hi = context.get("health_indicators") or {}
            if hi:
                lines.append(
                    f"- Green leaf vigor: {round(float(hi.get('green_dominance', 0)) * 100, 1)}%, "
                    f"Lesion edge density: {round(float(hi.get('edge_density', 0)) * 100, 1)}%"
                )
        else:
            lines.append(f"**{display_name}** ({urgency_disp})")
            if target_info.get("description"):
                lines.append(target_info["description"])
            if target_info.get("causal_agent"):
                lines.append(f"- **Cause:** {target_info['causal_agent']}")
            s_bullets = self._format_bullets(target_info.get("symptoms"), max_items=3)
            if s_bullets:
                lines.append(f"\n**{ph['symptoms_header']}**\n{s_bullets}")
            t_bullets = self._format_bullets(target_info.get("quick_actions") or target_info.get("treatment"), max_items=3)
            if t_bullets:
                lines.append(f"\n**{ph['treatment_header']}**\n{t_bullets}")

        matched_list = []
        for sc, mk, minfo in search_hits[:3]:
            matched_list.append({
                "key": mk,
                "name": minfo.get("name", mk),
                "crop": mk.split("___")[0].replace("_", " ") if "___" in mk else minfo.get("crop_type", ""),
                "urgency": minfo.get("urgency", "Medium"),
            })
        if not matched_list and target_key:
            matched_list.append({
                "key": target_key,
                "name": display_name,
                "crop": target_key.split("___")[0].replace("_", " ") if "___" in target_key else "",
                "urgency": urgency_raw,
            })

        return {
            "reply": "\n".join(lines),
            "language": lang,
            "intent": intent,
            "active_disease": target_key,
            "matched_diseases": matched_list,
            "suggested_followups": ph["suggestions"],
        }
