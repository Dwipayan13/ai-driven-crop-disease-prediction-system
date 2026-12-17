"""
Built-in Offline Agronomy AI Assistant ("AgriBot")
Provides conversational diagnosis explanations, symptom search, differential guidance,
and multilingual responses (en, hi, bn, es, fr, ta, te, mr) without external API keys.
"""

import math
import os
import re
import threading
from collections import Counter
import requests

try:
    from llama_cpp import Llama
except Exception:
    Llama = None

LANG_FULL_NAMES = {
    "en": "English",
    "hi": "Hindi (हिन्दी)",
    "bn": "Bengali (বাংলা)",
    "es": "Spanish (Español)",
    "fr": "French (Français)",
    "ta": "Tamil (தமிழ்)",
    "te": "Telugu (తెలుగు)",
    "mr": "Marathi (मराठी)",
}

_LOCAL_LLM_LOCK = threading.Lock()
_LOCAL_LLM = None
_LOCAL_LLM_PATH = None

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

REPLY_LABELS = {
    "en": {
        "agent": "Agent",
        "spread": "Spread",
        "urgency": "Urgency",
        "severity": "Severity",
        "cause": "Cause",
        "active_scan": "Active scan",
        "top_candidates": "Top model candidates on your scan",
        "vigor_fmt": "- Green leaf vigor: {green}%, Lesion edge density: {edge}%",
        "levels": {"High": "High", "Moderate": "Moderate", "Low": "Low"},
        "cnn_line": "- **CNN Leaf Scanner ({count} crops)**: {crops}",
        "db_line": "- **Extended Reference Database ({count} total disease guides)**: also includes {crops}",
        "crops_hint": "- Ask about any crop or symptom (e.g., *Rice blast*, *Wheat yellow rust*, *Mango anthracnose*, *Cotton blight*, or *Tomato early blight*).",
    },
    "hi": {
        "agent": "रोग कारक",
        "spread": "फैलाव",
        "urgency": "तात्कालिकता",
        "severity": "गंभीरता",
        "cause": "कारण",
        "active_scan": "सक्रिय स्कैन",
        "top_candidates": "आपके स्कैन के शीर्ष संभावित परिणाम",
        "vigor_fmt": "- हरी पत्ती की सक्रियता: {green}%, धब्बों का घनत्व: {edge}%",
        "levels": {"High": "उच्च", "Moderate": "मध्यम", "Low": "कम"},
        "cnn_line": "- **CNN लीफ स्कैनर ({count} फसलें)**: {crops}",
        "db_line": "- **विस्तारित रोग डेटाबेस (कुल {count} गाइड)**: इसमें यह भी शामिल हैं: {crops}",
        "crops_hint": "- किसी भी फसल या लक्षण के बारे में पूछें (जैसे *धान का ब्लास्ट*, *गेहूं का पीला रतुआ*, *आम का एन्थ्रेक्नोज़*, या *टमाटर का अगेती झुलसा*)।",
    },
    "bn": {
        "agent": "রোগের কারণ",
        "spread": "ছড়ানোর ধরন",
        "urgency": "জরুরি মাত্রা",
        "severity": "তীব্রতা",
        "cause": "কারণ",
        "active_scan": "বর্তমান স্ক্যান",
        "top_candidates": "আপনার স্ক্যানের শীর্ষ সম্ভাব্য রোগসমূহ",
        "vigor_fmt": "- সবুজ পাতার সতেজতা: {green}%, দাগের ঘনত্ব: {edge}%",
        "levels": {"High": "উচ্চ", "Moderate": "মাঝারি", "Low": "কম"},
        "cnn_line": "- **CNN পাতা স্ক্যানার ({count}টি ফসল)**: {crops}",
        "db_line": "- **বিস্তারিত তথ্যভাণ্ডার (মোট {count}টি রোগের গাইড)**: এতে আরও রয়েছে: {crops}",
        "crops_hint": "- যেকোনো ফসল বা লক্ষণ সম্পর্কে জিজ্ঞাসা করুন (যেমন *ধানের ব্লাস্ট*, *গমের হলুদ মরিচা*, *আমের অ্যানথ্রাকনোজ*, বা *টমেটো আর্লি ব্লাইট*)।",
    },
    "es": {
        "agent": "Agente causal",
        "spread": "Propagación",
        "urgency": "Urgencia",
        "severity": "Gravedad",
        "cause": "Causa",
        "active_scan": "Escaneo activo",
        "top_candidates": "Principales candidatos del modelo en su imagen",
        "vigor_fmt": "- Vigor de hoja verde: {green}%, Densidad de bordes de lesión: {edge}%",
        "levels": {"High": "Alta", "Moderate": "Moderada", "Low": "Baja"},
        "cnn_line": "- **Escáner foliar CNN ({count} cultivos)**: {crops}",
        "db_line": "- **Base de datos ampliada ({count} guías de enfermedades)**: también incluye {crops}",
        "crops_hint": "- Pregunte sobre cualquier cultivo o síntoma (p. ej., *tizón temprano del tomate*, *añublo del arroz*, *roya del trigo*).",
    },
    "fr": {
        "agent": "Agent causal",
        "spread": "Propagation",
        "urgency": "Urgence",
        "severity": "Gravité",
        "cause": "Cause",
        "active_scan": "Analyse active",
        "top_candidates": "Principaux résultats du modèle sur votre image",
        "vigor_fmt": "- Vigueur du feuillage vert : {green}%, Densité des bords de lésion : {edge}%",
        "levels": {"High": "Élevée", "Moderate": "Modérée", "Low": "Faible"},
        "cnn_line": "- **Scanner foliaire CNN ({count} cultures)** : {crops}",
        "db_line": "- **Base de référence étendue ({count} guides)** : inclut également {crops}",
        "crops_hint": "- Posez une question sur n'importe quelle culture ou symptôme (ex. *mildiou de la tomate*, *pyriculariose du riz*, *rouille jaune du blé*).",
    },
    "ta": {
        "agent": "நோய் காரணி",
        "spread": "பரவும் விதம்",
        "urgency": "அவசர நிலை",
        "severity": "தீவிரம்",
        "cause": "காரணம்",
        "active_scan": "தற்போதைய ஆய்வு",
        "top_candidates": "உங்கள் ஸ்கேனில் முக்கிய நோய்க் கணிப்புகள்",
        "vigor_fmt": "- பச்சை இலை வளம்: {green}%, புள்ளி அடர்த்தி: {edge}%",
        "levels": {"High": "அதிகம்", "Moderate": "மிதமானது", "Low": "குறைவு"},
        "cnn_line": "- **CNN இலை ஸ்கேனர் ({count} பயிர்கள்)**: {crops}",
        "db_line": "- **விரிவான தரவுத்தளம் ({count} நோய் வழிகாட்டிகள்)**: இவையும் உள்ளன: {crops}",
        "crops_hint": "- எந்தப் பயிர் அல்லது அறிகுறியையும் கேளுங்கள் (எ.கா., *நெல் குலைநோய்*, *தக்காளி ஆரம்ப கருகல்*, *மா ஆந்த்ராக்னோஸ்*).",
    },
    "te": {
        "agent": "వ్యాధి కారకం",
        "spread": "వ్యాప్తి",
        "urgency": "అత్యవసరత",
        "severity": "తీవ్రత",
        "cause": "కారణం",
        "active_scan": "ప్రస్తుత స్కాన్",
        "top_candidates": "మీ స్కాన్‌లో ప్రధాన మోడల్ అంచనాలు",
        "vigor_fmt": "- ఆకుపచ్చ ఆకు బలం: {green}%, మచ్చల అంచు సాంద్రత: {edge}%",
        "levels": {"High": "అధికం", "Moderate": "మధ్యస్థం", "Low": "తక్కువ"},
        "cnn_line": "- **CNN ఆకు స్కానర్ ({count} పంటలు)**: {crops}",
        "db_line": "- **విస్తృత డేటాబేస్ ({count} వ్యాధి గైడ్లు)**: ఇవి కూడా ఉన్నాయి: {crops}",
        "crops_hint": "- ఏదైనా పంట లేదా లక్షణం గురించి అడగండి (ఉదా. *వరి బ్లాస్ట్*, *టమాటా ఎర్లీ బ్లైట్*, *మామిడి ఆంత్రాక్నోజ్*).",
    },
    "mr": {
        "agent": "रोग कारक",
        "spread": "प्रसार",
        "urgency": "तातडी",
        "severity": "तीव्रता",
        "cause": "कारण",
        "active_scan": "सध्याचे स्कॅन",
        "top_candidates": "तुमच्या स्कॅनमधील प्रमुख संभाव्य रोग",
        "vigor_fmt": "- हिरव्या पानांची तंदुरुस्ती: {green}%, डागांची घनता: {edge}%",
        "levels": {"High": "उच्च", "Moderate": "मध्यम", "Low": "कमी"},
        "cnn_line": "- **CNN पान स्कॅनर ({count} पिके)**: {crops}",
        "db_line": "- **विस्तारित डेटाबेस (एकूण {count} रोग मार्गदर्शक)**: यात हेही समाविष्ट आहे: {crops}",
        "crops_hint": "- कोणत्याही पिकाबद्दल किंवा लक्षणाबद्दल विचारा (उदा. *भातावरील करपा*, *टोमॅटो लवकर येणारा करपा*, *आंब्यावरील करपा*).",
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

    def __init__(self, knowledge_source: dict, trained_crops: list, translations: dict = None):
        self.knowledge = knowledge_source or {}
        self.trained_crops = sorted(set(trained_crops or []))
        self.translations = translations or {}
        self.docs = {}
        self.idf = {}
        self.rebuild_index(self.knowledge, self.trained_crops, self.translations)

    def _tr(self, text, lang: str) -> str:
        """Translate a pre-computed knowledge string into `lang`, falling back to `text`."""
        if not text:
            return ""
        s = str(text)
        if not lang or lang == "en":
            return s
        lang_map = self.translations.get(lang)
        if not isinstance(lang_map, dict):
            return s
        norm = " ".join(s.split())
        return lang_map.get(s) or lang_map.get(norm) or s

    def _tr_list(self, items, lang: str) -> list:
        """Translate a list of strings (or scalar string) into `lang`."""
        if not items:
            return []
        if isinstance(items, str):
            return [self._tr(items, lang)]
        return [self._tr(item, lang) for item in items if str(item).strip()]

    def rebuild_index(self, knowledge_source: dict, trained_crops: list = None, translations: dict = None):
        self.knowledge = knowledge_source or {}
        if trained_crops is not None:
            self.trained_crops = sorted(set(trained_crops))
        if translations is not None:
            self.translations = translations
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
            name_key = " ".join(str(info.get("name", "")).split())
            if name_key and isinstance(self.translations, dict):
                for _tmap in self.translations.values():
                    if isinstance(_tmap, dict) and name_key in _tmap:
                        parts.append(_tmap[name_key])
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

    @staticmethod
    def _get_local_llm():
        """Lazily load local GGUF LLM (Qwen2.5-0.5B-Instruct) when installed."""
        global _LOCAL_LLM, _LOCAL_LLM_PATH
        model_path = os.environ.get("LOCAL_LLM_PATH", "models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf")
        if Llama is None or not os.path.exists(model_path):
            return None
        if _LOCAL_LLM is not None and _LOCAL_LLM_PATH == model_path:
            return _LOCAL_LLM
        with _LOCAL_LLM_LOCK:
            if _LOCAL_LLM is not None and _LOCAL_LLM_PATH == model_path:
                return _LOCAL_LLM
            try:
                _LOCAL_LLM = Llama(
                    model_path=model_path,
                    n_ctx=2048,
                    n_threads=max(2, min(6, (os.cpu_count() or 4))),
                    verbose=False,
                )
                _LOCAL_LLM_PATH = model_path
                return _LOCAL_LLM
            except Exception as exc:
                print(f"Warning: Local LLM init failed: {exc}")
                return None

    def get_engine_status(self, provider: str = "auto", api_key: str = None) -> dict:
        """Report which AI chat backend will handle open-ended queries."""
        prov = (provider or "auto").strip().lower()
        key = (api_key or "").strip()
        gem_key = key if (key and prov in ("auto", "gemini")) else os.environ.get("GEMINI_API_KEY", "").strip()
        groq_key = key if (key and prov == "groq") else os.environ.get("GROQ_API_KEY", "").strip()
        local_path = os.environ.get("LOCAL_LLM_PATH", "models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf")
        has_local = bool(Llama is not None and os.path.exists(local_path))

        active = "offline_rag"
        label = "Offline Agronomy RAG"
        if prov == "gemini" and gem_key:
            active, label = "gemini-2.5-flash", "Gemini 2.5 Flash"
        elif prov == "groq" and groq_key:
            active, label = "groq-llama-3.3", "Groq Llama-3.3-70B"
        elif prov == "auto":
            if gem_key:
                active, label = "gemini-2.5-flash", "Gemini 2.5 Flash"
            elif groq_key:
                active, label = "groq-llama-3.3", "Groq Llama-3.3-70B"
            elif has_local:
                active, label = "qwen2.5-0.5b-local", "Local AI (Qwen2.5-0.5B)"
        elif prov == "local" and has_local:
            active, label = "qwen2.5-0.5b-local", "Local AI (Qwen2.5-0.5B)"

        return {
            "active_engine": active,
            "label": label,
            "gemini_configured": bool(gem_key),
            "groq_configured": bool(groq_key),
            "local_llm_available": has_local,
        }

    def _build_grounding_context(self, lang: str, context: dict, target_key: str, target_info: dict, search_hits: list) -> str:
        blocks = []
        if context and context.get("predicted_class"):
            cls = str(context.get("predicted_class"))
            conf = round(float(context.get("confidence") or 0.0) * 100, 1)
            blocks.append(f"Active leaf scan: {cls} (confidence {conf}%, uncertain={bool(context.get('is_uncertain'))})")
            top3 = context.get("top3_predictions") or []
            if top3:
                top_str = ", ".join(f"{t.get('class')}: {round(float(t.get('confidence') or 0)*100,1)}%" for t in top3[:3])
                blocks.append(f"Top-3 model candidates: {top_str}")
            hi = context.get("health_indicators") or {}
            if hi:
                blocks.append(
                    f"Leaf telemetry: green_dominance={round(float(hi.get('green_dominance',0))*100,1)}%, "
                    f"edge_density={round(float(hi.get('edge_density',0))*100,1)}%"
                )

        docs_to_include = []
        if target_key and isinstance(target_info, dict):
            docs_to_include.append((target_key, target_info))
        else:
            for _sc, mk, minfo in (search_hits or [])[:2]:
                if isinstance(minfo, dict):
                    docs_to_include.append((mk, minfo))

        for dk, info in docs_to_include[:2]:
            name = info.get("name", dk)
            agent = info.get("causal_agent", "")
            urg = info.get("urgency", "")
            sym = "; ".join((info.get("symptoms") or [])[:3])
            trt = "; ".join((info.get("targeted_control") or info.get("treatment") or [])[:3])
            org = "; ".join((info.get("organic_management") or [])[:3])
            prev = "; ".join((info.get("prevention") or [])[:3])
            blocks.append(
                f"Database guide [{name}] (key={dk}, agent={agent}, urgency={urg}): "
                f"Symptoms: {sym}. Treatment: {trt}. Organic: {org}. Prevention: {prev}."
            )
        return "\n".join(blocks)

    @staticmethod
    def _call_gemini(api_key: str, system_prompt: str, messages: list) -> str:
        contents = []
        for m in messages:
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        resp = requests.post(
            url,
            json={
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.4, "maxOutputTokens": 480},
            },
            timeout=25,
        )
        resp.raise_for_status()
        data = resp.json()
        cands = data.get("candidates") or []
        parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
        return "".join(p.get("text", "") for p in parts).strip()

    @staticmethod
    def _call_groq(api_key: str, system_prompt: str, messages: list) -> str:
        full_msgs = [{"role": "system", "content": system_prompt}] + messages
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
                "messages": full_msgs,
                "temperature": 0.4,
                "max_tokens": 480,
            },
            timeout=25,
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        return (choices[0].get("message", {}).get("content", "") if choices else "").strip()

    def _generate_llm_reply(
        self,
        msg: str,
        lang: str,
        context: dict,
        target_key: str,
        target_info: dict,
        search_hits: list,
        history: list,
        provider: str,
        api_key: str,
    ):
        """Try Gemini -> Groq -> Local Qwen2.5 LLM. Returns (reply_text, engine_id) or (None, None)."""
        status = self.get_engine_status(provider=provider, api_key=api_key)
        engine = status["active_engine"]
        if engine == "offline_rag":
            return None, None

        lang_name = LANG_FULL_NAMES.get(lang, "English")
        grounding = self._build_grounding_context(lang, context, target_key, target_info, search_hits)
        target_label = target_info.get("name", "") if isinstance(target_info, dict) else ""
        disease_rule = f"Explicitly refer to the condition by its exact name '{target_label}' in your answer. " if target_label else ""
        system_prompt = (
            f"You are AgriBot, an expert agronomist and crop plant doctor helping farmers. "
            f"Always respond clearly in {lang_name}. {disease_rule}"
            f"Answer the user's exact question naturally and helpfully—do not just repeat fixed templates, and if they ask for organic options, avoid recommending synthetic chemical fungicides. "
            f"Use the scan & database facts below when relevant, and give practical, safe farming guidance. Finish your sentences cleanly.\n\n"
            + (f"Context & Agronomy Facts:\n{grounding}" if grounding else f"Supported CNN crops: {', '.join(self.trained_crops)}")
        )

        clean_history = []
        if isinstance(history, list):
            for h in history[-6:]:
                if isinstance(h, dict) and h.get("role") in ("user", "assistant") and str(h.get("content") or "").strip():
                    clean_history.append({"role": h["role"], "content": str(h["content"]).strip()[:600]})
        messages = clean_history + [{"role": "user", "content": msg}]

        prov = (provider or "auto").strip().lower()
        key = (api_key or "").strip()
        gem_key = key if (key and prov in ("auto", "gemini")) else os.environ.get("GEMINI_API_KEY", "").strip()
        groq_key = key if (key and prov == "groq") else os.environ.get("GROQ_API_KEY", "").strip()

        if engine == "gemini-2.5-flash" and gem_key:
            try:
                out = self._call_gemini(gem_key, system_prompt, messages)
                if out:
                    return out, "gemini-2.5-flash"
            except Exception as exc:
                print(f"Warning: Gemini API chat error: {exc}")

        if engine == "groq-llama-3.3" and groq_key:
            try:
                out = self._call_groq(groq_key, system_prompt, messages)
                if out:
                    return out, "groq-llama-3.3"
            except Exception as exc:
                print(f"Warning: Groq API chat error: {exc}")

        # Local offline GGUF Qwen2.5-0.5B-Instruct fallback
        # Note: Qwen2.5-0.5B handles English/Spanish/French fluently; for Indic scripts when a DB match exists
        # we pair RAG-translated precision unless user asks an open-ended general question.
        llm = self._get_local_llm()
        if llm is not None and (lang in ("en", "es", "fr") or target_info is None):
            try:
                # For local 0.5B, ask in clear English if Indic prompt has no API key so reply stays accurate & non-repetitive
                local_sys = system_prompt
                if lang in ("hi", "bn", "ta", "te", "mr"):
                    local_sys = (
                        f"You are AgriBot, an expert agronomist. {disease_rule}"
                        "Reply concisely in clear, simple English answering the farmer's exact question using these facts:\n" + grounding
                    )
                local_msgs = [{"role": "system", "content": local_sys}] + messages[-4:]
                out = llm.create_chat_completion(
                    messages=local_msgs,
                    max_tokens=340,
                    temperature=0.35,
                    repeat_penalty=1.15,
                )
                text = (out["choices"][0]["message"]["content"] or "").strip()
                if text:
                    return text, "qwen2.5-0.5b-local"
            except Exception as exc:
                print(f"Warning: Local LLM inference error: {exc}")

        return None, None

    def reply(
        self,
        message: str,
        lang: str = "en",
        context: dict = None,
        history: list = None,
        provider: str = "auto",
        api_key: str = None,
    ) -> dict:
        lang = lang if lang in SUPPORTED_LANGUAGES else "en"
        ph = UI_PHRASES[lang]
        rl = REPLY_LABELS.get(lang, REPLY_LABELS["en"])
        msg = (message or "").strip()
        engine_info = self.get_engine_status(provider=provider, api_key=api_key)
        if not msg:
            return {
                "reply": ph["greeting"],
                "language": lang,
                "intent": "greeting",
                "matched_diseases": [],
                "suggested_followups": ph["suggestions"],
                "engine": engine_info["active_engine"],
                "engine_label": engine_info["label"],
            }

        tokens = _tokenize(msg)
        intent = self._detect_intent(msg, tokens)
        context = context if isinstance(context, dict) else {}

        if intent == "greeting" and len(tokens) <= 3:
            extra = ""
            ctx_cls = context.get("predicted_class")
            if ctx_cls and ctx_cls in self.knowledge:
                cname = self._tr(self.knowledge[ctx_cls].get("name", ctx_cls), lang)
                extra = f"\n\n{rl['active_scan']}: **{cname}**."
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
                f"{rl['cnn_line'].format(count=len(self.trained_crops), crops=trained_str)}\n"
                f"{rl['db_line'].format(count=len(self.docs), crops=', '.join(db_only))}\n"
                f"{rl['crops_hint']}"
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

        # Try true Generative AI (Gemini -> Groq -> Local Qwen2.5 LLM) for open-ended & conversational Q&A
        ai_reply, ai_engine = self._generate_llm_reply(
            msg=msg,
            lang=lang,
            context=context,
            target_key=target_key,
            target_info=target_info,
            search_hits=search_hits,
            history=history or [],
            provider=provider,
            api_key=api_key,
        )
        if ai_reply:
            matched_list = []
            for _sc, mk, minfo in search_hits[:3]:
                matched_list.append({
                    "key": mk,
                    "name": self._tr(minfo.get("name", mk), lang),
                    "crop": mk.split("___")[0].replace("_", " ") if "___" in mk else minfo.get("crop_type", ""),
                    "urgency": ph["urgency_labels"].get(str(minfo.get("urgency", "Medium")), self._tr(minfo.get("urgency", "Medium"), lang)),
                })
            if not matched_list and target_key and isinstance(target_info, dict):
                urg_raw = str(target_info.get("urgency", "Medium"))
                matched_list.append({
                    "key": target_key,
                    "name": self._tr(target_info.get("name", target_key), lang),
                    "crop": target_key.split("___")[0].replace("_", " ") if "___" in target_key else "",
                    "urgency": ph["urgency_labels"].get(urg_raw, self._tr(urg_raw, lang)),
                })
            return {
                "reply": ai_reply,
                "language": lang,
                "intent": intent,
                "active_disease": target_key,
                "matched_diseases": matched_list,
                "suggested_followups": ph["suggestions"],
                "engine": ai_engine,
                "engine_label": self.get_engine_status(provider=provider, api_key=api_key)["label"],
            }

        if target_info is None:
            return {
                "reply": ph["not_found"],
                "language": lang,
                "intent": "not_found",
                "matched_diseases": [],
                "suggested_followups": ph["suggestions"],
                "engine": "offline_rag",
                "engine_label": "Offline Agronomy RAG",
            }

        raw_name = target_info.get("name", target_key.replace("___", " - ").replace("_", " "))
        display_name = self._tr(raw_name, lang)
        is_healthy = "healthy" in target_key.lower()
        urgency_raw = str(target_info.get("urgency", "Medium"))
        urgency_disp = ph["urgency_labels"].get(urgency_raw, self._tr(urgency_raw, lang))
        severity_disp = self._tr(target_info.get("severity", "Medium"), lang)
        description_disp = self._tr(target_info.get("description", ""), lang)
        causal_agent_disp = self._tr(target_info.get("causal_agent", ""), lang)
        spread_disp = self._tr(target_info.get("spread", ""), lang)
        symptoms_disp = self._tr_list(target_info.get("symptoms"), lang)
        treatment_disp = self._tr_list(target_info.get("treatment"), lang)
        targeted_disp = self._tr_list(target_info.get("targeted_control"), lang)
        organic_disp = self._tr_list(target_info.get("organic_management"), lang)
        prevention_disp = self._tr_list(target_info.get("prevention"), lang)
        quick_disp = self._tr_list(target_info.get("quick_actions"), lang)
        favorable_disp = self._tr_list(target_info.get("favorable_conditions"), lang)
        clues_disp = self._tr_list(target_info.get("differential_clues"), lang)

        lines = []
        if not used_context and not ctx_valid and intent == "overview":
            lines.append(ph["no_context"])

        if is_healthy and intent in ("overview", "treatment", "organic", "urgency"):
            lines.append(f"**{display_name}**")
            lines.append(ph["healthy_txt"])
            prev_bullets = self._format_bullets(prevention_disp)
            if prev_bullets:
                lines.append(f"\n**{ph['prevention_header']}**\n{prev_bullets}")
        elif intent == "treatment":
            lines.append(f"**{display_name} — {ph['treatment_header']}**")
            t_bullets = self._format_bullets(targeted_disp or treatment_disp)
            if t_bullets:
                lines.append(t_bullets)
            o_bullets = self._format_bullets(organic_disp, max_items=2)
            if o_bullets:
                lines.append(f"\n**{ph['organic_header']}**\n{o_bullets}")
        elif intent == "organic":
            lines.append(f"**{display_name} — {ph['organic_header']}**")
            o_bullets = self._format_bullets(organic_disp or treatment_disp)
            if o_bullets:
                lines.append(o_bullets)
        elif intent == "prevention":
            lines.append(f"**{display_name} — {ph['prevention_header']}**")
            p_bullets = self._format_bullets(prevention_disp)
            if p_bullets:
                lines.append(p_bullets)
        elif intent == "symptoms":
            lines.append(f"**{display_name} — {ph['symptoms_header']}**")
            s_bullets = self._format_bullets(symptoms_disp)
            if s_bullets:
                lines.append(s_bullets)
            clues = self._format_bullets(clues_disp, max_items=2)
            if clues:
                lines.append(f"\n**{ph['compare_header']}**\n{clues}")
        elif intent == "cause":
            lines.append(f"**{display_name} — {ph['cause_header']}**")
            if causal_agent_disp:
                lines.append(f"- **{rl['agent']}:** {causal_agent_disp}")
            if spread_disp:
                lines.append(f"- **{rl['spread']}:** {spread_disp}")
            fav = self._format_bullets(favorable_disp, max_items=3)
            if fav:
                lines.append(fav)
        elif intent == "urgency":
            lines.append(f"**{display_name} — {ph['urgency_header']}**")
            lines.append(f"- **{rl['urgency']}:** {urgency_disp} | **{rl['severity']}:** {severity_disp}")
            if spread_disp:
                lines.append(f"- {spread_disp}")
            qa = self._format_bullets(quick_disp, max_items=3)
            if qa:
                lines.append(qa)
        elif intent == "compare":
            lines.append(f"**{display_name} — {ph['compare_header']}**")
            clues = self._format_bullets(clues_disp)
            if clues:
                lines.append(clues)
            top3 = context.get("top3_predictions") or []
            if len(top3) > 1:
                lines.append(f"\n{rl['top_candidates']}:")
                for item in top3[:3]:
                    cls_id = item.get("class", "")
                    kinfo = self.knowledge.get(cls_id, {}) if cls_id else {}
                    raw_c = item.get("display_name") or kinfo.get("name") or cls_id.replace("___", " - ").replace("_", " ")
                    cname = self._tr(raw_c, lang)
                    pct = item.get("confidence_percent") or round(float(item.get("confidence", 0)) * 100, 1)
                    lines.append(f"- {cname}: {pct}%")
        elif intent == "confidence":
            conf = float(context.get("confidence") or 0.0)
            pct = round(conf * 100, 1)
            level_key = "High" if conf >= 0.8 else ("Moderate" if conf >= 0.55 else "Low")
            level = rl["levels"].get(level_key, level_key)
            unc_hint = ph["uncertain_txt"] if (conf < 0.7 or context.get("is_uncertain")) else ""
            lines.append(f"**{display_name} — {ph['confidence_header']}**")
            lines.append(ph["confidence_note"].format(pct=pct, level=level, uncertain_hint=unc_hint))
            hi = context.get("health_indicators") or {}
            if hi:
                lines.append(
                    rl["vigor_fmt"].format(
                        green=round(float(hi.get("green_dominance", 0)) * 100, 1),
                        edge=round(float(hi.get("edge_density", 0)) * 100, 1),
                    )
                )
        else:
            lines.append(f"**{display_name}** ({urgency_disp})")
            if description_disp:
                lines.append(description_disp)
            if causal_agent_disp:
                lines.append(f"- **{rl['cause']}:** {causal_agent_disp}")
            s_bullets = self._format_bullets(symptoms_disp, max_items=3)
            if s_bullets:
                lines.append(f"\n**{ph['symptoms_header']}**\n{s_bullets}")
            t_bullets = self._format_bullets(quick_disp or treatment_disp, max_items=3)
            if t_bullets:
                lines.append(f"\n**{ph['treatment_header']}**\n{t_bullets}")

        matched_list = []
        for sc, mk, minfo in search_hits[:3]:
            matched_list.append({
                "key": mk,
                "name": self._tr(minfo.get("name", mk), lang),
                "crop": mk.split("___")[0].replace("_", " ") if "___" in mk else minfo.get("crop_type", ""),
                "urgency": ph["urgency_labels"].get(str(minfo.get("urgency", "Medium")), self._tr(minfo.get("urgency", "Medium"), lang)),
            })
        if not matched_list and target_key:
            matched_list.append({
                "key": target_key,
                "name": display_name,
                "crop": target_key.split("___")[0].replace("_", " ") if "___" in target_key else "",
                "urgency": urgency_disp,
            })

        return {
            "reply": "\n".join(lines),
            "language": lang,
            "intent": intent,
            "active_disease": target_key,
            "matched_diseases": matched_list,
            "suggested_followups": ph["suggestions"],
            "engine": "offline_rag",
            "engine_label": "Offline Agronomy RAG",
        }
