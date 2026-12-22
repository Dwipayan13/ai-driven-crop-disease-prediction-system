from flask import Flask, request, jsonify, render_template, session
from flask_cors import CORS
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash
import secrets
import re
import smtplib
import socket
import ssl
import time
from email.message import EmailMessage
import numpy as np
from PIL import Image, UnidentifiedImageError
import io
import cv2
import tensorflow as tf
import os
import json
import sqlite3
import base64
import tempfile
import threading
from datetime import datetime, timezone
from collections import deque
import requests as pyrequests
try:
    from keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess_input
except (ImportError, ModuleNotFoundError):
    mobilenet_preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

app = Flask(__name__)
CORS(app, supports_credentials=True)


def _load_or_create_secret_key():
    env_key = (os.environ.get('SECRET_KEY') or '').strip()
    if env_key:
        return env_key
    secret_path = os.path.join('data', '.flask_secret')
    try:
        os.makedirs('data', exist_ok=True)
        if os.path.exists(secret_path):
            with open(secret_path, 'r', encoding='utf-8') as f:
                saved = f.read().strip()
                if len(saved) >= 32:
                    return saved
        generated = secrets.token_hex(32)
        with open(secret_path, 'w', encoding='utf-8') as f:
            f.write(generated)
        return generated
    except Exception:
        return secrets.token_hex(32)


app.secret_key = _load_or_create_secret_key()
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'

ADMIN_EMAIL = (os.environ.get('ADMIN_EMAIL') or 'debnathdwipayan04@gmail.com').strip().lower()


def _load_dotenv_map():
    env_map = {}
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    if os.path.exists(env_path):
        try:
            with open(env_path, 'r', encoding='utf-8') as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line or line.startswith('#') or '=' not in line:
                        continue
                    k, v = line.split('=', 1)
                    env_map[k.strip()] = v.strip().strip('"').strip("'")
        except Exception:
            pass
    return env_map


def _get_smtp_config():
    dotenv = _load_dotenv_map()
    smtp_json = {}
    smtp_json_path = os.path.join('data', '.smtp_config.json')
    if os.path.exists(smtp_json_path):
        try:
            with open(smtp_json_path, 'r', encoding='utf-8') as f:
                smtp_json = json.load(f) or {}
        except Exception:
            smtp_json = {}

    smtp_email = (
        os.environ.get('SMTP_EMAIL')
        or dotenv.get('SMTP_EMAIL')
        or smtp_json.get('smtp_email')
        or ADMIN_EMAIL
    ).strip()
    smtp_app_password = (
        os.environ.get('SMTP_APP_PASSWORD')
        or dotenv.get('SMTP_APP_PASSWORD')
        or smtp_json.get('smtp_app_password')
        or ''
    ).replace(' ', '').strip()
    gmail_webhook_url = (
        os.environ.get('GMAIL_WEBHOOK_URL')
        or dotenv.get('GMAIL_WEBHOOK_URL')
        or smtp_json.get('gmail_webhook_url')
        or ''
    ).strip()
    brevo_api_key = (
        os.environ.get('BREVO_API_KEY')
        or dotenv.get('BREVO_API_KEY')
        or smtp_json.get('brevo_api_key')
        or ''
    ).strip()
    resend_api_key = (
        os.environ.get('RESEND_API_KEY')
        or dotenv.get('RESEND_API_KEY')
        or smtp_json.get('resend_api_key')
        or ''
    ).strip()
    return {
        'smtp_email': smtp_email,
        'smtp_app_password': smtp_app_password,
        'gmail_webhook_url': gmail_webhook_url,
        'brevo_api_key': brevo_api_key,
        'resend_api_key': resend_api_key,
    }


def _ipv4_connect(host, port, timeout):
    infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)
    last_err = None
    for af, socktype, proto, _, sa in infos:
        s = None
        try:
            s = socket.socket(af, socktype, proto)
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT and timeout is not None:
                s.settimeout(timeout)
            s.connect(sa)
            return s
        except OSError as err:
            last_err = err
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
    raise last_err or OSError(f'Could not connect via IPv4 to {host}:{port}')


class _IPv4SMTP(smtplib.SMTP):
    def _get_socket(self, host, port, timeout):
        return _ipv4_connect(host, port, timeout)


class _IPv4SMTP_SSL(smtplib.SMTP_SSL):
    def _get_socket(self, host, port, timeout):
        sock = _ipv4_connect(host, port, timeout)
        return self.context.wrap_socket(sock, server_hostname=self._host or host)


def _mask_email(email_addr):
    if '@' not in email_addr:
        return email_addr
    local, domain = email_addr.split('@', 1)
    if len(local) <= 3:
        masked_local = local[:1] + '***'
    else:
        masked_local = local[:3] + '***' + local[-2:]
    return f'{masked_local}@{domain}'


def _send_admin_otp_email(recipient_email, otp_code):
    cfg = _get_smtp_config()
    smtp_email = cfg['smtp_email']
    smtp_app_password = cfg['smtp_app_password']
    subject = 'AI Crop Disease Predictor — Admin Verification Code'
    plain_body = (
        f'Your Admin Verification Code is: {otp_code}\n\n'
        'This code expires in 10 minutes. If you did not request this login, ignore this email.'
    )
    html_body = (
        '<div style="font-family:Segoe UI,Arial,sans-serif;max-width:480px;margin:0 auto;padding:24px;border:1px solid #d1e7dd;border-radius:12px;">'
        '<h2 style="color:#198754;margin-top:0;">AI Crop Disease Predictor</h2>'
        '<p style="color:#212529;">Use this 6-digit verification code to sign in to your Admin Feedback dashboard:</p>'
        f'<div style="font-size:32px;font-weight:800;letter-spacing:6px;text-align:center;padding:16px;background:#f6fcf7;border:1px solid #badbcc;border-radius:10px;color:#146c43;margin:18px 0;">{otp_code}</div>'
        '<p style="color:#6c757d;font-size:13px;margin-bottom:0;">Expires in 10 minutes. Do not share this code with anyone.</p>'
        '</div>'
    )

    # 1. HTTPS transports first (port 443 never blocked by cloud host SMTP firewalls)
    if cfg['gmail_webhook_url']:
        r = pyrequests.post(
            cfg['gmail_webhook_url'],
            json={
                'to': recipient_email,
                'subject': subject,
                'text': plain_body,
                'html': html_body,
                'code': otp_code,
            },
            timeout=15
        )
        if r.ok:
            return
        raise RuntimeError(f'Gmail Webhook returned HTTP {r.status_code}')

    if cfg['brevo_api_key']:
        r = pyrequests.post(
            'https://api.brevo.com/v3/smtp/email',
            headers={'api-key': cfg['brevo_api_key'], 'Content-Type': 'application/json'},
            json={
                'sender': {'name': 'AI Crop Disease Predictor', 'email': smtp_email},
                'to': [{'email': recipient_email}],
                'subject': subject,
                'textContent': plain_body,
                'htmlContent': html_body,
            },
            timeout=15
        )
        if r.ok:
            return
        raise RuntimeError(f'Brevo API error ({r.status_code}): {r.text[:160]}')

    if cfg['resend_api_key']:
        r = pyrequests.post(
            'https://api.resend.com/emails',
            headers={'Authorization': f"Bearer {cfg['resend_api_key']}", 'Content-Type': 'application/json'},
            json={
                'from': 'AI Crop Disease Predictor <onboarding@resend.dev>',
                'to': [recipient_email],
                'subject': subject,
                'text': plain_body,
                'html': html_body,
            },
            timeout=15
        )
        if r.ok:
            return
        raise RuntimeError(f'Resend API error ({r.status_code}): {r.text[:160]}')

    if not smtp_app_password:
        raise RuntimeError('SMTP_APP_PASSWORD is not configured')

    msg = EmailMessage()
    msg['Subject'] = subject
    msg['From'] = smtp_email
    msg['To'] = recipient_email
    msg.set_content(plain_body)
    msg.add_alternative(html_body, subtype='html')

    # 2. Try Gmail SMTP over forced IPv4 (avoids IPv6 [Errno 101] in containers) across 587 STARTTLS and 465 SSL
    last_smtp_err = None
    for transport in ('starttls_587', 'ssl_465'):
        try:
            if transport == 'starttls_587':
                with _IPv4SMTP('smtp.gmail.com', 587, timeout=12) as server:
                    server.ehlo()
                    server.starttls(context=ssl.create_default_context())
                    server.ehlo()
                    server.login(smtp_email, smtp_app_password)
                    server.send_message(msg)
                    return
            else:
                with _IPv4SMTP_SSL('smtp.gmail.com', 465, timeout=12) as server:
                    server.login(smtp_email, smtp_app_password)
                    server.send_message(msg)
                    return
        except Exception as err:
            last_smtp_err = err
    raise last_smtp_err

# Global variables for model and class names
model = None
class_names = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry___healthy', 'Cherry___Powdery_mildew',
    'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust', 'Corn___healthy', 'Corn___Northern_Leaf_Blight',
    'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___healthy', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___healthy', 'Potato___Late_blight',
    'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
    'Strawberry___healthy', 'Strawberry___Leaf_scorch', 'Tomato___Bacterial_spot', 'Tomato___Early_blight',
    'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
]

# Global variable for class name mapping (from trained model)
class_name_mapping = None
trained_model_class_names = None
crop_type_to_indices = None  # Mapping: crop_type -> list of class indices
model_input_size = (224, 224)  # Updated dynamically after model load
model_preprocess_mode = 'simple_01'  # one of: simple_01, mobilenet_v2, efficientnet_builtin
pre_expand_model = None
pre_expand_index_map = {}

# Inference tuning knobs
TEMPERATURE = float(os.environ.get("PRED_TEMPERATURE", "1.05"))  # >1 softens overconfident logits
UNKNOWN_CONF_THRESHOLD = float(os.environ.get("UNKNOWN_CONF_THRESHOLD", "0.45"))
UNKNOWN_MARGIN_THRESHOLD = float(os.environ.get("UNKNOWN_MARGIN_THRESHOLD", "0.10"))
CROP_ROUTING_MIN_PROB = float(os.environ.get("CROP_ROUTING_MIN_PROB", "0.52"))
SIMILARITY_MIN_SCORE = float(os.environ.get("SIMILARITY_MIN_SCORE", "0.55"))
SIMILARITY_OVERRIDE_SCORE = float(os.environ.get("SIMILARITY_OVERRIDE_SCORE", "0.70"))

# Optional external AI (vision) second opinion for difficult/unknown cases
EXTERNAL_AI_API_KEY = os.environ.get("AI_VISION_API_KEY", "").strip()
EXTERNAL_AI_MODEL = os.environ.get("AI_VISION_MODEL", "gpt-4o-mini").strip()
EXTERNAL_AI_BASE_URL = os.environ.get("AI_VISION_BASE_URL", "https://api.openai.com/v1/chat/completions").strip()
EXTERNAL_AI_TIMEOUT_SEC = int(os.environ.get("AI_VISION_TIMEOUT_SEC", "20"))
EXTERNAL_AI_MIN_CONFIDENCE = float(os.environ.get("AI_VISION_MIN_CONFIDENCE", "0.72"))
ENABLE_EXTERNAL_AI_OVERRIDE = os.environ.get("ENABLE_EXTERNAL_AI_OVERRIDE", "0").strip().lower() in ("1", "true", "yes")
STRICT_REQUIRE_PLANT_TYPE = os.environ.get("STRICT_REQUIRE_PLANT_TYPE", "0").strip().lower() in ("1", "true", "yes")
ENABLE_LOCAL_UNKNOWN_REJECTION = os.environ.get("ENABLE_LOCAL_UNKNOWN_REJECTION", "1").strip().lower() in ("1", "true", "yes")
UNKNOWN_REVIEW_LABEL = os.environ.get("UNKNOWN_REVIEW_LABEL", "Unknown___Needs_Review").strip() or "Unknown___Needs_Review"

# Optional class-specific confidence thresholds (override UNKNOWN_CONF_THRESHOLD by class label)
CLASS_CONF_THRESHOLDS = {
    # Example overrides (can tune later with validation data)
    'Tomato___Leaf_Mold': 0.50,
    'Tomato___Septoria_leaf_spot': 0.50,
    'Corn___Cercospora_leaf_spot Gray_leaf_spot': 0.50,
}

# Initialize Database Manager
from database_manager import DatabaseManager
from external_db_manager import ExternalDatabaseManager
from image_saver import ImageSaver
db = DatabaseManager()
external_db = ExternalDatabaseManager(db)
image_saver = ImageSaver()

# Initialize predictors globally to avoid reloading on every request
print("Initializing AI models...")
from optimized_similarity import OptimizedSimilarityPredictor
from improved_predictor import ImprovedPredictor
from agri_assistant import AgriAssistant

# Heavy helpers are lazy-loaded to speed up server startup
similarity_predictor = None
improved_predictor = None
agri_assistant = None
recent_predictions = deque(maxlen=20)
_model_lock = threading.Lock()


def ensure_model_loaded():
    """Thread-safe lazy loader so WSGI servers (gunicorn/flask) also load the model."""
    if model is not None:
        return True
    with _model_lock:
        if model is not None:
            return True
        return load_crop_disease_model()

# Optional extra disease descriptions from JSON file
DISEASE_TRANSLATIONS = {}
_TRANSLATIONS_MTIME = None


def get_disease_translations():
    """Load precomputed static offline translations from disease_info_translations.json."""
    global DISEASE_TRANSLATIONS, _TRANSLATIONS_MTIME
    path = 'disease_info_translations.json'
    if not os.path.exists(path):
        return DISEASE_TRANSLATIONS
    try:
        mtime = os.path.getmtime(path)
        if _TRANSLATIONS_MTIME != mtime or not DISEASE_TRANSLATIONS:
            with open(path, 'r', encoding='utf-8') as f:
                DISEASE_TRANSLATIONS = json.load(f) or {}
            _TRANSLATIONS_MTIME = mtime
    except Exception:
        pass
    return DISEASE_TRANSLATIONS


def _tr_text(text, lang: str):
    if text is None:
        return None
    s = str(text)
    if not s or not lang or lang == 'en':
        return s
    tmap = get_disease_translations().get(lang)
    if not isinstance(tmap, dict):
        return s
    norm = ' '.join(s.split())
    return tmap.get(s) or tmap.get(norm) or s


def _tr_list(items, lang: str):
    if not items:
        return []
    if isinstance(items, str):
        return [_tr_text(items, lang)]
    return [_tr_text(x, lang) for x in items if str(x).strip()]


def _format_display_name(class_name: str):
    if not class_name:
        return 'Unknown'
    return str(class_name).replace('___', ' - ').replace('_', ' ')


def localize_disease_info(info: dict, lang: str = 'en') -> dict:
    if not isinstance(info, dict):
        return info
    if not lang or lang == 'en':
        return info
    localized = dict(info)
    for field in ('name', 'description', 'causal_agent', 'problem_type', 'severity', 'urgency', 'spread', 'differential_clues', 'note', 'crop_type', 'problem'):
        if localized.get(field):
            localized[field] = _tr_text(localized[field], lang)
    for field in ('symptoms', 'treatment', 'prevention', 'organic_management', 'targeted_control', 'quick_actions', 'favorable_conditions', 'when_to_seek_help', 'do_not', 'affected_parts'):
        if isinstance(localized.get(field), list):
            localized[field] = _tr_list(localized[field], lang)
    return localized


RUNNER_UP_MSG_TEMPLATES = {
    'en': 'Runner-up candidate is {name} ({pct}%).',
    'hi': 'दूसरा संभावित रोग {name} ({pct}%) है।',
    'bn': 'দ্বিতীয় সম্ভাব্য রোগ হলো {name} ({pct}%)।',
    'es': 'El segundo candidato más probable es {name} ({pct}%).',
    'fr': 'Le deuxième candidat le plus probable est {name} ({pct}%).',
    'ta': 'இரண்டாவது சாத்தியமான நோய் {name} ({pct}%) ஆகும்.',
    'te': 'రెండవ సంభావ్య వ్యాధి {name} ({pct}%).',
    'mr': 'दुसरा संभाव्य रोग {name} ({pct}%) आहे.',
}


def localize_prediction_response(response: dict, lang: str = 'en') -> dict:
    if not isinstance(response, dict):
        return response
    lang = (lang or 'en').strip().lower()
    if lang not in ('en', 'hi', 'bn', 'es', 'fr', 'ta', 'te', 'mr'):
        lang = 'en'
    response['language'] = lang
    if lang == 'en':
        return response

    if isinstance(response.get('disease_info'), dict):
        response['disease_info'] = localize_disease_info(response['disease_info'], lang)

    if isinstance(response.get('top3_disease_info'), list):
        loc_t3d = []
        for entry in response['top3_disease_info']:
            if not isinstance(entry, dict):
                continue
            item = dict(entry)
            if isinstance(item.get('disease_info'), dict):
                item['disease_info'] = localize_disease_info(item['disease_info'], lang)
                item['display_name'] = item['disease_info'].get('name') or _tr_text(_format_display_name(item.get('class')), lang)
            loc_t3d.append(item)
        response['top3_disease_info'] = loc_t3d

    if isinstance(response.get('top3_predictions'), list):
        t3_name_lookup = {
            e.get('class'): e.get('display_name')
            for e in response.get('top3_disease_info', [])
            if isinstance(e, dict) and e.get('class')
        }
        loc_t3 = []
        for pred in response['top3_predictions']:
            if not isinstance(pred, dict):
                continue
            p = dict(pred)
            cls = p.get('class', '')
            fallback_name = _tr_text(_format_display_name(cls), lang)
            p['display_name'] = t3_name_lookup.get(cls) or fallback_name
            loc_t3.append(p)
        response['top3_predictions'] = loc_t3

    if isinstance(response.get('differential_note'), dict):
        dn = dict(response['differential_note'])
        r_cls = dn.get('runner_up_class', '')
        r_name = dn.get('runner_up_name') or _format_display_name(r_cls)
        loc_r_name = _tr_text(r_name, lang)
        pct = round(float(dn.get('runner_up_confidence') or 0.0) * 100)
        dn['runner_up_name'] = loc_r_name
        dn['message'] = RUNNER_UP_MSG_TEMPLATES.get(lang, RUNNER_UP_MSG_TEMPLATES['en']).format(name=loc_r_name, pct=pct)
        if dn.get('clue'):
            dn['clue'] = _tr_text(dn['clue'], lang)
        response['differential_note'] = dn

    if isinstance(response.get('leaf_health_summary'), dict):
        lhs = dict(response['leaf_health_summary'])
        for k in ('stress_signal', 'lighting', 'sharpness'):
            if lhs.get(k):
                lhs[k] = _tr_text(lhs[k], lang)
        response['leaf_health_summary'] = lhs

    if isinstance(response.get('ai_help'), dict):
        ah = dict(response['ai_help'])
        for k in ('message', 'safety_note'):
            if ah.get(k):
                ah[k] = _tr_text(ah[k], lang)
        for k in ('quality_advice', 'follow_up_steps'):
            if isinstance(ah.get(k), list):
                ah[k] = _tr_list(ah[k], lang)
        response['ai_help'] = ah

    if isinstance(response.get('ai_unknown_diagnosis'), dict):
        ud = dict(response['ai_unknown_diagnosis'])
        for k in ('message', 'description', 'next_step', 'safety_note'):
            if ud.get(k):
                ud[k] = _tr_text(ud[k], lang)
        for k in ('symptoms', 'treatment', 'prevention'):
            if isinstance(ud.get(k), list):
                ud[k] = _tr_list(ud[k], lang)
        if isinstance(ud.get('suspected_stress_pattern'), list):
            ud['suspected_stress_pattern'] = [
                _tr_text(str(s).replace('_', ' '), lang) for s in ud['suspected_stress_pattern']
            ]
        response['ai_unknown_diagnosis'] = ud

    return response


# We auto-generate `disease_info_extended.json` once so every class has richer fields.
DISEASE_INFO_JSON = {}
_DISEASE_INFO_SOURCE = 'disease_info_extended.json' if os.path.exists('disease_info_extended.json') else 'disease_info.json'
try:
    if os.path.exists(_DISEASE_INFO_SOURCE):
        with open(_DISEASE_INFO_SOURCE, 'r', encoding='utf-8') as f:
            DISEASE_INFO_JSON = json.load(f) or {}
except Exception:
    DISEASE_INFO_JSON = {}


def get_disease_json_info(class_name: str):
    """Get disease info from JSON, lazily upgrading to extended JSON when available."""
    global DISEASE_INFO_JSON, _DISEASE_INFO_SOURCE
    if not class_name:
        return None

    # If we started before `disease_info_extended.json` existed, upgrade on demand.
    try:
        if os.path.exists('disease_info_extended.json') and _DISEASE_INFO_SOURCE != 'disease_info_extended.json':
            with open('disease_info_extended.json', 'r', encoding='utf-8') as f:
                DISEASE_INFO_JSON = json.load(f) or {}
            _DISEASE_INFO_SOURCE = 'disease_info_extended.json'
    except Exception:
        pass

    if isinstance(DISEASE_INFO_JSON, dict):
        return DISEASE_INFO_JSON.get(class_name)
    return None


def _class_to_crop_and_problem(class_name: str):
    if not class_name:
        return "Unknown", "Unknown"
    if "___" in class_name:
        crop, problem = class_name.split("___", 1)
        return crop.strip(), problem.strip()
    return class_name.strip(), "Unknown"


def _infer_problem_type(class_name: str):
    label = (class_name or "").lower()
    if "healthy" in label:
        return "Healthy"
    if any(k in label for k in ("virus", "tungro", "mosaic", "curl", "ringspot")):
        return "Viral"
    if any(k in label for k in ("bacterial", "canker")):
        return "Bacterial"
    if any(k in label for k in ("mite", "mites", "weevil", "midge")):
        return "Pest"
    if any(k in label for k in (
        "rust", "blight", "mold", "mould", "rot", "scab", "spot", "mildew",
        "leaf_blight", "cercospora", "anthracnose", "die_back", "wilt",
        "sigatoka", "blast", "septoria", "blotch", "blister", "smut"
    )):
        return "Fungal"
    return "Other / Unknown"


def _infer_severity(class_name: str):
    label = (class_name or "").lower()
    if "healthy" in label:
        return "None"
    if any(k in label for k in (
        "late_blight", "haunglongbing", "yellow_leaf_curl_virus",
        "leaf_blast", "tungro", "yellow_rust", "sigatoka", "red_rot",
        "fusarium_wilt", "verticillium_wilt"
    )):
        return "High"
    if any(k in label for k in (
        "mosaic", "black_rot", "esca", "bacterial_blight",
        "bacterial_canker", "die_back", "anthracnose"
    )):
        return "Medium-High"
    return "Medium"


def _infer_urgency(class_name: str, severity: str):
    label = (class_name or "").lower()
    if "healthy" in label:
        return "Routine monitoring"
    if any(k in label for k in (
        "late_blight", "haunglongbing", "yellow_leaf_curl_virus",
        "leaf_blast", "tungro", "yellow_rust", "sigatoka", "red_rot"
    )):
        return "Immediate (within 24 hours)"
    if severity in ("High", "Medium-High", "Medium–High"):
        return "Prompt (1–3 days)"
    return "Moderate (within 3–7 days)"


def _infer_causal_agent(class_name: str, problem_type: str):
    agents = {
        "Apple___Apple_scab": "Venturia inaequalis (Fungus)",
        "Apple___Black_rot": "Botryosphaeria obtusa (Fungus)",
        "Apple___Cedar_apple_rust": "Gymnosporangium juniperi-virginianae (Fungus)",
        "Cherry___Powdery_mildew": "Podosphaera clandestina (Fungus)",
        "Corn___Cercospora_leaf_spot Gray_leaf_spot": "Cercospora zeae-maydis (Fungus)",
        "Corn___Common_rust": "Puccinia sorghi (Fungus)",
        "Corn___Northern_Leaf_Blight": "Exserohilum turcicum (Fungus)",
        "Grape___Black_rot": "Guignardia bidwellii (Fungus)",
        "Grape___Esca_(Black_Measles)": "Phaeoacremonium / Phaeomoniella complex (Fungal trunk complex)",
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Pseudocercospora vitis (Fungus)",
        "Orange___Haunglongbing_(Citrus_greening)": "Candidatus Liberibacter asiaticus (Phloem-limited bacterium)",
        "Peach___Bacterial_spot": "Xanthomonas arboricola pv. pruni (Bacterium)",
        "Pepper,_bell___Bacterial_spot": "Xanthomonas euvesicatoria / campestris (Bacterium)",
        "Potato___Early_blight": "Alternaria solani (Fungus)",
        "Potato___Late_blight": "Phytophthora infestans (Oomycete water mold)",
        "Squash___Powdery_mildew": "Podosphaera xanthii / Erysiphe cichoracearum (Fungus)",
        "Strawberry___Leaf_scorch": "Diplocarpon earlianum (Fungus)",
        "Tomato___Bacterial_spot": "Xanthomonas perforans / vesicatoria (Bacterium)",
        "Tomato___Early_blight": "Alternaria solani (Fungus)",
        "Tomato___Late_blight": "Phytophthora infestans (Oomycete water mold)",
        "Tomato___Leaf_Mold": "Passalora fulva (Fungus)",
        "Tomato___Septoria_leaf_spot": "Septoria lycopersici (Fungus)",
        "Tomato___Spider_mites Two-spotted_spider_mite": "Tetranychus urticae (Two-spotted spider mite)",
        "Tomato___Target_Spot": "Corynespora cassiicola (Fungus)",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato yellow leaf curl virus (Begomovirus, whitefly-borne)",
        "Tomato___Tomato_mosaic_virus": "Tomato mosaic virus (Tobamovirus, contact-transmitted)",
        "Mango___Anthracnose": "Colletotrichum gloeosporioides (Fungus)",
        "Mango___Bacterial_Canker": "Xanthomonas citri pv. mangiferaeindicae (Bacterium)",
        "Mango___Cutting_Weevil": "Deporaus marginatus (Mango leaf-cutting weevil)",
        "Mango___Die_Back": "Lasiodiplodia theobromae (Fungus)",
        "Mango___Gall_Midge": "Procontarinia matteiana (Mango gall midge)",
        "Mango___Powdery_Mildew": "Oidium mangiferae (Fungus)",
        "Mango___Sooty_Mould": "Capnodium spp. (Sooty mould on insect honeydew)",
        "Cotton___Alternaria_leaf_spot": "Alternaria macrospora (Fungus)",
        "Cotton___Bacterial_blight": "Xanthomonas citri pv. malvacearum (Bacterium)",
        "Cotton___Fusarium_wilt": "Fusarium oxysporum f. sp. vasinfectum (Soil-borne fungus)",
        "Cotton___Verticillium_wilt": "Verticillium dahliae (Soil-borne fungus)",
        "Banana___Cordana_leaf_spot": "Cordana musae (Fungus)",
        "Banana___Pestalotiopsis_leaf_spot": "Pestalotiopsis spp. (Fungus)",
        "Banana___Sigatoka": "Pseudocercospora fijiensis / musicola (Fungus)",
        "Rice___Bacterial_leaf_blight": "Xanthomonas oryzae pv. oryzae (Bacterium)",
        "Rice___Brown_spot": "Bipolaris oryzae (Fungus)",
        "Rice___Leaf_blast": "Magnaporthe oryzae (Fungus)",
        "Rice___Tungro": "Rice tungro bacilliform & spherical viruses (Leafhopper-borne)",
        "Wheat___Brown_rust": "Puccinia triticina (Fungus)",
        "Wheat___Septoria": "Zymoseptoria tritici (Fungus)",
        "Wheat___Yellow_rust": "Puccinia striiformis f. sp. tritici (Fungus)",
        "Sugarcane___Red_rot": "Colletotrichum falcatum (Fungus)",
        "Sugarcane___Mosaic": "Sugarcane mosaic virus (Potyvirus, aphid-borne)",
        "Citrus___Canker": "Xanthomonas citri subsp. citri (Bacterium)",
        "Chili___Leaf_curl": "Chilli leaf curl virus (Begomovirus, whitefly-borne)",
        "Chili___Anthracnose": "Colletotrichum capsici / scovillei (Fungus)",
        "Onion___Purple_blotch": "Alternaria porri (Fungus)",
        "Mustard___Alternaria_blight": "Alternaria brassicae (Fungus)",
        "Tea___Blister_blight": "Exobasidium vexans (Fungus)",
        "Coffee___Leaf_rust": "Hemileia vastatrix (Fungus)",
        "Groundnut___Early_leaf_spot": "Passalora arachidicola (Fungus)",
        "Soybean___Rust": "Phakopsora pachyrhizi (Fungus)",
        "Pomegranate___Bacterial_blight": "Xanthomonas axonopodis pv. punicae (Bacterium)",
        "Eggplant___Phomopsis_blight": "Phomopsis vexans (Fungus)",
        "Okra___Yellow_vein_mosaic": "Bhendi yellow vein mosaic virus (Begomovirus, whitefly-borne)",
        "Cucumber___Downy_mildew": "Pseudoperonospora cubensis (Oomycete water mold)",
        "Papaya___Ringspot": "Papaya ringspot virus (Potyvirus, aphid-borne)",
    }
    if class_name in agents:
        return agents[class_name]
    if problem_type == "Healthy":
        return "None (Healthy foliage)"
    return f"Suspected {problem_type.lower()} pathogen or stressor"


def enrich_disease_info(class_name: str, info: dict):
    """Add richer, evaluator-friendly details with safe defaults."""
    crop, problem = _class_to_crop_and_problem(class_name)
    problem_type = _infer_problem_type(class_name)
    severity = _infer_severity(class_name)
    urgency = _infer_urgency(class_name, severity)
    causal_agent = _infer_causal_agent(class_name, problem_type)

    enriched = dict(info or {})
    enriched.setdefault("crop_type", crop)
    enriched.setdefault("problem", problem.replace("_", " "))
    enriched.setdefault("problem_type", problem_type)
    enriched.setdefault("severity", severity)
    enriched.setdefault("urgency", urgency)
    enriched.setdefault("causal_agent", causal_agent)
    enriched.setdefault("affected_parts", ["Leaves"] if problem_type == "Healthy" else ["Leaves", "Canopy foliage"])
    enriched.setdefault(
        "differential_clues",
        "Uniform green blade without necrotic rings, pustules, or powdery coating."
        if problem_type == "Healthy"
        else "Compare lesion border shape, ring patterns, and leaf underside sporulation against runner-up candidates.",
    )

    # Spread/conditions are generic, meant as guidance (not a substitute for field confirmation).
    if problem_type == "Healthy":
        enriched.setdefault(
            "spread",
            "Not applicable. The leaf appears healthy based on the model’s training classes.",
        )
        enriched.setdefault(
            "favorable_conditions",
            ["Continue normal care: balanced nutrition, correct irrigation, and regular scouting."],
        )
        enriched.setdefault(
            "quick_actions",
            ["Keep monitoring weekly.", "Maintain sanitation: remove old/dead leaves.", "Avoid unnecessary sprays."],
        )
        enriched.setdefault(
            "organic_management",
            ["Maintain compost-rich soil, drip irrigation, and weekly scouting."],
        )
        enriched.setdefault(
            "targeted_control",
            ["No chemical intervention needed."],
        )
        enriched.setdefault(
            "when_to_seek_help",
            ["If new spots/spreading lesions appear, or if the plant shows rapid wilting/stunting."],
        )
    else:
        enriched.setdefault(
            "spread",
            "Often spreads via splashing water, wind-blown spores/insects, contaminated tools, or infected plant debris.",
        )
        enriched.setdefault(
            "favorable_conditions",
            [
                "High humidity / leaf wetness for long periods",
                "Overcrowded plants with poor airflow",
                "Overhead irrigation and frequent rain",
            ],
        )
        enriched.setdefault(
            "quick_actions",
            [
                "Remove heavily infected leaves (do not compost).",
                "Improve airflow (spacing/pruning) and water at soil level.",
                "Start a suitable control program (fungicide/bactericide/insect control) based on the problem type.",
            ],
        )
        enriched.setdefault(
            "organic_management",
            [
                "Prune lower/infected foliage and dispose away from the bed.",
                "Mulch soil to prevent rain splash and water only at the root zone.",
                "Use approved bio-controls (e.g., sulfur, copper, or neem/soap depending on pathogen/pest).",
            ],
        )
        enriched.setdefault(
            "targeted_control",
            list(enriched.get("treatment") or ["Apply labeled targeted control after confirming symptom match."]),
        )
        enriched.setdefault(
            "when_to_seek_help",
            [
                "If symptoms spread rapidly in 24–72 hours.",
                "If most of the plant canopy is affected.",
                "If you need confirmation for pesticide selection or large-scale field management.",
            ],
        )

    enriched.setdefault(
        "do_not",
        [
            "Do not over-spray without identifying the problem type.",
            "Do not water foliage late in the day (reduces drying time).",
        ],
    )
    enriched.setdefault(
        "note",
        "This is AI-assisted guidance from image-based classification. For critical decisions, confirm with local agronomy/extension advice.",
    )
    return enriched


def _specific_details_for_class(class_name: str) -> dict:
    """
    Disease-specific guidance (spread/conditions/actions) for PlantVillage classes.
    This prevents the "More details" section from looking identical across diseases.
    """
    c = (class_name or "").strip()
    lc = c.lower()

    # Healthy classes: consistent but still specific.
    if "___healthy" in lc:
        crop, _ = _class_to_crop_and_problem(c)
        return {
            "problem_type": "Healthy",
            "severity": "None",
            "spread": "Not applicable. No disease symptoms detected in this training class.",
            "favorable_conditions": [
                "Adequate sunlight and airflow",
                "Balanced irrigation (avoid water stress)",
                "Balanced nutrition (avoid excess nitrogen)",
            ],
            "quick_actions": [
                "Keep monitoring weekly for new spots or pests.",
                "Remove old/dead leaves and keep the area clean.",
                "Water at soil level when possible.",
            ],
            "when_to_seek_help": [
                f"If {crop} leaves begin showing rapid spots, mold growth, wilting, or stunting.",
            ],
            "do_not": [
                "Do not spray pesticides/fungicides without a clear need.",
                "Do not overwater (root stress can mimic disease).",
            ],
        }

    # Hand-tuned, class-specific guidance for the most common 38 classes.
    # (Short, actionable and distinct per class; not a substitute for local agronomy advice.)
    SPECIAL = {
        "Apple___Apple_scab": {
            "problem_type": "Fungal",
            "severity": "Medium",
            "spread": "Spores survive on fallen leaves; spread by rain splash and wind during cool, wet spring weather.",
            "favorable_conditions": ["Cool (10–20°C), wet spring", "Long leaf wetness periods", "Dense canopy / poor airflow"],
            "quick_actions": ["Remove fallen leaves/mummified fruit", "Prune to open canopy", "Apply scab fungicide early season (bud break to petal fall)"],
            "when_to_seek_help": ["If repeated infections occur yearly despite sanitation and sprays."],
            "do_not": ["Do not leave infected leaf litter under the tree."],
        },
        "Apple___Black_rot": {
            "problem_type": "Fungal",
            "severity": "Medium–High",
            "spread": "Overwinters in cankers and mummified fruit; spores spread by rain and wind to leaves and fruit.",
            "favorable_conditions": ["Warm, humid weather", "Wounds on fruit/branches", "Poor sanitation"],
            "quick_actions": ["Prune cankers and dead wood", "Remove mummified fruit", "Protect fruit with fungicide during infection periods"],
            "when_to_seek_help": ["If cankers are extensive or trunk is affected."],
            "do_not": ["Do not keep infected fruit on the tree or ground."],
        },
        "Apple___Cedar_apple_rust": {
            "problem_type": "Fungal",
            "severity": "Medium",
            "spread": "Requires juniper/cedar host; spores move from cedar galls to apple leaves in spring via wind.",
            "favorable_conditions": ["Wet spring weather", "Nearby juniper/cedar hosts", "Susceptible varieties"],
            "quick_actions": ["Apply rust fungicide at pink stage and after bloom", "Remove nearby galls if feasible", "Use resistant varieties when replanting"],
            "when_to_seek_help": ["If nearby cedar hosts are widespread (landscape-level management)."],
            "do_not": ["Do not rely on late sprays after heavy spotting appears."],
        },
        "Cherry___Powdery_mildew": {
            "problem_type": "Fungal",
            "severity": "Medium",
            "spread": "Airborne spores spread between leaves; thrives without free water but with high humidity.",
            "favorable_conditions": ["Warm days, cool nights", "Shaded/dense canopy", "Moderate–high humidity"],
            "quick_actions": ["Prune for airflow", "Remove heavily infected leaves", "Use sulfur/systemic fungicide as labeled"],
            "when_to_seek_help": ["If infections persist in multiple flushes or fruit is affected."],
            "do_not": ["Do not apply sulfur in very hot conditions (risk of burn)."],
        },
        "Corn___Cercospora_leaf_spot Gray_leaf_spot": {
            "problem_type": "Fungal",
            "severity": "Medium–High",
            "spread": "Survives on corn residue; spores spread by wind and rain splash within fields.",
            "favorable_conditions": ["Warm, humid weather", "Continuous corn with heavy residue", "Dense canopy"],
            "quick_actions": ["Rotate away from corn", "Manage residue (tillage where appropriate)", "Consider fungicide near tasseling if risk is high"],
            "when_to_seek_help": ["If lesions appear early and rapidly increase before tasseling."],
            "do_not": ["Do not ignore early disease in high-residue continuous corn."],
        },
        "Corn___Common_rust": {
            "problem_type": "Fungal",
            "severity": "Medium",
            "spread": "Wind-blown spores from regional sources; spreads leaf-to-leaf under suitable weather.",
            "favorable_conditions": ["Cool–moderate temps", "Dewy mornings/high humidity", "Susceptible hybrids"],
            "quick_actions": ["Scout upper canopy", "Use resistant hybrids next season", "Fungicide only if severe and early"],
            "when_to_seek_help": ["If pustules are dense and plants are young (yield risk)."],
            "do_not": ["Do not overuse fungicide when rust pressure is low."],
        },
        "Corn___Northern_Leaf_Blight": {
            "problem_type": "Fungal",
            "severity": "Medium–High",
            "spread": "Residue-borne spores spread by wind/rain; lesions expand quickly in humid weather.",
            "favorable_conditions": ["Moderate temperatures", "High humidity/leaf wetness", "Susceptible hybrids"],
            "quick_actions": ["Rotate crops", "Use resistant hybrids", "Fungicide if early onset and rapid spread"],
            "when_to_seek_help": ["If lesions reach ear leaf before grain fill."],
            "do_not": ["Do not plant susceptible hybrids back-to-back in high-residue fields."],
        },
        "Grape___Black_rot": {
            "problem_type": "Fungal",
            "severity": "Medium–High",
            "spread": "Overwinters in mummified berries; spores spread by rain splash/wind to leaves and clusters.",
            "favorable_conditions": ["Warm, wet weather", "Dense canopy", "Poor sanitation (mummies)"],
            "quick_actions": ["Remove mummified berries", "Prune/trellis for airflow", "Fungicide from bloom through fruit set if risk is high"],
            "when_to_seek_help": ["If cluster infection is widespread (crop loss risk)."],
            "do_not": ["Do not leave mummies on vines or the ground."],
        },
        "Grape___Esca_(Black_Measles)": {
            "problem_type": "Fungal",
            "severity": "Medium–High",
            "spread": "Trunk disease enters via pruning wounds; progresses inside wood over seasons.",
            "favorable_conditions": ["Large pruning wounds", "Older vines", "Stress (drought/poor nutrition)"],
            "quick_actions": ["Remove dead arms/wood", "Protect pruning wounds", "Improve vine vigor (water/nutrition)"],
            "when_to_seek_help": ["If multiple vines show chronic decline (trunk disease management)."],
            "do_not": ["Do not make large pruning cuts during wet periods without protection."],
        },
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
            "problem_type": "Fungal",
            "severity": "Medium",
            "spread": "Spores spread by rain splash and wind; survives on infected leaves and debris.",
            "favorable_conditions": ["Humid weather", "Poor airflow", "Overhead irrigation"],
            "quick_actions": ["Remove infected leaves when feasible", "Improve canopy airflow", "Protectant fungicide if severe"],
            "when_to_seek_help": ["If defoliation becomes significant and repeats yearly."],
            "do_not": ["Do not keep dense canopy that stays wet for long."],
        },
        "Orange___Haunglongbing_(Citrus_greening)": {
            "problem_type": "Bacterial",
            "severity": "High",
            "spread": "Spread by Asian citrus psyllid; also through infected planting material (grafts/trees).",
            "favorable_conditions": ["Presence of psyllids", "Warm citrus-growing climates", "Unmanaged infected trees nearby"],
            "quick_actions": ["Confirm with lab/extension if suspected", "Control psyllids aggressively", "Remove infected trees as recommended locally"],
            "when_to_seek_help": ["Immediately—HLB requires expert/extension guidance and coordinated management."],
            "do_not": ["Do not move plant material from infected areas.", "Do not delay psyllid control."],
        },
        "Peach___Bacterial_spot": {
            "problem_type": "Bacterial",
            "severity": "Medium",
            "spread": "Bacteria spread by rain splash and wind-driven rain; enters through natural openings and wounds.",
            "favorable_conditions": ["Warm, wet weather", "Overhead irrigation", "Susceptible cultivars"],
            "quick_actions": ["Avoid overhead irrigation", "Copper sprays as labeled (timing matters)", "Prune for airflow and rapid drying"],
            "when_to_seek_help": ["If fruit infection is high or defoliation is severe."],
            "do_not": ["Do not apply excessive copper (phytotoxicity risk)."],
        },
        "Pepper,_bell___Bacterial_spot": {
            "problem_type": "Bacterial",
            "severity": "Medium–High",
            "spread": "Seed/transplant-borne and spreads by splashing water, tools, and handling when wet.",
            "favorable_conditions": ["Warm, humid weather", "Overhead watering", "Working plants while wet"],
            "quick_actions": ["Use clean seed/transplants", "Copper + mancozeb programs as labeled", "Avoid handling wet plants"],
            "when_to_seek_help": ["If the disease spreads rapidly across beds/plots."],
            "do_not": ["Do not reuse contaminated trays/tools without disinfection."],
        },
        "Potato___Early_blight": {
            "problem_type": "Fungal",
            "severity": "Medium",
            "spread": "Survives on debris; spores spread by wind and rain splash; starts on older leaves.",
            "favorable_conditions": ["Warm weather", "Alternating wet/dry periods", "Nutrient stress"],
            "quick_actions": ["Remove lower infected leaves", "Maintain nutrition (avoid stress)", "Protectant fungicide program if needed"],
            "when_to_seek_help": ["If lesions move rapidly into upper canopy before tuber bulking."],
            "do_not": ["Do not leave infected debris in field after harvest."],
        },
        "Potato___Late_blight": {
            "problem_type": "Fungal",
            "severity": "High",
            "spread": "Airborne sporangia spread quickly in cool, wet weather; can infect foliage and tubers.",
            "favorable_conditions": ["Cool (10–20°C), wet weather", "Fog/dew/long leaf wetness", "Nearby infected fields/cull piles"],
            "quick_actions": ["Act immediately: apply late blight fungicide", "Remove/kill vines if severe", "Avoid irrigating foliage; protect tubers"],
            "when_to_seek_help": ["Immediately—late blight can destroy crop rapidly."],
            "do_not": ["Do not keep cull piles exposed.", "Do not delay treatment when suspected."],
        },
        "Squash___Powdery_mildew": {
            "problem_type": "Fungal",
            "severity": "Medium",
            "spread": "Airborne spores spread easily between plants; can occur without free water.",
            "favorable_conditions": ["Warm days/cool nights", "Shaded leaves", "Crowded vines"],
            "quick_actions": ["Increase airflow (train/prune)", "Remove badly infected leaves", "Fungicide/biocontrol sprays as labeled"],
            "when_to_seek_help": ["If leaves die back quickly causing fruit sunscald."],
            "do_not": ["Do not apply oils close to sulfur sprays (burn risk)."],
        },
        "Strawberry___Leaf_scorch": {
            "problem_type": "Fungal",
            "severity": "Medium",
            "spread": "Spores spread by splashing water and contaminated tools; survives on old leaves.",
            "favorable_conditions": ["Warm, humid conditions", "Overhead irrigation", "Dense plantings"],
            "quick_actions": ["Remove old/infected leaves", "Improve airflow", "Fungicide if needed and permitted"],
            "when_to_seek_help": ["If repeated defoliation reduces fruiting significantly."],
            "do_not": ["Do not keep wet foliage for long periods."],
        },
        "Tomato___Bacterial_spot": {
            "problem_type": "Bacterial",
            "severity": "Medium–High",
            "spread": "Seed/transplant-borne; spreads by splash, tools, and handling wet foliage.",
            "favorable_conditions": ["Warm, wet weather", "Overhead irrigation", "High wind-driven rain"],
            "quick_actions": ["Avoid overhead watering", "Copper-based sprays as labeled", "Remove heavily infected leaves and sanitize tools"],
            "when_to_seek_help": ["If fruit lesions are widespread or spread is rapid."],
            "do_not": ["Do not work plants when wet."],
        },
        "Tomato___Early_blight": {
            "problem_type": "Fungal",
            "severity": "Medium",
            "spread": "Residue-borne spores splash up from soil; begins on lower leaves and moves upward.",
            "favorable_conditions": ["Warm weather", "Leaf wetness from rain/irrigation", "Stressed plants"],
            "quick_actions": ["Mulch to reduce soil splash", "Remove infected lower leaves", "Fungicide program if progressing"],
            "when_to_seek_help": ["If defoliation progresses quickly during fruiting."],
            "do_not": ["Do not leave infected debris or volunteer plants."],
        },
        "Tomato___Late_blight": {
            "problem_type": "Fungal",
            "severity": "High",
            "spread": "Airborne sporangia spread rapidly; infects leaves, stems, and fruit in cool, wet weather.",
            "favorable_conditions": ["Cool, wet conditions", "Long leaf wetness", "Nearby infected plantings"],
            "quick_actions": ["Treat immediately with late blight fungicide", "Remove infected plants if severe", "Do not compost infected material"],
            "when_to_seek_help": ["Immediately—can wipe out tomatoes quickly."],
            "do_not": ["Do not delay control once suspected."],
        },
        "Tomato___Leaf_Mold": {
            "problem_type": "Fungal",
            "severity": "Medium",
            "spread": "Spores spread in humid environments; common in greenhouses/high humidity.",
            "favorable_conditions": ["High humidity (>85%)", "Poor ventilation", "Leaf wetness/condensation"],
            "quick_actions": ["Improve ventilation and reduce humidity", "Remove infected leaves", "Fungicide if needed"],
            "when_to_seek_help": ["If greenhouse outbreaks recur frequently."],
            "do_not": ["Do not keep foliage wet overnight."],
        },
        "Tomato___Septoria_leaf_spot": {
            "problem_type": "Fungal",
            "severity": "Medium",
            "spread": "Spores splash from soil/debris; starts low and moves upward under wet conditions.",
            "favorable_conditions": ["Frequent rain/overhead watering", "Warm temperatures", "Dense foliage"],
            "quick_actions": ["Remove lower infected leaves", "Mulch to reduce splash", "Protectant fungicide as labeled"],
            "when_to_seek_help": ["If defoliation becomes heavy and fruit sunscald risk increases."],
            "do_not": ["Do not reuse contaminated stakes/cages without cleaning."],
        },
        "Tomato___Spider_mites Two-spotted_spider_mite": {
            "problem_type": "Pest",
            "severity": "Medium–High",
            "spread": "Mites spread by wind, tools, and plant-to-plant contact; outbreaks explode in hot, dry weather.",
            "favorable_conditions": ["Hot, dry conditions", "Dusty environments", "Stressed plants"],
            "quick_actions": ["Check leaf undersides for mites/webbing", "Increase humidity / wash leaves with water", "Use miticides/insecticidal soap as labeled"],
            "when_to_seek_help": ["If webs are visible and leaves bronze quickly (fast population growth)."],
            "do_not": ["Do not use broad-spectrum insecticides that kill beneficial predators unnecessarily."],
        },
        "Tomato___Target_Spot": {
            "problem_type": "Fungal",
            "severity": "Medium",
            "spread": "Spores spread by wind and splashing water; survives on crop residue.",
            "favorable_conditions": ["Warm, humid weather", "Leaf wetness", "Dense canopy"],
            "quick_actions": ["Improve airflow", "Remove infected leaves", "Fungicide program if increasing"],
            "when_to_seek_help": ["If fruit lesions increase near harvest."],
            "do_not": ["Do not keep dense, wet foliage."],
        },
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
            "problem_type": "Viral",
            "severity": "High",
            "spread": "Transmitted by whiteflies; spreads quickly between plants, especially in warm climates.",
            "favorable_conditions": ["Whitefly pressure", "Warm temperatures", "Weed hosts nearby"],
            "quick_actions": ["Control whiteflies (traps/insecticides as labeled)", "Remove severely infected plants", "Use resistant varieties next season"],
            "when_to_seek_help": ["If many plants show curling/stunting (vector outbreak)."],
            "do_not": ["Do not move infected plants to new areas."],
        },
        "Tomato___Tomato_mosaic_virus": {
            "problem_type": "Viral",
            "severity": "Medium–High",
            "spread": "Spreads mechanically via hands/tools and contaminated plant material; very stable virus.",
            "favorable_conditions": ["Handling plants frequently", "Shared tools", "Infected transplants"],
            "quick_actions": ["Remove infected plants", "Disinfect tools/hands", "Avoid tobacco handling near plants"],
            "when_to_seek_help": ["If repeated infections occur despite hygiene measures."],
            "do_not": ["Do not compost infected plant material.", "Do not reuse trays without disinfection."],
        },
    }

    # Normalize a few known label variants (for safety)
    if c in SPECIAL:
        return SPECIAL[c]

    # ---------------------------------------------------------------------
    # Fallback for ALL remaining classes: class-specific generation.
    # This ensures each class gets unique, meaningful details.
    # ---------------------------------------------------------------------
    crop, problem = _class_to_crop_and_problem(c)
    problem_text = (problem or "Unknown").replace("_", " ").strip()
    p = problem_text.lower()
    ptype = _infer_problem_type(c)
    severity = _infer_severity(c)

    spread = (
        f"{problem_text} in {crop} usually spreads through contaminated plant debris, "
        "wind/rain movement, or transfer through tools and handling."
    )
    favorable = [
        f"Field/canopy conditions that favor {problem_text.lower()} progression",
        "Extended leaf wetness or high humidity",
        f"Crop stress in {crop} (water/nutrient imbalance)",
    ]
    quick = [
        f"Isolate and remove heavily affected {crop} leaves showing {problem_text.lower()} symptoms.",
        "Improve airflow and avoid wet foliage where possible.",
        "Apply class-appropriate control (fungal/bacterial/viral/vector/pest) after confirmation.",
    ]
    expert = [
        f"If {problem_text.lower()} keeps spreading despite first control steps.",
        f"If yield/fruit quality in {crop} is clearly dropping.",
    ]
    do_not = [
        "Do not over-apply chemicals without confirming disease type.",
        "Do not move infected plant material to clean areas.",
    ]

    # Keyword refinements for better specificity across all classes.
    if "rust" in p:
        spread = f"{problem_text} spreads mainly via wind-borne spores between leaves and nearby plants."
        favorable = ["Cool to mild temperatures", "Dew/high humidity", "Susceptible varieties and dense canopy"]
        quick = ["Scout upper leaves frequently", "Remove heavily infected leaves where feasible", "Use rust-targeting fungicide when threshold is exceeded"]
    elif "blight" in p:
        spread = f"{problem_text} can progress quickly through spores moved by wind and splashing water."
        favorable = ["Frequent rain or overhead irrigation", "Long leaf wetness duration", "Dense canopy with poor drying"]
        quick = ["Act early at first lesions", "Protect healthy foliage with recommended fungicide", "Reduce leaf wetness and improve drainage/airflow"]
    elif "spot" in p:
        spread = f"{problem_text} spreads by splash, wind, tools, and repeated contact in wet fields."
        favorable = ["Warm-humid weather", "Overhead irrigation", "Frequent handling when leaves are wet"]
        quick = ["Sanitize tools/hands", "Avoid handling crops while wet", "Remove strongly infected leaves and start targeted control"]
    elif "rot" in p:
        spread = f"{problem_text} often originates from infected debris/wounds and expands under humid conditions."
        favorable = ["High humidity", "Plant wounds/mechanical injury", "Poor sanitation around crop residues"]
        quick = ["Remove rotted/infected tissue quickly", "Protect against new wounds", "Improve sanitation around plants"]
    elif "mildew" in p:
        spread = f"{problem_text} spreads through airborne spores across nearby leaves."
        favorable = ["Humid air", "Shaded canopy", "Crowded planting"]
        quick = ["Increase sunlight/air movement", "Remove high-load infected leaves", "Use mildew-targeted sprays as labeled"]
    elif "mold" in p:
        spread = f"{problem_text} spreads in humid enclosed canopies via spores."
        favorable = ["High relative humidity", "Poor ventilation", "Condensation on leaves"]
        quick = ["Lower humidity", "Ventilate crop canopy/structure", "Remove infected leaves and apply targeted control"]
    elif "scab" in p:
        spread = f"{problem_text} usually starts from infected debris and spreads via rain splash."
        favorable = ["Cool/wet periods", "Frequent rain splash", "Orchard/field sanitation gaps"]
        quick = ["Clean fallen infected debris", "Open canopy for faster drying", "Use preventive/protective sprays at key growth stages"]
    elif "virus" in p:
        spread = f"{problem_text} is commonly vector- or contact-transmitted (e.g., whiteflies/tools/plant material)."
        favorable = ["High vector pressure", "Presence of alternate hosts/weeds", "Warm conditions supporting vectors"]
        quick = ["Control vectors immediately", "Rogue severely infected plants", "Use clean planting material and hygiene protocols"]
        expert = [f"Seek extension/agronomy support early for {problem_text.lower()} containment."]
        do_not = ["Do not move infected seedlings/transplants.", "Do not delay vector control."]
    elif "mite" in p:
        spread = f"{problem_text} spreads by wind, contact, and tools, especially in hot/dry environments."
        favorable = ["Hot dry weather", "Dusty fields", "Plant stress"]
        quick = ["Inspect undersides of leaves", "Use miticide/biocontrol strategy", "Reduce plant stress and dust"]
    elif "greening" in p or "haunglongbing" in p:
        spread = f"{problem_text} spreads via psyllid vectors and infected propagation material."
        favorable = ["Vector presence", "Warm climate", "Nearby unmanaged infected hosts"]
        quick = ["Immediate vector management", "Remove confirmed infected trees as advised", "Use certified clean planting stock"]
        expert = [f"Immediate expert support is recommended for {problem_text.lower()}."]

    return {
        "problem_type": ptype,
        "severity": severity,
        "spread": spread,
        "favorable_conditions": favorable,
        "quick_actions": quick,
        "when_to_seek_help": expert,
        "do_not": do_not,
    }


def _resolve_known_class_alias(class_name: str) -> str:
    """Map dataset-folder aliases/variants to canonical class keys when possible."""
    c = (class_name or "").strip()
    alias = {
        "Apple_scab": "Apple___Apple_scab",
        "healthy": "Tomato___healthy",
        "Cherry_(including_sour)___healthy": "Cherry___healthy",
        "Cherry_(including_sour)___Powdery_mildew": "Cherry___Powdery_mildew",
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Corn___Cercospora_leaf_spot Gray_leaf_spot",
        "Corn_(maize)___Common_rust_": "Corn___Common_rust",
        "Corn_(maize)___healthy": "Corn___healthy",
        "Corn_(maize)___Northern_Leaf_Blight": "Corn___Northern_Leaf_Blight",
    }
    return alias.get(c, c)


def ensure_extended_disease_info_json():
    """Create `disease_info_extended.json` (one-time) with enriched details for all classes."""
    global DISEASE_INFO_JSON, _DISEASE_INFO_SOURCE
    EXTENDED_SCHEMA_VERSION = 4
    try:
        regenerate = False
        if os.path.exists('disease_info_extended.json'):
            # Regenerate if we detect an old schema/version without class-specific details.
            try:
                with open('disease_info_extended.json', 'r', encoding='utf-8') as f:
                    existing = json.load(f) or {}
                if isinstance(existing, dict) and existing:
                    sample = next(iter(existing.values()))
                    if not isinstance(sample, dict) or sample.get('_extended_version') != EXTENDED_SCHEMA_VERSION:
                        regenerate = True
                    # Also regenerate if any dataset class folder is missing in extended JSON.
                    data_dir = os.path.join('data', 'train')
                    if os.path.isdir(data_dir):
                        class_dirs = [
                            d for d in os.listdir(data_dir)
                            if os.path.isdir(os.path.join(data_dir, d))
                        ]
                        if any(c not in existing for c in class_dirs):
                            regenerate = True
                else:
                    regenerate = True
            except Exception:
                regenerate = True
        else:
            regenerate = True

        if not regenerate:
            return
        # Prefer base disease_info.json as source when upgrading schema
        source_info = DISEASE_INFO_JSON
        if os.path.exists('disease_info.json'):
            try:
                with open('disease_info.json', 'r', encoding='utf-8') as bf:
                    base_json = json.load(bf) or {}
                if isinstance(base_json, dict) and base_json:
                    merged_src = dict(source_info or {})
                    merged_src.update(base_json)
                    source_info = merged_src
            except Exception:
                pass
        if not isinstance(source_info, dict) or not source_info:
            return
        enriched_all = {}
        for k, v in source_info.items():
            if isinstance(v, dict):
                base = dict(v)
                base.update(_specific_details_for_class(k))
                enriched = enrich_disease_info(k, base)
                enriched['_extended_version'] = EXTENDED_SCHEMA_VERSION
                enriched_all[k] = enriched

        # Ensure every dataset class folder has an entry (including aliases/variants).
        try:
            data_dir = os.path.join('data', 'train')
            if os.path.isdir(data_dir):
                class_dirs = sorted([
                    d for d in os.listdir(data_dir)
                    if os.path.isdir(os.path.join(data_dir, d))
                ])
                for raw_key in class_dirs:
                    if raw_key in enriched_all:
                        continue
                    canonical = _resolve_known_class_alias(raw_key)
                    if canonical in enriched_all:
                        # Clone canonical details under raw dataset class key.
                        alias_info = dict(enriched_all[canonical])
                        alias_info['name'] = alias_info.get('name', raw_key.replace('_', ' ').title())
                        alias_info['problem'] = _class_to_crop_and_problem(raw_key)[1].replace('_', ' ')
                        alias_info['_extended_version'] = EXTENDED_SCHEMA_VERSION
                        alias_info['_alias_of'] = canonical
                        enriched_all[raw_key] = alias_info
                    else:
                        # Build fresh details if canonical key is also missing.
                        fresh = enrich_disease_info(raw_key, {
                            'name': raw_key.replace('_', ' ').title(),
                            'description': f'Disease profile for {raw_key.replace("_", " ")}.',
                            'symptoms': ['Leaf spots/discoloration', 'Reduced plant vigor'],
                            'treatment': ['Remove infected tissue', 'Apply targeted control after confirmation'],
                            'prevention': ['Crop sanitation', 'Airflow and irrigation management'],
                        })
                        fresh.update(_specific_details_for_class(raw_key))
                        fresh = enrich_disease_info(raw_key, fresh)
                        fresh['_extended_version'] = EXTENDED_SCHEMA_VERSION
                        enriched_all[raw_key] = fresh
        except Exception as alias_err:
            print(f"Warning: could not include dataset class aliases: {alias_err}")

        if not enriched_all:
            return
        with open('disease_info_extended.json', 'w', encoding='utf-8') as f:
            json.dump(enriched_all, f, indent=2, ensure_ascii=False)
        DISEASE_INFO_JSON = enriched_all
        _DISEASE_INFO_SOURCE = 'disease_info_extended.json'
        print("Generated disease_info_extended.json with disease-specific enriched details for all classes")
    except Exception as e:
        print(f"Warning: could not generate disease_info_extended.json: {e}")


def ensure_helpers(load_similarity=False, load_improved=False):
    """Lazy-load heavy helper predictors only when needed."""
    global similarity_predictor, improved_predictor

    if load_similarity and similarity_predictor is None:
        try:
            print("Lazy-loading similarity predictor...")
            similarity_predictor = OptimizedSimilarityPredictor()
            print("Similarity predictor ready")
        except Exception as e:
            print(f"Error initializing similarity predictor: {e}")
            similarity_predictor = None

    if load_improved and improved_predictor is None:
        try:
            print("Lazy-loading improved predictor...")
            improved_predictor = ImprovedPredictor()
            print("Improved predictor ready")
        except Exception as e:
            print(f"Error initializing improved predictor: {e}")
            improved_predictor = None

def build_crop_type_mapping():
    """Build mapping from crop type to list of class indices"""
    global crop_type_to_indices
    
    crop_type_to_indices = {}
    
    # Use trained class names if available, otherwise use default class_names
    classes_to_use = trained_model_class_names if trained_model_class_names else class_names
    
    for idx, class_name in enumerate(classes_to_use):
        # Extract crop type (part before ___)
        if '___' in class_name:
            crop_type = class_name.split('___')[0].strip()
            # Handle special cases
            if crop_type.startswith('Pepper') or crop_type == 'Pepper,_bell':
                crop_type = 'Pepper'
            elif crop_type.startswith('Cherry') or 'Cherry' in crop_type:
                crop_type = 'Cherry'
            elif crop_type.startswith('Corn') or 'Corn' in crop_type or crop_type.startswith('Corn_(maize)'):
                crop_type = 'Corn'
        else:
            # For classes without ___, use the whole name
            crop_type = class_name.split()[0] if ' ' in class_name else class_name
        
        # Normalize crop type (capitalize first letter)
        crop_type = crop_type.capitalize()
        
        if crop_type not in crop_type_to_indices:
            crop_type_to_indices[crop_type] = []
        crop_type_to_indices[crop_type].append(idx)
    
    print(f"Built crop type mapping: {len(crop_type_to_indices)} crop types")
    for crop, indices in crop_type_to_indices.items():
        print(f"  {crop}: {len(indices)} classes (indices: {indices})")

def load_crop_disease_model():
    """Load the pre-trained crop disease prediction model"""
    global model, class_names, class_name_mapping, trained_model_class_names, model_input_size, model_preprocess_mode, pre_expand_model, pre_expand_index_map
    try:
        # First, try to load the trained model
        trained_model_path = 'models/trained_crop_disease_model.h5'
        class_names_path = 'models/class_names.json'
        
        if os.path.exists(trained_model_path) and os.path.exists(class_names_path):
            print("Loading trained model from PlantVillage dataset...")
            try:
                # Load class information from training
                with open(class_names_path, 'r') as f:
                    class_info = json.load(f)
                
                # Load the trained model
                try:
                    # Try loading with custom objects for metrics
                    custom_objects = {
                        'TopKCategoricalAccuracy': tf.keras.metrics.TopKCategoricalAccuracy
                    }
                    model = tf.keras.models.load_model(trained_model_path, custom_objects=custom_objects, compile=True)
                except Exception as load_error:
                    print(f"Error loading model: {load_error}")
                    # Try loading without compiling first
                    try:
                        model = tf.keras.models.load_model(trained_model_path, compile=False)
                        # Recompile with same metrics as training
                        model.compile(
                            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                            loss='categorical_crossentropy',
                            metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
                        )
                    except Exception as alt_error:
                        print(f"Alternative loading also failed: {alt_error}")
                        raise load_error
                
                # Extract class information
                trained_model_class_names = class_info.get('app_class_names', class_info.get('dataset_class_names', []))
                raw_mapping = class_info.get('class_index_mapping', {})
                if isinstance(raw_mapping, dict):
                    normalized_mapping = {}
                    for k, v in raw_mapping.items():
                        try:
                            normalized_mapping[int(k)] = v
                        except (TypeError, ValueError):
                            normalized_mapping[k] = v
                    class_name_mapping = normalized_mapping
                else:
                    class_name_mapping = {}
                
                # Sync app class list to trained classes when available
                if class_name_mapping and len(trained_model_class_names) > 0:
                    class_names = list(trained_model_class_names)
                    print(f"Loaded class mapping: {len(trained_model_class_names)} classes")
                    print("Class mapping available for prediction translation")
                elif len(trained_model_class_names) > 0:
                    class_names = list(trained_model_class_names)
                    print(f"Using trained model class names ({len(class_names)} classes)")
                
                print("Trained model loaded successfully!")
                print(f"Model ready for {len(class_names)} disease classes")
                print(f"Model input shape: {model.input_shape}")
                print(f"Model output shape: {model.output_shape}")
                if model.input_shape and len(model.input_shape) >= 3:
                    input_h = model.input_shape[1]
                    input_w = model.input_shape[2]
                    if input_h and input_w:
                        model_input_size = (int(input_w), int(input_h))

                # Auto-detect preprocessing mode from loaded model backbone.
                # EfficientNet models often include built-in rescaling/normalization layers.
                model_preprocess_mode = 'simple_01'
                try:
                    if hasattr(model, 'layers') and len(model.layers) > 0:
                        base = model.layers[0]
                        base_name = (getattr(base, 'name', '') or '').lower()
                        base_layers = [getattr(l, 'name', '').lower() for l in getattr(base, 'layers', [])[:12]]
                        if 'efficientnet' in base_name or any('rescaling' in n for n in base_layers):
                            model_preprocess_mode = 'efficientnet_builtin'
                        elif 'mobilenet' in base_name:
                            model_preprocess_mode = 'mobilenet_v2'
                except Exception as detect_err:
                    print(f"Warning: Could not auto-detect preprocess mode: {detect_err}")

                print(f"Using preprocess input size: {model_input_size}")
                print(f"Using preprocess mode: {model_preprocess_mode}")
                
                # Build crop type mapping after loading model
                build_crop_type_mapping()

                # Ensure we have enriched disease details for all classes
                ensure_extended_disease_info_json()

                # Optionally load 38-class PlantVillage specialist for dual-model field stabilization
                pre_expand_model = None
                pre_expand_index_map = {}
                pre_path = 'models/trained_crop_disease_model.pre_expand.h5'
                if len(class_names) > 38 and os.path.exists(pre_path):
                    try:
                        pre_m = tf.keras.models.load_model(pre_path, compile=False)
                        if int(pre_m.output_shape[-1]) == 38:
                            pv_38_sorted = [
                                'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
                                'Blueberry___healthy', 'Cherry___Powdery_mildew', 'Cherry___healthy',
                                'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust', 'Corn___Northern_Leaf_Blight', 'Corn___healthy',
                                'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
                                'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
                                'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
                                'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
                                'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight',
                                'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
                                'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
                                'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
                            ]
                            cur_idx_by_name = {cname: i for i, cname in enumerate(class_names)}
                            idx_map = {}
                            for p_idx, p_name in enumerate(pv_38_sorted):
                                if p_name in cur_idx_by_name:
                                    idx_map[p_idx] = cur_idx_by_name[p_name]
                            if len(idx_map) == 38:
                                pre_expand_model = pre_m
                                pre_expand_index_map = idx_map
                                print("Loaded 38-class PlantVillage specialist for dual-model ensemble boost")
                    except Exception as pre_err:
                        print(f"Optional pre-expand specialist skipped: {pre_err}")
                
                return True
            except Exception as e:
                print(f"Error loading trained model: {str(e)}")
                print("Falling back to default model initialization...")
        
        # Fallback: Use MobileNetV2 as base model for real-time predictions
        print("Initializing default model (no trained model found)...")
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze the base model
        base_model.trainable = False
        
        # Add custom classification head
        model = tf.keras.Sequential([
            base_model,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(len(class_names), activation='softmax')
        ])
        
        # Compile the model
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("Default model initialized successfully!")
        print(f"Model ready for {len(class_names)} disease classes")
        print("Note: Model is not trained. Run train_model.py to train on PlantVillage dataset.")
        model_input_size = (224, 224)
        model_preprocess_mode = 'mobilenet_v2'
        print(f"Using preprocess input size: {model_input_size}")
        print(f"Using preprocess mode: {model_preprocess_mode}")
        
        # Build crop type mapping even for default model
        build_crop_type_mapping()
        
        return True
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def preprocess_rgb_array(img_array: np.ndarray):
    """Resize and normalize an RGB uint8 numpy array according to model_preprocess_mode."""
    if len(img_array.shape) == 3 and img_array.shape[2] == 4:
        img_array = img_array[:, :, :3]
    elif len(img_array.shape) == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)

    img_resized = cv2.resize(img_array, model_input_size, interpolation=cv2.INTER_AREA)

    # Apply backbone-aware preprocessing to avoid distribution mismatch.
    if model_preprocess_mode == 'efficientnet_builtin':
        # EfficientNetB0 in this project includes built-in rescaling layers.
        img_normalized = img_resized.astype(np.float32)
    elif model_preprocess_mode == 'mobilenet_v2':
        img_normalized = mobilenet_preprocess_input(img_resized.astype(np.float32))
    else:
        img_normalized = img_resized.astype(np.float32) / 255.0

    return np.expand_dims(img_normalized, axis=0)


def preprocess_image(image):
    """Preprocess the uploaded image for model prediction"""
    try:
        # Ensure consistent 3-channel RGB image format
        image = image.convert('RGB')
        img_array = np.array(image)
        return preprocess_rgb_array(img_array)
    except Exception as e:
        print(f"Error preprocessing image: {str(e)}")
        return None


def assess_image_quality(image: Image.Image):
    """Lightweight quality gate: blur/brightness/size checks."""
    img = image.convert('RGB')
    arr = np.array(img)
    h, w = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    issues = []
    if min(h, w) < 128:
        issues.append('low_resolution')
    if lap_var < 35:
        issues.append('blurry')
    if brightness < 35:
        issues.append('too_dark')
    if brightness > 230:
        issues.append('too_bright')

    return {
        'ok': len(issues) == 0,
        'issues': issues,
        'metrics': {
            'width': int(w),
            'height': int(h),
            'laplacian_variance': lap_var,
            'brightness': brightness,
        }
    }


def apply_temperature_to_probs(probs: np.ndarray, temperature: float):
    """Calibrate confidence by temperature scaling in probability space."""
    if temperature <= 0 or abs(temperature - 1.0) < 1e-6:
        return probs
    p = np.clip(probs.astype(np.float64), 1e-12, 1.0)
    scaled = np.power(p, 1.0 / temperature)
    denom = np.sum(scaled)
    if denom <= 0:
        return probs
    return (scaled / denom).astype(np.float32)


def _label_key(text: str) -> str:
    """Normalize class labels for tolerant matching."""
    if not text:
        return ''
    return ''.join(ch for ch in text.lower() if ch.isalnum())


def normalize_predicted_class_label(raw_label: str):
    """Map free-text class label to closest known class label when exact match is absent."""
    if not raw_label:
        return None
    if raw_label in class_names:
        return raw_label
    key = _label_key(raw_label)
    for candidate in class_names:
        if _label_key(candidate) == key:
            return candidate
    return None


def image_to_base64_jpeg(image: Image.Image):
    """Encode PIL image to base64 JPEG for vision API requests."""
    try:
        buf = io.BytesIO()
        image.convert('RGB').save(buf, format='JPEG', quality=90)
        return base64.b64encode(buf.getvalue()).decode('utf-8')
    except Exception as e:
        print(f"Could not encode image for external AI: {e}")
        return None


def get_external_ai_second_opinion(image: Image.Image, base_prediction: dict, plant_type=None):
    """Call external vision API for second-opinion diagnosis on uncertain cases."""
    if not EXTERNAL_AI_API_KEY:
        return None

    img_b64 = image_to_base64_jpeg(image)
    if not img_b64:
        return None

    top3 = base_prediction.get('top3_predictions', []) if isinstance(base_prediction, dict) else []
    prompt = (
        "You are a plant pathology AI assistant. Analyze this crop leaf image and provide a cautious second opinion.\n"
        "Use the model hints but do NOT blindly trust them.\n"
        f"Plant type hint from user: {plant_type or 'unknown'}\n"
        f"Base model top predictions: {json.dumps(top3)}\n"
        "Return ONLY valid JSON with keys:\n"
        "predicted_class, crop_type, is_healthy, confidence, explanation, symptoms, treatment, prevention, needs_expert_review.\n"
        "Rules: confidence in [0,1], symptoms/treatment/prevention are arrays of short strings."
    )

    payload = {
        "model": EXTERNAL_AI_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                ]
            }
        ],
        "temperature": 0.2
    }
    headers = {
        "Authorization": f"Bearer {EXTERNAL_AI_API_KEY}",
        "Content-Type": "application/json"
    }

    try:
        resp = pyrequests.post(
            EXTERNAL_AI_BASE_URL,
            headers=headers,
            json=payload,
            timeout=EXTERNAL_AI_TIMEOUT_SEC
        )
        if resp.status_code >= 400:
            print(f"External AI API error: {resp.status_code} {resp.text[:300]}")
            return None

        data = resp.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        if not content:
            return None

        # Attempt to extract JSON object safely from content
        start = content.find('{')
        end = content.rfind('}')
        if start == -1 or end == -1 or end <= start:
            return None
        parsed = json.loads(content[start:end + 1])

        ai_conf = float(parsed.get('confidence', 0.0))
        raw_label = parsed.get('predicted_class')
        matched_label = normalize_predicted_class_label(raw_label)

        return {
            'predicted_class': matched_label or raw_label,
            'predicted_class_in_model': bool(matched_label),
            'crop_type': parsed.get('crop_type'),
            'is_healthy': bool(parsed.get('is_healthy', False)),
            'confidence': max(0.0, min(1.0, ai_conf)),
            'explanation': parsed.get('explanation', ''),
            'symptoms': parsed.get('symptoms') if isinstance(parsed.get('symptoms'), list) else [],
            'treatment': parsed.get('treatment') if isinstance(parsed.get('treatment'), list) else [],
            'prevention': parsed.get('prevention') if isinstance(parsed.get('prevention'), list) else [],
            'needs_expert_review': bool(parsed.get('needs_expert_review', False))
        }
    except Exception as e:
        print(f"External AI second opinion failed: {e}")
        return None


def normalize_plant_name(plant_type):
    """Normalize user-provided plant names to supported crop labels."""
    if not plant_type:
        return None
    name = plant_type.strip().lower()
    aliases = {
        'pepper': 'Pepper', 'bell pepper': 'Pepper', 'bell_pepper': 'Pepper', 'pepper bell': 'Pepper', 'pepper,_bell': 'Pepper',
        'cherry': 'Cherry', 'sour cherry': 'Cherry', 'cherry (including sour)': 'Cherry',
        'corn': 'Corn', 'maize': 'Corn', 'corn (maize)': 'Corn', 'sweet corn': 'Corn',
        'strawberry': 'Strawberry', 'strawberries': 'Strawberry',
        'tomato': 'Tomato', 'tomatoes': 'Tomato',
        'potato': 'Potato', 'potatoes': 'Potato',
        'grape': 'Grape', 'grapes': 'Grape', 'grapevine': 'Grape',
        'apple': 'Apple', 'apples': 'Apple',
        'peach': 'Peach', 'peaches': 'Peach',
        'orange': 'Orange', 'oranges': 'Orange', 'citrus': 'Orange',
        'blueberry': 'Blueberry', 'blueberries': 'Blueberry',
        'raspberry': 'Raspberry', 'raspberries': 'Raspberry',
        'soybean': 'Soybean', 'soybeans': 'Soybean',
        'squash': 'Squash', 'squashes': 'Squash',
        'mango': 'Mango', 'mangoes': 'Mango',
        'cotton': 'Cotton',
        'banana': 'Banana', 'bananas': 'Banana',
        'rice': 'Rice', 'paddy': 'Rice',
        'wheat': 'Wheat',
    }
    if name in aliases:
        return aliases[name]
    return plant_type.strip().capitalize()


def build_ai_unknown_disease_profile(prediction_result, image_quality, requested_plant_type=None):
    """Build AI-style guidance for unknown plants/diseases using image signals."""
    analysis = prediction_result.get('real_time_analysis', {}) if isinstance(prediction_result, dict) else {}
    indicators = analysis.get('health_indicators', {}) if isinstance(analysis, dict) else {}
    top3 = prediction_result.get('top3_predictions', []) if isinstance(prediction_result, dict) else []

    green_dom = float(indicators.get('green_dominance', 0.0))
    brown_ratio = float(indicators.get('brown_red_ratio', 1.0))
    edge_density = float(indicators.get('edge_density', 0.0))
    brightness = float(indicators.get('brightness', 0.0))

    stress_flags = []
    if green_dom < 0.32:
        stress_flags.append('chlorosis_or_wilting')
    if brown_ratio > 1.8:
        stress_flags.append('necrotic_or_burned_tissue')
    if edge_density > 0.09:
        stress_flags.append('spotting_or_lesion_pattern')
    if brightness < 45:
        stress_flags.append('low_light_image')

    possible_matches = []
    for pred in top3[:3]:
        cls = pred.get('class')
        conf = float(pred.get('confidence', 0.0))
        if cls:
            possible_matches.append({
                'class': cls,
                'confidence': conf,
                'confidence_percent': round(conf * 100, 1)
            })

    symptoms = [
        'Leaf discoloration or patchy color variation',
        'Irregular spots or tissue texture changes'
    ]
    if 'chlorosis_or_wilting' in stress_flags:
        symptoms.append('Yellowing or reduced green vigor visible on leaf tissue')
    if 'necrotic_or_burned_tissue' in stress_flags:
        symptoms.append('Brown or scorched areas suggest tissue necrosis')
    if 'spotting_or_lesion_pattern' in stress_flags:
        symptoms.append('Dense lesion/spot pattern may indicate fungal or bacterial infection')

    treatment = [
        'Isolate visibly affected plants to reduce spread risk',
        'Remove heavily infected leaves using sanitized tools',
        'Apply a broad-spectrum fungicide/bactericide according to crop label guidance'
    ]
    if requested_plant_type:
        treatment.append(f'Use products labeled for {requested_plant_type} specifically to avoid phytotoxicity')

    prevention = [
        'Improve airflow and avoid persistent leaf wetness',
        'Water at soil level, not over foliage',
        'Monitor every 2-3 days and remove new infected tissue early',
        'Disinfect tools between plants'
    ]

    quality_issues = image_quality.get('issues', []) if isinstance(image_quality, dict) else []
    return {
        'status': 'ai_assisted_unknown_case',
        'message': 'Plant or disease appears outside current database certainty. AI guidance is based on visual stress patterns.',
        'possible_matches': possible_matches,
        'suspected_stress_pattern': stress_flags if stress_flags else ['general_leaf_stress'],
        'description': 'Likely foliar stress condition with potential fungal, bacterial, nutrient, or environmental cause. Field confirmation is recommended.',
        'symptoms': symptoms,
        'treatment': treatment,
        'prevention': prevention,
        'image_quality_issues': quality_issues,
        'next_step': 'Upload 2-3 additional images (front/back leaf, close and full plant view) for stronger diagnosis.',
        'safety_note': 'For rapid spread or economic crops, consult a local plant pathology/agri-extension expert.'
    }


def build_unknown_leaf_ai_help(prediction_result, image_quality, requested_plant_type=None):
    """Create AI guidance when prediction is uncertain or not in the disease DB."""
    top3 = prediction_result.get('top3_predictions', []) if isinstance(prediction_result, dict) else []
    top_candidates = []
    for pred in top3[:3]:
        cls = pred.get('class')
        conf = float(pred.get('confidence', 0.0))
        if cls:
            top_candidates.append({
                'class': cls,
                'confidence': conf,
                'confidence_percent': round(conf * 100, 1)
            })

    quality_issues = image_quality.get('issues', []) if isinstance(image_quality, dict) else []
    quality_advice_map = {
        'low_resolution': 'Retake the image at higher resolution and keep the leaf centered.',
        'blurry': 'Hold the camera steady and focus on one leaf area with clear disease spots.',
        'too_dark': 'Use natural daylight or a bright light source; avoid shadows.',
        'too_bright': 'Avoid direct glare; move to softer light so spot patterns are visible.'
    }
    quality_advice = [quality_advice_map[issue] for issue in quality_issues if issue in quality_advice_map]

    follow_up_steps = [
        'Upload 2-3 more images from different leaves and angles.',
        'Include close-up images of spots and one full-leaf image.',
        'Avoid background clutter so the model sees mostly leaf tissue.'
    ]
    if requested_plant_type:
        follow_up_steps.append(f'Keep plant type set to "{requested_plant_type}" for more targeted diagnosis.')

    return {
        'status': 'needs_manual_review',
        'message': 'Leaf condition is not confidently matched in the current disease database.',
        'possible_matches': top_candidates,
        'quality_issues': quality_issues,
        'quality_advice': quality_advice,
        'follow_up_steps': follow_up_steps,
        'safety_note': 'If symptoms spread quickly, isolate affected plants and consult a local agronomist or plant pathologist.'
    }

def predict_disease(image, plant_type=None):
    """Predict crop disease from the uploaded image using intelligent analysis"""
    try:
        # Ensure model is loaded even under WSGI/import execution
        ensure_model_loaded()

        # Preprocess the image
        processed_image = preprocess_image(image)
        if processed_image is None:
            return {'error': 'Error preprocessing image'}
        
        # Use provided plant type or get from request if not provided
        if plant_type is None:
            plant_type = request.form.get('plant_type') if request else None
            
        # Check if plant type requires specific handling (skipping CNN)
        # No new crops that skip CNN anymore
        should_skip_cnn = False
        
        img_array = np.array(image)
        if len(img_array.shape) == 3 and img_array.shape[2] == 4:
            img_array = img_array[:, :, :3]
            
        if should_skip_cnn:
            print(f"Using Rule-Based Prediction for new crop: {plant_type}")
            ensure_helpers(load_improved=True)
            if improved_predictor:
                result = improved_predictor.predict_with_plant_type(img_array, plant_type)
                return {
                    'class': result['prediction'],
                    'confidence': result['confidence'],
                    'crop_type': result['plant_type'],
                    'health_analysis': {
                        'is_healthy': result['is_healthy'],
                        'confidence': result['confidence']
                    },
                    'method': 'rule_based_new_crop',
                    'plant_type': result['plant_type']
                }
            else:
                 return {'error': 'Improved predictor not initialized'}

        if model is None:
            return {'error': 'Model not loaded'}
        
        # Helper: map model index to class label (handles trained mapping)
        # Define this BEFORE it's used in crop filtering
        def idx_to_label(idx: int) -> str:
            idx_int = int(idx)
            # Prefer trained class names + index mapping when available
            if class_name_mapping:
                if idx_int in class_name_mapping:
                    return class_name_mapping[idx_int]
                if str(idx_int) in class_name_mapping:
                    return class_name_mapping[str(idx_int)]
            if trained_model_class_names and idx_int < len(trained_model_class_names):
                return trained_model_class_names[idx_int]
            return class_names[idx_int] if idx_int < len(class_names) else 'Unknown'
        
        # Get raw CNN model prediction (38-class softmax)
        base_predictions = model.predict(processed_image, verbose=0)
        probs = base_predictions[0].copy()  # copy to modify

        # Accuracy boost: batched 5-view test-time augmentation when confidence is moderate/low
        # or top1-top2 margin is narrow (original + hflip + 88% crop + flipped crop + 65% inner leaf ROI).
        sorted_raw = np.sort(probs)[::-1]
        initial_conf = float(sorted_raw[0])
        initial_margin = float(sorted_raw[0] - sorted_raw[1]) if len(sorted_raw) > 1 else initial_conf
        tta_applied = False
        if initial_conf < 0.85 or initial_margin < 0.35:
            aug_h = np.flip(processed_image, axis=2)
            src = np.array(image.convert('RGB'))
            h, w = src.shape[:2]
            ch, cw = max(1, int(h * 0.88)), max(1, int(w * 0.88))
            y0, x0 = max(0, (h - ch) // 2), max(0, (w - cw) // 2)
            aug_c = preprocess_rgb_array(src[y0:y0 + ch, x0:x0 + cw])
            aug_ch = np.flip(aug_c, axis=2)
            ch2, cw2 = max(1, int(h * 0.65)), max(1, int(w * 0.65))
            y2, x2 = max(0, (h - ch2) // 2), max(0, (w - cw2) // 2)
            aug_inner = preprocess_rgb_array(src[y2:y2 + ch2, x2:x2 + cw2])
            tta_batch = np.vstack([aug_h, aug_c, aug_ch, aug_inner])
            tta_preds = model.predict(tta_batch, batch_size=4, verbose=0)
            probs = (
                (0.36 * probs)
                + (0.18 * tta_preds[0])
                + (0.20 * tta_preds[1])
                + (0.12 * tta_preds[2])
                + (0.14 * tta_preds[3])
            )
            tta_applied = True

        # Dual-model ensemble stabilization when field photos of PlantVillage crops look spread out
        if pre_expand_model is not None and pre_expand_index_map and float(np.max(probs)) < 0.72:
            try:
                p38 = pre_expand_model.predict(processed_image, verbose=0)[0]
                p38_aligned = np.zeros_like(probs)
                for p_i, c_i in pre_expand_index_map.items():
                    p38_aligned[c_i] = float(p38[p_i])
                pv_total = float(np.sum(p38_aligned))
                pv_top = float(np.max(p38))
                if pv_top >= 0.40 and pv_total > 0:
                    # Only blend on the PlantVillage classes if the specialist has strong signal vs uncertain 64-class
                    if pv_top > float(np.max(probs)) + 0.08:
                        probs = (0.52 * probs) + (0.48 * p38_aligned)
                    else:
                        probs = (0.70 * probs) + (0.30 * p38_aligned)
                    s_sum = float(np.sum(probs))
                    if s_sum > 1e-6:
                        probs = probs / s_sum
            except Exception as ens_err:
                print(f"Dual-model blend skipped: {ens_err}")

        # Confidence calibration
        probs = apply_temperature_to_probs(probs, TEMPERATURE)
        probs_after_calibration = probs.copy()

        # Crop-first routing (auto) when user didn't provide plant_type
        auto_crop_routing = None
        crop_scores = {}
        if crop_type_to_indices:
            for crop, indices in crop_type_to_indices.items():
                crop_scores[crop] = float(np.sum([probs[i] for i in indices]))

        if (not plant_type) and crop_scores:
            best_crop = max(crop_scores, key=crop_scores.get)
            best_crop_prob = crop_scores[best_crop]
            if best_crop_prob >= CROP_ROUTING_MIN_PROB:
                mask = np.zeros_like(probs)
                for idx in crop_type_to_indices[best_crop]:
                    mask[idx] = 1.0
                probs = probs * mask
                prob_sum = float(np.sum(probs))
                if prob_sum > 1e-6:
                    probs = probs / prob_sum
                    auto_crop_routing = {
                        'crop': best_crop,
                        'crop_probability': best_crop_prob
                    }
        
        # If plant_type is provided, filter probabilities to only that crop's classes
        crop_filter_applied = False
        plant_type_warning = None
        plant_validation = None
        if plant_type and crop_type_to_indices:
            # Normalize plant_type input (capitalize first letter)
            plant_type_normalized = normalize_plant_name(plant_type)
            
            if plant_type_normalized in crop_type_to_indices:
                # Check for strong crop mismatch before masking
                selected_crop_prob = crop_scores.get(plant_type_normalized, 0.0)
                if crop_scores:
                    best_other_crop = max(crop_scores, key=crop_scores.get)
                    best_other_prob = crop_scores[best_other_crop]
                    if best_other_crop != plant_type_normalized and selected_crop_prob < 0.05 and best_other_prob >= 0.65:
                        plant_validation = {
                            'is_correct': False,
                            'confidence': float(best_other_prob),
                            'message': f"Image looks more like '{best_other_crop}' than '{plant_type_normalized}'. Results were filtered to '{plant_type_normalized}' as requested.",
                            'suggested_plant': best_other_crop
                        }

                # Create mask: keep only probabilities for this crop's classes
                mask = np.zeros_like(probs)
                for idx in crop_type_to_indices[plant_type_normalized]:
                    mask[idx] = 1.0
                
                # Apply mask and renormalize
                probs = probs * mask
                prob_sum = np.sum(probs)
                if prob_sum > 1e-6:  # Avoid division by zero
                    probs = probs / prob_sum
                else:
                    # If all probabilities are too low, fall back to calibrated probabilities
                    probs = probs_after_calibration.copy()
                
                crop_filter_applied = True
                filtered_classes = [idx_to_label(idx) for idx in crop_type_to_indices[plant_type_normalized]]
                print(f"Applied crop filter for '{plant_type_normalized}': {len(crop_type_to_indices[plant_type_normalized])} classes")
                print(f"  Filtered classes: {filtered_classes}")
            else:
                supported = sorted(crop_type_to_indices.keys())
                plant_type_warning = (
                    f"Plant type '{plant_type}' is not in supported crops ({', '.join(supported)}). "
                    f"Using all {len(class_names)} classes."
                )
                print(f"Warning: Unknown plant type '{plant_type_normalized}'. Available: {supported}")
                print("  Will use all 38 classes (lower accuracy)")
        
        # Compute leaf telemetry up-front for spotless-foliage healthy calibration & leaf gating
        analysis_result = real_time_image_analysis(img_array, 'pending', 0.5)
        indicators = analysis_result.get('health_indicators', {}) if isinstance(analysis_result, dict) else {}
        green_dom = float(indicators.get('green_dominance', 0.0))
        green_ratio = float(indicators.get('green_ratio', 0.0))
        foliage_ratio = float(indicators.get('foliage_ratio', 0.0))
        excess_green = float(indicators.get('excess_green', 0.0))
        edge_density = float(indicators.get('edge_density', 0.0))
        color_variance = float(indicators.get('color_variance', 0.0))
        brightness = float(indicators.get('brightness', 0.0))
        contrast = float(indicators.get('contrast', 0.0))
        brown_red_ratio = float(indicators.get('brown_red_ratio', 0.0))
        face_count = int(indicators.get('face_count', 0))

        # Calibrate healthy vs lesion classes inside the winning crop when foliage is spotless lush green
        if green_ratio >= 0.72 and brown_red_ratio <= 1.50 and edge_density <= 0.075 and face_count == 0:
            prelim_idx = int(np.argmax(probs))
            prelim_label = idx_to_label(prelim_idx)
            prelim_crop = prelim_label.split('___')[0] if '___' in prelim_label else ''
            healthy_key = f"{prelim_crop}___healthy" if prelim_crop else ''
            if healthy_key:
                for idx_candidate in range(len(probs)):
                    if idx_to_label(idx_candidate) == healthy_key and probs[idx_candidate] >= 0.15:
                        probs[idx_candidate] = float(probs[idx_candidate]) * 2.2
                        s_norm = float(np.sum(probs))
                        if s_norm > 1e-6:
                            probs = probs / s_norm
                        break

        predicted_class_idx = np.argmax(probs)
        model_confidence = float(probs[predicted_class_idx])
        
        # -------------------------------------------------------------
        # PURE CNN PREDICTION LOGIC (38 classes)
        # -------------------------------------------------------------
        # Map prediction index to disease label
        cnn_prediction = idx_to_label(predicted_class_idx)
        print(f"CNN prediction: {cnn_prediction} (confidence: {model_confidence:.3f})")

        # Compute top-3 predictions for transparency
        top3_indices = np.argsort(probs)[::-1][:3]
        top3_predictions = [
            {
                'class': idx_to_label(int(idx)),
                'confidence': float(probs[idx])
            }
            for idx in top3_indices
        ]
        # Better uncertainty signal: check both class confidence and crop-family clarity
        # so clear-crop cases (e.g., Corn disease with 2 close sister candidates) aren't erased to Unknown.
        top1_conf = float(probs[top3_indices[0]])
        top2_conf = float(probs[top3_indices[1]]) if len(top3_indices) > 1 else 0.0
        prediction_margin = top1_conf - top2_conf
        class_conf_threshold = float(CLASS_CONF_THRESHOLDS.get(cnn_prediction, UNKNOWN_CONF_THRESHOLD))
        top_crop_key = cnn_prediction.split('___')[0] if '___' in cnn_prediction else ''
        best_crop_prob_val = max(crop_scores.values()) if crop_scores else model_confidence
        same_crop_top2 = bool(
            len(top3_indices) > 1
            and top_crop_key
            and idx_to_label(int(top3_indices[1])).startswith(top_crop_key + '___')
        )
        if crop_filter_applied:
            is_uncertain = model_confidence < 0.25
        elif model_confidence < 0.28:
            is_uncertain = True
        elif same_crop_top2 and best_crop_prob_val >= 0.50:
            is_uncertain = False
        else:
            is_uncertain = (model_confidence < class_conf_threshold and best_crop_prob_val < 0.52) or (
                prediction_margin < UNKNOWN_MARGIN_THRESHOLD and best_crop_prob_val < 0.48
            )

        # Leaf-validation gate (local CV, never bypassed by closed-set CNN confidence):
        # combines foliage HSV coverage + excess-green signal + texture + brightness + face rejection.
        leaf_score = 0
        if green_dom >= 0.335 and green_ratio >= 0.08:
            leaf_score += 1
        if green_ratio >= 0.10 or (foliage_ratio >= 0.18 and excess_green >= 0.08):
            leaf_score += 1
        if 0.008 <= edge_density <= 0.34:
            leaf_score += 1
        if color_variance >= 900:
            leaf_score += 1
        if 32 <= brightness <= 235:
            leaf_score += 1
        if contrast >= 14:
            leaf_score += 1
        if brown_red_ratio <= 3.6 and excess_green >= 0.06:
            leaf_score += 1

        non_leaf_reasons = []
        if face_count > 0:
            non_leaf_reasons.append(f"Detected {face_count} human face(s) instead of a plant leaf.")
        if color_variance < 220 and contrast < 10:
            non_leaf_reasons.append("Image appears blank, flat, or lacks visible leaf detail.")
        if brightness < 28:
            non_leaf_reasons.append("Image is too dark to detect plant leaf tissue.")
        elif brightness > 242 and green_ratio < 0.08:
            non_leaf_reasons.append("Image is mostly white/overexposed background without enough leaf area.")
        if edge_density > 0.34 and green_ratio < 0.15:
            non_leaf_reasons.append("Image contains dense sharp clutter/text/object edges instead of leaf texture.")
        has_plant_foliage = (green_ratio >= 0.08) or (foliage_ratio >= 0.18 and excess_green >= 0.08)
        if not has_plant_foliage:
            non_leaf_reasons.append(
                f"Insufficient leaf foliage detected (only {green_ratio * 100:.1f}% green leaf coverage found)."
            )
        if not non_leaf_reasons and leaf_score < 4:
            non_leaf_reasons.append(
                f"Visual color and texture score ({leaf_score}/7) does not match a clear plant leaf."
            )

        likely_leaf = len(non_leaf_reasons) == 0 and leaf_score >= 4

        # Debug information
        print("Analysis:")
        print(f"  CNN prediction: {cnn_prediction} ({model_confidence:.3f})")
        print(f"  Image stats: {analysis_result['stats']}")
        print(f"  Health indicators: {analysis_result['health_indicators']}")

        # Stable prediction path:
        # keep CNN result (with optional plant_type crop filter) and avoid aggressive overrides.
        final_prediction = cnn_prediction
        final_confidence = model_confidence
        final_method = 'cnn_crop_filtered' if crop_filter_applied else 'cnn_only'
        similarity_result = None
        similarity_label = None
        visual_crop_hint = None
        suggested_crop_hint = None
        crop_vote_details = {}

        # Track recent outputs for observability of repeated-class behavior
        recent_predictions.append(final_prediction)

        # Build final prediction result
        detected_crop = final_prediction.split('___')[0] if '___' in final_prediction else ''
        
        result = {
            'class': final_prediction,
            'confidence': float(final_confidence),
            'crop_type': detected_crop,
            'likely_leaf': bool(likely_leaf),
            'leaf_score': int(leaf_score),
            'non_leaf_reasons': non_leaf_reasons,
            'health_analysis': {
                'health_score': 0.5,  # neutral, since we don't have per-disease health labels
                'is_healthy': 'healthy' in final_prediction.lower(),
                'is_diseased': 'healthy' not in final_prediction.lower(),
                'confidence': float(final_confidence)
            },
            'method': final_method,
            'tta_applied': bool(tta_applied),
            'cnn_prediction': cnn_prediction,
            'cnn_confidence': model_confidence,
            'top3_predictions': top3_predictions,
            'is_uncertain': is_uncertain,
            'prediction_margin': prediction_margin,
            'class_conf_threshold': class_conf_threshold,
            'temperature': TEMPERATURE,
            'auto_crop_routing': auto_crop_routing,
            'crop_filter_applied': crop_filter_applied,
            'requested_plant_type': plant_type if plant_type else None,
            'original_plant_type': plant_type if plant_type else None,
            'visual_crop_hint': visual_crop_hint,
            'suggested_crop_hint': suggested_crop_hint,
            'crop_vote_details': crop_vote_details,
            'real_time_analysis': analysis_result,
            'similarity_prediction': similarity_label,
            'similarity_score': float(similarity_result.get('similarity_score', 0.0)) if similarity_result else None,
            '_probs_vector': probs.tolist(),
        }
        if plant_type_warning:
            result['plant_type_warning'] = plant_type_warning
        if plant_validation:
            result['plant_validation'] = plant_validation

        return result
    except Exception as e:
        print(f"Error making prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return {'error': str(e)}


def predict_multiple_diseases(images, plant_type=None):
    """Run disease prediction over 1-3 leaf images and fuse probabilities weighted by leaf quality."""
    if not images:
        return {'error': 'No images provided'}
    if len(images) == 1:
        res = predict_disease(images[0], plant_type)
        if isinstance(res, dict) and 'error' not in res:
            res.pop('_probs_vector', None)
            res['images_analyzed'] = 1
        return res

    per_results = []
    weights = []
    non_leaf_candidate = None
    for img in images[:3]:
        res = predict_disease(img, plant_type)
        if not isinstance(res, dict) or 'error' in res:
            continue
        if not bool(res.get('likely_leaf', True)):
            if non_leaf_candidate is None:
                non_leaf_candidate = res
            continue
        q = assess_image_quality(img)
        issues = q.get('issues') or []
        q_factor = max(0.5, 1.0 - 0.15 * len(issues))
        w = (0.55 + 0.10 * float(res.get('leaf_score', 4))) * q_factor
        per_results.append(res)
        weights.append(w)

    if not per_results:
        if non_leaf_candidate is not None:
            return non_leaf_candidate
        return {'error': 'Prediction failed on all uploaded images'}

    if len(per_results) == 1:
        only = dict(per_results[0])
        only.pop('_probs_vector', None)
        only['images_analyzed'] = 1
        return only

    # Fuse aligned class probability vectors across valid leaf views
    vec_len = len(per_results[0].get('_probs_vector') or [])
    if vec_len == 0:
        best = dict(per_results[int(np.argmax(weights))])
        best.pop('_probs_vector', None)
        best['images_analyzed'] = len(per_results)
        return best

    fused_probs = np.zeros(vec_len, dtype=np.float64)
    total_w = float(sum(weights)) or 1.0
    for res, w in zip(per_results, weights):
        pv = res.get('_probs_vector')
        if pv and len(pv) == vec_len:
            fused_probs += (w / total_w) * np.array(pv, dtype=np.float64)

    fsum = float(np.sum(fused_probs))
    if fsum > 1e-6:
        fused_probs /= fsum

    def _idx_label(idx: int) -> str:
        if class_name_mapping:
            if idx in class_name_mapping:
                return class_name_mapping[idx]
            if str(idx) in class_name_mapping:
                return class_name_mapping[str(idx)]
        if trained_model_class_names and idx < len(trained_model_class_names):
            return trained_model_class_names[idx]
        return class_names[idx] if idx < len(class_names) else 'Unknown'

    top3_idx = np.argsort(fused_probs)[::-1][:3]
    top_idx = int(top3_idx[0])
    fused_cls = _idx_label(top_idx)
    fused_conf = float(fused_probs[top_idx])
    top2_conf = float(fused_probs[int(top3_idx[1])]) if len(top3_idx) > 1 else 0.0
    margin = fused_conf - top2_conf

    # Pick sharpest/highest-weight leaf result as telemetry carrier
    best_res = dict(per_results[int(np.argmax(weights))])
    best_res.pop('_probs_vector', None)
    detected_crop = fused_cls.split('___')[0] if '___' in fused_cls else ''
    top_crop_key = detected_crop
    crop_sum = 0.0
    if crop_type_to_indices:
        norm_c = normalize_plant_name(detected_crop) if detected_crop else ''
        for idx in crop_type_to_indices.get(norm_c, []):
            if idx < len(fused_probs):
                crop_sum += float(fused_probs[idx])
    else:
        crop_sum = fused_conf

    same_crop_top2 = bool(len(top3_idx) > 1 and top_crop_key and _idx_label(int(top3_idx[1])).startswith(top_crop_key + '___'))
    if best_res.get('crop_filter_applied'):
        is_uncertain = fused_conf < 0.25
    elif fused_conf < 0.28:
        is_uncertain = True
    elif same_crop_top2 and crop_sum >= 0.50:
        is_uncertain = False
    else:
        thr = float(CLASS_CONF_THRESHOLDS.get(fused_cls, UNKNOWN_CONF_THRESHOLD))
        is_uncertain = (fused_conf < thr and crop_sum < 0.52) or (margin < UNKNOWN_MARGIN_THRESHOLD and crop_sum < 0.48)

    best_res.update({
        'class': fused_cls,
        'cnn_prediction': fused_cls,
        'confidence': fused_conf,
        'cnn_confidence': fused_conf,
        'crop_type': detected_crop,
        'top3_predictions': [
            {'class': _idx_label(int(i)), 'confidence': float(fused_probs[int(i)])}
            for i in top3_idx
        ],
        'is_uncertain': bool(is_uncertain),
        'prediction_margin': float(margin),
        'method': f"multi_image_fusion_{len(per_results)}",
        'tta_applied': any(bool(r.get('tta_applied')) for r in per_results),
        'images_analyzed': len(per_results),
        'health_analysis': {
            'health_score': 0.8 if 'healthy' in fused_cls.lower() else 0.2,
            'is_healthy': 'healthy' in fused_cls.lower(),
            'is_diseased': 'healthy' not in fused_cls.lower(),
            'confidence': fused_conf,
        },
    })
    return best_res

def intelligent_disease_prediction(img_array, model_predictions, plant_type=None):
    """Advanced intelligent disease prediction using real photo similarity"""
    
    # Known crops that CNN handles well - prioritize CNN for these
    known_cnn_crops = ['Apple', 'Corn', 'Grape', 'Tomato', 'Potato', 'Peach', 'Pepper', 
                      'Strawberry', 'Cherry', 'Blueberry', 'Orange', 'Raspberry', 'Soybean', 'Squash']
    
    # Get CNN prediction
    predicted_class_idx = np.argmax(model_predictions)
    cnn_prediction = class_names[predicted_class_idx]
    cnn_confidence = float(model_predictions[predicted_class_idx])
    cnn_crop = cnn_prediction.split('___')[0] if '___' in cnn_prediction else ''
    is_known_crop = any(crop.lower() in cnn_crop.lower() for crop in known_cnn_crops)
    
    try:
        # If CNN predicted a known crop with good confidence, prioritize CNN for known crops
        if is_known_crop and cnn_confidence > 0.4:
            # Use similarity predictor but prioritize the CNN-detected crop
            result = None
            if similarity_predictor:
                # Pass the CNN-detected crop type to similarity predictor
                result = similarity_predictor.predict_from_similarity(img_array, cnn_crop)
            
            # If similarity matches CNN crop, use it; otherwise trust CNN
            if result and result.get('plant_type', '').lower() == cnn_crop.lower():
                return {
                    'class': result['prediction'],
                    'confidence': float(result['confidence']),
                    'crop_type': result['plant_type'],
                    'health_analysis': {
                        'health_score': 0.9 if result['is_healthy'] else 0.1,
                        'is_healthy': result['is_healthy'],
                        'is_diseased': not result['is_healthy'],
                        'confidence': float(result['confidence'])
                    },
                    'method': 'real_photo_similarity',
                    'similarity_score': float(result['similarity_score']),
                    'similar_image': result['similar_image'],
                    'plant_type': result['plant_type'],
                    'plant_validation': {
                        'is_correct': True,
                        'confidence': float(result['similarity_score']),
                        'message': f"Matched with {result['plant_type']} plant (similarity: {float(result['similarity_score']):.3f})"
                    }
                }
            else:
                # CNN prediction is reliable for known crops - always trust CNN for known crops
                print(f"Trusting CNN prediction for known crop '{cnn_crop}' (confidence: {cnn_confidence:.3f})")
                return {
                    'class': cnn_prediction,
                    'confidence': cnn_confidence,
                    'crop_type': cnn_crop,
                    'health_analysis': {
                        'health_score': 0.9 if 'healthy' in cnn_prediction.lower() else 0.1,
                        'is_healthy': 'healthy' in cnn_prediction.lower(),
                        'is_diseased': 'healthy' not in cnn_prediction.lower(),
                        'confidence': cnn_confidence
                    },
                    'method': 'cnn_known_crop'
                }
        
        # For unknown crops or low CNN confidence, try similarity prediction
        result = None
        if similarity_predictor:
            result = similarity_predictor.predict_from_similarity(img_array, plant_type)
        
        if result is None:
            # Fallback to improved predictor if similarity fails
            if improved_predictor:
                fallback_result = improved_predictor.predict_with_plant_type(img_array, plant_type)
                
                return {
                    'class': fallback_result['prediction'],
                    'confidence': fallback_result['confidence'],
                    'crop_type': fallback_result.get('plant_type', 'detected'),
                    'health_analysis': {
                        'health_score': 0.8 if fallback_result['is_healthy'] else 0.2,
                        'is_healthy': fallback_result['is_healthy'],
                        'is_diseased': not fallback_result['is_healthy'],
                        'confidence': fallback_result['confidence']
                    },
                    'method': 'fallback',
                    'plant_validation': fallback_result.get('plant_validation'),
                    'plant_type_warning': fallback_result.get('plant_type_warning'),
                    'suggested_plant_type': fallback_result.get('suggested_plant_type'),
                    'original_plant_type': fallback_result.get('original_plant_type')
                }
            else:
                raise Exception("Improved predictor not initialized")
        
        # Return similarity-based result
        return {
            'class': result['prediction'],
            'confidence': float(result['confidence']),
            'crop_type': result['plant_type'],
            'health_analysis': {
                'health_score': 0.9 if result['is_healthy'] else 0.1,
                'is_healthy': result['is_healthy'],
                'is_diseased': not result['is_healthy'],
                'confidence': float(result['confidence'])
            },
            'method': 'real_photo_similarity',
            'similarity_score': float(result['similarity_score']),
            'similar_image': result['similar_image'],
            'plant_type': result['plant_type'],
            'plant_validation': {
                'is_correct': True,
                'confidence': float(result['similarity_score']),
                'message': f"Matched with {result['plant_type']} plant (similarity: {float(result['similarity_score']):.3f})"
            }
        }
        
    except Exception as e:
        print(f"Error in similarity prediction: {e}")
        # Fallback to basic prediction
        return {
            'class': 'Unknown',
            'confidence': 0.5,
            'crop_type': 'unknown',
            'health_analysis': {
                'health_score': 0.5,
                'is_healthy': False,
                'is_diseased': True,
                'confidence': 0.5
            },
            'method': 'error_fallback'
        }

def determine_crop_type(img_array, mean_color, mean_hsv):
    """Determine crop type based on image characteristics"""
    
    # Analyze color patterns to identify crop type
    color_sum = np.sum(mean_color)
    if color_sum == 0:
        return 'general'
    green_dominance = mean_color[1] / color_sum
    hue = mean_hsv[0]
    saturation = mean_hsv[1]
    value = mean_hsv[2]
    
    # Apple characteristics (typically green with some red/brown)
    if 40 <= hue <= 80 and saturation > 50:
        return 'apple'
    
    # Tomato characteristics (green leaves, sometimes red fruit)
    elif 60 <= hue <= 120 and green_dominance > 0.4:
        return 'tomato'
    
    # Corn characteristics (tall, green, yellow)
    elif 50 <= hue <= 100 and value > 100:
        return 'corn'
    
    # Grape characteristics (green leaves, sometimes purple)
    elif 40 <= hue <= 90 and saturation > 30:
        return 'grape'
    
    # Potato characteristics (green leaves, sometimes brown)
    elif 60 <= hue <= 120 and green_dominance > 0.3:
        return 'potato'
    
    # Default to general crop
    else:
        return 'general'

def analyze_plant_health(img_array, mean_color, mean_hsv, image_variance):
    """Advanced plant health analysis"""
    
    # Calculate health indicators
    color_sum = np.sum(mean_color)
    if color_sum == 0:
        color_sum = 1.0  # Avoid division by zero
    green_ratio = mean_color[1] / color_sum
    red_ratio = mean_color[0] / color_sum
    blue_ratio = mean_color[2] / color_sum
    
    # HSV analysis
    hue = mean_hsv[0]
    saturation = mean_hsv[1]
    value = mean_hsv[2]
    
    # Health scoring based on multiple factors
    health_score = 0.5  # Start neutral
    
    # Green dominance indicates health
    if green_ratio > 0.5:
        health_score += 0.3
    elif green_ratio > 0.4:
        health_score += 0.2
    elif green_ratio < 0.3:
        health_score -= 0.2
    
    # Red/brown indicates disease
    if red_ratio > 0.4:
        health_score -= 0.3
    elif red_ratio > 0.3:
        health_score -= 0.1
    
    # High variance might indicate disease spots
    if image_variance > 2000:
        health_score -= 0.1
    
    # Saturation analysis
    if saturation < 30:  # Low saturation might indicate disease
        health_score -= 0.1
    
    # Ensure health score is between 0 and 1
    health_score = max(0, min(1, health_score))
    
    return {
        'health_score': health_score,
        'is_healthy': health_score > 0.6,
        'is_diseased': health_score < 0.4,
        'confidence': abs(health_score - 0.5) * 2,  # Higher confidence for extreme values
        'indicators': {
            'green_ratio': green_ratio,
            'red_ratio': red_ratio,
            'blue_ratio': blue_ratio,
            'hue': hue,
            'saturation': saturation,
            'value': value,
            'variance': image_variance
        }
    }

def get_relevant_classes(crop_type):
    """Get relevant disease classes for the identified crop type"""
    
    if crop_type == 'apple':
        return [cls for cls in class_names if 'Apple' in cls]
    elif crop_type == 'tomato':
        return [cls for cls in class_names if 'Tomato' in cls]
    elif crop_type == 'corn':
        return [cls for cls in class_names if 'Corn' in cls]
    elif crop_type == 'grape':
        return [cls for cls in class_names if 'Grape' in cls]
    elif crop_type == 'potato':
        return [cls for cls in class_names if 'Potato' in cls]
    else:
        return class_names

def create_intelligent_prediction(model_predictions, health_analysis, crop_type, relevant_classes):
    """Create intelligent prediction based on all analysis"""
    
    # Start with model predictions
    adjusted_predictions = model_predictions.copy()
    
    # Boost relevant classes for the identified crop type
    for i, class_name in enumerate(class_names):
        if class_name in relevant_classes:
            adjusted_predictions[i] *= 1.5  # Boost relevant crop classes
    
    # Apply health-based adjustments
    if health_analysis['is_healthy']:
        # Boost healthy classes
        for i, class_name in enumerate(class_names):
            if 'healthy' in class_name.lower():
                adjusted_predictions[i] *= (1 + health_analysis['health_score'])
    elif health_analysis['is_diseased']:
        # Boost disease classes
        for i, class_name in enumerate(class_names):
            if 'healthy' not in class_name.lower():
                adjusted_predictions[i] *= (1 + (1 - health_analysis['health_score']))
    
    # Normalize predictions
    prediction_sum = np.sum(adjusted_predictions)
    if prediction_sum > 0:
        adjusted_predictions = adjusted_predictions / prediction_sum
    else:
        # Fallback if all predictions are zero
        adjusted_predictions = np.ones_like(adjusted_predictions) / len(adjusted_predictions)
    
    # Get final prediction
    predicted_class_idx = np.argmax(adjusted_predictions)
    predicted_class = class_names[predicted_class_idx]
    confidence = float(adjusted_predictions[predicted_class_idx])
    
    # Ensure confidence is reasonable
    confidence = max(0.4, min(0.95, confidence))
    
    return {
        'class': predicted_class,
        'confidence': confidence,
        'crop_type': crop_type,
        'health_analysis': health_analysis,
        'color_analysis': health_analysis['indicators']
    }

def real_time_image_analysis(img_array, predicted_class, confidence):
    """Real-time computer vision analysis of crop images"""
    
    # Convert to different color spaces for analysis
    hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    
    # Extract color statistics
    mean_rgb = np.mean(img_array, axis=(0, 1))
    mean_hsv = np.mean(hsv, axis=(0, 1))
    
    # Calculate health indicators
    green_dominance = mean_rgb[1] / (mean_rgb[0] + mean_rgb[1] + mean_rgb[2] + 1e-6)
    brown_red_ratio = (mean_rgb[0] + mean_rgb[2]) / (mean_rgb[1] + 1e-6)

    # Leaf-color coverage in HSV space (more robust than channel mean only)
    green_mask = cv2.inRange(hsv, np.array([25, 35, 35]), np.array([100, 255, 255]))
    green_ratio = float(np.mean(green_mask > 0))
    foliage_mask = cv2.inRange(hsv, np.array([14, 28, 25]), np.array([98, 255, 255]))
    foliage_ratio = float(np.mean(foliage_mask > 0))
    exg_map = (
        2.0 * img_array[:, :, 1].astype(np.float32)
        - img_array[:, :, 0].astype(np.float32)
        - img_array[:, :, 2].astype(np.float32)
    )
    excess_green = float(np.mean(exg_map > 10.0))
    
    # Texture analysis using edge detection
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])

    # Face detection to block obvious non-leaf images (e.g., people/posters)
    face_count = 0
    try:
        face_cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        face_cascade = cv2.CascadeClassifier(face_cascade_path)
        if not face_cascade.empty():
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
            face_count = int(len(faces))
    except Exception:
        face_count = 0
    
    # Color variance analysis
    color_variance = np.var(img_array, axis=(0, 1))
    total_variance = np.sum(color_variance)
    
    # Health indicators
    health_indicators = {
        'green_dominance': green_dominance,
        'green_ratio': green_ratio,
        'foliage_ratio': foliage_ratio,
        'excess_green': excess_green,
        'brown_red_ratio': brown_red_ratio,
        'edge_density': edge_density,
        'color_variance': total_variance,
        'brightness': np.mean(gray),
        'contrast': np.std(gray),
        'face_count': face_count
    }
    
    # Determine health status based on indicators
    if green_dominance > 0.4 and brown_red_ratio < 1.5:
        health_status = "likely_healthy"
    elif brown_red_ratio > 2.0 or edge_density > 0.1:
        health_status = "likely_diseased"
    else:
        health_status = "uncertain"
    
    return {
        'stats': {
            'mean_rgb': [round(x, 1) for x in mean_rgb],
            'mean_hsv': [round(x, 1) for x in mean_hsv],
            'edge_density': round(edge_density, 3),
            'color_variance': round(total_variance, 1)
        },
        'health_indicators': health_indicators,
        'health_status': health_status,
        'predicted_class': predicted_class,
        'confidence': confidence
    }

def build_leaf_health_summary(analysis_result, quality):
    """Build user-friendly leaf telemetry summary from CV analysis and image quality metrics."""
    indicators = (analysis_result or {}).get('health_indicators', {}) if isinstance(analysis_result, dict) else {}
    q_metrics = (quality or {}).get('metrics', {}) if isinstance(quality, dict) else {}

    green_ratio = float(indicators.get('green_ratio', 0.0))
    brown_red = float(indicators.get('brown_red_ratio', 0.0))
    edge_density = float(indicators.get('edge_density', 0.0))
    brightness = float(q_metrics.get('brightness', indicators.get('brightness', 120.0)))
    lap_var = float(q_metrics.get('laplacian_variance', 100.0))
    width = int(q_metrics.get('width', 0))
    height = int(q_metrics.get('height', 0))

    if brightness < 55:
        lighting = 'Low light'
    elif brightness > 220:
        lighting = 'Bright / possible glare'
    else:
        lighting = 'Balanced'

    if lap_var < 35:
        sharpness = 'Soft / blurry'
    elif lap_var < 120:
        sharpness = 'Moderate'
    else:
        sharpness = 'Sharp'

    if brown_red > 1.9 or edge_density > 0.16:
        stress_signal = 'Elevated (spots / browning)'
    elif brown_red > 1.55 or edge_density > 0.09:
        stress_signal = 'Mild–moderate surface variation'
    else:
        stress_signal = 'Low visual stress'

    return {
        'green_foliage_percent': round(green_ratio * 100.0, 1),
        'brown_red_ratio': round(brown_red, 2),
        'lesion_texture_index': round(edge_density * 100.0, 1),
        'stress_signal': stress_signal,
        'lighting': lighting,
        'sharpness': sharpness,
        'resolution': f'{width} × {height}' if width and height else 'Unknown',
    }


def build_differential_note(top3_disease_info):
    """Explain close runner-up predictions when top-1 and top-2 are nearby."""
    if not isinstance(top3_disease_info, list) or len(top3_disease_info) < 2:
        return None
    first = top3_disease_info[0]
    second = top3_disease_info[1]
    c1 = float(first.get('confidence') or 0.0)
    c2 = float(second.get('confidence') or 0.0)
    if c2 < 0.08 and (c1 - c2) > 0.35:
        return None
    name2 = (second.get('disease_info') or {}).get('name') or second.get('class', '').replace('_', ' ')
    clue2 = (second.get('disease_info') or {}).get('differential_clues') or ''
    return {
        'runner_up_class': second.get('class'),
        'runner_up_name': name2,
        'runner_up_confidence': c2,
        'message': f"Runner-up candidate is {name2} ({round(c2 * 100)}%).",
        'clue': clue2,
    }


def get_disease_data_for_class(class_name, requested_plant_type=None):
    """Fetch disease info for a class with richer fallback content."""
    if class_name == UNKNOWN_REVIEW_LABEL:
        crop_label = normalize_plant_name(requested_plant_type) if requested_plant_type else None
        return {
            'name': 'Unknown / Needs Review',
            'description': (
                'Your model flagged this leaf as uncertain against current trained classes. '
                'Please review with additional images.'
            ),
            'symptoms': [
                'Visual pattern does not confidently match known labels',
                'Potential unseen disease variant or mixed stress',
                'Current image may be insufficient for class-level certainty'
            ],
            'treatment': [
                'Isolate visibly affected leaves/plants if spread risk exists',
                'Retake 2-3 clear images (close-up and full leaf)',
                'Use targeted control only after confirmation'
            ],
            'prevention': [
                'Maintain field sanitation and tool hygiene',
                'Monitor neighboring plants for symptom progression',
                'Reduce leaf wetness and improve airflow'
            ],
            'crop_type': crop_label or 'Unknown',
            'problem': 'Uncertain visual pattern',
            'problem_type': 'Other / Unknown',
            'severity': 'Unknown',
            'urgency': 'Verify before treating',
            'causal_agent': 'Unconfirmed (low model certainty)',
            'affected_parts': ['Leaves'],
            'differential_clues': 'Compare top candidate diseases carefully and retake a well-lit close-up of a single leaf.',
            'organic_management': [
                'Isolate heavily spotted leaves while confirming the diagnosis.',
                'Avoid overhead watering and sanitize pruning shears.'
            ],
            'targeted_control': [
                'Hold off on targeted chemical sprays until symptoms are confirmed with a clearer photo or local advisor.'
            ],
            'spread': 'Not reliably inferred from current image.',
            'favorable_conditions': ['Additional evidence required for condition-specific guidance.'],
            'quick_actions': ['Capture better images and re-run.', 'Escalate to local agronomy support if symptoms spread.'],
            'when_to_seek_help': ['If spread is fast or crop value/risk is high.'],
            'do_not': ['Do not rely on broad chemical treatment without confirmation.'],
            'note': 'This result is produced by your own local model uncertainty logic.'
        }

    info = db.get_disease_info(class_name) or {}
    json_info = get_disease_json_info(class_name)
    if isinstance(json_info, dict):
        merged = dict(info)
        merged.update(json_info)  # prefer JSON overrides when available
        return enrich_disease_info(class_name, merged)

    if info:
        return enrich_disease_info(class_name, info)

    fallback = {
        'name': class_name.replace('_', ' ').title(),
        'description': (
            f'AI Analysis: {class_name.replace("_", " ").title()} is a plant health condition. '
            'This can impact plant growth and yield if not managed early.'
        ),
        'symptoms': [
            'Visible spots/patches on leaves',
            'Discoloration (yellowing/browning) or irregular patterns',
            'Reduced vigor and slower growth',
            'Possible spread to other leaves/plant parts',
        ],
        'treatment': [
            'Remove heavily affected leaves and sanitize tools.',
            'Improve airflow and avoid wetting foliage.',
            'Use an appropriate control option based on diagnosis (fungal/bacterial/pest).',
        ],
        'prevention': [
            'Use clean planting material and practice crop rotation.',
            'Maintain proper spacing and field sanitation.',
            'Monitor regularly and act early at first symptoms.',
        ],
    }
    return enrich_disease_info(class_name, fallback)


def _decode_uploaded_image(file_storage):
    """Read and decode an uploaded image file, returning (Image, None) or (None, error_response)."""
    file_data = file_storage.read()
    if not file_data:
        return None, (jsonify({'error': 'Uploaded image file is empty.', 'code': 'INVALID_IMAGE'}), 400)
    try:
        image = Image.open(io.BytesIO(file_data)).convert('RGB')
        return image, None
    except (UnidentifiedImageError, OSError, ValueError):
        return None, (jsonify({
            'error': 'Invalid or corrupted image file. Please upload a valid image (JPG, PNG, WEBP).',
            'code': 'INVALID_IMAGE'
        }), 400)


def _non_leaf_error_response(prediction_result, lang: str = 'en'):
    """Build standardized 400 response when an image fails the leaf validation gate."""
    analysis = prediction_result.get('real_time_analysis', {}) if isinstance(prediction_result, dict) else {}
    indicators = analysis.get('health_indicators', {}) if isinstance(analysis, dict) else {}
    raw_reasons = prediction_result.get('non_leaf_reasons') if isinstance(prediction_result, dict) else None
    reasons = [str(r) for r in (raw_reasons or []) if r]
    if not reasons:
        reasons = ['Uploaded image does not appear to be a clear plant leaf photo.']
    localized_reasons = [_tr_text(r, lang) for r in reasons]
    primary_msg = _tr_text('Image rejected (not a valid leaf): ', lang) + localized_reasons[0]
    return jsonify({
        'error': primary_msg,
        'reasons': localized_reasons,
        'code': 'NON_LEAF_IMAGE',
        'green_dominance': float(indicators.get('green_dominance', 0.0)),
        'green_ratio': float(indicators.get('green_ratio', 0.0)),
        'edge_density': float(indicators.get('edge_density', 0.0)),
        'face_count': int(indicators.get('face_count', 0)),
        'leaf_score': int(prediction_result.get('leaf_score', 0))
    }), 400


@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and disease prediction"""
    try:
        ensure_model_loaded()

        uploaded_files = [
            f for f in (request.files.getlist('images') or request.files.getlist('image'))
            if f and f.filename != ''
        ][:3]
        if not uploaded_files:
            return jsonify({'error': 'No image file provided'}), 400

        images = []
        last_decode_err = None
        for f in uploaded_files:
            img, decode_err = _decode_uploaded_image(f)
            if decode_err:
                last_decode_err = decode_err
            else:
                images.append(img)
        if not images:
            return last_decode_err

        image = images[0]
        # Image quality gate on primary image
        quality = assess_image_quality(image)
        
        # Get plant type and UI language from form data
        plant_type = request.form.get('plant_type', '').strip()
        if not plant_type:
            plant_type = None
        lang = (request.form.get('language') or request.args.get('language') or 'en').strip().lower()

        # Enforce crop selection to avoid cross-crop false positives.
        if STRICT_REQUIRE_PLANT_TYPE and not plant_type:
            return jsonify({
                'error': 'Please provide plant type (crop name) for reliable prediction.',
                'code': 'PLANT_TYPE_REQUIRED',
                'supported_plant_types': sorted(list(crop_type_to_indices.keys())) if crop_type_to_indices else []
            }), 400
        
        # Check if user wants to save image to database (default: True if confidence high)
        save_to_db = request.form.get('save_to_database', 'true').lower() == 'true'
        
        # Make prediction (supports 1 to 3 uploaded leaf photos seamlessly)
        intelligent_prediction = predict_multiple_diseases(images, plant_type)
        
        if intelligent_prediction is None or 'error' in intelligent_prediction:
            error_msg = intelligent_prediction.get('error', 'Prediction failed') if intelligent_prediction else 'Prediction failed'
            return jsonify({'error': error_msg}), 500

        # Hard block for non-leaf uploads (restores previous behavior).
        # The classifier is closed-set and would otherwise force a disease class.
        if isinstance(intelligent_prediction, dict) and not bool(intelligent_prediction.get('likely_leaf', True)):
            return _non_leaf_error_response(intelligent_prediction, lang=lang)
        
        predicted_class = intelligent_prediction['class']
        confidence = intelligent_prediction['confidence']

        # External AI API is intentionally disabled for local-model-only operation.
        external_ai = None
        should_call_external_ai = False
        if should_call_external_ai:
            external_ai = get_external_ai_second_opinion(image, intelligent_prediction, plant_type=plant_type)
            if external_ai:
                ai_label = external_ai.get('predicted_class')
                ai_conf = float(external_ai.get('confidence', 0.0))
                ai_label_known = bool(external_ai.get('predicted_class_in_model'))
                if ai_label_known and ai_label and ai_conf >= 0.80 and (
                    bool(intelligent_prediction.get('is_uncertain')) or ai_conf > float(confidence) + 0.12
                ):
                    predicted_class = ai_label
                    confidence = ai_conf
                    intelligent_prediction['class'] = ai_label
                    intelligent_prediction['confidence'] = ai_conf
                    intelligent_prediction['method'] = 'external_ai_override'

        # Local rejection path: for low-confidence / ambiguous predictions,
        # mark as unknown so your model does not force a wrong disease label.
        if ENABLE_LOCAL_UNKNOWN_REJECTION and bool(intelligent_prediction.get('is_uncertain')):
            intelligent_prediction['original_cnn_class'] = predicted_class
            intelligent_prediction['original_cnn_confidence'] = float(confidence)
            predicted_class = UNKNOWN_REVIEW_LABEL
            confidence = float(intelligent_prediction.get('cnn_confidence', confidence))
            intelligent_prediction['class'] = predicted_class
            intelligent_prediction['confidence'] = confidence
            intelligent_prediction['method'] = 'local_unknown_rejection'
        
        # Auto-save image to database if similarity matching was used and confidence is high
        image_saved = None
        if save_to_db and confidence >= 0.7:
            # Check if similarity matching was used (more reliable for auto-saving)
            prediction_method = intelligent_prediction.get('method', '')
            if prediction_method in ['real_photo_similarity', 'cnn_known_crop']:
                # Save image to the correct directory
                save_result = image_saver.save_image_to_database(
                    image, 
                    predicted_class, 
                    confidence,
                    min_confidence=0.7
                )
                
                if save_result['success']:
                    image_saved = {
                        'saved': True,
                        'path': save_result['path'],
                        'message': save_result['message'],
                        'is_duplicate': save_result.get('is_duplicate', False)
                    }
                    
                    if save_result.get('is_duplicate', False):
                        print(f"Replaced duplicate image: {save_result['path']}")
                        image_saved['message'] = f"Replaced duplicate image in {predicted_class}"
                    else:
                        print(f"Auto-saved new user image: {save_result['path']}")
                    
                    # Add image to feature database only if similarity predictor is already loaded.
                    # This prevents long request blocking due to lazy initialization.
                    if similarity_predictor:
                        try:
                            # Extract plant and disease from predicted_class
                            parts = predicted_class.split('___')
                            if len(parts) == 2:
                                plant = parts[0]
                                disease = parts[1]
                                
                                # If duplicate was replaced, we need to update the feature database entry
                                if save_result.get('is_duplicate', False):
                                    # Remove old entry and add new one
                                    # Find and remove old entry by path
                                    old_key = None
                                    for key, info in similarity_predictor.image_info.items():
                                        if info['path'] == save_result['path']:
                                            old_key = key
                                            break
                                    
                                    if old_key:
                                        del similarity_predictor.feature_database[old_key]
                                        del similarity_predictor.image_info[old_key]
                                
                                # Add to feature database
                                added = similarity_predictor.add_image_to_database(
                                    save_result['path'],
                                    plant,
                                    disease
                                )
                                if added:
                                    image_saved['feature_db_updated'] = True
                                    print("Updated feature database for similarity matching")
                        except Exception as e:
                            print(f"Warning: Could not update feature database: {e}")
                            image_saved['feature_db_updated'] = False
                else:
                    image_saved = {
                        'saved': False,
                        'message': save_result['message'],
                        'is_duplicate': save_result.get('is_duplicate', False)
                    }
                    if save_result.get('is_duplicate', False):
                        print(f"Skipped duplicate image: {save_result.get('message', 'Duplicate found')}")
        
        # Get disease information for top-1 prediction
        disease_data = get_disease_data_for_class(predicted_class, requested_plant_type=plant_type)
        
        # Determine if the plant is healthy
        is_healthy = 'healthy' in predicted_class.lower()
        db_entry_exists = db.get_disease_info(predicted_class) is not None
        
        leaf_health_summary = build_leaf_health_summary(
            intelligent_prediction.get('real_time_analysis') if isinstance(intelligent_prediction, dict) else {},
            quality
        )

        response = {
            'prediction': predicted_class,
            'confidence': confidence,
            'is_healthy': is_healthy,
            'disease_info': disease_data,
            'image_quality': quality,
            'leaf_health_summary': leaf_health_summary,
            'disease_in_database': db_entry_exists
        }
        if external_ai:
            response['external_ai_opinion'] = external_ai
        
        # Add plant validation information if available
        if isinstance(intelligent_prediction, dict):
            if 'plant_validation' in intelligent_prediction:
                response['plant_validation'] = intelligent_prediction['plant_validation']
            
            if 'plant_type_warning' in intelligent_prediction:
                response['plant_type_warning'] = intelligent_prediction['plant_type_warning']
            
            if 'suggested_plant_type' in intelligent_prediction:
                response['suggested_plant_type'] = intelligent_prediction['suggested_plant_type']
            
            if 'original_plant_type' in intelligent_prediction:
                response['original_plant_type'] = intelligent_prediction['original_plant_type']
            
            if 'method' in intelligent_prediction:
                response['method'] = intelligent_prediction['method']
            if 'tta_applied' in intelligent_prediction:
                response['tta_applied'] = intelligent_prediction['tta_applied']
            if 'images_analyzed' in intelligent_prediction:
                response['images_analyzed'] = intelligent_prediction['images_analyzed']
            
            if 'plant_type' in intelligent_prediction:
                response['plant_type'] = intelligent_prediction['plant_type']

            # Add raw CNN info and top-3 predictions if available
            if 'cnn_prediction' in intelligent_prediction:
                response['cnn_prediction'] = intelligent_prediction['cnn_prediction']
            if 'cnn_confidence' in intelligent_prediction:
                response['cnn_confidence'] = intelligent_prediction['cnn_confidence']
            if 'top3_predictions' in intelligent_prediction:
                response['top3_predictions'] = intelligent_prediction['top3_predictions']
                top3_disease_info = []
                for pred in intelligent_prediction['top3_predictions']:
                    cls = pred.get('class')
                    if not cls:
                        continue
                    top3_disease_info.append({
                        'class': cls,
                        'confidence': pred.get('confidence'),
                        'disease_info': get_disease_data_for_class(cls, requested_plant_type=plant_type)
                    })
                response['top3_disease_info'] = top3_disease_info
                diff_note = build_differential_note(top3_disease_info)
                if diff_note:
                    response['differential_note'] = diff_note
            if 'is_uncertain' in intelligent_prediction:
                response['is_uncertain'] = intelligent_prediction['is_uncertain']

        needs_unknown_leaf_help = (
            not db_entry_exists
            or bool(response.get('is_uncertain'))
            or predicted_class.lower() == 'unknown'
            or predicted_class.lower().startswith('unknown___')
        )
        if needs_unknown_leaf_help:
            response['ai_help'] = build_unknown_leaf_ai_help(
                prediction_result=intelligent_prediction if isinstance(intelligent_prediction, dict) else {},
                image_quality=quality if isinstance(quality, dict) else {},
                requested_plant_type=plant_type
            )
            response['ai_unknown_diagnosis'] = build_ai_unknown_disease_profile(
                prediction_result=intelligent_prediction if isinstance(intelligent_prediction, dict) else {},
                image_quality=quality if isinstance(quality, dict) else {},
                requested_plant_type=plant_type
            )
            # Lightweight analytics log for retraining priorities:
            # capture uncertain/unknown cases seen in production usage.
            try:
                os.makedirs('data', exist_ok=True)
                uncertain_path = os.path.join('data', 'uncertain_cases.jsonl')
                uncertain_payload = {
                    'timestamp': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
                    'prediction': predicted_class,
                    'confidence': float(confidence),
                    'plant_type': plant_type,
                    'is_uncertain': bool(response.get('is_uncertain')),
                    'image_quality_issues': quality.get('issues', []) if isinstance(quality, dict) else [],
                    'top3_predictions': response.get('top3_predictions', []),
                }
                with open(uncertain_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(uncertain_payload, ensure_ascii=False) + '\n')
            except Exception as _log_err:
                print(f"Warning: Could not log uncertain case: {_log_err}")
        
        # Add image save information if image was saved
        if image_saved:
            response['image_saved'] = image_saved
        
        localized_res = localize_prediction_response(response, lang)
        _record_user_prediction_history(localized_res, requested_plant_type=plant_type)
        return jsonify(localized_res)
    
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500


FEEDBACK_DB_PATH = os.path.join('data', 'feedback.db')
FEEDBACK_JSONL_PATH = os.path.join('data', 'prediction_feedback.jsonl')
_feedback_db_lock = threading.Lock()
_USERNAME_RE = re.compile(r'^[A-Za-z0-9_.\-@]{3,32}$')


def _connect_feedback_db():
    os.makedirs('data', exist_ok=True)
    conn = sqlite3.connect(FEEDBACK_DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute('''
        CREATE TABLE IF NOT EXISTS prediction_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            prediction TEXT NOT NULL,
            display_name TEXT,
            is_correct INTEGER NOT NULL,
            expected_label TEXT,
            notes TEXT,
            confidence REAL,
            plant_type TEXT,
            images_analyzed INTEGER DEFAULT 1,
            submitted_by TEXT
        )
    ''')
    cols = {r[1] for r in conn.execute('PRAGMA table_info(prediction_feedback)').fetchall()}
    if 'submitted_by' not in cols:
        conn.execute('ALTER TABLE prediction_feedback ADD COLUMN submitted_by TEXT')

    conn.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL COLLATE NOCASE,
            display_name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            created_at TEXT NOT NULL
        )
    ''')

    conn.execute('''
        CREATE TABLE IF NOT EXISTS user_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            entry_type TEXT NOT NULL,
            title TEXT NOT NULL,
            prediction TEXT,
            confidence REAL,
            plant_type TEXT,
            is_healthy INTEGER,
            images_analyzed INTEGER DEFAULT 1,
            search_query TEXT,
            search_crop TEXT,
            result_count INTEGER,
            summary_json TEXT,
            created_at TEXT NOT NULL
        )
    ''')

    conn.execute('''
        CREATE TABLE IF NOT EXISTS admin_otp_codes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL COLLATE NOCASE,
            code_hash TEXT NOT NULL,
            created_ts REAL NOT NULL,
            expires_ts REAL NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            used INTEGER NOT NULL DEFAULT 0
        )
    ''')

    # Ensure strictly Gmail-OTP Admin account exists and remove any password-based admin accounts
    now_iso = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
    conn.execute(
        'DELETE FROM users WHERE role = "admin" AND username != ? COLLATE NOCASE',
        (ADMIN_EMAIL,)
    )
    admin_row = conn.execute(
        'SELECT id FROM users WHERE username = ? COLLATE NOCASE',
        (ADMIN_EMAIL,)
    ).fetchone()
    if admin_row is None:
        conn.execute(
            '''
            INSERT INTO users (username, display_name, password_hash, role, created_at)
            VALUES (?, 'Site Admin', '!otp_only!', 'admin', ?)
            ''',
            (ADMIN_EMAIL, now_iso)
        )
    else:
        conn.execute(
            'UPDATE users SET password_hash = "!otp_only!", role = "admin" WHERE id = ?',
            (admin_row['id'],)
        )

    # Backfill existing JSONL feedback once if SQLite table is empty
    existing_count = conn.execute('SELECT COUNT(*) FROM prediction_feedback').fetchone()[0]
    if existing_count == 0 and os.path.exists(FEEDBACK_JSONL_PATH):
        try:
            with open(FEEDBACK_JSONL_PATH, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    pred = str(row.get('prediction') or 'Unknown').strip()
                    conn.execute(
                        '''
                        INSERT INTO prediction_feedback
                        (created_at, prediction, display_name, is_correct, expected_label, notes, confidence, plant_type, images_analyzed, submitted_by)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ''',
                        (
                            row.get('timestamp') or now_iso,
                            pred,
                            row.get('display_name') or pred.replace('___', ' - ').replace('_', ' '),
                            1 if row.get('is_correct') else 0,
                            row.get('expected_label'),
                            row.get('notes'),
                            float(row.get('confidence') or 0.0),
                            row.get('plant_type'),
                            int(row.get('images_analyzed') or 1),
                            row.get('submitted_by'),
                        )
                    )
        except Exception:
            pass
    conn.commit()
    return conn


def _get_current_session_user():
    uid = session.get('user_id')
    if not uid:
        return None
    role = session.get('user_role') or 'user'
    return {
        'id': uid,
        'username': session.get('username') or '',
        'display_name': session.get('display_name') or session.get('username') or '',
        'role': role,
        'is_admin': role == 'admin',
    }


def _login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get('user_id'):
            return jsonify({'success': False, 'error': 'Please sign in to view your history.'}), 401
        return fn(*args, **kwargs)
    return wrapper


def _admin_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get('user_id') or session.get('user_role') != 'admin':
            return jsonify({'success': False, 'error': 'Admin access required to view feedback.'}), 403
        return fn(*args, **kwargs)
    return wrapper


def _record_user_prediction_history(localized_res, requested_plant_type=None):
    """Persist prediction history cleanly when a user is signed in."""
    uid = session.get('user_id')
    if not uid or not isinstance(localized_res, dict):
        return
    try:
        disease_info = localized_res.get('disease_info') or {}
        title = str(disease_info.get('name') or localized_res.get('prediction') or 'Leaf Scan').strip()
        compact_result = {
            'prediction': localized_res.get('prediction'),
            'confidence': localized_res.get('confidence'),
            'is_healthy': localized_res.get('is_healthy'),
            'is_uncertain': localized_res.get('is_uncertain'),
            'disease_info': disease_info,
            'image_quality': localized_res.get('image_quality'),
            'leaf_health_summary': localized_res.get('leaf_health_summary'),
            'top3_predictions': localized_res.get('top3_predictions'),
            'top3_disease_info': localized_res.get('top3_disease_info'),
            'differential_note': localized_res.get('differential_note'),
            'images_analyzed': localized_res.get('images_analyzed', 1),
            'plant_type': localized_res.get('plant_type') or requested_plant_type,
            'method': localized_res.get('method'),
            'tta_applied': localized_res.get('tta_applied'),
        }
        now_iso = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
        with _feedback_db_lock:
            with _connect_feedback_db() as conn:
                conn.execute(
                    '''
                    INSERT INTO user_history
                    (user_id, entry_type, title, prediction, confidence, plant_type, is_healthy, images_analyzed, summary_json, created_at)
                    VALUES (?, 'prediction', ?, ?, ?, ?, ?, ?, ?, ?)
                    ''',
                    (
                        int(uid),
                        title,
                        localized_res.get('prediction'),
                        float(localized_res.get('confidence') or 0.0),
                        localized_res.get('plant_type') or requested_plant_type or disease_info.get('crop_type'),
                        1 if localized_res.get('is_healthy') else 0,
                        int(localized_res.get('images_analyzed') or 1),
                        json.dumps(compact_result, ensure_ascii=False),
                        now_iso,
                    )
                )
                conn.commit()
    except Exception:
        pass


def _record_user_search_history(query, crop, result_count):
    """Persist database search history cleanly when a user is signed in."""
    uid = session.get('user_id')
    if not uid or (not query and not crop):
        return
    try:
        parts = []
        if query:
            parts.append(f'"{query}"')
        if crop:
            parts.append(f'Crop: {crop}')
        title = ' | '.join(parts)
        now_iso = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
        with _feedback_db_lock:
            with _connect_feedback_db() as conn:
                conn.execute(
                    '''
                    INSERT INTO user_history
                    (user_id, entry_type, title, search_query, search_crop, result_count, created_at)
                    VALUES (?, 'search', ?, ?, ?, ?, ?)
                    ''',
                    (int(uid), title, query or '', crop or '', int(result_count or 0), now_iso)
                )
                conn.commit()
    except Exception:
        pass


@app.route('/api/auth/me', methods=['GET'])
def auth_me():
    user = _get_current_session_user()
    return jsonify({
        'success': True,
        'authenticated': user is not None,
        'user': user,
    })


@app.route('/api/auth/register', methods=['POST'])
def auth_register():
    try:
        data = request.get_json(silent=True) or {}
        username = str(data.get('username') or '').strip()
        password = str(data.get('password') or '')
        display_name = str(data.get('display_name') or username).strip()

        if not _USERNAME_RE.match(username):
            return jsonify({'success': False, 'error': 'Username must be 3-32 characters (letters, numbers, _, ., -, @).'}), 400
        if username.lower() in ('admin', ADMIN_EMAIL.lower()):
            return jsonify({'success': False, 'error': 'That username/email is reserved.'}), 400
        if len(password) < 4:
            return jsonify({'success': False, 'error': 'Password must be at least 4 characters.'}), 400

        now_iso = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
        with _feedback_db_lock:
            with _connect_feedback_db() as conn:
                exists = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (username,)).fetchone()
                if exists:
                    return jsonify({'success': False, 'error': 'Username is already registered. Please sign in.'}), 409
                cur = conn.execute(
                    '''
                    INSERT INTO users (username, display_name, password_hash, role, created_at)
                    VALUES (?, ?, ?, 'user', ?)
                    ''',
                    (username, display_name or username, generate_password_hash(password), now_iso)
                )
                conn.commit()
                uid = cur.lastrowid

        session.clear()
        session['user_id'] = int(uid)
        session['username'] = username
        session['display_name'] = display_name or username
        session['user_role'] = 'user'
        return jsonify({'success': True, 'user': _get_current_session_user()})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/auth/login', methods=['POST'])
def auth_login():
    try:
        data = request.get_json(silent=True) or {}
        username = str(data.get('username') or '').strip()
        password = str(data.get('password') or '')
        mode = str(data.get('mode') or 'user').strip().lower()

        if mode == 'admin' or username.lower() == ADMIN_EMAIL.lower():
            return jsonify({'success': False, 'error': 'Admin must sign in using Gmail verification code.'}), 403

        if not username or not password:
            return jsonify({'success': False, 'error': 'Username and password are required.'}), 400

        with _feedback_db_lock:
            with _connect_feedback_db() as conn:
                row = conn.execute(
                    'SELECT id, username, display_name, password_hash, role FROM users WHERE username = ? COLLATE NOCASE',
                    (username,)
                ).fetchone()

        if row is None or row['role'] == 'admin' or not check_password_hash(row['password_hash'], password):
            return jsonify({'success': False, 'error': 'Invalid username or password.'}), 401

        session.clear()
        session['user_id'] = int(row['id'])
        session['username'] = row['username']
        session['display_name'] = row['display_name']
        session['user_role'] = 'user'
        return jsonify({'success': True, 'user': _get_current_session_user()})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/auth/admin/request-code', methods=['POST'])
def admin_request_otp_code():
    """Send a 6-digit verification code to the configured Admin Gmail."""
    try:
        data = request.get_json(silent=True) or {}
        email = str(data.get('email') or '').strip().lower()
        if not email or email != ADMIN_EMAIL:
            return jsonify({'success': False, 'error': 'Only the authorized Admin Gmail can request a verification code.'}), 403

        now_ts = time.time()
        with _feedback_db_lock:
            with _connect_feedback_db() as conn:
                recent = conn.execute(
                    'SELECT created_ts FROM admin_otp_codes WHERE email = ? COLLATE NOCASE ORDER BY id DESC LIMIT 1',
                    (email,)
                ).fetchone()
                if recent and (now_ts - float(recent['created_ts'])) < 30:
                    wait_sec = int(30 - (now_ts - float(recent['created_ts']))) + 1
                    return jsonify({'success': False, 'error': f'Please wait {wait_sec}s before requesting another code.'}), 429

        email_cfg = _get_smtp_config()
        has_transport = bool(
            email_cfg['smtp_app_password']
            or email_cfg['gmail_webhook_url']
            or email_cfg['brevo_api_key']
            or email_cfg['resend_api_key']
        )
        if not has_transport:
            return jsonify({
                'success': False,
                'smtp_not_configured': True,
                'error': 'Gmail SMTP_APP_PASSWORD (or GMAIL_WEBHOOK_URL) is not configured on the server yet.'
            }), 503

        otp_code = f'{secrets.randbelow(900000) + 100000}'
        try:
            _send_admin_otp_email(ADMIN_EMAIL, otp_code)
        except Exception as mail_err:
            err_str = str(mail_err)
            if '101' in err_str or 'unreachable' in err_str.lower() or 'timed out' in err_str.lower():
                return jsonify({
                    'success': False,
                    'smtp_blocked': True,
                    'error': f'Cloud host blocked direct Gmail SMTP ({err_str}). Set GMAIL_WEBHOOK_URL (free Google Apps Script HTTPS sender) or RESEND_API_KEY in Railway Variables to send via HTTPS.'
                }), 502
            return jsonify({
                'success': False,
                'error': f'Failed to send verification email via Gmail SMTP: {err_str}'
            }), 502

        with _feedback_db_lock:
            with _connect_feedback_db() as conn:
                conn.execute(
                    'UPDATE admin_otp_codes SET used = 1 WHERE email = ? COLLATE NOCASE AND used = 0',
                    (ADMIN_EMAIL,)
                )
                conn.execute(
                    '''
                    INSERT INTO admin_otp_codes (email, code_hash, created_ts, expires_ts, attempts, used)
                    VALUES (?, ?, ?, ?, 0, 0)
                    ''',
                    (ADMIN_EMAIL, generate_password_hash(otp_code), now_ts, now_ts + 600.0)
                )
                conn.commit()

        return jsonify({
            'success': True,
            'masked_email': _mask_email(ADMIN_EMAIL),
            'message': f'6-digit verification code sent to {_mask_email(ADMIN_EMAIL)} (valid for 10 minutes).'
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/auth/admin/verify-code', methods=['POST'])
def admin_verify_otp_code():
    """Verify the 6-digit Gmail OTP and establish an Admin session."""
    try:
        data = request.get_json(silent=True) or {}
        email = str(data.get('email') or '').strip().lower()
        code = str(data.get('code') or '').strip()

        if email != ADMIN_EMAIL:
            return jsonify({'success': False, 'error': 'Invalid Admin Gmail address.'}), 403
        if not re.fullmatch(r'\d{6}', code):
            return jsonify({'success': False, 'error': 'Please enter a valid 6-digit numeric code.'}), 400

        now_ts = time.time()
        with _feedback_db_lock:
            with _connect_feedback_db() as conn:
                otp_row = conn.execute(
                    '''
                    SELECT id, code_hash, expires_ts, attempts
                    FROM admin_otp_codes
                    WHERE email = ? COLLATE NOCASE AND used = 0
                    ORDER BY id DESC LIMIT 1
                    ''',
                    (ADMIN_EMAIL,)
                ).fetchone()

                if otp_row is None:
                    return jsonify({'success': False, 'error': 'No active verification code found. Please request a new code.'}), 401
                if now_ts > float(otp_row['expires_ts']):
                    conn.execute('UPDATE admin_otp_codes SET used = 1 WHERE id = ?', (otp_row['id'],))
                    conn.commit()
                    return jsonify({'success': False, 'error': 'Verification code expired. Please request a new code.'}), 401
                if int(otp_row['attempts']) >= 5:
                    conn.execute('UPDATE admin_otp_codes SET used = 1 WHERE id = ?', (otp_row['id'],))
                    conn.commit()
                    return jsonify({'success': False, 'error': 'Too many failed attempts. Please request a new code.'}), 429

                if not check_password_hash(otp_row['code_hash'], code):
                    new_attempts = int(otp_row['attempts']) + 1
                    conn.execute(
                        'UPDATE admin_otp_codes SET attempts = ?, used = ? WHERE id = ?',
                        (new_attempts, 1 if new_attempts >= 5 else 0, otp_row['id'])
                    )
                    conn.commit()
                    return jsonify({'success': False, 'error': 'Incorrect verification code.'}), 401

                conn.execute('UPDATE admin_otp_codes SET used = 1 WHERE id = ?', (otp_row['id'],))
                admin_user = conn.execute(
                    'SELECT id, username, display_name, role FROM users WHERE username = ? COLLATE NOCASE',
                    (ADMIN_EMAIL,)
                ).fetchone()
                conn.commit()

        if admin_user is None:
            return jsonify({'success': False, 'error': 'Admin account not initialized.'}), 500

        session.clear()
        session['user_id'] = int(admin_user['id'])
        session['username'] = admin_user['username']
        session['display_name'] = admin_user['display_name']
        session['user_role'] = 'admin'
        return jsonify({'success': True, 'user': _get_current_session_user()})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/auth/logout', methods=['POST'])
def auth_logout():
    session.clear()
    return jsonify({'success': True})


@app.route('/api/history', methods=['GET'])
@_login_required
def get_user_history():
    try:
        uid = int(session['user_id'])
        entry_type = (request.args.get('type') or 'all').strip().lower()
        try:
            limit = min(max(int(request.args.get('limit') or 60), 1), 200)
        except (TypeError, ValueError):
            limit = 60

        where_extra = ''
        params = [uid]
        if entry_type in ('prediction', 'search'):
            where_extra = ' AND entry_type = ?'
            params.append(entry_type)
        params.append(limit)

        with _feedback_db_lock:
            with _connect_feedback_db() as conn:
                rows = conn.execute(
                    f'SELECT * FROM user_history WHERE user_id = ?{where_extra} ORDER BY id DESC LIMIT ?',
                    tuple(params)
                ).fetchall()
                counts = conn.execute(
                    '''
                    SELECT
                        COUNT(*) AS total,
                        COALESCE(SUM(CASE WHEN entry_type = 'prediction' THEN 1 ELSE 0 END), 0) AS scans,
                        COALESCE(SUM(CASE WHEN entry_type = 'search' THEN 1 ELSE 0 END), 0) AS searches
                    FROM user_history WHERE user_id = ?
                    ''',
                    (uid,)
                ).fetchone()

        items = []
        for r in rows:
            summary_data = None
            if r['summary_json']:
                try:
                    summary_data = json.loads(r['summary_json'])
                except Exception:
                    summary_data = None
            items.append({
                'id': r['id'],
                'entry_type': r['entry_type'],
                'title': r['title'],
                'prediction': r['prediction'],
                'confidence': float(r['confidence']) if r['confidence'] is not None else None,
                'plant_type': r['plant_type'],
                'is_healthy': bool(r['is_healthy']) if r['is_healthy'] is not None else None,
                'images_analyzed': int(r['images_analyzed'] or 1),
                'search_query': r['search_query'],
                'search_crop': r['search_crop'],
                'result_count': r['result_count'],
                'result_data': summary_data,
                'created_at': r['created_at'],
            })

        return jsonify({
            'success': True,
            'summary': {
                'total': int(counts['total']) if counts else 0,
                'scans': int(counts['scans']) if counts else 0,
                'searches': int(counts['searches']) if counts else 0,
            },
            'items': items,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/history/<int:item_id>', methods=['DELETE'])
@_login_required
def delete_user_history_item(item_id):
    try:
        uid = int(session['user_id'])
        with _feedback_db_lock:
            with _connect_feedback_db() as conn:
                conn.execute('DELETE FROM user_history WHERE id = ? AND user_id = ?', (item_id, uid))
                conn.commit()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/history', methods=['DELETE'])
@_login_required
def clear_user_history():
    try:
        uid = int(session['user_id'])
        with _feedback_db_lock:
            with _connect_feedback_db() as conn:
                conn.execute('DELETE FROM user_history WHERE user_id = ?', (uid,))
                conn.commit()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


def _get_feedback_summary(conn):
    row = conn.execute(
        '''
        SELECT
            COUNT(*) AS total,
            COALESCE(SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END), 0) AS correct_count,
            COALESCE(SUM(CASE WHEN is_correct = 0 THEN 1 ELSE 0 END), 0) AS incorrect_count
        FROM prediction_feedback
        '''
    ).fetchone()
    total = int(row['total']) if row else 0
    correct = int(row['correct_count']) if row else 0
    incorrect = int(row['incorrect_count']) if row else 0
    acc = round((correct / total) * 100, 1) if total > 0 else None
    return {
        'total': total,
        'correct': correct,
        'incorrect': incorrect,
        'accuracy_percent': acc,
    }


def _serialize_feedback_row(row):
    return {
        'id': row['id'],
        'created_at': row['created_at'],
        'prediction': row['prediction'],
        'display_name': row['display_name'] or str(row['prediction']).replace('___', ' - ').replace('_', ' '),
        'is_correct': bool(row['is_correct']),
        'expected_label': row['expected_label'],
        'notes': row['notes'],
        'confidence': float(row['confidence']) if row['confidence'] is not None else None,
        'plant_type': row['plant_type'],
        'images_analyzed': int(row['images_analyzed'] or 1),
        'submitted_by': row['submitted_by'] if 'submitted_by' in row.keys() else None,
    }


@app.route('/api/feedback', methods=['POST'])
def submit_feedback():
    """Store user feedback in SQLite and JSONL (anyone can submit; Admin views)."""
    try:
        data = request.get_json(silent=True) or {}
        prediction = str(data.get('prediction') or '').strip()
        if not prediction:
            return jsonify({'success': False, 'error': 'Prediction label is required'}), 400

        is_correct = bool(data.get('is_correct'))
        display_name = str(data.get('display_name') or prediction.replace('___', ' - ').replace('_', ' ')).strip()
        expected_label = str(data.get('expected_label') or '').strip() or None
        notes = str(data.get('notes') or '').strip() or None
        plant_type = str(data.get('plant_type') or '').strip() or None
        submitted_by = session.get('username') or None
        try:
            confidence = float(data.get('confidence')) if data.get('confidence') is not None else None
        except (TypeError, ValueError):
            confidence = None
        try:
            images_analyzed = max(1, int(data.get('images_analyzed') or 1))
        except (TypeError, ValueError):
            images_analyzed = 1

        now_iso = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
        payload = {
            'timestamp': now_iso,
            'prediction': prediction,
            'display_name': display_name,
            'is_correct': is_correct,
            'expected_label': expected_label,
            'notes': notes,
            'confidence': confidence,
            'plant_type': plant_type,
            'images_analyzed': images_analyzed,
            'submitted_by': submitted_by,
        }

        with _feedback_db_lock:
            with _connect_feedback_db() as conn:
                cur = conn.execute(
                    '''
                    INSERT INTO prediction_feedback
                    (created_at, prediction, display_name, is_correct, expected_label, notes, confidence, plant_type, images_analyzed, submitted_by)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''',
                    (
                        now_iso,
                        prediction,
                        display_name,
                        1 if is_correct else 0,
                        expected_label,
                        notes,
                        confidence,
                        plant_type,
                        images_analyzed,
                        submitted_by,
                    )
                )
                conn.commit()
                saved_row = conn.execute(
                    'SELECT * FROM prediction_feedback WHERE id = ?', (cur.lastrowid,)
                ).fetchone()
                is_admin = session.get('user_role') == 'admin'
                summary = _get_feedback_summary(conn) if is_admin else None

            with open(FEEDBACK_JSONL_PATH, 'a', encoding='utf-8') as f:
                f.write(json.dumps(payload, ensure_ascii=False) + '\n')

        resp_body = {
            'success': True,
            'message': 'Feedback saved',
        }
        if session.get('user_role') == 'admin':
            resp_body['item'] = _serialize_feedback_row(saved_row) if saved_row else payload
            resp_body['summary'] = summary
        return jsonify(resp_body)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/feedback', methods=['GET'])
@_admin_required
def list_feedback():
    """Admin-only: return stored feedback records and accuracy stats."""
    try:
        filter_mode = (request.args.get('filter') or 'all').strip().lower()
        try:
            limit = min(max(int(request.args.get('limit') or 50), 1), 200)
        except (TypeError, ValueError):
            limit = 50

        where_sql = ''
        if filter_mode == 'correct':
            where_sql = 'WHERE is_correct = 1'
        elif filter_mode == 'incorrect':
            where_sql = 'WHERE is_correct = 0'

        with _feedback_db_lock:
            with _connect_feedback_db() as conn:
                rows = conn.execute(
                    f'SELECT * FROM prediction_feedback {where_sql} ORDER BY id DESC LIMIT ?',
                    (limit,)
                ).fetchall()
                summary = _get_feedback_summary(conn)

        return jsonify({
            'success': True,
            'summary': summary,
            'items': [_serialize_feedback_row(r) for r in rows],
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/feedback/<int:item_id>', methods=['DELETE'])
@_admin_required
def delete_feedback_item(item_id):
    """Admin-only: delete a stored feedback entry by ID."""
    try:
        with _feedback_db_lock:
            with _connect_feedback_db() as conn:
                conn.execute('DELETE FROM prediction_feedback WHERE id = ?', (item_id,))
                conn.commit()
                summary = _get_feedback_summary(conn)
        return jsonify({'success': True, 'summary': summary})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/debug')
def debug():
    """Debug page for testing functionality"""
    return jsonify({
        'status': 'debug',
        'model_loaded': model is not None,
        'similarity_predictor': similarity_predictor is not None,
        'improved_predictor': improved_predictor is not None,
        'database_ready': db is not None
    })

@app.route('/health')
def health_check():
    """Health check endpoint"""
    ensure_model_loaded()
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})


def get_agri_assistant():
    """Lazily initialize or refresh the offline AgriBot assistant."""
    global agri_assistant
    ensure_extended_disease_info_json()
    translations = get_disease_translations()
    crops = sorted(crop_type_to_indices.keys()) if crop_type_to_indices else sorted({
        c.split('___')[0] for c in class_names if '___' in c
    })
    if agri_assistant is None:
        agri_assistant = AgriAssistant(DISEASE_INFO_JSON, crops, translations=translations)
    else:
        agri_assistant.rebuild_index(DISEASE_INFO_JSON, crops, translations=translations)
    return agri_assistant


@app.route('/api/chat', methods=['POST'])
def api_chat():
    """Hybrid generative AI assistant endpoint ("AgriBot") with Gemini/Groq/Local-Qwen2.5 & offline RAG."""
    try:
        payload = request.get_json(silent=True) or {}
        message = str(payload.get('message') or '').strip()
        lang = str(payload.get('language') or payload.get('lang') or 'en').strip().lower()
        context = payload.get('context') if isinstance(payload.get('context'), dict) else {}
        history = payload.get('history') if isinstance(payload.get('history'), list) else []
        provider = str(payload.get('provider') or 'auto').strip().lower()
        api_key = str(payload.get('api_key') or '').strip() or None
        assistant = get_agri_assistant()
        result = assistant.reply(
            message,
            lang=lang,
            context=context,
            history=history,
            provider=provider,
            api_key=api_key,
        )
        return jsonify({'success': True, **result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/chat/status', methods=['GET'])
def api_chat_status():
    """Return active AI engine availability for AgriBot."""
    try:
        provider = str(request.args.get('provider') or 'auto').strip().lower()
        assistant = get_agri_assistant()
        return jsonify({'success': True, **assistant.get_engine_status(provider=provider)})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/diseases/search', methods=['GET'])
def api_diseases_search():
    """Search the expanded crop & disease knowledge database."""
    try:
        query = (request.args.get('q') or '').strip()
        crop = (request.args.get('crop') or '').strip()
        lang = (request.args.get('language') or request.args.get('lang') or 'en').strip().lower()
        limit = min(max(int(request.args.get('limit', '30')), 1), 100)
        ensure_extended_disease_info_json()

        items = []
        if query:
            assistant = get_agri_assistant()
            hits = assistant.search(query, crop_filter=crop or None, top_k=limit)
            for score, key, info in hits:
                items.append({
                    'key': key,
                    'score': round(float(score), 2),
                    **localize_disease_info(enrich_disease_info(key, info), lang),
                })
        else:
            db_rows = db.search_diseases(query='', crop_type=crop or None, limit=limit)
            for row in db_rows:
                key = row.get('key')
                json_info = get_disease_json_info(key) or {}
                merged = dict(row)
                merged.update(json_info)
                items.append({'key': key, **localize_disease_info(enrich_disease_info(key, merged), lang)})

        all_crops = sorted({
            k.split('___')[0].replace('_', ' ')
            for k in (DISEASE_INFO_JSON or {})
            if '___' in k and not k.startswith('_')
        })
        trained_crops = sorted(crop_type_to_indices.keys()) if crop_type_to_indices else []
        if request.args.get('track') == '1' and (query or crop):
            _record_user_search_history(query, crop, len(items))
        return jsonify({
            'success': True,
            'count': len(items),
            'total_database_diseases': len([k for k in (DISEASE_INFO_JSON or {}) if not k.startswith('_') and not (isinstance(DISEASE_INFO_JSON[k], dict) and DISEASE_INFO_JSON[k].get('_alias_of'))]),
            'crops': all_crops,
            'trained_crops': trained_crops,
            'results': items,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/disease/<path:class_name>')
def api_disease_details(class_name):
    """Return richer disease details for a given class label."""
    try:
        class_name = (class_name or "").strip()
        lang = (request.args.get('language') or request.args.get('lang') or 'en').strip().lower()
        if class_name == UNKNOWN_REVIEW_LABEL:
            return jsonify(localize_disease_info(get_disease_data_for_class(class_name), lang))
        info = db.get_disease_info(class_name) or {}
        json_info = get_disease_json_info(class_name)
        if isinstance(json_info, dict):
            merged = dict(info)
            merged.update(json_info)
            return jsonify(localize_disease_info(enrich_disease_info(class_name, merged), lang))
        if info:
            return jsonify(localize_disease_info(enrich_disease_info(class_name, info), lang))
        return jsonify(localize_disease_info(enrich_disease_info(class_name, {"name": class_name, "description": "No record found."}), lang))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/localize_prediction', methods=['POST'])
def api_localize_prediction():
    """Re-localize an existing prediction response payload cleanly offline."""
    try:
        payload = request.get_json(silent=True) or {}
        raw = payload.get('result')
        lang = str(payload.get('language') or 'en').strip().lower()
        if not isinstance(raw, dict):
            return jsonify({'success': False, 'error': 'Missing result payload'}), 400

        rebuilt = dict(raw)
        predicted_class = str(rebuilt.get('prediction') or '')
        plant_type = rebuilt.get('plant_type')

        rebuilt['disease_info'] = get_disease_data_for_class(predicted_class, requested_plant_type=plant_type)

        if isinstance(rebuilt.get('top3_predictions'), list) and rebuilt['top3_predictions']:
            t3d = []
            for pred in rebuilt['top3_predictions']:
                cls = pred.get('class') if isinstance(pred, dict) else None
                if not cls:
                    continue
                t3d.append({
                    'class': cls,
                    'confidence': pred.get('confidence'),
                    'disease_info': get_disease_data_for_class(cls, requested_plant_type=plant_type),
                })
            rebuilt['top3_disease_info'] = t3d
            diff_note = build_differential_note(t3d)
            if diff_note:
                rebuilt['differential_note'] = diff_note

        lhs = rebuilt.get('leaf_health_summary')
        qual = rebuilt.get('image_quality') if isinstance(rebuilt.get('image_quality'), dict) else {}
        if isinstance(lhs, dict):
            rebuilt['leaf_health_summary'] = build_leaf_health_summary({
                'health_indicators': {
                    'green_ratio': float(lhs.get('green_foliage_percent') or 0.0) / 100.0,
                    'brown_red_ratio': float(lhs.get('brown_red_ratio') or 0.0),
                    'edge_density': float(lhs.get('lesion_texture_index') or 0.0) / 100.0,
                }
            }, qual)

        if rebuilt.get('ai_help') or rebuilt.get('ai_unknown_diagnosis') or bool(rebuilt.get('is_uncertain')) or predicted_class == UNKNOWN_REVIEW_LABEL:
            sim_pred = {
                'top3_predictions': rebuilt.get('top3_predictions') or [],
                'real_time_analysis': {
                    'health_indicators': {
                        'green_dominance': float((lhs or {}).get('green_foliage_percent') or 0.0) / 100.0,
                        'brown_red_ratio': float((lhs or {}).get('brown_red_ratio') or 0.0),
                        'edge_density': float((lhs or {}).get('lesion_texture_index') or 0.0) / 100.0,
                        'brightness': float((qual.get('metrics') or {}).get('brightness') or 120.0),
                    }
                }
            }
            if rebuilt.get('ai_help'):
                rebuilt['ai_help'] = build_unknown_leaf_ai_help(sim_pred, qual, requested_plant_type=plant_type)
            if rebuilt.get('ai_unknown_diagnosis'):
                rebuilt['ai_unknown_diagnosis'] = build_ai_unknown_disease_profile(sim_pred, qual, requested_plant_type=plant_type)

        localized = localize_prediction_response(rebuilt, lang)
        return jsonify({'success': True, 'result': localized})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/analyze', methods=['POST'])
def analyze_image():
    """Enhanced real-time image analysis endpoint"""
    try:
        ensure_model_loaded()

        uploaded_files = [
            f for f in (request.files.getlist('images') or request.files.getlist('image'))
            if f and f.filename != ''
        ][:3]
        if not uploaded_files:
            return jsonify({'error': 'No image file provided'}), 400

        images = []
        last_decode_err = None
        for f in uploaded_files:
            img, decode_err = _decode_uploaded_image(f)
            if decode_err:
                last_decode_err = decode_err
            else:
                images.append(img)
        if not images:
            return last_decode_err

        image = images[0]
        quality = assess_image_quality(image)
        plant_type = request.form.get('plant_type', '').strip() or None
        lang = (request.form.get('language') or request.args.get('language') or 'en').strip().lower()
        
        # Get prediction across 1-3 uploaded images
        intelligent_prediction = predict_multiple_diseases(images, plant_type)
        
        if intelligent_prediction is None or 'error' in intelligent_prediction:
            error_msg = intelligent_prediction.get('error', 'Prediction failed') if intelligent_prediction else 'Prediction failed'
            return jsonify({'error': error_msg}), 500

        if isinstance(intelligent_prediction, dict) and not bool(intelligent_prediction.get('likely_leaf', True)):
            return _non_leaf_error_response(intelligent_prediction, lang=lang)
        
        predicted_class = intelligent_prediction['class']
        confidence = intelligent_prediction['confidence']
        if ENABLE_LOCAL_UNKNOWN_REJECTION and bool(intelligent_prediction.get('is_uncertain')):
            predicted_class = UNKNOWN_REVIEW_LABEL
            confidence = float(intelligent_prediction.get('cnn_confidence', confidence))
            intelligent_prediction['method'] = 'local_unknown_rejection'
        
        analysis = intelligent_prediction.get('real_time_analysis')
        if not analysis:
            img_array = np.array(image)
            analysis = real_time_image_analysis(img_array, predicted_class, confidence)
        
        # Get enriched disease information
        disease_data = get_disease_data_for_class(predicted_class, requested_plant_type=plant_type)
        leaf_health_summary = build_leaf_health_summary(analysis, quality)
        
        response = {
            'prediction': predicted_class,
            'confidence': confidence,
            'is_healthy': 'healthy' in predicted_class.lower(),
            'is_uncertain': bool(intelligent_prediction.get('is_uncertain', False)),
            'top3_predictions': intelligent_prediction.get('top3_predictions', []),
            'image_quality': quality,
            'leaf_health_summary': leaf_health_summary,
            'disease_info': disease_data,
            'real_time_analysis': analysis,
            'tta_applied': bool(intelligent_prediction.get('tta_applied', False)),
            'timestamp': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
        }
        
        # Add method information if available
        if isinstance(intelligent_prediction, dict) and 'method' in intelligent_prediction:
            response['method'] = intelligent_prediction['method']
        if isinstance(intelligent_prediction, dict) and 'plant_type_warning' in intelligent_prediction:
            response['plant_type_warning'] = intelligent_prediction['plant_type_warning']
        
        localized_res = localize_prediction_response(response, lang)
        _record_user_prediction_history(localized_res, requested_plant_type=plant_type)
        return jsonify(localized_res)
    
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/api/database/export', methods=['GET'])
def export_database():
    """Export database to JSON"""
    try:
        format_type = request.args.get('format', 'json').lower()
        filename = request.args.get('filename', None)
        
        if format_type == 'json':
            output_path = filename or 'exported_disease_data.json'
            success = external_db.export_to_json(output_path)
            if success:
                return jsonify({
                    'success': True,
                    'message': f'Database exported to {output_path}',
                    'file': output_path
                })
            else:
                return jsonify({'success': False, 'error': 'Export failed'}), 500
        
        elif format_type == 'csv':
            output_path = filename or 'exported_disease_data.csv'
            success = external_db.export_to_csv(output_path)
            if success:
                return jsonify({
                    'success': True,
                    'message': f'Database exported to {output_path}',
                    'file': output_path
                })
            else:
                return jsonify({'success': False, 'error': 'Export failed'}), 500
        else:
            return jsonify({'success': False, 'error': 'Invalid format. Use json or csv'}), 400
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/database/import', methods=['POST'])
def import_database():
    """Import database from JSON/CSV file"""
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400
        
        format_type = request.form.get('format', 'json').lower()
        
        # Save uploaded file temporarily
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix='.json' if format_type == 'json' else '.csv') as tmp_file:
            file.save(tmp_file.name)
            tmp_path = tmp_file.name
        
        try:
            if format_type == 'json':
                count = external_db.import_from_json(tmp_path)
            elif format_type == 'csv':
                count = external_db.import_from_csv(tmp_path)
            else:
                return jsonify({'success': False, 'error': 'Invalid format. Use json or csv'}), 400
            
            return jsonify({
                'success': True,
                'message': f'Successfully imported {count} diseases',
                'imported_count': count
            })
        finally:
            # Clean up temp file
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/database/import-url', methods=['POST'])
def import_from_url():
    """Import database from external URL"""
    try:
        data = request.get_json()
        if not data or 'url' not in data:
            return jsonify({'success': False, 'error': 'URL not provided'}), 400
        
        url = data['url']
        format_type = data.get('format', 'json').lower()
        
        count = external_db.import_from_url(url, format_type)
        
        return jsonify({
            'success': True,
            'message': f'Successfully imported {count} diseases from URL',
            'imported_count': count
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/database/sync', methods=['POST'])
def sync_database():
    """Sync database with external source"""
    try:
        data = request.get_json()
        if not data or 'url' not in data:
            return jsonify({'success': False, 'error': 'URL not provided'}), 400
        
        url = data['url']
        format_type = data.get('format', 'json').lower()
        
        result = external_db.sync_with_external(url, format_type)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/database/stats', methods=['GET'])
def database_stats():
    """Get database statistics"""
    try:
        stats = external_db.get_database_stats()
        return jsonify({
            'success': True,
            'stats': stats
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/database/update-features', methods=['POST'])
def update_feature_database():
    """Manually update feature database from saved images"""
    try:
        ensure_helpers(load_similarity=True)
        if similarity_predictor:
            payload = request.get_json(silent=True) or {}
            dataset_dir = payload.get('dataset_dir') or payload.get('datasetDir') or None
            recursive = payload.get('recursive', True)
            supported_crops = payload.get('supported_crops') or payload.get('supportedCrops') or None
            max_images_total = payload.get('max_images_total') or payload.get('maxImagesTotal') or 2000
            max_images_per_class = payload.get('max_images_per_class') or payload.get('maxImagesPerClass') or 250

            # Allow passing supported_crops as comma-separated string
            if isinstance(supported_crops, str):
                supported_crops = [x.strip() for x in supported_crops.split(',') if x.strip()]

            similarity_predictor.create_database(
                dataset_dir=dataset_dir,
                supported_crops=supported_crops,
                recursive=bool(recursive),
                max_images_total=int(max_images_total) if max_images_total is not None else 0,
                max_images_per_class=int(max_images_per_class) if max_images_per_class is not None else 0,
            )
            return jsonify({
                'success': True,
                'message': 'Feature database updated successfully',
                'image_count': len(similarity_predictor.feature_database),
                'dataset_dir': dataset_dir or os.environ.get("REAL_PHOTO_DATASET_DIR") or "data/train",
                'recursive': bool(recursive),
                'supported_crops': supported_crops or ['Apple', 'Corn', 'Grape', 'Tomato', 'Potato', 'Peach', 'Pepper', 'Strawberry'],
                'max_images_total': int(max_images_total) if max_images_total is not None else 0,
                'max_images_per_class': int(max_images_per_class) if max_images_per_class is not None else 0,
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Similarity predictor not initialized'
            }), 500
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/database/download', methods=['GET'])
def download_database():
    """Download database as JSON file"""
    try:
        format_type = request.args.get('format', 'json').lower()
        
        if format_type == 'json':
            with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as tmp_file:
                tmp_path = tmp_file.name
            try:
                if external_db.export_to_json(tmp_path):
                    with open(tmp_path, 'rb') as f:
                        payload = f.read()
                    from flask import send_file
                    return send_file(
                        io.BytesIO(payload),
                        mimetype='application/json',
                        as_attachment=True,
                        download_name='disease_database.json'
                    )
                return jsonify({'error': 'Export failed'}), 500
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        else:
            return jsonify({'error': 'Only JSON format supported for download'}), 400
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    use_reloader = os.environ.get('FLASK_USE_RELOADER', '1').strip().lower() in ('1', 'true', 'yes')
    # In Flask reloader mode, only load the heavy TensorFlow model in the worker process.
    if (not use_reloader) or os.environ.get('WERKZEUG_RUN_MAIN') == 'true':
        load_crop_disease_model()
    # Default to HTTP for local development to avoid browser certificate warnings.
    # Set FLASK_USE_HTTPS=1 if you explicitly want HTTPS with an ad-hoc cert.
    use_https = os.environ.get('FLASK_USE_HTTPS', '0').strip().lower() in ('1', 'true', 'yes')
    port = int(os.environ.get('PORT', '5000'))
    if use_https:
        app.run(debug=True, use_reloader=use_reloader, host='0.0.0.0', port=port, ssl_context='adhoc')
    else:
        app.run(debug=True, use_reloader=use_reloader, host='0.0.0.0', port=port)
