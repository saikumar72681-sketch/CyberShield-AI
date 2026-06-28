import re
import ipaddress
from urllib.parse import urlparse
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score

SUSPICIOUS_KEYWORDS = [
    'login', 'verify', 'secure', 'update', 'bank', 'account', 'reset', 'confirm',
    'password', 'payment', 'security', 'signin', 'credentials', 'invoice',
    'wallet', 'unlock', 'limited', 'suspend', 'support', 'kyc', 'otp'
]
SHORTENER_DOMAINS = [
    'bit.ly', 'tinyurl.com', 'goo.gl', 't.co', 'ow.ly', 'buff.ly', 'is.gd',
    'shorte.st', 'tiny.cc', 'lc.chat', 'rb.gy', 's.id', 'cutt.ly', 'rebrand.ly'
]
BRAND_IMPERSONATION_PATTERNS = [
    'paypa1', 'g00gle', 'goog1e', 'micr0soft', 'faceb00k', 'amaz0n',
    'appleid', 'paypal-secure', 'secure-paypal', 'apple-login', 'bankofarnerica',
    'netfIix', 'instagrarn', 'whatsap', 'paytm-secure', 'sbi-login'
]
ABNORMAL_SUBDOMAIN_PATTERNS = [
    'secure', 'login', 'verify', 'account', 'webmail', 'signin', 'update',
    'pay', 'billing', 'auth', 'reset'
]
MODEL_FEATURE_COLUMNS = [
    'url_length',
    'dot_count',
    'subdomain_count',
    'path_depth',
    'special_char_count',
    'has_ip',
    'uses_https',
    'suspicious_keyword_count',
    'shortener_flag',
    'brand_impersonation_flag',
    'abnormal_subdomain_flag',
    'domain_age_days'
]

TRUSTED_DOMAINS = {
    'google.com', 'gmail.com', 'youtube.com', 'microsoft.com', 'live.com',
    'office.com', 'apple.com', 'icloud.com', 'amazon.com', 'facebook.com',
    'instagram.com', 'whatsapp.com', 'netflix.com', 'github.com', 'wikipedia.org',
    'paypal.com', 'paytm.com', 'phonepe.com', 'sbi.co.in', 'hdfcbank.com',
    'icicibank.com', 'axisbank.com'
}

PROTECTED_BRANDS = {
    'google': ['google.com', 'gmail.com'],
    'youtube': ['youtube.com'],
    'microsoft': ['microsoft.com', 'live.com', 'office.com'],
    'apple': ['apple.com', 'icloud.com'],
    'amazon': ['amazon.com'],
    'facebook': ['facebook.com'],
    'instagram': ['instagram.com'],
    'whatsapp': ['whatsapp.com'],
    'netflix': ['netflix.com'],
    'paypal': ['paypal.com'],
    'paytm': ['paytm.com'],
    'phonepe': ['phonepe.com'],
    'sbi': ['sbi.co.in'],
    'hdfc': ['hdfcbank.com'],
    'icici': ['icicibank.com'],
    'axis': ['axisbank.com'],
}

RISKY_TLDS = {
    'zip', 'mov', 'top', 'xyz', 'click', 'work', 'cam', 'country', 'gq', 'cf',
    'tk', 'ml', 'ga', 'rest', 'support', 'quest', 'buzz', 'fit'
}


def normalize_url(raw_url):
    if not raw_url or not raw_url.strip():
        return None
    url = raw_url.strip()
    if not re.match(r'^[a-zA-Z][a-zA-Z0-9+\.-]*://', url):
        url = f'http://{url}'
    return url


def is_ip_address(hostname):
    try:
        hostname = hostname.split(':')[0]
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False
    except Exception:
        return False


def get_registered_domain(hostname):
    parts = [part for part in hostname.lower().strip('.').split('.') if part]
    if len(parts) < 2:
        return hostname.lower()

    common_second_level = {'co', 'com', 'net', 'org', 'gov', 'ac', 'edu'}
    if len(parts) >= 3 and len(parts[-1]) == 2 and parts[-2] in common_second_level:
        return '.'.join(parts[-3:])
    return '.'.join(parts[-2:])


def levenshtein_distance(first, second):
    if first == second:
        return 0
    if not first:
        return len(second)
    if not second:
        return len(first)

    previous = list(range(len(second) + 1))
    for i, char_first in enumerate(first, start=1):
        current = [i]
        for j, char_second in enumerate(second, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            replace_cost = previous[j - 1] + (char_first != char_second)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def get_brand_warning(domain, registered_domain, url_text):
    domain_label = registered_domain.split('.')[0]

    for brand, official_domains in PROTECTED_BRANDS.items():
        if registered_domain in official_domains:
            continue

        if brand in domain and registered_domain not in official_domains:
            return f'Brand name "{brand}" appears outside its official domain'

        if levenshtein_distance(domain_label, brand) == 1:
            return f'Domain looks like a typo of "{brand}"'

        for official_domain in official_domains:
            official_label = official_domain.split('.')[0]
            if official_label in url_text and registered_domain != official_domain:
                return f'URL mentions "{official_label}" but the real domain is {registered_domain}'

    return None


def simulate_domain_age(domain):
    if not domain:
        return 1
    if get_registered_domain(domain) in TRUSTED_DOMAINS:
        return 3650
    weight = sum(ord(char) for char in domain) % 365
    age = max(1, 30 + weight)
    if any(keyword in domain for keyword in ['secure', 'login', 'verify', 'bank', 'payment', 'account', 'pay']):
        age = min(age, 120)
    return age


def extract_url_features(raw_url):
    normalized = normalize_url(raw_url)
    if not normalized:
        return {'error': 'Invalid URL format', 'features': None}

    parsed = urlparse(normalized)
    hostname = parsed.netloc.lower()
    has_userinfo = '@' in hostname
    hostname = hostname.split('@')[-1]
    domain = hostname.split(':')[0]
    if not domain:
        return {'error': 'Please enter a valid URL with a domain name', 'features': None}

    domain_parts = [p for p in domain.split('.') if p]
    has_valid_domain = is_ip_address(domain) or domain == 'localhost' or (
        len(domain_parts) >= 2 and all(domain_parts) and len(domain_parts[-1]) >= 2
    )
    if not has_valid_domain:
        return {'error': 'Please enter a complete URL like example.com', 'features': None}

    registered_domain = get_registered_domain(domain)
    tld = domain_parts[-1] if domain_parts else ''
    path = parsed.path.lower() if parsed.path else ''
    query = parsed.query.lower() if parsed.query else ''
    url_text = normalized.lower()

    dot_count = domain.count('.')
    subdomain_count = max(0, len(domain_parts) - 2)
    path_depth = len([segment for segment in path.split('/') if segment])
    special_char_count = sum(url_text.count(token) for token in ['@', '-', '_', '%', '=', '?', '&'])
    has_ip = is_ip_address(domain)
    if has_ip:
        subdomain_count = 0
    uses_https = parsed.scheme == 'https'
    has_punycode = 'xn--' in domain
    risky_tld_flag = int(tld in RISKY_TLDS)
    trusted_domain_flag = int(registered_domain in TRUSTED_DOMAINS)

    suspicious_keyword_count = sum(1 for keyword in SUSPICIOUS_KEYWORDS if keyword in url_text)
    shortener_flag = int(registered_domain in SHORTENER_DOMAINS or any(shortener in domain for shortener in SHORTENER_DOMAINS))
    brand_impersonation_flag = int(any(pattern in url_text for pattern in BRAND_IMPERSONATION_PATTERNS))
    brand_warning = get_brand_warning(domain, registered_domain, url_text)
    if brand_warning:
        brand_impersonation_flag = 1

    abnormal_subdomain_flag = 0
    if subdomain_count > 0 and len(domain_parts) > 2:
        for segment in domain_parts[:-2]:
            if any(pattern in segment for pattern in ABNORMAL_SUBDOMAIN_PATTERNS) or any(char.isdigit() for char in segment):
                abnormal_subdomain_flag = 1
                break

    domain_age_days = simulate_domain_age(registered_domain)

    features = {
        'normalized_url': normalized,
        'url_length': len(normalized),
        'dot_count': dot_count,
        'subdomain_count': subdomain_count,
        'path_depth': path_depth,
        'special_char_count': special_char_count,
        'has_ip': int(has_ip),
        'uses_https': int(uses_https),
        'suspicious_keyword_count': suspicious_keyword_count,
        'shortener_flag': shortener_flag,
        'brand_impersonation_flag': brand_impersonation_flag,
        'abnormal_subdomain_flag': abnormal_subdomain_flag,
        'domain_age_days': domain_age_days,
        'domain': domain,
        'registered_domain': registered_domain,
        'tld': tld,
        'path': path,
        'query': query,
        'has_userinfo': int(has_userinfo),
        'has_punycode': int(has_punycode),
        'risky_tld_flag': risky_tld_flag,
        'trusted_domain_flag': trusted_domain_flag,
        'brand_warning': brand_warning,
    }
    return {'error': None, 'features': features}


def feature_vector_from_features(features):
    return [
        features['url_length'],
        features['dot_count'],
        features['subdomain_count'],
        features['path_depth'],
        features['special_char_count'],
        features['has_ip'],
        features['uses_https'],
        features['suspicious_keyword_count'],
        features['shortener_flag'],
        features['brand_impersonation_flag'],
        features['abnormal_subdomain_flag'],
        features['domain_age_days'],
    ]


def prepare_dataset(csv_path):
    df = pd.read_csv(csv_path)
    df = df.rename(columns={col: col.strip() for col in df.columns})
    if 'URL' not in df.columns or 'Label' not in df.columns:
        raise ValueError('Dataset must contain URL and Label columns')

    df = df[['URL', 'Label']].drop_duplicates().dropna(subset=['URL', 'Label']).reset_index(drop=True)
    df['URL'] = df['URL'].astype(str)
    df['Label'] = df['Label'].astype(int)

    feature_rows = []
    labels = []
    skipped = 0

    for _, row in df.iterrows():
        entry = extract_url_features(row['URL'])
        if entry['error']:
            skipped += 1
            continue
        feature_rows.append(feature_vector_from_features(entry['features']))
        labels.append(row['Label'])

    if len(feature_rows) == 0:
        raise ValueError('No valid URL rows found after preprocessing')

    X = pd.DataFrame(feature_rows, columns=MODEL_FEATURE_COLUMNS)
    y = np.array(labels)
    return X, y, skipped


def train_model(csv_path, model_path='phishing_model.pkl', test_size=0.2, random_state=42):
    X, y, skipped = prepare_dataset(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=random_state,
        class_weight='balanced',
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else np.zeros_like(y_pred, dtype=float)

    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'samples_tested': len(y_test),
        'skipped_rows': skipped,
    }

    joblib.dump({'model': model, 'feature_columns': MODEL_FEATURE_COLUMNS}, model_path)
    return model_path, metrics


def load_model(model_path='phishing_model.pkl'):
    loaded = joblib.load(model_path)
    return loaded['model'], loaded['feature_columns']


def explain_prediction(features):
    reasons = []
    if features.get('trusted_domain_flag'):
        reasons.append(f'Recognized official domain: {features["registered_domain"]}')
    if features.get('has_userinfo'):
        reasons.append('URL hides the real destination using an @ symbol')
    if features.get('has_punycode'):
        reasons.append('Domain uses punycode, which can hide look-alike characters')
    if features.get('risky_tld_flag'):
        reasons.append(f'Risky or frequently abused domain ending: .{features["tld"]}')
    if features.get('brand_warning'):
        reasons.append(features['brand_warning'])
    if features['url_length'] > 80:
        reasons.append('URL is unusually long')
    if features['dot_count'] > 3:
        reasons.append('Many dots in the domain')
    if features['subdomain_count'] > 1:
        reasons.append('Multiple subdomains present')
    if features['has_ip']:
        reasons.append('URL uses an IP address')
    if features['special_char_count'] > 6:
        reasons.append('Too many special characters')
    if features['suspicious_keyword_count'] >= 2:
        reasons.append('Multiple suspicious keywords found')
    elif features['suspicious_keyword_count'] == 1:
        reasons.append('One suspicious keyword found')
    if features['shortener_flag']:
        reasons.append('URL shortening service detected')
    if features['brand_impersonation_flag']:
        reasons.append('Brand impersonation pattern detected')
    if features['abnormal_subdomain_flag']:
        reasons.append('Abnormal subdomain pattern detected')
    if features['domain_age_days'] < 120:
        reasons.append(f'New or young domain ({features["domain_age_days"]} days)')
    return reasons or ['No strong phishing indicators were detected']


def calculate_rule_score(features):
    score = 0

    if features.get('trusted_domain_flag') and features['uses_https'] and not features['path'] and not features['query']:
        score -= 15
    elif features.get('trusted_domain_flag') and features['uses_https']:
        score -= 8

    if features.get('has_userinfo'):
        score += 35
    if features.get('has_punycode'):
        score += 25
    if features.get('risky_tld_flag'):
        score += 18
    if features['url_length'] > 120:
        score += 18
    elif features['url_length'] > 80:
        score += 12
    if features['dot_count'] > 4:
        score += 14
    elif features['dot_count'] > 3:
        score += 10
    if features['subdomain_count'] > 2:
        score += 16
    elif features['subdomain_count'] > 1:
        score += 10
    if features['has_ip']:
        score += 25
    if features['shortener_flag']:
        score += 18
    if features['brand_impersonation_flag']:
        score += 40
    if features['abnormal_subdomain_flag']:
        score += 14
    if features['suspicious_keyword_count'] >= 3:
        score += 22
    elif features['suspicious_keyword_count'] == 2:
        score += 15
    elif features['suspicious_keyword_count'] == 1:
        score += 7
    if features['special_char_count'] > 8:
        score += 14
    elif features['special_char_count'] > 5:
        score += 8
    if not features['uses_https']:
        score += 10
    if features['domain_age_days'] < 60:
        score += 18
    elif features['domain_age_days'] < 120:
        score += 12
    elif features['domain_age_days'] < 365:
        score += 6
    if features['path_depth'] > 5:
        score += 8
    elif features['path_depth'] > 3:
        score += 5

    return min(100, max(0, score))


def label_from_score(score):
    if score >= 60:
        return 'Phishing'
    if score >= 30:
        return 'Suspicious'
    return 'Safe'


def predict_url(raw_url, model_path='phishing_model.pkl'):
    entry = extract_url_features(raw_url)
    if entry['error']:
        return {
            'url': raw_url,
            'prediction': 'Error',
            'confidence': 0.0,
            'risk_score': 0,
            'reasons': [entry['error']],
            'features': None
        }

    features = entry['features']
    vector = np.array(feature_vector_from_features(features)).reshape(1, -1)

    try:
        model, columns = load_model(model_path)
        proba = float(model.predict_proba(vector)[0][1]) if hasattr(model, 'predict_proba') else 0.0
        pred = int(model.predict(vector)[0])
        prediction = 'Phishing' if pred == 1 else 'Safe'
        confidence = round(max(proba, 1.0 - proba), 2)
    except FileNotFoundError:
        # Fallback to rule-based detection if no model is trained yet
        reasons = explain_prediction(features)
        score = calculate_rule_score(features)
        prediction = label_from_score(score)
        confidence = round(score / 100, 2) if prediction != 'Safe' else round(1 - (score / 100), 2)
        return {
            'url': raw_url,
            'prediction': prediction,
            'confidence': confidence,
            'risk_score': score,
            'reasons': reasons,
            'features': features
        }
    except Exception as exc:
        prediction = 'Error'
        confidence = 0.0
        return {
            'url': raw_url,
            'prediction': prediction,
            'confidence': confidence,
            'risk_score': 0,
            'reasons': [f'Model load or prediction failed: {exc}'],
            'features': features
        }

    reasons = explain_prediction(features)
    rule_score = calculate_rule_score(features)
    rule_prediction = label_from_score(rule_score)
    if rule_prediction == 'Phishing' and prediction == 'Safe':
        prediction = 'Suspicious'
        confidence = max(confidence, 0.75)
        reasons.insert(0, 'Rule checks found high-risk phishing indicators')
    if prediction == 'Phishing' and confidence >= 0.8:
        reasons.insert(0, 'High-confidence phishing prediction from trained model')

    return {
        'url': raw_url,
        'prediction': prediction,
        'confidence': confidence,
        'risk_score': rule_score,
        'reasons': reasons,
        'features': features
    }
