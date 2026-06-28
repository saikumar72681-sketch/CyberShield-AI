from flask import Flask, render_template, request, redirect, session
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash  # for secure password storage
import datetime
import os
import re
import ipaddress
from urllib.parse import urlparse
from phishing_detector import predict_url

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "database.db")


def get_db_connection():
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            mobile TEXT UNIQUE,
            password TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cur.execute("PRAGMA table_info(users)")
    existing_columns = {row[1] for row in cur.fetchall()}
    for column_name, column_type in {
        "dob": "TEXT",
        "gender": "TEXT",
        "mobile": "TEXT",
    }.items():
        if column_name not in existing_columns:
            cur.execute(f"ALTER TABLE users ADD COLUMN {column_name} {column_type}")

    cur.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_users_mobile ON users(mobile)")

    conn.commit()
    conn.close()

def get_profile_pic(user=None, user_id=None):
    if not user and not user_id:
        return None

    if not user_id:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT id FROM users WHERE name=?", (user,))
        row = cur.fetchone()
        conn.close()
        if row:
            user_id = row[0]

    if user_id:
        profile_pic = f"profile_{user_id}.jpg"
        return profile_pic if os.path.exists(os.path.join("static", profile_pic)) else None
    return None

# secret key for session management
app = Flask(__name__)
app.secret_key = "change_this_to_a_random_value"  # replace in production
init_db()

def get_greeting():
    hour = datetime.datetime.now().hour
    if hour < 12:
        return "Good morning"
    elif hour < 18:
        return "Good afternoon"
    else:
        return "Good evening"


def normalize_url(raw_url):
    if not raw_url or not raw_url.strip():
        return None
    url = raw_url.strip()
    if not re.match(r'^[a-zA-Z][a-zA-Z0-9+\.\-]*://', url):
        url = f"http://{url}"
    return url


def is_ip_address(hostname):
    try:
        hostname = hostname.split(':')[0]
        ipaddress.ip_address(hostname)
        return True
    except Exception:
        return False


def simulate_domain_age(domain):
    trusted = [
        'google.com', 'amazon.com', 'microsoft.com', 'apple.com', 'facebook.com',
        'twitter.com', 'github.com', 'wikipedia.org'
    ]
    if any(d in domain for d in trusted):
        return 3650
    seed = sum(ord(char) for char in domain) % 3650
    age = 30 + seed
    suspicious_patterns = ['secure', 'login', 'verify', 'bank', 'payment', 'account', 'pay']
    if any(pattern in domain for pattern in suspicious_patterns):
        age = min(age, 120)
    return max(1, age)


def extract_url_features(raw_url):
    normalized = normalize_url(raw_url)
    if not normalized:
        return {"error": "Invalid URL format", "features": None}

    parsed = urlparse(normalized)
    domain = parsed.netloc.lower()
    domain_clean = domain.split(':')[0]
    path = parsed.path.lower() if parsed.path else ""
    query = parsed.query.lower() if parsed.query else ""
    url_text = normalized.lower()

    dot_count = domain_clean.count('.')
    sections = domain_clean.split('.') if domain_clean else []
    subdomain_count = max(0, len(sections) - 2)
    path_depth = max(0, len([p for p in path.split('/') if p]))
    special_chars = sum(url_text.count(token) for token in ['@', '-', '_', '%', '=', '?', '&', '/'])

    suspicious_words_list = [
        'login', 'verify', 'secure', 'update', 'bank', 'account', 'reset', 'confirm',
        'password', 'payment', 'security', 'signin', 'credentials', 'invoice'
    ]
    suspicious_words = [w for w in suspicious_words_list if w in url_text]

    shortener_list = [
        'bit.ly', 'tinyurl.com', 'goo.gl', 't.co', 'ow.ly', 'buff.ly', 'is.gd', 'shorte.st', 'tiny.cc'
    ]
    shortener_matches = [s for s in shortener_list if s in url_text]

    brand_impersonation_patterns = [
        'paypa1', 'g00gle', 'goog1e', 'micr0soft', 'faceb00k', 'amaz0n', 'appleid', 'paypal-secure',
        'bankofarnerica', 'secure-paypal', 'apple-login'
    ]
    brand_impersonation = [b for b in brand_impersonation_patterns if b in url_text]

    abnormal_subdomain_patterns = [
        'secure-', 'login-', 'verify-', 'account-', 'webmail-', 'signin-', 'update-'
    ]
    abnormal_subdomain = False
    if subdomain_count > 0:
        for segment in sections[:-2]:
            if any(pattern in segment for pattern in abnormal_subdomain_patterns) or any(char.isdigit() for char in segment):
                abnormal_subdomain = True
                break

    domain_age_days = simulate_domain_age(domain_clean)
    uses_https = parsed.scheme == 'https'

    features = {
        'normalized_url': normalized,
        'url_length': len(normalized),
        'dots': dot_count,
        'subdomain_count': subdomain_count,
        'path_depth': path_depth,
        'special_chars': special_chars,
        'has_ip': is_ip_address(domain_clean),
        'uses_https': uses_https,
        'suspicious_words': suspicious_words,
        'shortener_matches': shortener_matches,
        'brand_impersonation': brand_impersonation,
        'abnormal_subdomain': abnormal_subdomain,
        'domain_age_days': domain_age_days,
        'domain': domain_clean,
        'path': path,
        'query': query
    }
    return {'error': None, 'features': features}


def ml_predict_url_threat(features):
    risk = 0.0
    risk += 0.20 if features['has_ip'] else 0.0
    risk += 0.15 if features['shortener_matches'] else 0.0
    risk += 0.15 if features['brand_impersonation'] else 0.0
    risk += 0.12 if features['abnormal_subdomain'] else 0.0
    risk += 0.10 if len(features['suspicious_words']) >= 2 else (0.05 if len(features['suspicious_words']) == 1 else 0.0)
    risk += 0.08 if features['special_chars'] > 6 else 0.0
    risk += 0.08 if features['subdomain_count'] > 1 else 0.0
    risk += 0.08 if features['dots'] > 3 else 0.0
    risk += 0.06 if not features['uses_https'] else 0.0
    risk += 0.10 if features['domain_age_days'] < 90 else (0.05 if features['domain_age_days'] < 365 else 0.0)
    risk += min(0.15, max(0.0, (features['url_length'] - 60) / 200.0))

    probability = min(0.99, max(0.01, round(risk, 2)))
    prediction = 'phishing' if probability >= 0.75 else 'safe'
    return prediction, probability


def threat_intel_check(features):
    blacklist = [
        'malicious.com', 'phishing-site.net', 'badbanking.com', 'unsafe-login.org',
        'secure-login.cf', 'verify-account.xyz', 'phishingsite.com', 'bank-login.net'
    ]
    domain = features['domain']
    matched = next((item for item in blacklist if item in domain), None)
    return {
        'malicious': bool(matched),
        'matched_domain': matched,
        'source': 'local_blacklist',
        'confidence': 0.92 if matched else 0.0
    }


def scan_url(raw_url):
    response = {
        'url': raw_url,
        'risk_score': 0,
        'classification': 'Safe',
        'confidence': 0.0,
        'reasons': [],
        'features': None,
        'ml_prediction': None,
        'threat_intel': None
    }

    extracted = extract_url_features(raw_url)
    if extracted['error']:
        response['classification'] = 'Error'
        response['confidence'] = 0.0
        response['reasons'] = [extracted['error']]
        return response

    features = extracted['features']
    response['features'] = features

    reasons = []
    score = 0

    if features['url_length'] > 80:
        reasons.append('URL is longer than 80 characters')
        score += 12
    if features['dots'] > 3:
        reasons.append('Excessive number of dots in domain')
        score += 10
    if features['subdomain_count'] > 1:
        reasons.append('Multiple subdomains detected')
        score += 10
    if features['has_ip']:
        reasons.append('URL uses a raw IP address instead of a domain')
        score += 20
    if features['shortener_matches']:
        reasons.append(f'Shortened URL service detected: {features["shortener_matches"][0]}')
        score += 20
    if features['brand_impersonation']:
        reasons.append(f'Brand impersonation pattern found: {features["brand_impersonation"][0]}')
        score += 25
    if features['abnormal_subdomain']:
        reasons.append('Abnormal or keyword-based subdomain structure detected')
        score += 12
    if len(features['suspicious_words']) >= 2:
        reasons.append('Multiple suspicious terms found in URL')
        score += 15
    elif len(features['suspicious_words']) == 1:
        reasons.append(f'Suspicious term found: {features["suspicious_words"][0]}')
        score += 8
    if features['special_chars'] > 6:
        reasons.append('Excessive special characters in URL')
        score += 10
    if not features['uses_https']:
        reasons.append('URL does not use HTTPS')
        score += 10
    if features['domain_age_days'] < 90:
        reasons.append(f'Domain age is new ({features["domain_age_days"]} days)')
        score += 15
    elif features['domain_age_days'] < 365:
        reasons.append(f'Domain age is moderately new ({features["domain_age_days"]} days)')
        score += 8
    if features['path_depth'] > 4:
        reasons.append('Deep URL path depth detected')
        score += 6

    score = min(100, max(0, score))
    response['risk_score'] = score

    ml_prediction, ml_confidence = ml_predict_url_threat(features)
    response['ml_prediction'] = ml_prediction
    response['confidence'] = ml_confidence
    response['threat_intel'] = threat_intel_check(features)

    if response['threat_intel']['malicious']:
        reasons.append(f'Threat intel blacklist match: {response["threat_intel"]["matched_domain"]}')
        score = min(100, score + 20)

    if score >= 70 or ml_confidence >= 0.85:
        response['classification'] = 'Phishing'
        response['confidence'] = max(response['confidence'], 0.9)
    elif score >= 40 or ml_confidence >= 0.65:
        response['classification'] = 'Suspicious'
        response['confidence'] = max(response['confidence'], 0.75)
    else:
        response['classification'] = 'Safe'
        response['confidence'] = max(response['confidence'], 0.55)

    response['confidence'] = round(response['confidence'], 2)
    response['reasons'] = reasons or ['No suspicious indicators were found']
    return response

# Home Page
@app.route("/")
def home():
    # pass user info (email or name) to template if logged in
    user = session.get("user")
    if user:
        greeting = get_greeting()
        profile_pic = get_profile_pic(user, session.get("user_id"))
        return render_template("index.html", user=user, greeting=greeting, profile_pic=profile_pic)
    return render_template("index.html", user=user)

# Login Page
@app.route("/login")
def login():
    user = session.get("user")
    if user:
        return redirect("/")
    return render_template("login.html", user=None, error=None)

# Signup Page
@app.route("/signup")
def signup():
    user = session.get("user")
    if user:
        return redirect("/")
    return render_template("signup.html", user=None, error=None)


# Save Signup Data
@app.route("/register", methods=["POST"])
def register():
    # Step 1: Collect and sanitize form data
    name = request.form["name"].strip()
    email = request.form["email"].strip().lower()
    mobile = request.form["mobile"].strip()
    password = request.form["password"]
    confirm_password = request.form["confirm_password"]

    # Step 2: Validate input data
    if not all([name, email, mobile, password, confirm_password]):
        return render_template("signup.html", error="Please fill out all fields")

    if len(name) < 2:
        return render_template("signup.html", error="Name must be at least 2 characters long")

    if "@" not in email or "." not in email:
        return render_template("signup.html", error="Please enter a valid email address")

    if len(mobile) < 10:
        return render_template("signup.html", error="Please enter a valid mobile number")

    if len(password) < 6:
        return render_template("signup.html", error="Password must be at least 6 characters long")

    if password != confirm_password:
        return render_template("signup.html", error="Passwords do not match")

    # Step 3: Hash the password securely
    password_hash = generate_password_hash(password)

    # Step 4: Database operations with detailed steps
    conn = None
    try:
        # Step 4a: Establish database connection
        conn = get_db_connection()
        cur = conn.cursor()

        # Step 4b: Check for existing email
        cur.execute("SELECT id FROM users WHERE email=?", (email,))
        existing_user = cur.fetchone()
        if existing_user:
            conn.close()
            return render_template("signup.html", error="account_exists")

        # Step 4c: Check for existing mobile (optional additional validation)
        cur.execute("SELECT id FROM users WHERE mobile=?", (mobile,))
        existing_mobile = cur.fetchone()
        if existing_mobile:
            conn.close()
            return render_template("signup.html", error="Mobile number already registered")

        # Step 4d: Prepare user data for insertion
        user_data = {
            'name': name,
            'email': email,
            'mobile': mobile,
            'password_hash': password_hash
        }

        # Step 4e: Insert user record
        cur.execute(
            "INSERT INTO users(name, email, mobile, password) VALUES(?, ?, ?, ?)",
            (user_data['name'], user_data['email'], user_data['mobile'], user_data['password_hash'])
        )

        # Step 4f: Verify insertion was successful
        if cur.rowcount != 1:
            conn.rollback()
            conn.close()
            return render_template("signup.html", error="Failed to create account. Please try again.")

        # Step 4g: Commit the transaction
        conn.commit()

        # Step 4h: Get the new user ID for verification
        user_id = cur.lastrowid

        # Step 4i: Close database connection
        conn.close()
        conn = None

        # Step 5: Success - redirect to login
        return redirect("/login")

    except sqlite3.IntegrityError as e:
        # Handle database integrity errors
        if conn:
            try:
                conn.close()
            except:
                pass
        return render_template("signup.html", error="Account already exists with this information")

    except Exception as e:
        # Handle any other database errors
        if conn:
            try:
                conn.close()
            except:
                pass
        return render_template("signup.html", error=f"Registration failed: {str(e)}")


# Login Check
@app.route("/logincheck", methods=["POST"])
def logincheck():
    # 1. retrieve credentials from form
    email = request.form.get("email")
    password = request.form.get("password")

    if not email or not password:
        return render_template("login.html", error="Please enter both email and password")

    try:
        conn = get_db_connection()
        cur = conn.cursor()

        # fetch hashed password + user identity for this email
        cur.execute("SELECT id, name, password FROM users WHERE email=?", (email,))
        row = cur.fetchone()
        conn.close()

        if row:
            # Email exists, check password
            if check_password_hash(row[2], password):
                # successful login; store display name in session
                session["user_id"] = row[0]
                session["user"] = row[1]
                return render_template("login_loading.html")
            else:
                # Email exists but wrong password
                return render_template("login.html", error="wrong_password")
        else:
            # Email doesn't exist
            return render_template("login.html", error="wrong_email")
    except Exception as e:
        return render_template("login.html", error=f"Error: {e}")


@app.route("/profile")
def profile():
    user = session.get("user")
    if not user:
        return redirect("/login")
    greeting = get_greeting()
    # Fetch user details
    conn = get_db_connection()
    cur = conn.cursor()
    user_id = session.get("user_id")
    if user_id:
        cur.execute("SELECT email, dob, gender, mobile FROM users WHERE id=?", (user_id,))
    else:
        cur.execute("SELECT id, email, dob, gender, mobile FROM users WHERE name=?", (user,))
    row = cur.fetchone()
    conn.close()
    if row and user_id:
        email, dob, gender, mobile = row
    elif row:
        user_id, email, dob, gender, mobile = row
        session["user_id"] = user_id
    else:
        email = dob = gender = mobile = ""
    profile_pic = get_profile_pic(user, session.get("user_id"))
    message = session.pop('message', None)
    error_message = session.pop('error_message', None)
    return render_template("profile.html", user=user, greeting=greeting, email=email, dob=dob, gender=gender, mobile=mobile, profile_pic=profile_pic, message=message, error_message=error_message)


@app.route("/update_profile", methods=["POST"])
def update_profile():
    user = session.get("user")
    if not user:
        return redirect("/login")
    name = (request.form.get("name") or "").strip()
    email = (request.form.get("email") or "").strip().lower()
    dob = (request.form.get("dob") or "").strip()
    gender = (request.form.get("gender") or "").strip()
    mobile = (request.form.get("mobile") or "").strip() or None
    pic = request.files.get("pic")
    conn = get_db_connection()
    cur = conn.cursor()
    user_id = session.get("user_id")
    if not user_id:
        cur.execute("SELECT id FROM users WHERE name=?", (user,))
        row = cur.fetchone()
        user_id = row[0] if row else None

    if not user_id:
        conn.close()
        return redirect("/login")

    if not name or not email:
        conn.close()
        session['error_message'] = 'Name and email are required.'
        return redirect("/profile")

    cur.execute("SELECT id FROM users WHERE email=? AND id<>?", (email, user_id))
    if cur.fetchone():
        conn.close()
        session['error_message'] = 'This email is already used by another account.'
        return redirect("/profile")

    if mobile:
        cur.execute("SELECT id FROM users WHERE mobile=? AND id<>?", (mobile, user_id))
        if cur.fetchone():
            conn.close()
            session['error_message'] = 'This mobile number is already used by another account.'
            return redirect("/profile")

    try:
        cur.execute("UPDATE users SET name=?, email=?, dob=?, gender=?, mobile=? WHERE id=?", (name, email, dob, gender, mobile, user_id))
        conn.commit()
        if pic and pic.filename:
            pic.save(os.path.join("static", f"profile_{user_id}.jpg"))
    except sqlite3.IntegrityError as exc:
        conn.rollback()
        error_text = str(exc).lower()
        if "users.mobile" in error_text:
            session['error_message'] = 'This mobile number is already used by another account.'
        elif "users.email" in error_text:
            session['error_message'] = 'This email is already used by another account.'
        else:
            session['error_message'] = 'Profile update failed because this information already exists.'
        conn.close()
        return redirect("/profile")
    finally:
        if conn:
            conn.close()

    session["user_id"] = user_id
    session["user"] = name
    session['message'] = 'Profile updated successfully!'
    return redirect("/profile")


@app.route("/scan", methods=["POST"])
def scan():
    user = session.get("user")
    greeting = get_greeting() if user else None
    profile_pic = get_profile_pic(user, session.get("user_id")) if user else None
    query = request.form.get("query")

    if not user:
        return render_template(
            "index.html",
            user=None,
            query=query,
            login_prompt=True
        )

    # Perform actual URL scanning
    scan_result = predict_url(query)
    result = scan_result['prediction'].lower() if scan_result['prediction'] else None

    # Simulate scan delay (already done in JS, but for backend)
    import time
    time.sleep(0.1)  # minimal, since JS handles 4s

    return render_template(
        "index.html",
        user=user,
        greeting=greeting,
        result=result,
        scan_report=scan_result,
        query=query,
        profile_pic=profile_pic
    )




@app.route("/logout")
def logout():
    return render_template("logout_confirm.html")


@app.route("/confirm_logout", methods=["POST"])
def confirm_logout():
    session.pop("user", None)
    session.pop("user_id", None)
    return render_template("logout_loading.html")


@app.route("/password_strength")
def password_strength():
    user = session.get("user")
    if not user:
        return render_template(
            "index.html",
            user=None,
            password_login_prompt=True
        )

    greeting = get_greeting() if user else None
    profile_pic = get_profile_pic(user, session.get("user_id"))
    return render_template("password_strength.html", user=user, greeting=greeting, profile_pic=profile_pic)


@app.route("/forgot_password")
def forgot_password():
    return render_template("forgot_password.html", error=None)


@app.route("/verify_account", methods=["POST"])
def verify_account():
    email_or_mobile = request.form.get("email_or_mobile")
    
    if not email_or_mobile:
        return render_template("forgot_password.html", error="Please enter email or mobile number")
    
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        # Check if user exists by email or mobile
        cur.execute("SELECT email FROM users WHERE email=? OR mobile=?", (email_or_mobile, email_or_mobile))
        row = cur.fetchone()
        conn.close()
        
        if row:
            email = row[0]
            return render_template("reset_password.html", email=email)
        else:
            return render_template("forgot_password.html", error="No account found with this email or mobile number.")
    except Exception as e:
        return render_template("forgot_password.html", error=f"Error: {e}")


@app.route("/reset_password", methods=["POST"])
def reset_password():
    email = request.form.get("email")
    password = request.form.get("password")
    confirm_password = request.form.get("confirm_password")
    
    if not all([email, password, confirm_password]):
        return "Error: Please fill out all fields"
    
    if password != confirm_password:
        return "Error: Passwords do not match"
    
    try:
        # Hash the new password
        password_hash = generate_password_hash(password)
        
        # Update password in database
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("UPDATE users SET password=? WHERE email=?", (password_hash, email))
        conn.commit()
        conn.close()
        
        return "Password reset success"
    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    app.run(debug=True)
