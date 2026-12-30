from flask import Flask, jsonify, request, g, send_file, render_template
import tensorflow as tf
import os
import fitz
import numpy as np
import pytesseract
import io
import sqlite3
import re
import jwt
import glob
import shutil

from difflib import SequenceMatcher
from datetime import datetime, timedelta, timezone
from functools import wraps
from PIL import Image, ImageChops, ImageEnhance
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from database import get_db_connection, create_tables

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib.units import inch
from xml.sax.saxutils import escape


# ==========================================
# CONFIGURATION
# ==========================================

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

app = Flask(__name__)

app.config["JWT_SECRET_KEY"] = os.environ.get(
    "DOCUSHIELD_JWT_SECRET",
    "dev-only-change-this-secret-before-deployment"
)

app.config["JWT_ACCESS_TOKEN_EXPIRES_MINUTES"] = 60

UPLOAD_FOLDER = "uploads"
REPORT_FOLDER = "reports"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "pdf"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

create_tables()


# ==========================================
# JWT AUTHENTICATION
# ==========================================

def token_required(f):

    @wraps(f)
    def decorated(*args, **kwargs):

        auth_header = request.headers.get("Authorization", "")
        parts = auth_header.split()

        if len(parts) != 2 or parts[0].lower() != "bearer":
            return jsonify({
                "error": "Authorization token required"
            }), 401

        try:
            payload = jwt.decode(
                parts[1],
                app.config["JWT_SECRET_KEY"],
                algorithms=["HS256"]
            )

            user_id = int(payload["user_id"])

        except (
            jwt.InvalidTokenError,
            KeyError,
            ValueError,
            TypeError
        ):
            return jsonify({
                "error": "Invalid or expired token"
            }), 401

        conn = get_db_connection()

        try:
            user = conn.execute("""
                SELECT id, username, email
                FROM users
                WHERE id = ?
            """, (user_id,)).fetchone()

        finally:
            conn.close()

        if user is None:
            return jsonify({
                "error": "User not found"
            }), 401

        g.current_user = dict(user)

        return f(*args, **kwargs)

    return decorated


# ==========================================
# SIGNUP API
# ==========================================

@app.route("/signup", methods=["POST"])
def signup():

    data = request.get_json(silent=True) or {}

    username = str(data.get("username", "")).strip()
    email = str(data.get("email", "")).strip().lower()
    password = data.get("password", "")

    if not username or not email or not password:
        return jsonify({
            "error": "Username, email and password are required"
        }), 400

    if len(username) > 50:
        return jsonify({
            "error": "Username must be 50 characters or less"
        }), 400

    if len(email) > 254 or not re.match(
        r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email
    ):
        return jsonify({
            "error": "Please enter a valid email address"
        }), 400

    if not isinstance(password, str) or len(password) < 8:
        return jsonify({
            "error": "Password must contain at least 8 characters"
        }), 400

    password_hash = generate_password_hash(password)

    conn = get_db_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO users (username, email, password_hash)
            VALUES (?, ?, ?)
        """, (username, email, password_hash))

        user_id = cursor.lastrowid
        conn.commit()

    except sqlite3.IntegrityError:
        return jsonify({
            "error": "Username or email already exists"
        }), 409

    finally:
        conn.close()

    return jsonify({
        "message": "Account created successfully",
        "user": {
            "id": user_id,
            "username": username,
            "email": email
        }
    }), 201


# ==========================================
# LOGIN API
# ==========================================

@app.route("/login", methods=["POST"])
def login():

    data = request.get_json(silent=True) or {}

    email = str(data.get("email", "")).strip().lower()
    password = data.get("password", "")

    if not email or not password:
        return jsonify({
            "error": "Email and password are required"
        }), 400

    if not isinstance(password, str):
        return jsonify({
            "error": "Invalid email or password"
        }), 401

    conn = get_db_connection()

    try:
        user = conn.execute("""
            SELECT id, username, email, password_hash
            FROM users
            WHERE email = ?
        """, (email,)).fetchone()

    finally:
        conn.close()

    if user is None or not check_password_hash(
        user["password_hash"], password
    ):
        return jsonify({
            "error": "Invalid email or password"
        }), 401

    now = datetime.now(timezone.utc)

    token = jwt.encode(
        {
            "user_id": user["id"],
            "iat": now,
            "exp": now + timedelta(
                minutes=app.config["JWT_ACCESS_TOKEN_EXPIRES_MINUTES"]
            )
        },
        app.config["JWT_SECRET_KEY"],
        algorithm="HS256"
    )

    return jsonify({
        "message": "Login successful",
        "access_token": token,
        "token_type": "Bearer",
        "expires_in": (
            app.config["JWT_ACCESS_TOKEN_EXPIRES_MINUTES"] * 60
        ),
        "user": {
            "id": user["id"],
            "username": user["username"],
            "email": user["email"]
        }
    }), 200


# ==========================================
# USER PROFILE API
# ==========================================

@app.route("/me", methods=["GET"])
@token_required
def get_profile():

    return jsonify({
        "message": "User profile fetched successfully",
        "user": g.current_user
    }), 200


# ==========================================
# LOAD TRAINED AI MODELS
# ==========================================

print("Loading DocuShield AI models...")

classifier = tf.keras.models.load_model(
    "Model/docushield_final_classifier.keras",
    compile=False
)

localizer = tf.keras.models.load_model(
    "Model/docushield_final_localization.keras",
    compile=False
)

print("Both AI models loaded successfully!")


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# ==========================================
# PDF REPORT CREATION HELPER
# ==========================================

def create_pdf_report(title, details, filename, note=None):

    report_path = os.path.join(REPORT_FOLDER, filename)

    document = SimpleDocTemplate(
        report_path,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=50,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    story = []

    story.append(Paragraph(
        "DocuShield",
        styles["Title"]
    ))

    story.append(Paragraph(
        escape(title),
        styles["Heading2"]
    ))

    story.append(Spacer(1, 20))

    table_data = [["Field", "Details"]]

    for key, value in details.items():

        if isinstance(value, (list, dict)):
            value = str(value)

        table_data.append([
            Paragraph(escape(str(key)), styles["BodyText"]),
            Paragraph(escape(str(value)), styles["BodyText"])
        ])

    report_table = Table(
        table_data,
        colWidths=[2 * inch, 4.2 * inch],
        repeatRows=1
    )

    report_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B55")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(report_table)

    if note:
        story.append(Spacer(1, 20))
        story.append(Paragraph(
            escape(note),
            styles["Italic"]
        ))

    story.append(Spacer(1, 25))

    story.append(Paragraph(
        "Generated by DocuShield AI Document Verification System.",
        styles["Italic"]
    ))

    document.build(story)

    return report_path


# ==========================================
# PDF TO IMAGE CONVERSION
# ==========================================

def convert_pdf_to_images(pdf_path):

    parent_folder = os.path.basename(
        os.path.dirname(pdf_path)
    )

    filename_without_extension = os.path.splitext(
        os.path.basename(pdf_path)
    )[0]

    output_folder = os.path.join(
        UPLOAD_FOLDER,
        "converted",
        parent_folder,
        filename_without_extension
    )

    os.makedirs(output_folder, exist_ok=True)

    pdf_document = fitz.open(pdf_path)
    image_paths = []

    try:
        for page_number, page in enumerate(pdf_document):

            pix = page.get_pixmap(
                matrix=fitz.Matrix(2, 2)
            )

            image_path = os.path.join(
                output_folder,
                f"page_{page_number + 1}.png"
            )

            pix.save(image_path)
            image_paths.append(image_path)

    finally:
        pdf_document.close()

    return image_paths


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image_path, size):

    image = Image.open(image_path).convert("RGB")
    image = image.resize(size)

    image_array = np.array(
        image,
        dtype=np.float32
    )

    return np.expand_dims(image_array, axis=0)


# ==========================================
# OCR TEXT EXTRACTION
# ==========================================

def extract_text(image_path):

    image = Image.open(image_path).convert("RGB")

    extracted_text = pytesseract.image_to_string(
        image,
        lang="eng"
    )

    return extracted_text.strip()


# ==========================================
# DOCUMENT TEXT EXTRACTION
# ==========================================

def extract_document_text(file_path, filename):

    if filename.lower().endswith(".pdf"):
        image_paths = convert_pdf_to_images(file_path)
    else:
        image_paths = [file_path]

    extracted_pages = []

    for image_path in image_paths:
        text = extract_text(image_path)
        extracted_pages.append(text)

    return "\n".join(extracted_pages)


# ==========================================
# IMAGE METADATA ANALYSIS
# ==========================================

def extract_metadata(image_path):

    image = Image.open(image_path)

    metadata = {
        "format": image.format,
        "width": image.width,
        "height": image.height,
        "mode": image.mode,
        "file_size_bytes": os.path.getsize(image_path),
        "metadata_fields": list(image.info.keys())
    }

    return metadata


# ==========================================
# ERROR LEVEL ANALYSIS
# ==========================================

def perform_ela(image_path, document_id, page_number):

    image = Image.open(image_path).convert("RGB")

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=90
    )

    buffer.seek(0)

    compressed_image = Image.open(buffer).convert("RGB")

    difference = ImageChops.difference(
        image,
        compressed_image
    )

    extrema = difference.getextrema()

    max_difference = max(
        channel[1] for channel in extrema
    )

    scale = 255 / max_difference if max_difference > 0 else 1

    ela_image = ImageEnhance.Brightness(
        difference
    ).enhance(scale)

    ela_folder = os.path.join(
        UPLOAD_FOLDER,
        "ela"
    )

    os.makedirs(ela_folder, exist_ok=True)

    ela_path = os.path.join(
        ela_folder,
        f"document_{document_id}_page_{page_number}_ela.png"
    )

    ela_image.save(ela_path)

    mean_difference = float(
        np.array(
            difference,
            dtype=np.float32
        ).mean()
    )

    return {
        "ela_image": ela_path,
        "mean_difference": round(mean_difference, 4),
        "max_difference": max_difference,
        "note": "ELA highlights compression differences; it does not prove tampering."
    }


# ==========================================
# AI DOCUMENT ANALYSIS
# ==========================================

def analyze_image(image_path, document_id, page_number):

    classifier_input = preprocess_image(
        image_path,
        (224, 224)
    )

    prediction = classifier.predict(
        classifier_input,
        verbose=0
    )

    authentic_score = float(prediction[0][0])

    if authentic_score >= 0.5:
        classification = "Potentially Genuine"
    else:
        classification = "Potentially Tampered"

    localizer_input = preprocess_image(
        image_path,
        (512, 512)
    )

    mask = localizer.predict(
        localizer_input,
        verbose=0
    )

    mask_array = mask[0, :, :, 0]

    mask_image = (
        (mask_array * 255)
        .clip(0, 255)
        .astype(np.uint8)
    )

    mask_folder = os.path.join(
        UPLOAD_FOLDER,
        "masks"
    )

    os.makedirs(mask_folder, exist_ok=True)

    mask_filename = (
        f"document_{document_id}_page_{page_number}_mask.png"
    )

    mask_path = os.path.join(
        mask_folder,
        mask_filename
    )

    Image.fromarray(mask_image).save(mask_path)

    extracted_text = extract_text(image_path)
    metadata = extract_metadata(image_path)

    ela_result = perform_ela(
        image_path,
        document_id,
        page_number
    )

    return {
        "page": page_number,
        "classification": classification,
        "authentic_score": round(authentic_score, 4),
        "tampering_score": round(1 - authentic_score, 4),
        "mask_path": mask_path,
        "extracted_text": extracted_text,
        "metadata": metadata,
        "ela_analysis": ela_result
    }


# ==========================================
# FRONTEND PAGE ROUTES
# ==========================================

@app.route("/", methods=["GET"])
def home():

    return render_template("login.html")


@app.route("/login", methods=["GET"])
def login_page():

    return render_template("login.html")


@app.route("/register", methods=["GET"])
def register_page():

    return render_template("register.html")


@app.route("/dashboard", methods=["GET"])
def dashboard_page():

    return render_template("overview.html")


# ==========================================
# HEALTH API
# ==========================================

@app.route("/health")
def health():

    return jsonify({
        "flask": "Running",
        "classifier": "Loaded",
        "localizer": "Loaded",
        "ocr": "Configured",
        "database": "Connected"
    })


# ==========================================
# DOCUMENT UPLOAD API
# ==========================================

@app.route("/upload", methods=["POST"])
@token_required
def upload_document():

    if "document" not in request.files:
        return jsonify({
            "error": "No document selected"
        }), 400

    file = request.files["document"]

    if file.filename == "":
        return jsonify({
            "error": "No file selected"
        }), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": "Only JPG, JPEG, PNG and PDF files are allowed"
        }), 400

    filename = secure_filename(file.filename)

    if not filename:
        return jsonify({
            "error": "Invalid filename"
        }), 400

    user_id = g.current_user["id"]

    user_folder = os.path.join(
        UPLOAD_FOLDER,
        f"user_{user_id}"
    )

    os.makedirs(user_folder, exist_ok=True)

    file_path = os.path.join(
        user_folder,
        filename
    )

    if os.path.exists(file_path):
        return jsonify({
            "error": "File already exists in your account"
        }), 409

    file.save(file_path)

    converted_images = []

    if filename.lower().endswith(".pdf"):

        try:
            converted_images = convert_pdf_to_images(file_path)

        except Exception as e:

            if os.path.exists(file_path):
                os.remove(file_path)

            return jsonify({
                "error": "PDF conversion failed",
                "details": str(e)
            }), 400

    conn = get_db_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO documents (
                user_id,
                filename,
                file_path
            )
            VALUES (?, ?, ?)
        """, (
            user_id,
            filename,
            file_path
        ))

        document_id = cursor.lastrowid
        conn.commit()

    finally:
        conn.close()

    return jsonify({
        "message": "Document uploaded successfully",
        "document_id": document_id,
        "filename": filename,
        "user_id": user_id,
        "converted_pages": len(converted_images),
        "converted_images": converted_images,
        "status": "Uploaded and saved in database"
    }), 201


# ==========================================
# DOCUMENT HISTORY API
# ==========================================

@app.route("/history", methods=["GET"])
@token_required
def document_history():

    conn = get_db_connection()

    try:

        documents = conn.execute("""
            SELECT id, filename, file_path, upload_date
            FROM documents
            WHERE user_id = ?
            ORDER BY id DESC
        """, (
            g.current_user["id"],
        )).fetchall()

        result = []

        for doc in documents:

            result.append({
                "id": doc["id"],
                "filename": doc["filename"],
                "file_path": doc["file_path"],
                "upload_date": doc["upload_date"]
            })

    finally:
        conn.close()

    return jsonify({
        "total_documents": len(result),
        "documents": result
    }), 200


# ==========================================
# AI DOCUMENT ANALYSIS API
# ==========================================

@app.route("/analyze", methods=["POST"])
@token_required
def analyze_document():

    data = request.get_json(silent=True) or {}
    document_id = data.get("document_id")

    try:
        document_id = int(document_id)

        if document_id <= 0:
            raise ValueError()

    except (ValueError, TypeError):
        return jsonify({
            "error": "Invalid document_id"
        }), 400

    conn = get_db_connection()

    try:

        document = conn.execute("""
            SELECT id, filename, file_path
            FROM documents
            WHERE id = ? AND user_id = ?
        """, (
            document_id,
            g.current_user["id"]
        )).fetchone()

    finally:
        conn.close()

    if document is None:
        return jsonify({
            "error": "Document not found in your account"
        }), 404

    file_path = document["file_path"]

    if not os.path.exists(file_path):
        return jsonify({
            "error": "Uploaded document file not found"
        }), 404

    try:

        if document["filename"].lower().endswith(".pdf"):
            image_paths = convert_pdf_to_images(file_path)
        else:
            image_paths = [file_path]

        if not image_paths:
            return jsonify({
                "error": "No pages found in document"
            }), 400

        page_results = []

        for page_number, image_path in enumerate(
            image_paths,
            start=1
        ):

            result = analyze_image(
                image_path,
                document_id,
                page_number
            )

            page_results.append(result)

        average_authentic = float(np.mean([
            item["authentic_score"]
            for item in page_results
        ]))

        average_tampering = 1 - average_authentic

        if average_authentic >= 0.5:
            final_classification = "Potentially Genuine"
            tampering_detected = 0
        else:
            final_classification = "Potentially Tampered"
            tampering_detected = 1

        confidence = max(
            average_authentic,
            average_tampering
        )

        conn = get_db_connection()

        try:

            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO scan_results (
                    document_id,
                    classification,
                    confidence,
                    tampering_detected
                )
                VALUES (?, ?, ?, ?)
            """, (
                document_id,
                final_classification,
                confidence,
                tampering_detected
            ))

            scan_id = cursor.lastrowid
            conn.commit()

        finally:
            conn.close()

        return jsonify({
            "message": "Document analysis completed",
            "scan_id": scan_id,
            "document_id": document_id,
            "filename": document["filename"],
            "classification": final_classification,
            "authentic_score": round(average_authentic, 4),
            "tampering_score": round(average_tampering, 4),
            "confidence": round(confidence, 4),
            "tampering_detected": bool(tampering_detected),
            "total_pages_scanned": len(page_results),
            "page_results": page_results,
            "note": "Experimental AI prediction. ELA and metadata are indicators, not proof of document authenticity."
        }), 200

    except Exception as e:

        return jsonify({
            "error": "Document analysis failed",
            "details": str(e)
        }), 500

# ==========================================
# DELETE SELECTED DOCUMENT API
# ==========================================

@app.route("/documents/<int:document_id>", methods=["DELETE"])
@token_required
def delete_document(document_id):

    user_id = g.current_user["id"]

    conn = get_db_connection()

    try:
        # Verify document belongs to logged-in user
        document = conn.execute("""
            SELECT id, filename, file_path
            FROM documents
            WHERE id = ? AND user_id = ?
        """, (document_id, user_id)).fetchone()

        if document is None:
            return jsonify({
                "error": "Document not found in your account"
            }), 404

        # Get related report files
        reports = conn.execute("""
            SELECT report_path
            FROM reports
            WHERE document_id = ?
            AND user_id = ?
        """, (document_id, user_id)).fetchall()

        # Delete report database records
        conn.execute("""
            DELETE FROM reports
            WHERE document_id = ?
            AND user_id = ?
        """, (document_id, user_id))

        # Delete AI scan records
        conn.execute("""
            DELETE FROM scan_results
            WHERE document_id = ?
        """, (document_id,))

        # Delete document database record
        conn.execute("""
            DELETE FROM documents
            WHERE id = ? AND user_id = ?
        """, (document_id, user_id))

        conn.commit()

    except Exception as e:
        conn.rollback()

        return jsonify({
            "error": "Document deletion failed",
            "details": str(e)
        }), 500

    finally:
        conn.close()

    # Delete original uploaded file safely
    upload_root = os.path.abspath(UPLOAD_FOLDER)
    original_path = os.path.abspath(document["file_path"])

    if os.path.commonpath([
        upload_root, original_path
    ]) == upload_root:

        if os.path.isfile(original_path):
            os.remove(original_path)

    # Delete converted PDF pages
    converted_root = os.path.abspath(
        os.path.join(UPLOAD_FOLDER, "converted")
    )

    user_folder = os.path.basename(
        os.path.dirname(original_path)
    )

    filename_without_extension = os.path.splitext(
        document["filename"]
    )[0]

    converted_folder = os.path.abspath(
        os.path.join(
            converted_root,
            user_folder,
            filename_without_extension
        )
    )

    if os.path.commonpath([
        converted_root, converted_folder
    ]) == converted_root:

        if os.path.isdir(converted_folder):
            shutil.rmtree(converted_folder)

    # Delete generated AI masks and ELA images
    for folder, pattern in [
        ("masks", f"document_{document_id}_page_*_mask.png"),
        ("ela", f"document_{document_id}_page_*_ela.png")
    ]:

        folder_path = os.path.abspath(
            os.path.join(UPLOAD_FOLDER, folder)
        )

        for file_path in glob.glob(
            os.path.join(folder_path, pattern)
        ):

            file_path = os.path.abspath(file_path)

            if os.path.commonpath([
                folder_path, file_path
            ]) == folder_path:

                if os.path.isfile(file_path):
                    os.remove(file_path)

    # Delete related PDF reports
    report_root = os.path.abspath(REPORT_FOLDER)

    for report in reports:

        report_path = os.path.abspath(
            report["report_path"]
        )

        if os.path.commonpath([
            report_root, report_path
        ]) == report_root:

            if os.path.isfile(report_path):
                os.remove(report_path)

    return jsonify({
        "message": "Selected document and related history deleted successfully",
        "document_id": document_id
    }), 200


# ==========================================
# MULTI-DOCUMENT COMPARISON API
# ==========================================

@app.route("/compare", methods=["POST"])
@token_required
def compare_documents():

    data = request.get_json(silent=True) or {}

    try:

        document_id_1 = int(data.get("document_id_1"))
        document_id_2 = int(data.get("document_id_2"))

        if document_id_1 <= 0 or document_id_2 <= 0:
            raise ValueError()

    except (ValueError, TypeError):

        return jsonify({
            "error": "Please provide two valid document IDs"
        }), 400

    if document_id_1 == document_id_2:

        return jsonify({
            "error": "Please select two different documents"
        }), 400

    user_id = g.current_user["id"]

    conn = get_db_connection()

    try:

        document_1 = conn.execute("""
            SELECT id, filename, file_path
            FROM documents
            WHERE id = ? AND user_id = ?
        """, (document_id_1, user_id)).fetchone()

        document_2 = conn.execute("""
            SELECT id, filename, file_path
            FROM documents
            WHERE id = ? AND user_id = ?
        """, (document_id_2, user_id)).fetchone()

    finally:
        conn.close()

    if document_1 is None or document_2 is None:
        return jsonify({
            "error": "One or both documents were not found in your account"
        }), 404

    if not os.path.exists(document_1["file_path"]):
        return jsonify({
            "error": "First document file not found"
        }), 404

    if not os.path.exists(document_2["file_path"]):
        return jsonify({
            "error": "Second document file not found"
        }), 404

    try:

        text_1 = extract_document_text(
            document_1["file_path"],
            document_1["filename"]
        )

        text_2 = extract_document_text(
            document_2["file_path"],
            document_2["filename"]
        )

        if not text_1.strip() or not text_2.strip():
            return jsonify({
                "error": "Unable to extract readable text from one or both documents"
            }), 400

        normalized_1 = re.sub(
            r"\s+", " ", text_1
        ).strip().lower()

        normalized_2 = re.sub(
            r"\s+", " ", text_2
        ).strip().lower()

        matcher = SequenceMatcher(
            None,
            normalized_1,
            normalized_2,
            autojunk=True
        )

        similarity = round(
            matcher.ratio() * 100, 2
        )

        matching_text = []

        for block in matcher.get_matching_blocks():

            if block.size >= 20:

                snippet = normalized_1[
                    block.a:block.a + block.size
                ]

                matching_text.append(snippet[:300])

                if len(matching_text) >= 50:
                    break

        differences = []

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():

            if tag != "equal":

                differences.append({
                    "type": tag,
                    "document_1_text": normalized_1[i1:i2][:300],
                    "document_2_text": normalized_2[j1:j2][:300]
                })

            if len(differences) >= 50:
                break

        if similarity >= 90:
            comparison_status = "Highly Similar"
        elif similarity >= 60:
            comparison_status = "Moderately Similar"
        else:
            comparison_status = "Significantly Different"

        return jsonify({
            "message": "Document comparison completed successfully",
            "comparison": {
                "document_1": {
                    "id": document_1["id"],
                    "filename": document_1["filename"]
                },
                "document_2": {
                    "id": document_2["id"],
                    "filename": document_2["filename"]
                },
                "similarity_percentage": similarity,
                "difference_percentage": round(100 - similarity, 2),
                "status": comparison_status,
                "matching_text": matching_text,
                "differences": differences,
                "total_differences_found": len(differences)
            },
            "note": "Text similarity is based on OCR output. It does not establish document authenticity or prove tampering."
        }), 200

    except Exception as e:

        return jsonify({
            "error": "Document comparison failed",
            "details": str(e)
        }), 500


# ==========================================
# GENERATE AI SCAN PDF REPORT
# ==========================================

@app.route("/generate-report", methods=["POST"])
@token_required
def generate_scan_report():

    data = request.get_json(silent=True) or {}
    document_id = data.get("document_id")

    try:

        document_id = int(document_id)

        if document_id <= 0:
            raise ValueError()

    except (ValueError, TypeError):

        return jsonify({
            "error": "Please provide a valid document_id"
        }), 400

    conn = get_db_connection()

    try:

        result = conn.execute("""
            SELECT
                d.id,
                d.filename,
                s.classification,
                s.confidence,
                s.tampering_detected,
                s.scan_date
            FROM documents d
            JOIN scan_results s
                ON d.id = s.document_id
            WHERE d.id = ? AND d.user_id = ?
            ORDER BY s.id DESC
            LIMIT 1
        """, (
            document_id,
            g.current_user["id"]
        )).fetchone()

    finally:
        conn.close()

    if result is None:
        return jsonify({
            "error": "No scan result found for this document"
        }), 404

    filename = (
        f"scan_report_{g.current_user['id']}_"
        f"{document_id}_{datetime.now().strftime('%Y%m%d%H%M%S%f')}.pdf"
    )

    details = {
        "Document ID": result["id"],
        "Document Name": result["filename"],
        "Classification": result["classification"],
        "Confidence": f"{result['confidence'] * 100:.2f}%",
        "Tampering Detected": (
            "Yes" if result["tampering_detected"] else "No"
        ),
        "Scan Date": result["scan_date"]
    }

    note = (
        "This is an experimental AI assessment. "
        "The prediction, ELA and metadata indicators do not "
        "establish document authenticity or prove tampering."
    )

    try:

        report_path = create_pdf_report(
            "AI Document Scan Report",
            details,
            filename,
            note
        )

        conn = get_db_connection()

        try:

            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO reports (
                    document_id,
                    report_path,
                    user_id,
                    report_type
                )
                VALUES (?, ?, ?, ?)
            """, (
                document_id,
                report_path,
                g.current_user["id"],
                "scan"
            ))

            report_id = cursor.lastrowid
            conn.commit()

        finally:
            conn.close()

        return jsonify({
            "message": "Scan report generated successfully",
            "report_id": report_id,
            "report_type": "scan",
            "filename": filename,
            "download_url": f"/download-report/{report_id}"
        }), 201

    except Exception as e:

        return jsonify({
            "error": "Report generation failed",
            "details": str(e)
        }), 500


# ==========================================
# GENERATE DOCUMENT COMPARISON PDF REPORT
# ==========================================

@app.route("/generate-comparison-report", methods=["POST"])
@token_required
def generate_comparison_report():

    data = request.get_json(silent=True) or {}

    try:

        id_1 = int(data.get("document_id_1"))
        id_2 = int(data.get("document_id_2"))

        if id_1 <= 0 or id_2 <= 0 or id_1 == id_2:
            raise ValueError()

    except (ValueError, TypeError):

        return jsonify({
            "error": "Please provide two different valid document IDs"
        }), 400

    user_id = g.current_user["id"]

    conn = get_db_connection()

    try:

        doc_1 = conn.execute("""
            SELECT id, filename, file_path
            FROM documents
            WHERE id = ? AND user_id = ?
        """, (id_1, user_id)).fetchone()

        doc_2 = conn.execute("""
            SELECT id, filename, file_path
            FROM documents
            WHERE id = ? AND user_id = ?
        """, (id_2, user_id)).fetchone()

    finally:
        conn.close()

    if doc_1 is None or doc_2 is None:
        return jsonify({
            "error": "One or both documents were not found"
        }), 404

    if not os.path.exists(doc_1["file_path"]) or not os.path.exists(doc_2["file_path"]):
        return jsonify({
            "error": "One or both document files are missing"
        }), 404

    try:

        text_1 = extract_document_text(
            doc_1["file_path"],
            doc_1["filename"]
        )

        text_2 = extract_document_text(
            doc_2["file_path"],
            doc_2["filename"]
        )

        if not text_1.strip() or not text_2.strip():
            return jsonify({
                "error": "Unable to extract readable text"
            }), 400

        normalized_1 = re.sub(
            r"\s+", " ", text_1
        ).strip().lower()

        normalized_2 = re.sub(
            r"\s+", " ", text_2
        ).strip().lower()

        matcher = SequenceMatcher(
            None,
            normalized_1,
            normalized_2
        )

        similarity = round(
            matcher.ratio() * 100, 2
        )

        differences = []

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():

            if tag != "equal":

                differences.append(
                    f"Type: {tag} | "
                    f"Document 1: {normalized_1[i1:i2][:150]} | "
                    f"Document 2: {normalized_2[j1:j2][:150]}"
                )

            if len(differences) >= 20:
                break

        matching_text = []

        for block in matcher.get_matching_blocks():

            if block.size >= 20:

                matching_text.append(
                    normalized_1[
                        block.a:block.a + min(block.size, 150)
                    ]
                )

            if len(matching_text) >= 20:
                break

        if similarity >= 90:
            status = "Highly Similar"
        elif similarity >= 60:
            status = "Moderately Similar"
        else:
            status = "Significantly Different"

        filename = (
            f"comparison_report_{user_id}_"
            f"{datetime.now().strftime('%Y%m%d%H%M%S%f')}.pdf"
        )

        details = {
            "Document 1": doc_1["filename"],
            "Document 1 ID": id_1,
            "Document 2": doc_2["filename"],
            "Document 2 ID": id_2,
            "Similarity": f"{similarity}%",
            "Difference": f"{round(100 - similarity, 2)}%",
            "Comparison Status": status,
            "Matching Text": " | ".join(matching_text) or "No significant matching text",
            "Differences": " | ".join(differences) or "No differences detected"
        }

        report_path = create_pdf_report(
            "Multi-Document Comparison Report",
            details,
            filename,
            "OCR text similarity is an indicator only. It does not establish authenticity or prove tampering."
        )

        conn = get_db_connection()

        try:

            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO reports (
                    document_id,
                    report_path,
                    user_id,
                    report_type
                )
                VALUES (?, ?, ?, ?)
            """, (
                id_1,
                report_path,
                user_id,
                "comparison"
            ))

            report_id = cursor.lastrowid
            conn.commit()

        finally:
            conn.close()

        return jsonify({
            "message": "Comparison report generated successfully",
            "report_id": report_id,
            "report_type": "comparison",
            "similarity_percentage": similarity,
            "status": status,
            "download_url": f"/download-report/{report_id}"
        }), 201

    except Exception as e:

        return jsonify({
            "error": "Comparison report generation failed",
            "details": str(e)
        }), 500


# ==========================================
# REPORT HISTORY API
# ==========================================

@app.route("/reports", methods=["GET"])
@token_required
def report_history():

    conn = get_db_connection()

    try:

        reports = conn.execute("""
            SELECT
                r.id,
                r.document_id,
                d.filename,
                r.report_type,
                r.report_path,
                r.generated_at
            FROM reports r
            JOIN documents d
                ON r.document_id = d.id
            WHERE r.user_id = ?
            ORDER BY r.id DESC
        """, (
            g.current_user["id"],
        )).fetchall()

        result = []

        for report in reports:

            result.append({
                "report_id": report["id"],
                "document_id": report["document_id"],
                "filename": report["filename"],
                "report_type": report["report_type"],
                "generated_at": report["generated_at"],
                "download_url": f"/download-report/{report['id']}"
            })

    finally:
        conn.close()

    return jsonify({
        "total_reports": len(result),
        "reports": result
    }), 200


# ==========================================
# DOWNLOAD GENERATED PDF REPORT
# ==========================================

@app.route("/download-report/<int:report_id>", methods=["GET"])
@token_required
def download_report(report_id):

    conn = get_db_connection()

    try:

        report = conn.execute("""
            SELECT id, report_path
            FROM reports
            WHERE id = ? AND user_id = ?
        """, (
            report_id,
            g.current_user["id"]
        )).fetchone()

    finally:
        conn.close()

    if report is None:
        return jsonify({
            "error": "Report not found in your account"
        }), 404

    report_path = os.path.abspath(report["report_path"])
    report_folder = os.path.abspath(REPORT_FOLDER)

    if os.path.commonpath([
        report_folder,
        report_path
    ]) != report_folder:
        return jsonify({
            "error": "Invalid report path"
        }), 403

    if not os.path.isfile(report_path):
        return jsonify({
            "error": "PDF report file not found"
        }), 404

    return send_file(
        report_path,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=os.path.basename(report_path)
    )


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(debug=True)