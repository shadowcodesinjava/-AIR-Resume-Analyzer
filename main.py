from flask import Flask, request, render_template
import pickle
import re
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# --- LOAD THE TRAINED MODELS ---
# We use a try-except block just in case you haven't run model.py yet
try:
    tfidf = pickle.load(open('tfidf.pkl', 'rb'))
    clf = pickle.load(open('clf.pkl', 'rb'))
    encoder = pickle.load(open('encoder.pkl', 'rb'))
    print("✅ Models loaded successfully!")
except FileNotFoundError:
    print("❌ Error: Model files not found. Run 'model.py' first!")
    exit()

# --- HELPER FUNCTIONS ---

def extract_text_from_pdf(file_stream):
    """Reads the uploaded PDF file"""
    try:
        pdf = PdfReader(file_stream)
        text = ""
        for page in pdf.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        return ""

def clean_text(text):
    """Cleans the text (removes URLs, special chars, etc.)"""
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.lower()

def calculate_similarity(resume_text, job_desc):
    """Calculates match percentage using Cosine Similarity"""
    if not job_desc.strip():
        return 0.0
    
    cv = CountVectorizer()
    content = [resume_text, job_desc]
    try:
        matrix = cv.fit_transform(content)
        similarity_matrix = cosine_similarity(matrix)
        match_percentage = similarity_matrix[0][1] * 100
        return round(match_percentage, 2)
    except:
        return 0.0

# --- FLASK ROUTES ---

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = ""
    match_score = 0
    message = ""

    if request.method == 'POST':
        # 1. Check if file is uploaded
        if 'resume' not in request.files:
            return render_template('index.html', message="No file uploaded")
        
        file = request.files['resume']
        job_description = request.form['job_description']

        if file.filename == '':
            return render_template('index.html', message="No selected file")

        if file:
            # 2. Extract & Clean Text
            resume_text = extract_text_from_pdf(file)
            cleaned_resume = clean_text(resume_text)

            if cleaned_resume:
                # 3. FEATURE A: PREDICT CATEGORY (KNN)
                # We use the loaded TF-IDF to convert text to numbers
                input_features = tfidf.transform([cleaned_resume])
                # Predict the ID (e.g., 6)
                prediction_id = clf.predict(input_features)[0]
                # Convert ID to Name (e.g., "Data Science")
                prediction = encoder.inverse_transform([prediction_id])[0]

                # 4. FEATURE B: MATCH SCORE (Cosine Similarity)
                match_score = calculate_similarity(cleaned_resume, clean_text(job_description))

            else:
                message = "Could not extract text from the PDF. It might be empty or image-based."

    return render_template('index.html', prediction=prediction, match_score=match_score, message=message)

# --- RUN THE APP ---
if __name__ == '__main__':
    app.run(debug=True)