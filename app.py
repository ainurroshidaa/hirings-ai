# import library

# basic library
import gdown
import os
import re
import warnings
import joblib
import pdfplumber

import numpy as np
import pandas as pd

# typing
from typing import (
    List,
    Dict,
    Optional
)

# tensorflow
import tensorflow as tf

from tensorflow.keras.models import (
    load_model
)

# sklearn
from sklearn.metrics.pairwise import (
    cosine_similarity
)

# scipy
from scipy.sparse import (
    load_npz
)

# nlp
from sentence_transformers import (
    SentenceTransformer
)

# generative ai
import google.generativeai as genai

# fastapi
from fastapi import (
    FastAPI,
    UploadFile,
    File
)

from pydantic import BaseModel

# warning
warnings.filterwarnings('ignore')


# gemini config
GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY"
)

genai.configure(
    api_key=GEMINI_API_KEY
)

gemini_model = genai.GenerativeModel(
    "gemini-2.5-flash-lite"
)


# fastapi app
app = FastAPI(
    title="Hirings AI Service"
)

# clean text
def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r'<.*?>',
        ' ',
        text
    )

    text = re.sub(
        r'http\S+|www\S+',
        ' ',
        text
    )

    text = re.sub(
        r'[^a-zA-Z0-9\s]',
        ' ',
        text
    )

    text = re.sub(
        r'\s+',
        ' ',
        text
    )

    return text.strip()

# download files
if not os.path.exists(
    'final_jobs_data.csv'
):

    gdown.download(
        'https://drive.google.com/uc?id=1huZCfGSnq9SOGYb-zM9_ATy_wLxYq4dH',
        'final_jobs_data.csv',
        quiet=False
    )

if not os.path.exists(
    'job_embeddings.npy'
):

    gdown.download(
        'https://drive.google.com/uc?id=1ueagG984DBYqbrhLtkOMHe-fisy8O-0N',
        'job_embeddings.npy',
        quiet=False
    )

if not os.path.exists(
    'tfidf_matrix.npz'
):

    gdown.download(
        'https://drive.google.com/uc?id=1ADxNww9brEmaasXU7pkFjVhFXhcQ_vhw',
        'tfidf_matrix.npz',
        quiet=False
    )

# load dataset
df = pd.read_csv(
    'final_jobs_data.csv'
)

salary_df = pd.read_csv(
    'job_salary_mean.csv'
)

# fill missing values
df['title'] = df['title'].fillna('')
df['description'] = df['description'].fillna('')

# apply cleaning
df['clean_title'] = (
    df['title']
    .apply(clean_text)
)

df['clean_description'] = (
    df['description']
    .apply(clean_text)
)


# combine text feature
df['combined_text'] = (

    # prioritize title relevance
    df['clean_title'].astype(str) + ' ' +
    df['clean_title'].astype(str) + ' ' +
    df['clean_title'].astype(str) + ' ' +

    df['clean_description'].astype(str)
)

# load model
tfidf_matrix = load_npz(
    'tfidf_matrix.npz'
)

tfidf_vectorizer = joblib.load(
    'tfidf_vectorizer.pkl'
)

job_embeddings = np.load(
    'job_embeddings.npy'
)

embedding_model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)

forecast_model = load_model(
    'skill_forecast_model.keras'
)


# skill mapping
skill_mapping = {

    'ml': 'machine learning',
    'ai': 'artificial intelligence',
    'js': 'javascript',
    'tf': 'tensorflow'

}

# normalize skills
def normalize_skills(text):

    text = str(text).lower()

    for short, full in skill_mapping.items():

        text = text.replace(
            short,
            full
        )

    return text


# salary recommendation
def get_salary_recommendation(role):

    filtered = salary_df[

        salary_df[
            'Judul Pekerjaan'
        ]

        .str.lower()

        .str.contains(
            role.lower(),
            na=False
        )
    ]

    if filtered.empty:

        return {

            'industry': 'Unknown',
            'salary_min': 0,
            'salary_max': 0,
            'salary_average': 0,
            'company_example': 'Unknown',
            'location_example': 'Unknown'
        }

    salary_avg = filtered[
        'Gaji_Rata2'
    ].mean()

    salary_min = filtered[
        'Gaji_Rata2'
    ].min()

    salary_max = filtered[
        'Gaji_Rata2'
    ].max()

    company_sample = filtered[
        'Perusahaan'
    ].iloc[0]

    location_sample = filtered[
        'Lokasi'
    ].iloc[0]

    return {

        'industry': role,

        'salary_min': round(
            salary_min,
            2
        ),

        'salary_max': round(
            salary_max,
            2
        ),

        'salary_average': round(
            salary_avg,
            2
        ),

        'company_example': company_sample,

        'location_example': location_sample
    }


# roadmap generation
def get_learning_roadmap(role):

    role = role.lower()

    roadmap_dict = {

        'data scientist': [

            'Python',
            'Machine Learning',
            'Deep Learning',
            'SQL',
            'TensorFlow'
        ],

        'frontend developer': [

            'HTML',
            'CSS',
            'JavaScript',
            'React',
            'API Integration'
        ],

        'backend developer': [

            'Node.js',
            'Database',
            'API Development',
            'Authentication',
            'Deployment'
        ]
    }

    for key in roadmap_dict:

        if key in role:

            return roadmap_dict[key]

    return [

        'Communication',
        'Problem Solving',
        'Portfolio Building'
    ]


# cv parsing
def parse_cv(file_path):

    text = ""

    with pdfplumber.open(file_path) as pdf:

        for page in pdf.pages:

            extracted = page.extract_text()

            if extracted:

                text += extracted + " "

    skills_list = [

        "Python",
        "SQL",
        "Machine Learning",
        "TensorFlow",
        "React",
        "Node.js",
        "MongoDB"
    ]

    found_skills = []

    for skill in skills_list:

        if skill.lower() in text.lower():

            found_skills.append(skill)

    return {

        "skills": found_skills,
        "raw_text": text[:500]
    }


# recommendation function
def recommend_jobs(user_input):

    user_input = normalize_skills(
        user_input
    )

    user_embedding = embedding_model.encode(
        [user_input]
    )

    embedding_similarity = cosine_similarity(
        user_embedding,
        job_embeddings
    )[0]

    user_tfidf = tfidf_vectorizer.transform(
        [user_input]
    )

    tfidf_similarity = cosine_similarity(
        user_tfidf,
        tfidf_matrix
    )[0]

    final_similarity = (

        0.45 * embedding_similarity +
        0.55 * tfidf_similarity
    )

    user_skills = user_input.lower().split()

    for idx, text in enumerate(
        df['combined_text']
    ):

        text = str(text).lower()

        title = str(
            df.iloc[idx]['title']
        ).lower()

        boost = 0

        for skill in user_skills:

            if skill in text:

                if skill in [

                    'laravel',
                    'django',
                    'flask',
                    'react',
                    'flutter',
                    'tensorflow',
                    'pytorch',
                    'docker',
                    'kubernetes'

                ]:

                    boost += 0.25

                elif skill in [

                    'python',
                    'java',
                    'javascript',
                    'php',
                    'golang'

                ]:

                    boost += 0.15

                else:

                    boost += 0.05

            if skill in title:

                boost += 0.80

        final_similarity[idx] += boost

    sorted_indices = np.argsort(
        final_similarity
    )[::-1]

    top_indices = []

    for i in sorted_indices:

        if final_similarity[i] < 0.35:
            continue

        job_text = str(
            df.iloc[i]['combined_text']
        ).lower()

        job_title = str(
            df.iloc[i]['title']
        ).lower()

        matched_skills = []

        for skill in user_skills:

            if (
                skill in job_text or
                skill in job_title
            ):

                matched_skills.append(
                    skill
                )

        if len(matched_skills) >= max(
            2,
            len(user_skills) // 3
        ):

            top_indices.append(i)

        if len(top_indices) >= 10:
            break

    recommendations = df.iloc[
        top_indices
    ][[

        'job_id',
        'company_id',
        'title',
        'location',
        'formatted_experience_level',
        'min_salary',
        'max_salary',
        'avg_salary',
        'salary_range',
        'remote_allowed'

    ]].copy()

    recommendations[
        'similarity_score'
    ] = final_similarity[top_indices]

    roadmaps = []

    for title in recommendations['title']:

        roadmap = get_learning_roadmap(
            title
        )

        roadmaps.append(
            roadmap
        )

    recommendations[
        'roadmap'
    ] = roadmaps

    recommendations = recommendations.sort_values(
        by='similarity_score',
        ascending=False
    )

    recommendations = recommendations.fillna(0)

    return recommendations.to_dict(
        orient='records'
    )


# forecasting function
def forecast_skill_trend(trend):

    input_data = np.array(
        trend
    ).reshape(1, 3, 1)

    prediction = forecast_model.predict(
        input_data
    )

    return float(
        prediction[0][0]
    )


# prompt builder
def build_career_prompt(

    user_message,
    context

):

    return f"""

    Kamu adalah AI Career Assistant
    untuk platform Hirings.

    USER MESSAGE:
    {user_message}

    USER SKILLS:
    {context.get('skills', [])}

    CV:
    {context.get('cv_raw_text', '')}

    SKILL GAP:
    {context.get('skill_gap', {})}

    CAREER RECOMMENDATIONS:
    {context.get('career_recommendations', [])}

    Tugas kamu:
    - Jawab pertanyaan user
    - Berikan career advice
    - Jelaskan skill gap
    - Berikan roadmap belajar
    - Berikan saran pengembangan skill

    Gunakan bahasa Indonesia.
    Maksimal 200 kata.
    """


# generate llm response
def generate_career_response(

    user_message,
    context

):

    if (

        len(
            context.get(
                "skills",
                []
            )
        ) == 0

        and

        context.get(
            "cv_raw_text",
            ""
        ).strip() == ""
    ):

        return {

            "success": False,

            "reply": (

                "Belum bisa menganalisis "
                "profil Anda karena "
                "profil atau CV belum lengkap."
            ),

            "recommendations": [],
            "next_steps": []
        }

    prompt = build_career_prompt(
        user_message,
        context
    )

    response = gemini_model.generate_content(
        prompt
    )

    reply_text = response.text

    return {

        "success": True,

        "reply": reply_text,

        "recommendations": context.get(
            "career_recommendations",
            []
        ),

        "next_steps": context.get(
            "skill_gap",
            {}
        ).get(
            "missing_skills",
            []
        )
    }


# request schema
class RecommendationRequest(
    BaseModel
):

    skills: str


class ForecastRequest(
    BaseModel
):

    trend: List[float]


class CareerChatRequest(
    BaseModel
):

    user_message: str
    context: Dict


# api endpoint
@app.get("/")
def home():

    return {

        "message": "Hirings AI Service Running"
    }


@app.post("/recommend")
def recommend_api(

    request: RecommendationRequest
):

    result = recommend_jobs(
        request.skills
    )

    return result


@app.post("/forecast")
def forecast_api(

    request: ForecastRequest
):

    prediction = forecast_skill_trend(
        request.trend
    )

    return {

        "prediction": prediction
    }


@app.post("/career-suggestion")
def career_suggestion_api(

    request: RecommendationRequest
):

    recommendations = recommend_jobs(
        request.skills
    )

    return {

        "career_suggestion":

        f"Based on your skills in "
        f"{request.skills}, "
        f"you are suitable for "
        f"technology-related careers."
    }


@app.post("/ai-career-chat")
def ai_career_chat(

    request: CareerChatRequest
):

    result = generate_career_response(

        request.user_message,
        request.context
    )

    return result