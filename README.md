
# AVA – AI Voice HR Assistant

AVA is an AI-powered voice assistant designed to help HR teams verify and update candidate details before an interview.

It interacts with candidates through natural voice conversations, identifies missing or incorrect information, asks relevant follow-up questions, and updates details only after candidate confirmation.

## Features

- Interactive, custom-designed AI avatar.
- Natural voice conversations.
- Speech-to-text and text-to-speech.
- AI-powered understanding of candidate responses.
- Verification of name, email, phone number, and address.
- Dynamic follow-up questions based on candidate responses.
- Supports multiple corrections in a single response.
- Updates candidate details only after confirmation.
- Stores candidate information and correction history in SQLite.
- Text-based interaction as an alternative to voice.

## Tech Stack

- **Frontend:** Streamlit, HTML, CSS, JavaScript
- **Backend:** Python
- **LLM:** Groq
- **Speech-to-Text:** Groq Whisper
- **Text-to-Speech:** Groq Orpheus
- **Database:** SQLite
- **Validation:** Pydantic and Python validation libraries

## Project Structure

```text
HR_assist/
├── app.py
├── requirements.txt
├── .env.example
├── data/
│   └── ava_hr.db
├── src/
│   ├── config.py
│   ├── backend/
│   │   └── service.py
│   ├── audio/
│   │   └── groq_speech.py
│   ├── llm/
│   ├── domain/
│   ├── services/
│   ├── db/
│   └── ui/
└── tests/
```

## Getting Started

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd HR_assist
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

For local development, create a `.env` file in the project root and add your Groq API key
and model configurations. On Streamlit Cloud, add `GROQ_API_KEY` to the app's Secrets instead.

Refer to `.env.example` for the required variables.

### 4. Run the Application

```bash
streamlit run app.py
```

## Security

- API keys are stored in environment variables.
- Sensitive credentials are not exposed in the frontend.
- Candidate information is updated only after explicit confirmation.

## Project Scope

AVA focuses on candidate detail verification and correction before an HR interview. It is not designed to conduct the complete HR interview.

---

**AVA – Making candidate verification smarter and simpler.**
