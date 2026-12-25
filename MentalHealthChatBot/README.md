# Mental Health Chatbot

A Streamlit-based conversational agent that uses Google Gemini to provide supportive, mental health–focused guidance. The bot is constrained to answer only within the mental health domain and gently refuses out-of-scope questions.

## Features

- Chat-style interface powered by Streamlit's `st.chat_message` and `st.chat_input` components.
- Google Gemini (Generative AI) for empathetic, evidence-informed responses.
- Lightweight scope filter that blocks non–mental health prompts.
- Built-in crisis support reminders and non-professional disclaimer.

## Prerequisites

1. Python 3.9 or newer.
2. A Google AI Studio API key with access to Gemini models.
3. Recommended: virtual environment (e.g., `python -m venv .venv`).

## Setup

```powershell
# Clone or extract this project, then from the project root:
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Set your API key (PowerShell example):

```powershell
$env:GEMINI_API_KEY = "your_api_key_here"
# Optional fallback for older scripts
$env:GOOGLE_API_KEY = $env:GEMINI_API_KEY
```

> You can place this command in a profile script or `.env` loader if you prefer.

Optionally specify a Gemini model (defaults to `gemini-2.5-flash`):

```powershell
$env:GEMINI_MODEL = "gemini-2.5-flash"
```

To discover allowed model names run this helper script:

```powershell
python - <<'PY'
import os
from google import genai

api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
if not api_key:
	raise SystemExit("Set GEMINI_API_KEY before listing models.")

client = genai.Client(api_key=api_key)

for model in client.models.list():
	methods = getattr(model, "supported_generation_methods", [])
	if "generateContent" in methods:
		print(model.name)
PY
```

## Run the App

```powershell
streamlit run app.py
```

The chatbot will open in your browser. Ask questions about mental health, coping skills, stress management, or similar topics. The assistant refuses to answer unrelated prompts.

## Troubleshooting

- If Streamlit shows an error about connecting to Gemini, run the inline listing script above to confirm the model name is available to your API key.
- You can send a quick health check request outside Streamlit:

	```powershell
	python - <<'PY'
	import os
	  from google import genai

	  api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
	  if not api_key:
		  raise SystemExit("Set GEMINI_API_KEY before running this check.")

	  client = genai.Client(api_key=api_key)
	  response = client.models.generate_content(
		  model="gemini-2.5-flash",
		  contents="Say hello briefly.",
	  )
	  print(response.text)
	PY
	```

- Verify the machine has internet access and that your Google AI Studio billing/quota allows the selected model.

## Notes

- This tool is not a substitute for professional medical or mental health advice.
- If you or someone you know is in crisis, contact local emergency services or a crisis hotline immediately.
