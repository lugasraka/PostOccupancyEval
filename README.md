# EcoVoice - Post-Occupancy Evaluation System

AI-driven building occupant feedback analysis tool with dual LLM provider support (local + cloud).

## Try the Demo

🚀 **Live Demo**: [https://postoccupancyeval-2026.streamlit.app/](https://postoccupancyeval-2026.streamlit.app/)

Test the app directly in your browser without any installation!

## Features

- **Sentiment Analysis**: Automatic sentiment scoring and categorization of occupant feedback
- **Zone Comfort Metrics**: Aggregated comfort scores by building zone
- **Category Classification**: AI-powered categorization (Thermal, Acoustic, Lighting, Air Quality, Space)
- **Trend Analysis**: Time-series visualization of sentiment patterns
- **Critical Issue Detection**: Automatic flagging of negative feedback requiring attention
- **LLM-Powered Insights**: Root cause analysis and trend explanations using AI
- **Dual LLM Providers**: Choose between local (Ollama) or cloud (HuggingFace) AI models
- **PDF Report Generation**: Professional downloadable reports with charts and AI analysis

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download

```bash
cd PostOccupancyEval
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

Dependencies installed:
- streamlit (web framework)
- pandas (data processing)
- plotly (interactive charts)
- textblob (sentiment analysis)
- reportlab (PDF generation)
- requests (API calls)

### Step 3: Configure Environment (Optional)

Copy the example environment file:

```bash
cp .env.example .env
```

Edit `.env` to configure your LLM preferences. The app works out-of-the-box with default settings.

## LLM Provider Setup

EcoVoice supports two LLM providers. You can use either or both:

### Option 1: Ollama (Local, Free, No Internet Required)

**Pros**: Fast, private, no rate limits, works offline
**Cons**: Requires installation and downloads (3-7GB models)

**Installation**:

1. Download Ollama from [https://ollama.ai](https://ollama.ai)
2. Install and start Ollama
3. Download a model:

```bash
ollama pull llama3.2
# Or try other models:
ollama pull mistral
ollama pull phi3
```

4. Start Ollama (if not already running):

```bash
ollama serve
```

**Configuration** (optional):

In `.env` file:
```bash
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_DEFAULT_MODEL=llama3.2
```

### Option 2: HuggingFace (Cloud, Free, No Installation)

**Pros**: Works immediately, no installation, access to latest models
**Cons**: Requires internet, rate limits on free tier, slower on first use

**Setup (No Installation Required)**:

1. The app works with HuggingFace out-of-the-box (free tier: ~60 requests/hour)

2. **Optional - Get Higher Rate Limits** (~3000 requests/hour):
   - Visit [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
   - Create a free account (if needed)
   - Generate a new token (read access is sufficient)
   - Add to `.env` file:

```bash
HF_API_TOKEN=hf_yourTokenHere
```

**Available Models**:
- `meta-llama/Llama-3.2-3B-Instruct` (Recommended - best balance)
- `meta-llama/Llama-3.2-1B-Instruct` (Faster, smaller model)
- `meta-llama/Llama-3.1-8B-Instruct` (More powerful, slower)
- `HuggingFaceTB/SmolLM3-3B` (Compact, efficient)

**First Use**: Models may take 20-30 seconds to load on first request (shown as 503 error). Just retry after waiting.

## Running the Application

### Local Development

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Usage Workflow

1. **Upload Data**: Click "Browse files" to upload a CSV with occupant feedback
   - Required columns: `Date`, `Zone`, `Feedback`, `Category` (optional), `Rating` (optional)
   - See `sample_data.csv` for format example

2. **Select LLM Provider**: In the sidebar, choose your preferred provider:
   - **Ollama (Local)**: Requires Ollama running locally
   - **HuggingFace (Online)**: Works immediately with internet connection

3. **Select Model**: Choose from available models for your selected provider

4. **View Analysis**:
   - Sentiment distribution charts
   - Zone comfort scores
   - Category breakdown
   - Trend visualization

5. **Generate AI Insights** (requires LLM provider):
   - Click "Generate AI Root Cause Analysis" for critical issue explanations
   - Click "Generate AI Trend Insights" for time-based pattern analysis

6. **Download Report**: Click "Generate Full PDF Report" to download comprehensive analysis

## Configuration Options

### Environment Variables

Create a `.env` file (copy from `.env.example`) to customize settings:

```bash
# === Ollama Configuration ===
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_DEFAULT_MODEL=llama3.2

# === HuggingFace Configuration ===
HF_API_TOKEN=                              # Optional, for higher rate limits
HF_DEFAULT_MODEL=meta-llama/Llama-3.2-3B-Instruct

# === LLM Generation Parameters ===
LLM_TEMPERATURE=0.7                        # 0.0 (deterministic) to 1.0 (creative)
LLM_MAX_TOKENS=500                         # Maximum response length

# === Default Provider ===
DEFAULT_PROVIDER=Ollama (Local)            # or "HuggingFace (Online)"
```

### Streamlit Cloud Deployment

For deploying to Streamlit Cloud:

1. Push your code to GitHub (exclude `.env` file)

2. In Streamlit Cloud dashboard, add secrets via Settings > Secrets:

```toml
[llm]
hf_api_token = "hf_yourTokenHere"
default_provider = "HuggingFace (Online)"
```

3. Deploy normally - the app will use HuggingFace automatically

## Troubleshooting

### Ollama Issues

**Error: "Cannot connect to Ollama"**
- Ensure Ollama is running: `ollama serve`
- Check Ollama is on port 11434: `curl http://localhost:11434`
- Verify model is downloaded: `ollama list`

**Error: "Request timed out"**
- First model load can take 1-2 minutes (downloading weights)
- Wait and retry
- Try a smaller model like `phi3`

### HuggingFace Issues

**Error: "Model is loading"**
- This is normal on first request (20-30 seconds)
- Wait and click the button again
- Model will be cached for subsequent requests

**Error: "Rate limit exceeded"**
- Free tier: ~60 requests/hour
- Solution 1: Wait 60 seconds and retry
- Solution 2: Add `HF_API_TOKEN` for 3000 requests/hour limit

**Error: "Invalid HuggingFace API token"**
- Check token is correct in `.env` file
- Regenerate token at [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
- Ensure no extra spaces in token string

**Error: "Could not connect to HuggingFace API"**
- Check internet connection
- Verify no firewall blocking `api-inference.huggingface.co`
- Try switching to Ollama (local) as fallback

### General Issues

**No LLM provider available**
- App still works with rule-based analysis (sentiment, categorization)
- AI features (root cause, trends) will be disabled
- Install Ollama or configure internet for HuggingFace

**CSV upload fails**
- Ensure CSV has required columns: `Date`, `Zone`, `Feedback`
- Check date format is `YYYY-MM-DD`
- Verify no special characters in column names

## Project Structure

```
PostOccupancyEval/
├── app.py                      # Main Streamlit application
├── config.py                   # Centralized configuration
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── .gitignore                  # Git ignore rules
├── LICENSE                     # MIT License
├── PRD.md                      # Product requirements document
├── README.md                   # This file
├── dataset/
│   └── sample_data.csv         # Example feedback data
├── llm_providers/              # LLM provider abstraction
│   ├── __init__.py
│   ├── base.py                 # LLMProvider interface
│   ├── ollama.py               # Ollama local provider
│   └── huggingface.py          # HuggingFace cloud provider
├── exported/                   # Generated reports and exports
└── .streamlit/
    └── config.toml             # Streamlit theme configuration
```

## Data Format

### Input CSV Format

Your CSV should have the following columns:

| Column   | Type   | Required | Description                          |
|----------|--------|----------|--------------------------------------|
| Date     | string | Yes      | Format: YYYY-MM-DD                   |
| Zone     | string | Yes      | Building zone/area identifier        |
| Feedback | string | Yes      | Occupant comment/feedback text       |
| Category | string | No       | Pre-classified category (if available)|
| Rating   | number | No       | User-provided rating (if available)  |

**Example**:
```csv
Date,Zone,Feedback,Category,Rating
2024-01-15,Zone A,The office is too cold in the morning,Thermal,3
2024-01-15,Zone B,Great natural lighting throughout the day,Lighting,9
```

### Output Data

The app generates:
- Enhanced CSV with sentiment scores and AI classifications
- PDF report with visualizations and insights
- Session data stored in Streamlit session state

## Advanced Usage

### Custom Models

**Ollama**: Pull any compatible model from [https://ollama.ai/library](https://ollama.ai/library)

```bash
ollama pull <model-name>
```

Then select it from the dropdown in the app.

**HuggingFace**: Modify `llm_providers/huggingface.py` to add models to `DEFAULT_MODELS` dictionary.

### Batch Processing

For large datasets (>1000 feedback items):
- Use HuggingFace with API token (higher rate limits)
- Or use Ollama (no rate limits)
- Process in smaller date ranges if needed

### API Integration

The LLM providers can be imported and used standalone:

```python
from llm_providers import OllamaProvider, HuggingFaceProvider

# Local inference
ollama = OllamaProvider()
response = ollama.generate("Analyze this feedback...", model="llama3.2")

# Cloud inference
hf = HuggingFaceProvider(api_token="hf_xxx")
response = hf.generate("Analyze this feedback...", model="meta-llama/Llama-3.2-3B-Instruct")
```

## Version History

- **v2.0 (Phase 2)** - Dual LLM provider support, PDF reports, enhanced AI analysis
- **v1.0 (Phase 1)** - Initial release with sentiment analysis and basic categorization

## License

This project is provided as-is for building performance analysis and post-occupancy evaluation.

## Support

For issues or questions:
1. Check this README troubleshooting section
2. Review `.env.example` for configuration options
3. Test with `sample_data.csv` to verify setup
4. Check provider-specific documentation:
    - Ollama: [https://ollama.ai/](https://ollama.ai/)
    - HuggingFace: [https://huggingface.co/docs/api-inference/index](https://huggingface.co/docs/api-inference/index)

## Credits

Built with:
- Streamlit for web framework
- TextBlob for sentiment analysis
- HuggingFace Inference API for cloud LLM
- Ollama for local LLM inference
- Plotly for interactive visualizations
- ReportLab for PDF generation

## About the Creator

**Raka Adrianto** - Product Manager & Developer

Connect on LinkedIn: [https://www.linkedin.com/in/lugasraka/](https://www.linkedin.com/in/lugasraka/)
