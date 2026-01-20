"""
EcoVoice - AI-Driven Post-Occupancy Evaluation
Version: 2.0 (Phase 2)
A Streamlit application for analyzing building occupant feedback using NLP and Local LLM.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from textblob import TextBlob
from datetime import datetime
import requests
from io import BytesIO
import re
from llm_providers import OllamaProvider, HuggingFaceProvider, LLMProvider
from config import Config

# Page configuration
st.set_page_config(
    page_title="EcoVoice - Post-Occupancy Evaluation",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .stAlert {
        margin-top: 1rem;
    }
    .llm-response {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1E88E5;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Category keywords for auto-categorization (FR-04)
CATEGORY_KEYWORDS = {
    "Thermal": ["cold", "hot", "freezing", "warm", "temperature", "heating", "cooling",
                "hvac", "air conditioning", "ac", "thermostat", "draft", "stuffy", "humid",
                "chilly", "sweltering", "heat", "cool"],
    "Acoustic": ["noise", "loud", "quiet", "sound", "acoustic", "echo", "noisy",
                 "soundproof", "disturbance", "talking", "music", "silent", "peaceful"],
    "Lighting": ["light", "dark", "bright", "dim", "glare", "window", "blind",
                 "lamp", "fluorescent", "natural light", "sunshine", "shadow", "blinds"],
    "Air Quality": ["smell", "odor", "fresh air", "ventilation", "stuffy", "stale",
                    "dusty", "air quality", "fumes", "pollutant", "musty", "fresh"],
    "Space": ["crowded", "space", "room", "desk", "chair", "furniture", "layout",
              "cramped", "spacious", "seating", "ergonomic"],
}

# LLM Provider initialization
def initialize_providers():
    """Initialize and return available LLM providers."""
    providers = {
        "Ollama (Local)": OllamaProvider(base_url=Config.OLLAMA_BASE_URL),
        "HuggingFace (Online)": HuggingFaceProvider(api_token=Config.HF_API_TOKEN)
    }
    return providers


def generate_llm_root_cause_analysis(critical_feedback: pd.DataFrame, provider: LLMProvider, model: str) -> str:
    """
    Use LLM provider to analyze critical feedback and identify root causes (FR-05 Phase 2).

    Args:
        critical_feedback: DataFrame with negative feedback items
        provider: LLMProvider instance (Ollama or HuggingFace)
        model: Model identifier for the provider

    Returns:
        LLM-generated analysis or error message
    """
    if critical_feedback.empty:
        return "No critical issues to analyze."

    # Prepare feedback text for LLM
    feedback_text = "\n".join([
        f"- Zone {row['Zone']}: \"{row['Feedback']}\" (Category: {row['Category']})"
        for _, row in critical_feedback.head(10).iterrows()
    ])

    prompt = f"""You are an expert Facility Manager analyst. Analyze the following negative feedback from building occupants and provide:

1. TOP 3 ROOT CAUSES: What are the underlying issues causing these complaints?
2. AFFECTED SYSTEMS: Which building systems need attention (HVAC, Lighting, etc.)?
3. PRIORITY ZONES: Which zones need immediate attention?
4. RECOMMENDED ACTIONS: Specific steps to address each root cause.

OCCUPANT FEEDBACK:
{feedback_text}

Provide a concise, actionable analysis in bullet points. Focus on practical solutions."""

    return provider.generate(prompt, model, temperature=0.7, max_tokens=500)


def generate_llm_trend_insights(df: pd.DataFrame, provider: LLMProvider, model: str) -> str:
    """
    Use LLM provider to analyze trends and patterns in feedback over time.

    Args:
        df: Full DataFrame with processed feedback
        provider: LLMProvider instance (Ollama or HuggingFace)
        model: Model identifier for the provider

    Returns:
        LLM-generated trend insights or error message
    """
    # Prepare trend summary
    if not pd.api.types.is_datetime64_any_dtype(df["Date"]):
        return "Unable to analyze trends: Date column not in datetime format."

    # Prepare summary for LLM
    trend_summary = f"""
Date Range: {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}
Total Feedback: {len(df)}
Average Sentiment: {df['Sentiment_Score'].mean():.2f}
Most Common Category: {df['Category'].mode().iloc[0] if not df['Category'].mode().empty else 'N/A'}
Zones with Most Complaints: {', '.join(df[df['Sentiment_Label'] == 'Negative']['Zone'].value_counts().head(3).index.tolist())}
"""

    prompt = f"""You are a building performance analyst. Based on the following occupant feedback trends, provide insights:

TREND SUMMARY:
{trend_summary}

Provide:
1. KEY PATTERNS: What patterns do you see in the feedback?
2. SEASONAL/TIMING ISSUES: Any time-based patterns suggesting scheduling problems?
3. IMPROVEMENT OPPORTUNITIES: Where can the building management improve?
4. POSITIVE HIGHLIGHTS: What's working well?

Be concise and actionable."""

    return provider.generate(prompt, model, temperature=0.7, max_tokens=500)


def categorize_feedback(text: str) -> str:
    """
    Categorize feedback based on keyword matching (FR-04).
    Returns the category with the most keyword matches.
    """
    text_lower = text.lower()
    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        score = sum(1 for keyword in keywords if keyword in text_lower)
        if score > 0:
            scores[category] = score

    if scores:
        return max(scores, key=scores.get)
    return "General"


def analyze_sentiment(text: str) -> tuple:
    """
    Analyze sentiment using TextBlob (FR-03).
    Returns (polarity, label) where polarity is -1.0 to +1.0.
    """
    blob = TextBlob(str(text))
    polarity = blob.sentiment.polarity

    if polarity > 0.1:
        label = "Positive"
    elif polarity < -0.1:
        label = "Negative"
    else:
        label = "Neutral"

    return polarity, label


def validate_csv(df: pd.DataFrame) -> tuple:
    """
    Validate uploaded CSV has required columns (FR-02).
    Returns (is_valid, error_message).
    """
    required_columns = ["Date", "Zone", "Feedback"]
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        return False, f"Missing required columns: {', '.join(missing)}"

    if df.empty:
        return False, "The uploaded file is empty."

    return True, None


def process_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Process the dataframe with sentiment analysis and categorization.
    """
    # Apply sentiment analysis
    sentiment_results = df["Feedback"].apply(analyze_sentiment)
    df["Sentiment_Score"] = sentiment_results.apply(lambda x: x[0])
    df["Sentiment_Label"] = sentiment_results.apply(lambda x: x[1])

    # Apply categorization
    df["Category"] = df["Feedback"].apply(categorize_feedback)

    # Parse dates if possible
    try:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    except Exception:
        pass

    return df


def calculate_zone_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate average sentiment scores per zone for the Comfort Score.
    """
    zone_stats = df.groupby("Zone").agg({
        "Sentiment_Score": ["mean", "count"],
        "Feedback": "count"
    }).reset_index()

    zone_stats.columns = ["Zone", "Avg_Sentiment", "Feedback_Count", "Total"]

    # Convert sentiment (-1 to 1) to comfort score (0 to 10)
    zone_stats["Comfort_Score"] = ((zone_stats["Avg_Sentiment"] + 1) / 2 * 10).round(1)

    return zone_stats


def get_critical_feedback(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Get the most negative feedback items for LLM summarization context.
    """
    negative_df = df[df["Sentiment_Label"] == "Negative"].copy()
    return negative_df.nsmallest(top_n, "Sentiment_Score")


def generate_rule_based_summary(critical_feedback: pd.DataFrame) -> str:
    """
    Generate a rule-based summary when LLM is not available.
    """
    if critical_feedback.empty:
        return "No critical issues detected. All feedback is positive or neutral."

    # Group by category
    category_counts = critical_feedback["Category"].value_counts()
    zone_counts = critical_feedback["Zone"].value_counts()

    summary_parts = ["**Critical Issues Analysis (Rule-Based):**\n"]

    # Top categories
    summary_parts.append("**Top Issue Categories:**")
    for cat, count in category_counts.head(3).items():
        summary_parts.append(f"- {cat}: {count} complaints")

    summary_parts.append("\n**Most Affected Zones:**")
    for zone, count in zone_counts.head(3).items():
        summary_parts.append(f"- {zone}: {count} negative reports")

    summary_parts.append("\n**Sample Critical Feedback:**")
    for _, row in critical_feedback.head(3).iterrows():
        feedback_text = row['Feedback'][:100] + "..." if len(str(row['Feedback'])) > 100 else row['Feedback']
        summary_parts.append(f"- [{row['Zone']}] \"{feedback_text}\"")

    return "\n".join(summary_parts)


def sanitize_text_for_pdf(text: str) -> str:
    """
    Sanitize text for PDF generation by escaping special characters.
    """
    if not text:
        return ""
    # Must escape & first, then others (order matters!)
    text = text.replace('&', '&amp;')
    text = text.replace('<', '&lt;')
    text = text.replace('>', '&gt;')
    return text


def format_llm_text_for_pdf(text: str) -> str:
    """
    Format LLM output for PDF, converting markdown to reportlab tags.
    """
    if not text:
        return ""
    # First sanitize
    text = sanitize_text_for_pdf(text)
    # Convert markdown bold **text** to <b>text</b>
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    # Convert markdown bullets
    text = text.replace('• ', '&#8226; ')
    text = text.replace('- ', '&#8226; ')
    return text


def generate_pdf_report(df: pd.DataFrame, zone_stats: pd.DataFrame,
                        building_name: str, llm_summary: str = None) -> bytes:
    """
    Generate a PDF report summarizing key insights (FR-10).
    Uses reportlab for PDF generation.
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.enums import TA_CENTER

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=72)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='CenterTitle', alignment=TA_CENTER, fontSize=24, spaceAfter=20, textColor=colors.HexColor('#1E88E5')))
    styles.add(ParagraphStyle(name='SubTitle', alignment=TA_CENTER, fontSize=12, spaceAfter=30, textColor=colors.grey))
    styles.add(ParagraphStyle(name='SectionHeader', fontSize=14, spaceAfter=10, spaceBefore=20, textColor=colors.HexColor('#1E88E5'), fontName='Helvetica-Bold'))
    styles.add(ParagraphStyle(name='CustomBody', fontSize=10, spaceAfter=8, leading=14))

    story = []

    # Title
    story.append(Paragraph("EcoVoice Comfort Analysis Report", styles['CenterTitle']))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y')}", styles['SubTitle']))
    story.append(Spacer(1, 20))

    # Building Info
    story.append(Paragraph("Building Information", styles['SectionHeader']))

    date_min = df['Date'].min()
    date_max = df['Date'].max()
    date_range = f"{date_min.strftime('%b %d, %Y')} - {date_max.strftime('%b %d, %Y')}" if pd.notna(date_min) else "N/A"

    info_data = [
        ["Building:", sanitize_text_for_pdf(building_name)],
        ["Date Range:", date_range],
        ["Total Feedback:", str(len(df))],
    ]
    info_table = Table(info_data, colWidths=[2*inch, 4*inch])
    info_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 20))

    # Summary Statistics
    story.append(Paragraph("Summary Statistics", styles['SectionHeader']))

    total = len(df)
    negative = len(df[df["Sentiment_Label"] == "Negative"])
    positive = len(df[df["Sentiment_Label"] == "Positive"])
    neutral = len(df[df["Sentiment_Label"] == "Neutral"])
    avg_sentiment = df["Sentiment_Score"].mean()
    comfort_score = ((avg_sentiment + 1) / 2 * 10)

    stats_data = [
        ["Metric", "Value", "Percentage"],
        ["Total Feedback", str(total), "100%"],
        ["Positive Feedback", str(positive), f"{(positive/total*100):.1f}%"],
        ["Neutral Feedback", str(neutral), f"{(neutral/total*100):.1f}%"],
        ["Negative Feedback", str(negative), f"{(negative/total*100):.1f}%"],
        ["Overall Comfort Score", f"{comfort_score:.1f}/10", ""],
    ]

    stats_table = Table(stats_data, colWidths=[2.5*inch, 1.5*inch, 1.5*inch])
    stats_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E88E5')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BACKGROUND', (0, 4), (-1, 4), colors.HexColor('#FFEBEE')),  # Highlight negative row
    ]))
    story.append(stats_table)
    story.append(Spacer(1, 20))

    # Zone Analysis
    story.append(Paragraph("Zone Comfort Scores", styles['SectionHeader']))

    zone_data = [["Zone", "Comfort Score", "Feedback Count", "Status"]]
    for _, row in zone_stats.sort_values("Comfort_Score").iterrows():
        status = "Critical" if row["Comfort_Score"] < 4 else "Needs Attention" if row["Comfort_Score"] < 6 else "Good"
        zone_data.append([
            sanitize_text_for_pdf(str(row["Zone"])),
            f"{row['Comfort_Score']:.1f}/10",
            str(int(row["Feedback_Count"])),
            status
        ])

    zone_table = Table(zone_data, colWidths=[1.5*inch, 1.5*inch, 1.5*inch, 1.5*inch])
    zone_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E88E5')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(zone_table)
    story.append(Spacer(1, 20))

    # Category Breakdown
    story.append(Paragraph("Issue Categories", styles['SectionHeader']))

    category_counts = df["Category"].value_counts()
    cat_data = [["Category", "Count", "Percentage"]]
    for cat, count in category_counts.items():
        cat_data.append([sanitize_text_for_pdf(str(cat)), str(count), f"{(count/total*100):.1f}%"])

    cat_table = Table(cat_data, colWidths=[2*inch, 1.5*inch, 1.5*inch])
    cat_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E88E5')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(cat_table)
    story.append(Spacer(1, 20))

    # Top Complaints
    story.append(Paragraph("Top Complaints Requiring Attention", styles['SectionHeader']))

    critical_df = df[df["Sentiment_Label"] == "Negative"].nsmallest(5, "Sentiment_Score")
    if not critical_df.empty:
        for i, (_, row) in enumerate(critical_df.iterrows(), 1):
            feedback_text = row['Feedback'][:150] + "..." if len(str(row['Feedback'])) > 150 else row['Feedback']
            feedback_text = sanitize_text_for_pdf(feedback_text)
            zone_name = sanitize_text_for_pdf(str(row['Zone']))
            story.append(Paragraph(f"{i}. [{zone_name}] \"{feedback_text}\"", styles['CustomBody']))
    else:
        story.append(Paragraph("No critical complaints identified.", styles['CustomBody']))

    story.append(Spacer(1, 20))

    # AI Analysis (if available)
    if llm_summary and not llm_summary.startswith("Error"):
        story.append(Paragraph("AI-Powered Root Cause Analysis", styles['SectionHeader']))
        # Clean and format the LLM summary for PDF
        for line in llm_summary.split('\n'):
            if line.strip():
                clean_line = format_llm_text_for_pdf(line.strip())
                try:
                    story.append(Paragraph(clean_line, styles['CustomBody']))
                except Exception:
                    # Fallback: strip all formatting if parsing fails
                    plain_line = sanitize_text_for_pdf(line.strip())
                    story.append(Paragraph(plain_line, styles['CustomBody']))
        story.append(Spacer(1, 20))

    # Recommendations
    story.append(Paragraph("Recommendations", styles['SectionHeader']))

    # Generate recommendations based on data
    recommendations = []

    # Check for thermal issues
    thermal_complaints = len(df[(df["Category"] == "Thermal") & (df["Sentiment_Label"] == "Negative")])
    if thermal_complaints > len(df) * 0.1:
        recommendations.append("Investigate HVAC system scheduling and thermostat calibration in affected zones.")

    # Check for lighting issues
    lighting_complaints = len(df[(df["Category"] == "Lighting") & (df["Sentiment_Label"] == "Negative")])
    if lighting_complaints > len(df) * 0.1:
        recommendations.append("Consider installing window blinds or adjustable lighting in problematic areas.")

    # Check for zones with low scores
    problem_zones = zone_stats[zone_stats["Comfort_Score"] < 5]["Zone"].tolist()
    if problem_zones:
        zones_str = ', '.join([sanitize_text_for_pdf(str(z)) for z in problem_zones])
        recommendations.append(f"Prioritize maintenance inspection in: {zones_str}")

    if not recommendations:
        recommendations.append("Continue monitoring feedback and maintaining current comfort levels.")

    for rec in recommendations:
        story.append(Paragraph(f"• {rec}", styles['CustomBody']))

    # Footer
    story.append(Spacer(1, 40))
    story.append(Paragraph("Generated by EcoVoice v2.0 | AI-Driven Post-Occupancy Evaluation",
                          ParagraphStyle(name='Footer', alignment=TA_CENTER, fontSize=8, textColor=colors.grey)))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# Main App
def main():
    # Header
    st.markdown('<h1 class="main-header">🏢 EcoVoice</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Driven Post-Occupancy Evaluation | Phase 2</p>',
                unsafe_allow_html=True)

    # Initialize LLM providers
    if 'llm_providers' not in st.session_state:
        st.session_state.llm_providers = initialize_providers()

    providers = st.session_state.llm_providers

    # Sidebar
    with st.sidebar:
        st.header("📁 Data Input")
        st.markdown("Upload your feedback data or use the sample dataset.")

        # File upload (FR-01)
        uploaded_file = st.file_uploader(
            "Upload CSV File",
            type=["csv"],
            help="CSV must contain: Date, Zone, Feedback columns"
        )

        use_sample = st.checkbox("Use Sample Data", value=False)

        st.markdown("---")

        # LLM Configuration
        st.header("🤖 AI Settings")

        # Provider selection dropdown
        provider_names = list(providers.keys())
        # Get default index from config
        try:
            default_index = provider_names.index(Config.DEFAULT_PROVIDER)
        except (ValueError, AttributeError):
            default_index = 0  # Fallback to first provider

        selected_provider_name = st.selectbox(
            "LLM Provider",
            options=provider_names,
            index=default_index,
            help="Choose between local (Ollama) or cloud (HuggingFace) LLM"
        )

        selected_provider = providers[selected_provider_name]

        # Check provider availability
        is_available, available_models = selected_provider.is_available()

        if is_available:
            st.success(f"✅ {selected_provider.get_provider_name()} Connected")

            # Model selection (provider-specific display)
            if available_models:
                if isinstance(selected_provider, HuggingFaceProvider):
                    # HuggingFace: Show user-friendly names
                    model_display_map = {
                        "meta-llama/Llama-3.2-3B-Instruct": "Llama 3.2 3B (Recommended)",
                        "mistralai/Mistral-7B-Instruct-v0.2": "Mistral 7B",
                        "google/flan-t5-large": "Flan-T5 Large (Fastest)"
                    }
                    display_names = [model_display_map.get(m, m) for m in available_models]
                    selected_display = st.selectbox(
                        "Select Model",
                        options=display_names,
                        index=0,
                        help="Choose the AI model for analysis"
                    )
                    # Map back to actual model ID
                    selected_model = available_models[display_names.index(selected_display)]
                else:
                    # Ollama: Use model names directly
                    selected_model = st.selectbox(
                        "Select Model",
                        options=available_models,
                        index=0,
                        help="Choose the local LLM model for analysis"
                    )
            else:
                selected_model = selected_provider.get_default_model()
                st.info(f"Using default model: {selected_model}")

            # HuggingFace-specific: API token configuration
            if isinstance(selected_provider, HuggingFaceProvider):
                with st.expander("⚙️ Advanced Settings"):
                    st.markdown("""
                    **Optional:** Add HuggingFace API token for:
                    - Higher rate limits (60 req/hour → 3000 req/hour)
                    - Faster response times
                    - Better reliability

                    Get your free token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
                    """)

                    hf_token = st.text_input(
                        "HF API Token (Optional)",
                        type="password",
                        help="Stored in session only, not persisted",
                        key="hf_token_input"
                    )

                    if hf_token and hf_token.strip():
                        # Update provider with token
                        providers[selected_provider_name] = HuggingFaceProvider(api_token=hf_token.strip())
                        selected_provider = providers[selected_provider_name]
                        st.success("✅ Token configured for this session")

        else:
            st.warning(f"⚠️ {selected_provider.get_provider_name()} Not Available")

            if isinstance(selected_provider, OllamaProvider):
                st.markdown("""
                To enable Ollama:
                1. Install [Ollama](https://ollama.ai)
                2. Run: `ollama pull llama3.2`
                3. Restart this app
                """)
            else:  # HuggingFace
                st.markdown("""
                **HuggingFace requires internet connection.**

                Tips:
                - Check your internet connection
                - Add API token for better reliability
                - Try again in a moment (models may be loading)
                """)

            selected_model = None

        # Store in session state for use across the app
        st.session_state.selected_provider = selected_provider
        st.session_state.selected_model = selected_model
        st.session_state.llm_available = is_available

        st.markdown("---")

        # Building name for report
        building_name = st.text_input(
            "Building Name",
            value="Main Office Building",
            help="Used in PDF reports"
        )

        st.markdown("---")
        st.markdown("### 📋 Required CSV Format")
        st.code("Date, Zone, Feedback\n2026-01-15, Zone-3A, It's freezing here!")

        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.markdown("""
        **EcoVoice v2.0** transforms unstructured occupant
        feedback into actionable insights using NLP and AI.

        **Phase 2 Features:**
        - Sentiment Analysis
        - Auto-Categorization
        - Zone Comfort Scores
        - 🆕 Dual LLM Support (Local + Cloud)
        - 🆕 AI Root Cause Analysis
        - 🆕 Trend Analysis
        - 🆕 PDF Report Generation
        """)
        st.markdown("---")
        st.markdown("**Raka Adrianto** - Product Manager & Developer")
        st.markdown("[LinkedIn](https://www.linkedin.com/in/lugasraka/)")

    # Load data
    df = None

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, quotechar='"')
            is_valid, error_msg = validate_csv(df)

            if not is_valid:
                st.error(f"❌ Invalid CSV: {error_msg}")
                st.info("Please ensure your CSV contains: Date, Zone, Feedback columns")
                return
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")
            return

    elif use_sample:
        # Sample data for demonstration
        sample_data = {
            "Date": [
                "2026-01-10", "2026-01-10", "2026-01-10", "2026-01-11", "2026-01-11",
                "2026-01-11", "2026-01-12", "2026-01-12", "2026-01-12", "2026-01-12",
                "2026-01-13", "2026-01-13", "2026-01-13", "2026-01-13", "2026-01-14",
                "2026-01-14", "2026-01-14", "2026-01-14", "2026-01-15", "2026-01-15",
                "2026-01-15", "2026-01-15", "2026-01-16", "2026-01-16", "2026-01-16",
                "2026-01-17", "2026-01-17", "2026-01-17", "2026-01-18", "2026-01-18"
            ],
            "Zone": [
                "Zone-3A", "Zone-2B", "Zone-1C", "Zone-3A", "Zone-2B", "Zone-4D",
                "Zone-3A", "Zone-1C", "Zone-2B", "Zone-4D", "Zone-3A", "Zone-2B",
                "Zone-1C", "Zone-4D", "Zone-3A", "Zone-2B", "Zone-1C", "Zone-5E",
                "Zone-3A", "Zone-2B", "Zone-4D", "Zone-5E", "Zone-3A", "Zone-2B",
                "Zone-1C", "Zone-3A", "Zone-2B", "Zone-5E", "Zone-3A", "Zone-4D"
            ],
            "Feedback": [
                "It's absolutely freezing in here every afternoon. The heating system needs attention.",
                "The lighting is way too bright near the windows. Causing severe glare on monitors.",
                "Great working environment today. Very quiet and productive atmosphere.",
                "Still freezing cold in the afternoon. This has been going on for weeks!",
                "Need blinds urgently. The sun glare makes it impossible to see my screen.",
                "Temperature is perfect and air quality is great. Very comfortable.",
                "The HVAC system seems broken. It's like working in a refrigerator.",
                "Love the new plants! Makes the office feel fresh and welcoming.",
                "Glare problem persists. Several colleagues have complained about headaches.",
                "Excellent temperature control. Best zone in the building!",
                "Freezing again. Had to bring a space heater from home.",
                "Windows need shading solutions. This is affecting productivity.",
                "A bit noisy during lunch hours but manageable otherwise.",
                "Very satisfied with the environment. Keep up the good work!",
                "Temperature dropped to uncomfortable levels after 2pm.",
                "The bright sunlight is unbearable. Please install blinds.",
                "Good air quality and comfortable temperature today.",
                "Strange chemical smell coming from somewhere. Concerning.",
                "Cold draft coming from the vents. Very uncomfortable to work.",
                "Finally got some temporary blinds. Slight improvement but need permanent solution.",
                "Perfect as always. Thank you maintenance team!",
                "The odor from yesterday is gone. Thank you for addressing it quickly.",
                "Heating improved slightly but still too cold after lunch.",
                "Temporary blinds fell down. Back to square one with the glare.",
                "Very pleased with the acoustic improvements. Much quieter now.",
                "Maintenance came to check the HVAC. Hoping for improvement.",
                "Desperate for proper window treatments. The glare is unbearable.",
                "Air feels a bit stuffy today. Could use better ventilation.",
                "HVAC fixed! Temperature is finally comfortable. Thank you!",
                "Consistently comfortable. This zone should be the standard."
            ]
        }
        df = pd.DataFrame(sample_data)
        st.info("📊 Using sample data. Upload your own CSV for real analysis.")

    if df is None:
        # Welcome screen
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("### 👋 Welcome to EcoVoice!")
            st.markdown("""
            Transform your building's occupant feedback into actionable insights.

            **Get Started:**
            1. Upload a CSV file with your feedback data
            2. Or check "Use Sample Data" to explore the dashboard

            **Your CSV should contain:**
            - `Date` - When the feedback was submitted
            - `Zone` - Building zone/area identifier
            - `Feedback` - The actual feedback text

            **Phase 2 Features:**
            - 🤖 AI-powered root cause analysis (requires Ollama)
            - 📈 Advanced trend analysis
            - 📄 PDF report generation
            """)
        return

    # Process the data
    with st.spinner("Analyzing feedback..."):
        df = process_dataframe(df)

    # Store processed data in session state for report generation
    st.session_state['processed_df'] = df
    st.session_state['building_name'] = building_name

    # Dashboard
    st.markdown("---")

    # KPI Cards (FR-07)
    col1, col2, col3, col4 = st.columns(4)

    total_feedback = len(df)
    negative_count = len(df[df["Sentiment_Label"] == "Negative"])
    positive_count = len(df[df["Sentiment_Label"] == "Positive"])
    avg_sentiment = df["Sentiment_Score"].mean()

    with col1:
        st.metric(
            label="Total Feedback",
            value=total_feedback,
            help="Total number of feedback entries"
        )

    with col2:
        st.metric(
            label="🔴 Critical Alerts",
            value=negative_count,
            delta=f"{(negative_count/total_feedback*100):.1f}%",
            delta_color="inverse",
            help="Negative sentiment feedback requiring attention"
        )

    with col3:
        st.metric(
            label="🟢 Positive Feedback",
            value=positive_count,
            delta=f"{(positive_count/total_feedback*100):.1f}%",
            help="Positive sentiment feedback"
        )

    with col4:
        comfort_score = ((avg_sentiment + 1) / 2 * 10)
        st.metric(
            label="Overall Comfort Score",
            value=f"{comfort_score:.1f}/10",
            help="Building-wide comfort score (0-10)"
        )

    st.markdown("---")

    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Zone Analysis",
        "📈 Trends & Categories",
        "🔴 Critical Issues",
        "📋 Raw Data",
        "📄 Reports"
    ])

    with tab1:
        st.header("Zone Comfort Analysis")

        # Calculate zone scores
        zone_stats = calculate_zone_scores(df)

        col1, col2 = st.columns(2)

        with col1:
            # Zone Heatmap / Bar Chart (FR-06)
            fig_zones = px.bar(
                zone_stats.sort_values("Comfort_Score"),
                x="Zone",
                y="Comfort_Score",
                color="Comfort_Score",
                color_continuous_scale=["#EF5350", "#FFEE58", "#66BB6A"],
                title="Comfort Score by Zone (0-10)",
                labels={"Comfort_Score": "Comfort Score"}
            )
            fig_zones.update_layout(
                xaxis_title="Zone",
                yaxis_title="Comfort Score",
                yaxis_range=[0, 10]
            )
            st.plotly_chart(fig_zones, use_container_width=True)

        with col2:
            # Feedback count by zone
            fig_count = px.bar(
                zone_stats.sort_values("Feedback_Count", ascending=False),
                x="Zone",
                y="Feedback_Count",
                color="Feedback_Count",
                color_continuous_scale="Blues",
                title="Feedback Volume by Zone"
            )
            fig_count.update_layout(
                xaxis_title="Zone",
                yaxis_title="Number of Feedback"
            )
            st.plotly_chart(fig_count, use_container_width=True)

        # Zone details table
        st.subheader("Zone Summary Table")
        zone_display = zone_stats[["Zone", "Comfort_Score", "Feedback_Count", "Avg_Sentiment"]].copy()
        zone_display["Avg_Sentiment"] = zone_display["Avg_Sentiment"].round(3)
        zone_display = zone_display.rename(columns={
            "Comfort_Score": "Comfort Score (0-10)",
            "Feedback_Count": "Total Feedback",
            "Avg_Sentiment": "Avg Sentiment (-1 to 1)"
        })
        st.dataframe(zone_display, use_container_width=True, hide_index=True)

    with tab2:
        st.header("Trends & Category Analysis")

        col1, col2 = st.columns(2)

        with col1:
            # Category distribution
            category_counts = df["Category"].value_counts().reset_index()
            category_counts.columns = ["Category", "Count"]

            fig_cat = px.pie(
                category_counts,
                values="Count",
                names="Category",
                title="Feedback by Category",
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            st.plotly_chart(fig_cat, use_container_width=True)

        with col2:
            # Sentiment distribution
            sentiment_counts = df["Sentiment_Label"].value_counts().reset_index()
            sentiment_counts.columns = ["Sentiment", "Count"]

            colors = {"Positive": "#66BB6A", "Neutral": "#FFEE58", "Negative": "#EF5350"}
            fig_sent = px.pie(
                sentiment_counts,
                values="Count",
                names="Sentiment",
                title="Sentiment Distribution",
                color="Sentiment",
                color_discrete_map=colors
            )
            st.plotly_chart(fig_sent, use_container_width=True)

        # Category by sentiment heatmap
        st.subheader("Category vs Sentiment Analysis")
        cat_sent = pd.crosstab(df["Category"], df["Sentiment_Label"])

        fig_heatmap = px.imshow(
            cat_sent,
            text_auto=True,
            color_continuous_scale="RdYlGn",
            title="Category-Sentiment Heatmap"
        )
        fig_heatmap.update_layout(
            xaxis_title="Sentiment",
            yaxis_title="Category"
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)

        # Enhanced Trend Analysis (Phase 2)
        if pd.api.types.is_datetime64_any_dtype(df["Date"]):
            st.subheader("📈 Comfort Trend Over Time (Phase 2)")

            col1, col2 = st.columns(2)

            with col1:
                # Daily sentiment trend
                daily_sentiment = df.groupby(df["Date"].dt.date)["Sentiment_Score"].mean().reset_index()
                daily_sentiment.columns = ["Date", "Avg_Sentiment"]
                daily_sentiment["Comfort_Score"] = ((daily_sentiment["Avg_Sentiment"] + 1) / 2 * 10).round(1)

                fig_trend = px.line(
                    daily_sentiment,
                    x="Date",
                    y="Comfort_Score",
                    title="Daily Comfort Score Trend",
                    markers=True
                )
                fig_trend.update_layout(
                    yaxis_title="Comfort Score (0-10)",
                    yaxis_range=[0, 10]
                )
                fig_trend.add_hline(y=5, line_dash="dash", line_color="orange",
                                   annotation_text="Warning Threshold")
                st.plotly_chart(fig_trend, use_container_width=True)

            with col2:
                # Category trend over time
                daily_category = df.groupby([df["Date"].dt.date, "Category"]).size().reset_index(name="Count")
                daily_category.columns = ["Date", "Category", "Count"]

                fig_cat_trend = px.area(
                    daily_category,
                    x="Date",
                    y="Count",
                    color="Category",
                    title="Category Volume Over Time"
                )
                st.plotly_chart(fig_cat_trend, use_container_width=True)

            # Feedback volume over time
            st.subheader("Feedback Volume Trend")
            daily_volume = df.groupby(df["Date"].dt.date).agg({
                "Feedback": "count",
                "Sentiment_Label": lambda x: (x == "Negative").sum()
            }).reset_index()
            daily_volume.columns = ["Date", "Total", "Negative"]

            fig_volume = go.Figure()
            fig_volume.add_trace(go.Bar(x=daily_volume["Date"], y=daily_volume["Total"],
                                        name="Total Feedback", marker_color="#1E88E5"))
            fig_volume.add_trace(go.Bar(x=daily_volume["Date"], y=daily_volume["Negative"],
                                        name="Negative Feedback", marker_color="#EF5350"))
            fig_volume.update_layout(
                title="Daily Feedback Volume",
                xaxis_title="Date",
                yaxis_title="Count",
                barmode="overlay"
            )
            st.plotly_chart(fig_volume, use_container_width=True)

            # LLM Trend Insights (Phase 2)
            if st.session_state.llm_available and st.session_state.selected_model:
                provider = st.session_state.selected_provider
                model = st.session_state.selected_model

                st.subheader("🤖 AI Trend Insights")
                if st.button("Generate AI Trend Analysis", key="trend_analysis"):
                    with st.spinner(f"Analyzing with {provider.get_provider_name()}..."):
                        trend_insights = generate_llm_trend_insights(df, provider, model)
                        st.session_state['trend_insights'] = trend_insights

                if 'trend_insights' in st.session_state:
                    st.container(border=True).markdown(st.session_state["trend_insights"])

    with tab3:
        st.header("🔴 Critical Issues Analysis")

        critical_df = get_critical_feedback(df, top_n=10)
        zone_stats = calculate_zone_scores(df)

        if critical_df.empty:
            st.success("✅ No critical issues detected! All feedback is positive or neutral.")
        else:
            # LLM Root Cause Analysis (FR-05 Phase 2)
            st.subheader("🤖 AI Root Cause Analysis")

            if st.session_state.llm_available and st.session_state.selected_model:
                provider = st.session_state.selected_provider
                model = st.session_state.selected_model

                if st.button("Generate AI Root Cause Analysis", key="root_cause"):
                    with st.spinner(f"Analyzing with {provider.get_provider_name()}..."):
                        llm_analysis = generate_llm_root_cause_analysis(critical_df, provider, model)
                        st.session_state['llm_analysis'] = llm_analysis

                if 'llm_analysis' in st.session_state:
                    st.container(border=True).markdown(st.session_state["llm_analysis"])
            else:
                st.info("🤖 Enable an LLM provider for AI-powered root cause analysis. Using rule-based analysis.")
                summary = generate_rule_based_summary(critical_df)
                st.markdown(summary)

            st.markdown("---")

            # Rule-based summary (always shown)
            st.subheader("Statistical Analysis")
            summary = generate_rule_based_summary(critical_df)
            st.markdown(summary)

            st.markdown("---")

            # Critical feedback list
            st.subheader("Critical Feedback Items")
            for idx, row in critical_df.iterrows():
                with st.expander(f"🔴 {row['Zone']} | Score: {row['Sentiment_Score']:.2f} | {row['Category']}"):
                    st.write(f"**Date:** {row['Date']}")
                    st.write(f"**Feedback:** {row['Feedback']}")
                    st.write(f"**Sentiment Score:** {row['Sentiment_Score']:.3f}")

    with tab4:
        st.header("📋 Raw Data Table")

        # Filters
        col1, col2, col3 = st.columns(3)

        with col1:
            zone_filter = st.multiselect(
                "Filter by Zone",
                options=df["Zone"].unique(),
                default=[]
            )

        with col2:
            sentiment_filter = st.multiselect(
                "Filter by Sentiment",
                options=["Positive", "Neutral", "Negative"],
                default=[]
            )

        with col3:
            category_filter = st.multiselect(
                "Filter by Category",
                options=df["Category"].unique(),
                default=[]
            )

        # Apply filters
        filtered_df = df.copy()
        if zone_filter:
            filtered_df = filtered_df[filtered_df["Zone"].isin(zone_filter)]
        if sentiment_filter:
            filtered_df = filtered_df[filtered_df["Sentiment_Label"].isin(sentiment_filter)]
        if category_filter:
            filtered_df = filtered_df[filtered_df["Category"].isin(category_filter)]

        # Display table (FR-08)
        st.dataframe(
            filtered_df[["Date", "Zone", "Feedback", "Sentiment_Score", "Sentiment_Label", "Category"]],
            use_container_width=True,
            hide_index=True
        )

        st.write(f"Showing {len(filtered_df)} of {len(df)} records")

        # Export button (FR-09)
        st.markdown("---")
        st.subheader("Export Data")

        csv_export = filtered_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Processed CSV",
            data=csv_export,
            file_name=f"ecovoice_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

    with tab5:
        st.header("📄 Report Generation (Phase 2)")

        zone_stats = calculate_zone_scores(df)

        st.markdown("""
        Generate a comprehensive PDF report summarizing the analysis results.
        The report includes:
        - Building information and date range
        - Summary statistics
        - Zone comfort scores
        - Category breakdown
        - Top complaints
        - AI analysis (if available)
        - Recommendations
        """)

        col1, col2 = st.columns(2)

        with col1:
            report_building_name = st.text_input(
                "Building Name for Report",
                value=building_name,
                key="report_building_name"
            )

        with col2:
            include_ai = st.checkbox(
                "Include AI Analysis",
                value=True,
                help="Include LLM-generated root cause analysis in the report"
            )

        # Generate PDF Report (FR-10)
        if st.button("📄 Generate PDF Report", type="primary"):
            with st.spinner("Generating PDF report..."):
                # Get LLM analysis if available and requested
                llm_summary = None
                if include_ai and st.session_state.llm_available and st.session_state.selected_model:
                    provider = st.session_state.selected_provider
                    model = st.session_state.selected_model

                    critical_df_for_report = get_critical_feedback(df, top_n=10)
                    if not critical_df_for_report.empty:
                        llm_summary = generate_llm_root_cause_analysis(critical_df_for_report, provider, model)

                try:
                    pdf_bytes = generate_pdf_report(
                        df,
                        zone_stats,
                        report_building_name,
                        llm_summary
                    )

                    st.download_button(
                        label="📥 Download PDF Report",
                        data=pdf_bytes,
                        file_name=f"ecovoice_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf"
                    )
                    st.success("✅ PDF report generated successfully!")

                except ImportError as e:
                    st.error(f"❌ PDF generation requires reportlab. Install with: `pip install reportlab`\n\nDetails: {e}")
                except Exception as e:
                    import traceback
                    st.error(f"❌ Error generating PDF: {str(e)}")
                    st.code(traceback.format_exc())

        st.markdown("---")

        # Quick Export Options
        st.subheader("Quick Export")

        col1, col2, col3 = st.columns(3)

        with col1:
            # Export processed data
            csv_full = df.to_csv(index=False)
            st.download_button(
                label="📥 Full Processed CSV",
                data=csv_full,
                file_name=f"ecovoice_full_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )

        with col2:
            # Export zone summary
            zone_csv = zone_stats.to_csv(index=False)
            st.download_button(
                label="📥 Zone Summary CSV",
                data=zone_csv,
                file_name=f"ecovoice_zones_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )

        with col3:
            # Export critical issues only
            critical_csv = get_critical_feedback(df, top_n=50).to_csv(index=False)
            st.download_button(
                label="📥 Critical Issues CSV",
                data=critical_csv,
                file_name=f"ecovoice_critical_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )

    # Footer
    st.markdown("---")

    # AI status for footer
    if st.session_state.llm_available:
        ai_status = st.session_state.selected_provider.get_provider_name()
    else:
        ai_status = "Offline Mode"

    st.markdown(
        "<p style='text-align: center; color: #888;'>"
        "EcoVoice v2.0 (Phase 2) | Built with Streamlit | "
        f"AI: {ai_status} | "
        "© 2026 EcoVoice</p>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
