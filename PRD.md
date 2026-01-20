# Product Requirements Document (PRD)

**Product Name:** EcoVoice (AI-Driven Post-Occupancy Evaluation)
**Version:** 2.0 (Phase 2)
**Status:** In Development
**Owner:** [Your Name]
**Date:** January 20, 2026

---

## 1. Problem Statement

**The "Silent Building" Problem:**
Facility Managers (FMs) rely on annual surveys to measure tenant comfort, resulting in a **6-12 month lag** between a problem occurring and it being fixed. Meanwhile, valuable day-to-day feedback (emails, tickets, Slack messages) is ignored because it is unstructured text.

* **Consequence:** High tenant churn, energy waste (over-cooling empty rooms), and reactive rather than predictive maintenance.

## 2. Product Vision

To transform buildings from passive structures into responsive assets by using AI to listen to the "Voice of the Occupant" in real-time.

* **Strategic Alignment:** Supports the "User-Centric Building" model (Rampini et al., 2022) by linking occupant comfort directly to building performance data.

## 3. Target Audience

* **Primary User:** Facility Managers (FMs) responsible for maintenance and tenant satisfaction.
* **Secondary User:** Sustainability Leads looking to correlate comfort complaints (e.g., "It's freezing") with energy waste.

## 4. Key Objectives (OKRs)

* **Objective 1:** Drastically reduce the "Time to Insight."
* *Key Result:* Process 100+ raw feedback items into actionable charts in < 5 seconds.


* **Objective 2:** Quantify qualitative data.
* *Key Result:* Assign a numerical "Comfort Score" (0-10) to every zone in the building.


* **Objective 3:** Demonstrate AI utility.
* *Key Result:* The LLM summarizer successfully identifies the top 3 root causes of complaints without human intervention.



---

## 5. Technical Architecture & User Flow

To help engineering and stakeholders understand the system, we visualize the data pipeline.

### 5.1 Open Source Tech Stack

EcoVoice is built entirely on **open-source technologies** that can run locally without paid services:

| Layer | Technology | License | Notes |
| --- | --- | --- | --- |
| **Frontend/UI** | Streamlit | Apache 2.0 | Python-native dashboard framework |
| **Backend** | Python 3.10+ | PSF | Core runtime |
| **NLP - Sentiment** | TextBlob / VADER | MIT | Lightweight, no GPU required |
| **NLP - Categorization** | spaCy | MIT | Rule-based + ML classification |
| **LLM (Local)** | Ollama + Llama 3 / Mistral | Various OSS | Runs 100% locally, no API costs |
| **Data Processing** | Pandas | BSD | CSV manipulation |
| **Visualization** | Plotly / Altair | MIT | Interactive charts |
| **Database (optional)** | SQLite / DuckDB | Public Domain | Zero-config local storage |

**Local LLM Options (No API Costs):**
* **Ollama** - Simple CLI to run Llama 3, Mistral, Phi-3 locally
* **LM Studio** - GUI for running local models
* **llama.cpp** - CPU-optimized inference (works without GPU)

### 5.2 The User Journey

1. **Ingest:** FM uploads a raw CSV dump of helpdesk tickets or survey comments.
2. **Process:** The app uses NLP (TextBlob/VADER) to assign sentiment scores and tag categories (Thermal, Acoustic, etc.).
3. **Analyze:** The app filters for "Critical" (Negative) feedback.
4. **Reason:** The local LLM (Ollama) reads the critical feedback and generates a 1-sentence "Root Cause" summary.
5. **Act:** FM views the "Red Zones" on the dashboard and deploys a technician.

---

## 6. Functional Requirements (MVP Features)

### 6.1 Data Ingestion Module

| ID | Feature | Description | Priority |
| --- | --- | --- | --- |
| **FR-01** | **CSV Upload** | User must be able to upload a `.csv` file containing at least `Date`, `Zone`, and `Feedback` columns. | **P0 (Critical)** |
| **FR-02** | **Error Handling** | System must alert the user if the CSV format is incorrect. | P1 |

### 6.2 The "AI Brain" (NLP Engine)

| ID | Feature | Description | Priority |
| --- | --- | --- | --- |
| **FR-03** | **Sentiment Scoring** | System assigns a polarity score (-1.0 to +1.0) to every row. | **P0** |
| **FR-04** | **Auto-Categorization** | System classifies text into predefined buckets: `Thermal`, `Acoustic`, `Lighting`, `General`. | **P0** |
| **FR-05** | **LLM Summarization** | System sends top 5 negative comments to a local LLM (Ollama/Llama 3) and displays a generated summary. No external API required. | **P1 (Enhancement)** |

### 6.3 Dashboard & Visualization

| ID | Feature | Description | Priority |
| --- | --- | --- | --- |
| **FR-06** | **Zone Heatmap** | A bar chart or histogram showing Average Sentiment per Zone. | **P0** |
| **FR-07** | **Critical Alert Counter** | A KPI card displaying the count of "Negative" feedback items. | P1 |
| **FR-08** | **Raw Data Table** | Sortable/filterable table with columns: Date, Zone, Feedback, Sentiment Score, Label | P1 |

### 6.4 Reporting & Export
| ID | Feature | Description | Priority |
| --- | --- | --- | --- |
| **FR-09** | **Export Processed Data** | User can download the processed data (with sentiment and category columns) as a new CSV. | P2 |
| **FR-10** | **Summary Report** | Generate a PDF report summarizing key insights (top issues, zones, sentiment trends). | P2 |

**PDF Report Template:**
```
╔═══════════════════════════════════════════════════╗
║        EcoVoice Comfort Analysis Report           ║
║        Generated: Jan 20, 2026                    ║
╠═══════════════════════════════════════════════════╣
║  Building: [User Input]                           ║
║  Date Range: Jan 1 - Jan 18, 2026                 ║
║                                                   ║
║  📈 Summary:                                      ║
║  • Total Feedback: 847 items                      ║
║  • Negative: 127 (15%)                            ║
║  • Zones with issues: 3A, 2B                      ║
║                                                   ║
║  [Zone Heatmap Chart Image]                       ║
║                                                   ║
║  🔴 Top Complaints:                               ║
║  1. "Freezing in Zone 3A afternoons" (18 reports) ║
║  2. "Too bright - need blinds in 2B" (12 reports) ║
║                                                   ║
║  💡 Recommendation:                               ║
║  Investigate HVAC schedule for Zone 3A            ║
╚═══════════════════════════════════════════════════╝
```

---

## 7. Non-Functional Requirements

* **Performance:** Dashboard must load within 3 seconds for datasets under 1,000 rows.
* **Privacy:** No PII (Personally Identifiable Information) retention. The app processes text but does not store tenant names permanently.
* **Usability:** "One-Click" interface. No coding knowledge required for the Facility Manager.

---

## 8. MVP Roadmap (Phasing)

**Phase 1: The "MVP" (Current Build)**

* Simple Sentiment Analysis (Positive/Negative).
* Static CSV upload.
* Basic Category Keyword matching.

**Phase 2: The "Smart" Version (Enhancement 1)**

* Local LLM Integration for Root Cause Analysis (Ollama).
* Trend Analysis (Comfort vs. Time).

**Phase 3: The "Pro" Version (Future)**

* Integration with Live APIs (ServiceNow, Jira).
* Spatial Mapping (Floor plan overlays).
* Multilingual support (using multilingual local models like mBERT).

---

## 9. Success Metrics (KPIs)

* **Technical Success:** 95% of uploaded valid CSVs are processed without error.
* **User Success:** The "LLM Summary" accurately reflects the content of the raw rows (verified by human spot-check).

---

## 10. MVP Deployment Strategy

For early feedback and demos, EcoVoice MVP will be deployed using **free-tier cloud services**:

### 10.1 Recommended Deployment Options

| Platform | Cost | Pros | Cons | Best For |
| --- | --- | --- | --- | --- |
| **Streamlit Community Cloud** | Free | One-click deploy from GitHub; SSL included; Auto-sleep | 1GB RAM limit; Public repos only | Quick demos, early feedback |
| **Hugging Face Spaces** | Free | Generous resources; GPU available; Great for AI apps | Slower cold starts | LLM-heavy demos |
| **Railway** | Free tier ($5 credit/month) | Easy Docker deploy; Persistent storage | Limited free hours | Small team testing |
| **Render** | Free tier | Auto-deploy from Git; Good docs | Spins down after inactivity | Persistent demos |
| **Vercel + FastAPI** | Free tier | Fast edge deployment | More setup for Python | API-first approach |

### 10.2 Recommended MVP Stack for Deployment

```
┌─────────────────────────────────────────────────────┐
│                DEPLOYMENT ARCHITECTURE              │
├─────────────────────────────────────────────────────┤
│  GitHub Repo ──► Streamlit Community Cloud (Free)   │
│                                                     │
│  • Streamlit app (UI + Logic)                       │
│  • TextBlob/VADER (Sentiment - no GPU needed)       │
│  • Keyword-based categorization (Phase 1)           │
│  • CSV processing with Pandas                       │
│                                                     │
│  Note: For LLM features, use Hugging Face           │
│  Inference API free tier OR deploy to HF Spaces    │
│  with Ollama/Transformers                           │
└─────────────────────────────────────────────────────┘
```

### 10.3 Deployment Checklist

- [ ] Create `requirements.txt` with pinned versions
- [ ] Add `.streamlit/config.toml` for theme/settings
- [ ] Include sample CSV for instant demo
- [ ] Set up GitHub repo (public for free hosting)
- [ ] Configure secrets via platform's environment variables
- [ ] Add "Try Demo" button with pre-loaded sample data
- [ ] Create shareable link for user feedback collection

### 10.4 Early Feedback Collection

| Method | Tool (Free) | Purpose |
| --- | --- | --- |
| **In-App Feedback** | Streamlit `st.feedback()` widget | Quick reactions |
| **Bug Reports** | GitHub Issues | Technical issues |
| **User Interviews** | Calendly free tier | Qualitative feedback |
| **Usage Analytics** | Plausible (self-hosted) or simple logging | Feature usage patterns |
| **Survey** | Google Forms / Tally.so | Structured feedback |

---

## 11. Competitive Landscape

### 11.1 Market Overview

The Post-Occupancy Evaluation (POE) and Building Performance market is fragmented, with solutions ranging from traditional survey tools to integrated smart building platforms.

### 11.2 Direct Competitors

| Competitor | Description | Strengths | Weaknesses |
| --- | --- | --- | --- |
| **Leesman** | Enterprise workplace experience surveys | Strong benchmarking database; Fortune 500 clients | Annual surveys only; no real-time feedback; expensive |
| **Measurabl** | ESG & sustainability reporting platform | Comprehensive ESG metrics; investor-grade reports | Limited occupant feedback; compliance-focused, not comfort-focused |
| **Comfy (Siemens)** | Workplace experience app | Real-time comfort requests; BMS integration | Requires significant hardware investment; enterprise pricing |
| **VergeSense** | Occupancy sensing platform | AI-powered spatial analytics; real-time occupancy | Hardware-dependent; no NLP for qualitative feedback |
| **Qualtrics (XM)** | Experience management platform | Powerful survey builder; advanced analytics | Generic platform (not FM-specific); steep learning curve |

### 11.3 Indirect Competitors

| Competitor | Overlap | Differentiation from EcoVoice |
| --- | --- | --- |
| **ServiceNow FM** | Ticket management | No AI sentiment analysis; manual categorization |
| **Planon** | IWMS platform | Broad scope but lacks NLP-driven insights |
| **SpaceIQ** | Space management | Focuses on utilization, not occupant sentiment |
| **SurveyMonkey** | Generic surveys | No building-specific categorization or BMS context |

### 11.4 Competitive Positioning

```
                    High Cost
                        │
         Comfy          │         Leesman
     (Hardware+SW)      │      (Consulting)
                        │
    ────────────────────┼────────────────────
                        │
      VergeSense        │       ★ EcoVoice
     (Sensors)          │    (AI-First, Lean)
                        │
                    Low Cost
       
       Hardware-Based ◄──────► Software-Only
```

**EcoVoice's Unique Value Proposition:**
* **AI-Native:** Purpose-built NLP for facility feedback (not retrofitted survey tools)
* **Zero Hardware:** Pure SaaS with no sensor deployment required
* **Speed to Value:** Instant insights vs. 6-12 month survey cycles
* **Affordable Entry:** Accessible to mid-market FMs, not just enterprise

### 11.5 Competitive Moats

| Moat Type | Strategy |
| --- | --- |
| **Data Network Effects** | As more FMs use EcoVoice, the categorization model improves |
| **Integration Lock-in** | Phase 3 API integrations create switching costs |
| **Domain Expertise** | FM-specific prompt engineering for LLM accuracy |

---

## 12. Monetization Strategy

### 12.1 Business Model: SaaS Subscription

EcoVoice will operate as a **B2B SaaS** product with tiered subscription pricing.

### 12.2 Pricing Tiers

| Tier | Price | Target User | Features Included |
| --- | --- | --- | --- |
| **Free (Pilot)** | $0/month | Individual FMs, Small Buildings | 500 feedback rows/month; Basic sentiment; 1 user; Community support |
| **Starter** | $149/month | SMB (1-5 buildings) | 5,000 rows/month; Full NLP categorization; 3 users; Email support |
| **Professional** | $499/month | Mid-Market (5-20 buildings) | 25,000 rows/month; LLM summaries; Trend analysis; 10 users; Priority support |
| **Enterprise** | Custom | Large Portfolios (20+ buildings) | Unlimited rows; API integrations; SSO; Dedicated CSM; SLA guarantees |

### 12.3 Pricing Rationale

* **Value Metric:** "Feedback rows processed" aligns cost with usage and scales naturally with building size
* **Free Tier:** Enables product-led growth (PLG) and reduces sales friction
* **3-5x Jump Between Tiers:** Standard SaaS multiplier encouraging upgrades as portfolios grow

### 12.4 Revenue Projections (Year 1-3)

| Year | Free Users | Paid Users | ARR (Annual Recurring Revenue) |
| --- | --- | --- | --- |
| **Year 1** | 200 | 30 | $80,000 |
| **Year 2** | 800 | 150 | $450,000 |
| **Year 3** | 2,000 | 500 | $1,800,000 |

*Assumptions: 15% free-to-paid conversion; 70% Starter, 25% Professional, 5% Enterprise mix*

### 12.5 Additional Revenue Streams

| Stream | Description | Timeline |
| --- | --- | --- |
| **Onboarding Services** | White-glove CSV migration & dashboard setup ($500-2,000 one-time) | Phase 2 |
| **Custom Integrations** | Bespoke API connections to legacy BMS/CMMS ($5,000-15,000) | Phase 3 |
| **Benchmarking Reports** | Anonymized cross-portfolio comfort benchmarks ($1,000/report) | Phase 3 |
| **Partner Referrals** | Revenue share with BMS vendors who recommend EcoVoice | Phase 3 |

### 12.6 Go-to-Market Strategy

| Channel | Approach | CAC Target |
| --- | --- | --- |
| **Product-Led Growth** | Free tier → Self-serve upgrade; In-app prompts | < $50 |
| **Content Marketing** | SEO blog on FM pain points; LinkedIn thought leadership | < $100 |
| **Industry Events** | IFMA, CoreNet conferences; Demo booths | < $500 |
| **Channel Partners** | Reseller agreements with CMMS vendors (Archibus, FM:Systems) | Revenue share |

### 12.7 Unit Economics (Target)

| Metric | Target | Industry Benchmark |
| --- | --- | --- |
| **LTV (Lifetime Value)** | $5,000+ | — |
| **CAC (Customer Acquisition Cost)** | < $500 | — |
| **LTV:CAC Ratio** | > 10:1 | 3:1 is healthy |
| **Gross Margin** | 80%+ | 70-85% for SaaS |
| **Net Revenue Retention** | 110%+ | 100%+ is good |

---

## 13. Risks & Mitigations

| Risk | Mitigation Strategy |
| --- | --- |
| **Data Quality Issues** | Implement robust error handling and user guidance for CSV uploads. |
| **LLM Misinterpretation** | Regularly update and fine-tune the LLM prompts based on user feedback. |
| **User Adoption** | Provide onboarding tutorials and in-app guidance to ease the learning curve. |
| **Competitive Response** | Move fast on Phase 2/3 features; build integration moats before incumbents react. |
| **Pricing Sensitivity** | A/B test price points; offer annual discounts (20%) to improve cash flow. |
| **Churn Risk** | Implement health scoring; proactive outreach when usage drops. |
| **Local LLM Performance** | Test multiple models (Llama 3 8B, Mistral 7B, Phi-3); fall back to cloud API if needed. |
| **Free Tier Hosting Limits** | Monitor usage; upgrade to paid tier if demo traffic exceeds limits. |

---
