# 🏠 Real Estate Listing Agent

> Scrapes property listings, enriches with neighborhood intelligence, matches listings to buyer criteria with AI scoring, and generates compelling MLS-ready descriptions.

## What It Does
Provide buyer criteria. The agent finds matching properties, scores each one against the buyer's must-haves and deal-breakers, ranks them, and writes professional listing descriptions.

**Pipeline:** `Buyer Profile → Web Scrape Listings → Neighborhood Enrichment → AI Match Score → Rank → Generate Descriptions`

## Real-World Impact
- Saves agents 3–5 hours per buyer search
- Objective scoring removes guesswork from property matching
- Professional descriptions ready for MLS submission

## Tech Stack
- OpenAI GPT-4o | Serper API | Python

## Setup
```bash
pip install openai requests
export OPENAI_API_KEY=your_key
export SERPER_API_KEY=your_key
python agent.py
```

---
**Built by Philip** | AI Agents & Automation Specialist
