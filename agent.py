"""
Real Estate Listing Agent
==========================
Scrapes property listings, enriches with neighborhood data,
matches listings to buyer criteria, and generates compelling
listing descriptions for agents and buyers.

Real-world use: Real estate agents, property platforms, buyers.
"""

import os, json
from dataclasses import dataclass, field
from typing import Optional
from openai import OpenAI
import requests

client     = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
SERPER_KEY = os.getenv("SERPER_API_KEY")


@dataclass
class BuyerProfile:
    name: str
    budget_max: float
    bedrooms_min: int
    location_preferences: list[str]
    must_haves: list[str]       # e.g. ["garage", "backyard", "home office"]
    nice_to_haves: list[str]
    deal_breakers: list[str]    # e.g. ["flood zone", "busy street", "no parking"]
    purpose: str = "primary_residence"  # primary_residence / investment / vacation


@dataclass
class Listing:
    id: str
    address: str
    price: float
    bedrooms: int
    bathrooms: float
    sqft: int
    features: list[str] = field(default_factory=list)
    description: Optional[str] = None
    days_on_market: int = 0

    # Enriched fields
    neighborhood_score: Optional[int] = None
    match_score: Optional[int] = None
    match_notes: Optional[str] = None
    generated_description: Optional[str] = None
    investment_analysis: Optional[str] = None


def search_listings(location: str, max_price: float, bedrooms: int) -> list[dict]:
    """Search for real listings via Serper (Zillow/Realtor.com results)."""
    query = f"homes for sale {location} {bedrooms} bedroom under ${int(max_price):,} site:zillow.com OR site:realtor.com"
    r = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": SERPER_KEY, "Content-Type": "application/json"},
        json={"q": query, "num": 8},
    )
    if r.ok:
        return r.json().get("organic", [])
    return []


def enrich_neighborhood(address: str) -> dict:
    """Get neighborhood intelligence: schools, crime, walkability, etc."""
    queries = [
        f"{address} neighborhood safety walkability",
        f"{address} school ratings nearby",
        f"{address} amenities restaurants cafes parks",
    ]
    snippets = []
    for q in queries:
        r = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": SERPER_KEY, "Content-Type": "application/json"},
            json={"q": q, "num": 3},
        )
        if r.ok:
            snippets.extend([i.get("snippet", "") for i in r.json().get("organic", [])[:2]])

    prompt = f"""
Analyze neighborhood quality for: {address}

Research snippets:
{" | ".join(snippets[:6])}

Return JSON:
{{
  "neighborhood_score": 1-100,
  "strengths": ["strength1", "strength2"],
  "concerns": ["concern1"],
  "walkability": "low/medium/high",
  "school_quality": "low/medium/high/unknown",
  "summary": "2-sentence neighborhood overview"
}}
"""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        max_tokens=300,
    )
    return json.loads(response.choices[0].message.content)


def match_listing_to_buyer(listing: Listing, buyer: BuyerProfile) -> Listing:
    """Score how well a listing matches the buyer's criteria."""
    prompt = f"""
Score how well this property matches the buyer's criteria.

BUYER PROFILE:
Budget max: ${buyer.budget_max:,.0f}
Bedrooms min: {buyer.bedrooms_min}
Locations: {buyer.location_preferences}
Must haves: {buyer.must_haves}
Deal breakers: {buyer.deal_breakers}
Purpose: {buyer.purpose}

LISTING:
Address: {listing.address}
Price: ${listing.price:,.0f}
Bedrooms: {listing.bedrooms} | Bathrooms: {listing.bathrooms}
Sqft: {listing.sqft}
Features: {listing.features}
Description: {listing.description or 'Not provided'}

Return JSON:
{{
  "match_score": 0-100,
  "verdict": "strong_match/good_match/partial_match/poor_match",
  "met_criteria": ["criterion met"],
  "missing_criteria": ["criterion not met"],
  "deal_breakers_found": ["any deal breakers"],
  "notes": "2-sentence summary for the buyer agent"
}}
"""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        max_tokens=400,
    )
    data = json.loads(response.choices[0].message.content)
    listing.match_score = data.get("match_score", 0)
    listing.match_notes = data.get("notes", "")
    return listing


def generate_listing_description(listing: Listing) -> str:
    """Write a compelling, MLS-ready property description."""
    prompt = f"""
Write a compelling real estate listing description.

Property: {listing.bedrooms}BR/{listing.bathrooms}BA | {listing.sqft} sqft
Address: {listing.address}
Price: ${listing.price:,.0f}
Features: {', '.join(listing.features)}
Days on market: {listing.days_on_market}

Write 150-200 words. Lead with the lifestyle, not the specs.
Make buyers feel what it's like to LIVE there.
End with a subtle urgency element.
Professional real estate tone.
"""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=350,
    )
    return response.choices[0].message.content


SAMPLE_LISTINGS = [
    Listing("LST-001", "142 Maple Ave, Austin TX 78701", 485000, 3, 2.0, 1850,
            ["hardwood floors", "updated kitchen", "backyard", "2-car garage", "home office"], days_on_market=12),
    Listing("LST-002", "89 Oak Street, Austin TX 78702",  520000, 4, 2.5, 2100,
            ["pool", "new roof", "open floor plan", "master suite"], days_on_market=3),
    Listing("LST-003", "33 Pine Road, Austin TX 78703",   395000, 2, 1.0, 1100,
            ["updated bathrooms", "pet friendly", "condo", "gym access"], days_on_market=45),
]

SAMPLE_BUYER = BuyerProfile(
    name="David & Lisa Chen",
    budget_max=510000,
    bedrooms_min=3,
    location_preferences=["Austin TX", "78701", "78702"],
    must_haves=["garage", "backyard or outdoor space", "home office or extra room"],
    nice_to_haves=["pool", "new kitchen", "open floor plan"],
    deal_breakers=["HOA over $300/mo", "condo"],
    purpose="primary_residence",
)


if __name__ == "__main__":
    print("\n🏠 REAL ESTATE LISTING AGENT")
    print("=" * 50)
    print(f"Finding matches for: {SAMPLE_BUYER.name}")
    print(f"Budget: ${SAMPLE_BUYER.budget_max:,.0f} | Min beds: {SAMPLE_BUYER.bedrooms_min}\n")

    results = []
    for listing in SAMPLE_LISTINGS:
        print(f"  Analyzing: {listing.address}")
        listing = match_listing_to_buyer(listing, SAMPLE_BUYER)
        listing.generated_description = generate_listing_description(listing)
        results.append(listing)

    results.sort(key=lambda x: x.match_score or 0, reverse=True)

    print("\n📊 MATCHES RANKED:")
    for listing in results:
        verdict = "✅" if listing.match_score >= 70 else "⚠️" if listing.match_score >= 50 else "❌"
        print(f"\n  {verdict} [{listing.match_score}/100] {listing.address}")
        print(f"       ${listing.price:,.0f} | {listing.bedrooms}BR {listing.bathrooms}BA | {listing.sqft} sqft")
        print(f"       {listing.match_notes}")

    print(f"\n🏆 TOP PICK: {results[0].address}")
    print(f"\nGenerated Description:\n{results[0].generated_description}")
