from openai import OpenAI
import json, os, time
from pathlib import Path

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)


def ask(prompt: str) -> dict | list:
    """Call GPT and return parsed JSON. Retries once on failure."""
    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Return ONLY valid JSON. "
                            "No explanation, no markdown, no backticks. "
                            "Just the raw JSON object or array."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7
            )
            raw = response.choices[0].message.content.strip()
            return json.loads(raw)
        except json.JSONDecodeError as e:
            if attempt == 0:
                print(f"  JSON parse error, retrying ({e})")
                time.sleep(2)
            else:
                raise


#attractions
print("attractions first batch")
attractions_1 = ask("""
Generate a JSON array of 30 Lebanese tourist attractions.
Each object must have these exact keys:
  id (string slug like "jeita-grotto"),
  name (string),
  category (one of: historical, nature, beach, ski, nightlife, museum, religious, winery),
  location (string, e.g. "Keserwan, Mount Lebanon"),
  description (2-3 sentences),
  opening_hours (string, e.g. "9am-5pm daily, closed Monday"),
  price_usd (number, 0 if free),
  rating (float 1-5),
  best_seasons (array of strings from: spring, summer, autumn, winter),
  practical_tips (string, 1 sentence of advice)

Cover these areas: Beirut, Byblos, Baalbek, Sidon, Tyre, Jounieh.
Include historical sites, museums, religious sites, and nightlife.
Make the data realistic and accurate for Lebanon.
""")
print(f"done: {len(attractions_1)} attractions in batch 1")
time.sleep(1)

print("attractions second batch")
attractions_2 = ask("""
Generate a JSON array of 30 Lebanese tourist attractions.
Each object must have these exact keys:
  id (string slug like "cedars-forest"),
  name (string),
  category (one of: historical, nature, beach, ski, nightlife, museum, religious, winery),
  location (string, e.g. "Bcharre, North Lebanon"),
  description (2-3 sentences),
  opening_hours (string, e.g. "9am-5pm daily, closed Monday"),
  price_usd (number, 0 if free),
  rating (float 1-5),
  best_seasons (array of strings from: spring, summer, autumn, winter),
  practical_tips (string, 1 sentence of advice)

Cover these areas: Ehden, Faraya, Bcharre, Chouf, Bekaa valley, Batroun.
Include nature spots, ski resorts, wineries, beaches, and hiking areas.
Make the data realistic and accurate for Lebanon.
Do NOT repeat any attractions from Beirut, Byblos, Baalbek, Sidon, Tyre, or Jounieh.
""")
print(f"done: {len(attractions_2)} attractions in batch 2")

attractions = attractions_1 + attractions_2
(OUT / "attractions.json").write_text(
    json.dumps(attractions, indent=2, ensure_ascii=False)
)
print(f"total: {len(attractions)} attractions saved")
time.sleep(1)


#resto
print("restaurants first batch")
restaurants_1 = ask("""
Generate a JSON array of 25 Lebanese restaurants.
Each object must have these exact keys:
  id (string slug),
  name (string),
  location (string, neighborhood and city),
  cuisine (one of: lebanese-traditional, seafood, mezze, grill, fusion, fast-food, vegetarian, international),
  price_range (one of: budget, mid-range, upscale),
  rating (float 1-5),
  dietary_options (array, values from: vegetarian, vegan, gluten-free, halal),
  description (2 sentences),
  must_try (string, one dish name),
  group_size_max (integer),
  reservation_required (boolean)

Cover: Beirut areas: Gemmayzeh, Mar Mikhael, Hamra, Achrafieh.
Include a mix of budget, mid-range and upscale options.
Include famous real restaurants where possible.
""")
print(f"done: {len(restaurants_1)} restaurants in batch 1")
time.sleep(1)

print("restaurants second batch")
restaurants_2 = ask("""
Generate a JSON array of 25 Lebanese restaurants.
Each object must have these exact keys:
  id (string slug),
  name (string),
  location (string, neighborhood and city),
  cuisine (one of: lebanese-traditional, seafood, mezze, grill, fusion, fast-food, vegetarian, international),
  price_range (one of: budget, mid-range, upscale),
  rating (float 1-5),
  dietary_options (array, values from: vegetarian, vegan, gluten-free, halal),
  description (2 sentences),
  must_try (string, one dish name),
  group_size_max (integer),
  reservation_required (boolean)

Cover: Beirut Downtown, Jounieh, Byblos, Batroun, Bekaa valley.
Include a mix of budget, mid-range and upscale options.
Do NOT repeat any restaurants from Gemmayzeh, Mar Mikhael, Hamra, or Achrafieh.
""")
print(f"done: {len(restaurants_2)} restaurants in batch 2")

restaurants = restaurants_1 + restaurants_2
(OUT / "restaurants.json").write_text(
    json.dumps(restaurants, indent=2, ensure_ascii=False)
)
print(f"total: {len(restaurants)} restaurants saved")
time.sleep(1)


#travel guides
print("travel guides")
guides = ask("""
Generate a JSON object with these exact top-level keys,
each containing a detailed guide string:
  transportation: how to get around Lebanon (taxis, buses, rental cars, ride apps),
  safety: current safety tips, areas to be aware of, general advice,
  currency: Lebanese pound situation, USD usage, ATMs, tipping norms,
  sim_cards: which carriers, where to buy, data plans,
  cultural_etiquette: dress codes, religious sites, greetings, photography rules,
  food_guide: must-try dishes, street food, food allergies awareness,
  hiking_trails: top 5 trails with difficulty and location,
  best_time_to_visit: seasonal breakdown for different traveler types

Each value should be 3-5 sentences of practical, accurate advice.
""")
(OUT / "guides.json").write_text(
    json.dumps(guides, indent=2, ensure_ascii=False)
)
print(f"done: {len(guides)} guide sections saved")
time.sleep(1)



print("itinerary templates")
templates = ask("""
Generate a JSON array of 4 itinerary templates for Lebanon.
Each object must have:
  id (string slug),
  title (string, e.g. "3 Days in Beirut"),
  duration_days (integer),
  type (one of: city, country-wide, wine, adventure),
  description (1 sentence summary),
  days (array of day objects, each with:
    day (integer),
    theme (string, e.g. "History and architecture"),
    morning (string, activity description),
    afternoon (string, activity description),
    evening (string, activity description)
  )

The 4 templates must be:
1. "3 Days in Beirut" - city focus
2. "1 Week All-Lebanon" - full country tour
3. "Wine Country Weekend" - Bekaa valley wineries
4. "Adventure Trip" - hiking, skiing, outdoor

Make them realistic and practical for actual tourists.
""")
(OUT / "templates.json").write_text(
    json.dumps(templates, indent=2, ensure_ascii=False)
)
print(f"done: {len(templates)} templates saved")


print("\nAll data generated successfully in data/raw/")
print("Files created:")
for f in OUT.iterdir():
    size = f.stat().st_size
    print(f"  {f.name} ({size:,} bytes)")