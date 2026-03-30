import json
from pathlib import Path

RAW = Path("data/raw")
errors = []


def check(condition, message):
    if not condition:
        errors.append(message)


print("Check if files exist")
required_files = ["attractions.json", "restaurants.json",
                  "guides.json", "templates.json"]
for fname in required_files:
    path = RAW / fname
    if not path.exists():
        errors.append(f"MISSING FILE: {fname}")
    else:
        print(f"  found: {fname}")

if errors:
    print("\nMissing files. run generate_data.py first:")
    for e in errors:
        print(f"  {e}")
    exit(1)


print("\nCheck attractions.json")
attractions = json.loads((RAW / "attractions.json").read_text(encoding="utf-8", errors="ignore"))

check(isinstance(attractions, list), "attractions.json should be a list")
check(len(attractions) >= 40,
      f"Expected 40+ attractions, got {len(attractions)}")

ATTRACTION_KEYS = ["id", "name", "category", "location", "description",
                   "opening_hours", "price_usd", "rating",
                   "best_seasons", "practical_tips"]
VALID_CATEGORIES = {"historical", "nature", "beach", "ski", "nightlife",
                    "museum", "religious", "winery"}
VALID_SEASONS = {"spring", "summer", "autumn", "winter", "year-round"}

for i, a in enumerate(attractions):
    for key in ATTRACTION_KEYS:
        check(key in a,
              f"Attraction #{i} ('{a.get('name', '?')}') missing key: '{key}'")
    if "category" in a:
        check(a["category"] in VALID_CATEGORIES,
              f"Attraction #{i} invalid category: '{a['category']}'")
    if "rating" in a:
        check(0 <= a["rating"] <= 5,
              f"Attraction #{i} rating out of range: {a['rating']}")
    if "best_seasons" in a:
        for s in a["best_seasons"]:
            check(s in VALID_SEASONS,
                  f"Attraction #{i} invalid season: '{s}'")

print(f"  {len(attractions)} attractions found")



print("\nCheck restaurants.json")
restaurants = json.loads((RAW / "restaurants.json").read_text(encoding="utf-8", errors="ignore"))

check(isinstance(restaurants, list), "restaurants.json should be a list")
check(len(restaurants) >= 35,
      f"Expected 35+ restaurants, got {len(restaurants)}")

RESTAURANT_KEYS = ["id", "name", "location", "cuisine", "price_range",
                   "rating", "dietary_options", "description", "must_try",
                   "group_size_max", "reservation_required"]
VALID_PRICE = {"budget", "mid-range", "upscale"}

for i, r in enumerate(restaurants):
    for key in RESTAURANT_KEYS:
        check(key in r,
              f"Restaurant #{i} ('{r.get('name', '?')}') missing key: '{key}'")
    if "price_range" in r:
        check(r["price_range"] in VALID_PRICE,
              f"Restaurant #{i} invalid price_range: '{r['price_range']}'")
    if "rating" in r:
        check(0 <= r["rating"] <= 5,
              f"Restaurant #{i} rating out of range: {r['rating']}")

print(f"  {len(restaurants)} restaurants found")



print("\nCheck guides.json")
guides = json.loads((RAW / "guides.json").read_text(encoding="utf-8", errors="ignore"))

check(isinstance(guides, dict), "guides.json should be an object")

GUIDE_KEYS = ["transportation", "safety", "currency", "sim_cards",
              "cultural_etiquette", "food_guide",
              "hiking_trails", "best_time_to_visit"]

for key in GUIDE_KEYS:
    check(key in guides,
          f"guides.json missing section: '{key}'")
    if key in guides:
        value = guides[key]
        # Handle both string sections and list sections (e.g. hiking_trails)
        if isinstance(value, list):
            check(len(value) > 0,
                  f"guides.json section '{key}' is empty")
        else:
            check(len(value) > 50,
                  f"guides.json section '{key}' seems too short")

print(f"  {len(guides)} guide sections found")


print("\nCheck templates.json")
templates = json.loads((RAW / "templates.json").read_text(encoding="utf-8", errors="ignore"))

check(isinstance(templates, list), "templates.json should be a list")
check(len(templates) == 4,
      f"Expected 4 templates, got {len(templates)}")

TEMPLATE_KEYS = ["id", "title", "duration_days", "type", "description", "days"]
DAY_KEYS = ["day", "theme", "morning", "afternoon", "evening"]

for i, t in enumerate(templates):
    for key in TEMPLATE_KEYS:
        check(key in t,
              f"Template #{i} ('{t.get('title', '?')}') missing key: '{key}'")
    if "days" in t:
        for j, d in enumerate(t["days"]):
            for key in DAY_KEYS:
                check(key in d,
                      f"Template #{i} day #{j} missing key: '{key}'")

print(f"  {len(templates)} templates found")


print("\n")
if errors:
    print(f"FAILED: {len(errors)} issue(s) found:\n")
    for e in errors:
        print(f"  x {e}")
    print("\nFix these before running embed_data.py")
else:
    print("ALL CHECKS PASSED: data is ready to embed into Qdrant")