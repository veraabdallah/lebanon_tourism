#mcp server tools for booking and transportation
#currently uses realistic stub data, in production these would call
# real APIs like Booking.com, Google Maps, and transport operators

from pydantic import BaseModel
from typing import Optional


#classes for requests
class HotelRequest(BaseModel):
    location: str
    check_in: str
    check_out: str
    budget_usd: Optional[int] = 100


class TaxiRequest(BaseModel):
    origin: str
    destination: str


class BusRequest(BaseModel):
    route: str


#stub data
def find_hotel(req: HotelRequest) -> dict:
    """
    Returns hotel options based on location and budget.
    Options are categorized into budget, mid-range, and upscale tiers.
    """
    budget = req.budget_usd

    hotels_by_location = {
        "beirut": [
            {
                "name": "Le Gray Beirut",
                "area": "Downtown Beirut",
                "price_per_night_usd": 280,
                "tier": "upscale",
                "rating": 4.8,
                "amenities": ["pool", "spa", "restaurant", "gym", "wifi"],
                "available": True
            },
            {
                "name": "Albergo Hotel",
                "area": "Achrafieh",
                "price_per_night_usd": 180,
                "tier": "mid-range",
                "rating": 4.5,
                "amenities": ["restaurant", "bar", "wifi", "rooftop"],
                "available": True
            },
            {
                "name": "Hotel Cavalier",
                "area": "Hamra",
                "price_per_night_usd": 95,
                "tier": "budget",
                "rating": 3.9,
                "amenities": ["wifi", "breakfast included"],
                "available": True
            },
            {
                "name": "The Smallville Hotel",
                "area": "Badaro",
                "price_per_night_usd": 150,
                "tier": "mid-range",
                "rating": 4.3,
                "amenities": ["pool", "restaurant", "wifi", "gym"],
                "available": True
            },
            {
                "name": "Saifi Suites",
                "area": "Saifi Village",
                "price_per_night_usd": 120,
                "tier": "mid-range",
                "rating": 4.1,
                "amenities": ["wifi", "kitchenette", "terrace"],
                "available": True
            }
        ],
        "byblos": [
            {
                "name": "Byblos Sur Mer",
                "area": "Byblos Port",
                "price_per_night_usd": 160,
                "tier": "upscale",
                "rating": 4.6,
                "amenities": ["pool", "sea view", "restaurant", "wifi"],
                "available": True
            },
            {
                "name": "Byblos Fishing Club",
                "area": "Old Souk",
                "price_per_night_usd": 90,
                "tier": "budget",
                "rating": 4.0,
                "amenities": ["wifi", "breakfast included"],
                "available": True
            }
        ],
        "jounieh": [
            {
                "name": "Golden Tulip Serenada",
                "area": "Jounieh Bay",
                "price_per_night_usd": 130,
                "tier": "mid-range",
                "rating": 4.2,
                "amenities": ["pool", "sea view", "restaurant", "wifi"],
                "available": True
            }
        ],
        "baalbek": [
            {
                "name": "Palmyra Hotel",
                "area": "Baalbek City Center",
                "price_per_night_usd": 80,
                "tier": "budget",
                "rating": 3.8,
                "amenities": ["wifi", "restaurant", "historic building"],
                "available": True
            }
        ],
        "batroun": [
            {
                "name": "Gefinor Rotana Batroun",
                "area": "Batroun Coast",
                "price_per_night_usd": 140,
                "tier": "mid-range",
                "rating": 4.3,
                "amenities": ["pool", "sea view", "restaurant", "wifi"],
                "available": True
            }
        ]
    }

    location_key = req.location.lower()
    matched_hotels = []
    for key, hotels in hotels_by_location.items():
        if key in location_key or location_key in key:
            matched_hotels = hotels
            break

    if not matched_hotels:
        matched_hotels = hotels_by_location["beirut"]

    affordable = [h for h in matched_hotels
                  if h["price_per_night_usd"] <= budget * 1.5]
    if not affordable:
        affordable = sorted(matched_hotels,
                            key=lambda x: x["price_per_night_usd"])[:2]

    affordable = sorted(affordable, key=lambda x: x["rating"], reverse=True)

    return {
        "location": req.location,
        "check_in": req.check_in,
        "check_out": req.check_out,
        "budget_per_night_usd": budget,
        "options": affordable,
        "note": "Prices are per night per room. Contact hotel directly to confirm availability."
    }


def estimate_taxi(req: TaxiRequest) -> dict:
    """
    Returns taxi and transport options between two points in Lebanon.
    Covers main tourist routes. Both Uber and Bolt operate in Lebanon.
    """
    routes = {
        ("beirut airport", "beirut"): {
            "distance_km": 9,
            "options": [
                {
                    "type": "Private taxi",
                    "estimated_price_usd": 25,
                    "duration_minutes": 20,
                    "notes": "Negotiate price before getting in. Fixed rate from airport."
                },
                {
                    "type": "Uber / Bolt app",
                    "estimated_price_usd": 18,
                    "duration_minutes": 22,
                    "notes": "More reliable pricing. Both Uber and Bolt available at airport."
                },
                {
                    "type": "Shared taxi (service)",
                    "estimated_price_usd": 3,
                    "duration_minutes": 35,
                    "notes": "Cheapest option. Goes to Cola transport hub."
                }
            ]
        },
        ("beirut", "byblos"): {
            "distance_km": 37,
            "options": [
                {
                    "type": "Private taxi",
                    "estimated_price_usd": 40,
                    "duration_minutes": 45,
                    "notes": "Direct and comfortable."
                },
                {
                    "type": "Shared taxi (service)",
                    "estimated_price_usd": 5,
                    "duration_minutes": 60,
                    "notes": "Take from Charles Helou station."
                },
                {
                    "type": "Bus (LCC)",
                    "estimated_price_usd": 2,
                    "duration_minutes": 75,
                    "notes": "Cheapest option. Limited schedule."
                }
            ]
        },
        ("beirut", "baalbek"): {
            "distance_km": 85,
            "options": [
                {
                    "type": "Private taxi",
                    "estimated_price_usd": 80,
                    "duration_minutes": 90,
                    "notes": "Most convenient for day trip."
                },
                {
                    "type": "Shared taxi (service)",
                    "estimated_price_usd": 8,
                    "duration_minutes": 120,
                    "notes": "From Cola transport hub. Changes in Chtaura."
                }
            ]
        },
        ("beirut", "sidon"): {
            "distance_km": 48,
            "options": [
                {
                    "type": "Private taxi",
                    "estimated_price_usd": 45,
                    "duration_minutes": 50,
                    "notes": "Direct route via coastal highway."
                },
                {
                    "type": "Shared taxi (service)",
                    "estimated_price_usd": 4,
                    "duration_minutes": 70,
                    "notes": "From Cola transport hub."
                }
            ]
        },
        ("beirut", "tyre"): {
            "distance_km": 83,
            "options": [
                {
                    "type": "Private taxi",
                    "estimated_price_usd": 70,
                    "duration_minutes": 75,
                    "notes": "Direct route via coastal highway. Negotiate price upfront."
                },
                {
                    "type": "Shared taxi (service)",
                    "estimated_price_usd": 6,
                    "duration_minutes": 100,
                    "notes": "From Cola intersection. May require change in Sidon."
                },
                {
                    "type": "Uber / Bolt app",
                    "estimated_price_usd": 55,
                    "duration_minutes": 75,
                    "notes": "Both Uber and Bolt operate in Lebanon for more reliable pricing."
                }
            ]
        },
        ("beirut", "tripoli"): {
            "distance_km": 85,
            "options": [
                {
                    "type": "Private taxi",
                    "estimated_price_usd": 75,
                    "duration_minutes": 90,
                    "notes": "Direct route via northern highway."
                },
                {
                    "type": "Shared taxi (service)",
                    "estimated_price_usd": 7,
                    "duration_minutes": 110,
                    "notes": "From Charles Helou station."
                },
                {
                    "type": "Bus (LCC)",
                    "estimated_price_usd": 3,
                    "duration_minutes": 120,
                    "notes": "From Charles Helou station. Most affordable option."
                }
            ]
        },
        ("beirut", "jounieh"): {
            "distance_km": 21,
            "options": [
                {
                    "type": "Private taxi",
                    "estimated_price_usd": 20,
                    "duration_minutes": 25,
                    "notes": "Quick drive north along coastal highway."
                },
                {
                    "type": "Uber / Bolt app",
                    "estimated_price_usd": 15,
                    "duration_minutes": 25,
                    "notes": "Both Uber and Bolt available in Beirut."
                },
                {
                    "type": "Bus (LCC)",
                    "estimated_price_usd": 1,
                    "duration_minutes": 40,
                    "notes": "Very frequent service from Charles Helou."
                }
            ]
        }
    }

    origin_lower = req.origin.lower()
    dest_lower = req.destination.lower()
    matched_route = None

    for (orig, dest), data in routes.items():
        if (orig in origin_lower or origin_lower in orig) and \
           (dest in dest_lower or dest_lower in dest):
            matched_route = data
            break
        if (orig in dest_lower or dest_lower in orig) and \
           (dest in origin_lower or origin_lower in dest):
            matched_route = data
            break

    if not matched_route:
        matched_route = {
            "distance_km": "varies",
            "options": [
                {
                    "type": "Private taxi",
                    "estimated_price_usd": 20,
                    "duration_minutes": 30,
                    "notes": "Always negotiate price before ride in Lebanon."
                },
                {
                    "type": "Uber / Bolt app",
                    "estimated_price_usd": 15,
                    "duration_minutes": 30,
                    "notes": "Both Uber and Bolt operate in Lebanon for transparent pricing."
                }
            ]
        }

    return {
        "origin": req.origin,
        "destination": req.destination,
        "distance_km": matched_route["distance_km"],
        "transport_options": matched_route["options"],
        "tip": "In Lebanon, always agree on price before entering a taxi. "
               "Uber and Bolt both operate in Lebanon and offer more reliable pricing."
    }


def get_bus_schedule(req: BusRequest) -> dict:
    """
    Returns bus schedule and pricing for Lebanese routes.
    Covers main intercity routes. For undefined routes, returns general guidance.
    """
    schedules = {
        "beirut to byblos": {
            "operator": "LCC (Lebanese Commuting Company)",
            "departures": ["06:30", "07:30", "08:30", "10:00",
                           "12:00", "14:00", "16:00", "18:00"],
            "ticket_price_usd": 2,
            "duration_minutes": 75,
            "departure_point": "Charles Helou Station, Beirut",
            "arrival_point": "Byblos Town Center",
            "notes": "Bus runs daily. More frequent on weekdays."
        },
        "beirut to sidon": {
            "operator": "Cola Transport Hub",
            "departures": ["06:00", "07:00", "08:00", "09:00",
                           "11:00", "13:00", "15:00", "17:00"],
            "ticket_price_usd": 3,
            "duration_minutes": 70,
            "departure_point": "Cola Intersection, Beirut",
            "arrival_point": "Sidon Bus Station",
            "notes": "Shared minibus service. Leaves when full."
        },
        "beirut to baalbek": {
            "operator": "Private minibus",
            "departures": ["07:00", "09:00", "13:00"],
            "ticket_price_usd": 8,
            "duration_minutes": 120,
            "departure_point": "Cola Intersection, Beirut",
            "arrival_point": "Baalbek Town Center",
            "notes": "Limited departures. Book early in peak season."
        },
        "beirut to tripoli": {
            "operator": "LCC (Lebanese Commuting Company)",
            "departures": ["06:00", "07:00", "08:30", "10:00",
                           "12:00", "14:00", "16:00", "18:00"],
            "ticket_price_usd": 3,
            "duration_minutes": 90,
            "departure_point": "Charles Helou Station, Beirut",
            "arrival_point": "Tripoli Bus Station",
            "notes": "Most frequent intercity route."
        },
        "beirut to jounieh": {
            "operator": "LCC (Lebanese Commuting Company)",
            "departures": ["06:00", "07:00", "08:00", "09:00", "10:00",
                           "12:00", "14:00", "16:00", "17:00", "18:00"],
            "ticket_price_usd": 1,
            "duration_minutes": 30,
            "departure_point": "Charles Helou Station, Beirut",
            "arrival_point": "Jounieh Town Center",
            "notes": "Very frequent. One of the busiest routes."
        },
        "beirut to tyre": {
            "operator": "Cola Transport Hub",
            "departures": ["07:00", "09:00", "11:00", "13:00", "15:00"],
            "ticket_price_usd": 4,
            "duration_minutes": 100,
            "departure_point": "Cola Intersection, Beirut",
            "arrival_point": "Tyre City Center",
            "notes": "May require change in Sidon. Check locally for latest schedule."
        },
        "jounieh to tripoli": {
            "operator": "LCC (Lebanese Commuting Company)",
            "departures": ["06:30", "08:00", "10:00",
                           "12:00", "14:00", "16:00", "18:00"],
            "ticket_price_usd": 2,
            "duration_minutes": 60,
            "departure_point": "Jounieh Town Center",
            "arrival_point": "Tripoli Bus Station",
            "notes": "Change at Charles Helou Station in Beirut if direct not available."
        },
        "byblos to beirut": {
            "operator": "LCC (Lebanese Commuting Company)",
            "departures": ["07:00", "08:00", "09:30", "11:00",
                           "13:00", "15:00", "17:00", "19:00"],
            "ticket_price_usd": 2,
            "duration_minutes": 75,
            "departure_point": "Byblos Town Center",
            "arrival_point": "Charles Helou Station, Beirut",
            "notes": "Return route from Byblos to Beirut."
        }
    }

    route_lower = req.route.lower()
    matched = None

    for route_key, data in schedules.items():
        if route_key in route_lower or route_lower in route_key:
            matched = data
            break
        parts = route_key.split(" to ")
        if len(parts) == 2:
            if parts[0] in route_lower and parts[1] in route_lower:
                matched = data
                break

    if not matched:
        return {
            "route": req.route,
            "operator": "Route not in database",
            "departures": [],
            "ticket_price_usd": None,
            "duration_minutes": None,
            "departure_point": "Check locally at Cola intersection or Charles Helou Station",
            "arrival_point": "Destination city center",
            "notes": (
                "This specific route is not in our database. "
                "In Lebanon, most intercity buses depart from Cola intersection "
                "or Charles Helou Station in Beirut. Ask locally for schedules "
                "as they change frequently. Ticket prices are typically $1-8 USD "
                "depending on distance."
            )
        }

    return {
        "route": req.route,
        "operator": matched["operator"],
        "departures": matched["departures"],
        "ticket_price_usd": matched["ticket_price_usd"],
        "duration_minutes": matched["duration_minutes"],
        "departure_point": matched["departure_point"],
        "arrival_point": matched["arrival_point"],
        "notes": matched["notes"]
    }