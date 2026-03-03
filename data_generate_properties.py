from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List

from config import PROPERTIES_DIR, ensure_directories


random.seed(42)


@dataclass
class PropertySpec:
    property_id: str
    city: str
    neighborhood: str
    price_eur: int
    size_sqm: int
    rooms: int
    property_type: str
    floor: str
    features: List[str]
    condition: str
    transport: str


CITIES = {
    "Sofia": [
        "Lozenets",
        "Mladost",
        "Studentski Grad",
        "Vitosha",
        "Center",
        "Druzhba",
    ],
    "Plovdiv": ["Center", "Kamenitza", "Trakia", "Kyuchuk Paris"],
    "Varna": ["Center", "Chayka", "Vazrazhdane", "Levski"],
}

PROPERTY_TYPES = ["Apartment", "House", "Maisonette", "Studio"]

CONDITIONS = ["New build", "Renovated", "Needs renovation", "Good"]

FEATURE_POOL = [
    "balcony",
    "large terrace",
    "elevator",
    "underground parking",
    "garage",
    "storage room",
    "furnished",
    "partly furnished",
    "unfurnished",
    "air conditioning",
    "central heating",
    "close to metro",
    "close to bus stop",
    "near park",
    "near school",
    "quiet street",
]

TRANSPORT_TEMPLATES = [
    "5 min walk to the nearest metro station",
    "2 min to a major bus stop",
    "10 min walk to tram and bus lines",
    "direct access to the ring road",
    "easy access to the city center by public transport",
]


def random_price(property_type: str, city: str, size_sqm: int) -> int:
    base_per_sqm = {
        "Apartment": 1500,
        "Studio": 1300,
        "Maisonette": 1600,
        "House": 1700,
    }.get(property_type, 1500)

    city_factor = {"Sofia": 1.25, "Plovdiv": 1.0, "Varna": 1.1}.get(city, 1.0)
    noise = random.uniform(0.85, 1.15)
    return int(size_sqm * base_per_sqm * city_factor * noise)


def generate_property_spec(idx: int) -> PropertySpec:
    property_id = f"P-{idx:03d}"
    city = random.choice(list(CITIES.keys()))
    neighborhood = random.choice(CITIES[city])
    property_type = random.choice(PROPERTY_TYPES)
    rooms = random.randint(1, 5)
    size_sqm = random.randint(35, 160)
    floor = (
        f"{random.randint(1, 8)}/{random.randint(5, 9)}"
        if property_type != "House"
        else "House"
    )
    features = random.sample(FEATURE_POOL, k=random.randint(4, 7))
    condition = random.choice(CONDITIONS)
    transport = random.choice(TRANSPORT_TEMPLATES)
    price_eur = random_price(property_type, city, size_sqm)

    return PropertySpec(
        property_id=property_id,
        city=city,
        neighborhood=neighborhood,
        price_eur=price_eur,
        size_sqm=size_sqm,
        rooms=rooms,
        property_type=property_type,
        floor=floor,
        features=features,
        condition=condition,
        transport=transport,
    )


def build_description(spec: PropertySpec) -> str:
    return (
        f"This {spec.rooms}-room {spec.property_type.lower()} is located in the "
        f"{spec.neighborhood} area of {spec.city}. The property offers approximately "
        f"{spec.size_sqm} square meters of living space and is situated on floor "
        f"{spec.floor}. The surrounding neighborhood is well developed, with a mix of "
        "residential buildings, small shops, and services. Daily amenities such as "
        "grocery stores, pharmacies, and cafes are within short walking distance.\n\n"
        "The living area is functionally separated into a comfortable living room, "
        "kitchen and dining space, and private bedrooms. Natural light enters through "
        "large windows, making the apartment feel bright throughout most of the day. "
        "The layout is suitable for both couples and small families who value a "
        "practical distribution of space."
    )


def build_inspection_notes(spec: PropertySpec) -> str:
    features_text = ", ".join(spec.features)
    return (
        f"- Features: {features_text}.\n"
        f"- Condition: {spec.condition}. Walls and flooring are in "
        "good overall condition, with only minor cosmetic improvements recommended.\n"
        "- Kitchen: Functional kitchen with sufficient storage and workspace. "
        "Some appliances are included, depending on the agreement.\n"
        "- Bathroom: Maintained, with no visible signs of leakage or moisture.\n"
        "- Building: Common areas are maintained, with secure entrance and "
        "intercom system.\n"
        "- Legal: Ownership documents are in order according to the seller. "
        "No known encumbrances have been reported."
    )


def build_nearby_amenities(spec: PropertySpec) -> str:
    return (
        f"- Transport: {spec.transport}.\n"
        "- Green areas: Access to nearby parks and playgrounds for recreation.\n"
        "- Education: Schools and kindergartens can be reached within a short "
        "walk or a few stops by public transport.\n"
        "- Shopping: Supermarkets and local shops are available in the area, "
        "along with smaller convenience stores.\n"
        "- Services: Pharmacies, medical centers, and various service providers "
        "are easily accessible from the property."
    )


def render_property_markdown(spec: PropertySpec) -> str:
    title = (
        f"{spec.rooms}BR {spec.property_type} in "
        f"{spec.city} {spec.neighborhood}"
    )
    features_str = ", ".join(spec.features)

    header = (
        f"# Property {spec.property_id} – {title}\n\n"
        f"Location: {spec.city}, {spec.neighborhood}\n"
        f"Price: {spec.price_eur} EUR\n"
        f"Size: {spec.size_sqm} sqm\n"
        f"Rooms: {spec.rooms}\n"
        f"PropertyType: {spec.property_type}\n"
        f"Floor: {spec.floor}\n"
        f"Features: {features_str}\n"
        f"Condition: {spec.condition}\n"
        f"Transport: {spec.transport}\n\n"
    )

    description = f"## Description\n\n{build_description(spec)}\n\n"
    inspection = f"## Inspection Notes\n\n{build_inspection_notes(spec)}\n\n"
    amenities = f"## Nearby Amenities\n\n{build_nearby_amenities(spec)}\n"

    return header + description + inspection + amenities


def generate_properties(
    count: int = 30,
    overwrite: bool = False,
) -> None:
    ensure_directories()
    PROPERTIES_DIR.mkdir(parents=True, exist_ok=True)

    for idx in range(1, count + 1):
        spec = generate_property_spec(idx)
        filename = PROPERTIES_DIR / f"{spec.property_id}.md"
        if filename.exists() and not overwrite:
            continue
        content = render_property_markdown(spec)
        filename.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic real estate property documents."
    )
    parser.add_argument(
        "--count",
        type=int,
        default=30,
        help="Number of properties to generate (default: 30).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing property files.",
    )
    args = parser.parse_args()
    generate_properties(count=args.count, overwrite=bool(args.overwrite))


if __name__ == "__main__":
    main()

