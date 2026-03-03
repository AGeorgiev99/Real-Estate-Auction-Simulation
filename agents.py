from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


@dataclass
class BuyerPreferences:
    preferred_cities: List[str]
    min_size_sqm: int
    max_price_eur: int
    min_rooms: int
    property_types: List[str]
    desired_features: List[str]


class BidDecision(BaseModel):
    agent_name: str
    will_bid: bool
    bid_eur: Optional[int]
    score: float


@dataclass
class BuyerAgent:
    name: str
    budget_eur: int
    strategy: str  # "aggressive" | "conservative" | "analytical"
    preferences: BuyerPreferences

    def score_property(self, metadata: Dict[str, Any]) -> float:
        score = 0.0
        max_score = 1e-9  # avoid division by zero

        price = metadata.get("price_eur")
        size = metadata.get("size_sqm")
        rooms = metadata.get("rooms")
        location = metadata.get("location", "")
        features = set(metadata.get("features", []))
        property_type = metadata.get("property_type")

        # Budget / price
        max_score += 2.0
        if isinstance(price, int) and price <= self.preferences.max_price_eur:
            score += 2.0

        # Size
        max_score += 1.5
        if isinstance(size, int) and size >= self.preferences.min_size_sqm:
            score += 1.5

        # Rooms
        max_score += 1.0
        if isinstance(rooms, int) and rooms >= self.preferences.min_rooms:
            score += 1.0

        # Location
        max_score += 1.5
        for city in self.preferences.preferred_cities:
            if city.lower() in location.lower():
                score += 1.5
                break

        # Property type
        max_score += 1.0
        if property_type in self.preferences.property_types:
            score += 1.0

        # Features
        max_score += 1.5
        if features:
            desired = set(self.preferences.desired_features)
            overlap = len(features & desired)
            score += min(overlap, 3) * 0.5

        return max(0.0, min(1.0, score / max_score))

    def decide_bid(
        self,
        current_price: Optional[int],
        metadata: Dict[str, Any],
    ) -> BidDecision:
        score = self.score_property(metadata)
        if score < 0.2:
            return BidDecision(
                agent_name=self.name,
                will_bid=False,
                bid_eur=None,
                score=score,
            )

        base_price = metadata.get("price_eur")
        if not isinstance(base_price, int):
            base_price = self.preferences.max_price_eur

        # Estimate agent's internal valuation
        valuation = int(base_price * (0.8 + 0.6 * score))
        valuation = min(valuation, self.budget_eur)

        if current_price is None:
            initial_fraction = {
                "aggressive": 0.9,
                "analytical": 0.8,
                "conservative": 0.7,
            }.get(self.strategy, 0.8)
            bid = int(valuation * initial_fraction)
        else:
            increment_base = max(int(valuation * 0.02), 500)
            factor = {
                "aggressive": 2.0,
                "analytical": 1.5,
                "conservative": 1.0,
            }.get(self.strategy, 1.2)
            bid = current_price + int(increment_base * factor)

        if bid > valuation or bid > self.budget_eur:
            return BidDecision(
                agent_name=self.name,
                will_bid=False,
                bid_eur=None,
                score=score,
            )
        if current_price is not None and bid <= current_price:
            return BidDecision(
                agent_name=self.name,
                will_bid=False,
                bid_eur=None,
                score=score,
            )

        return BidDecision(
            agent_name=self.name,
            will_bid=True,
            bid_eur=bid,
            score=score,
        )


def example_agents() -> List[BuyerAgent]:
    return [
        BuyerAgent(
            name="Family Sofia",
            budget_eur=180_000,
            strategy="conservative",
            preferences=BuyerPreferences(
                preferred_cities=["Sofia"],
                min_size_sqm=70,
                max_price_eur=180_000,
                min_rooms=3,
                property_types=["Apartment", "Maisonette"],
                desired_features=["near park", "near school", "balcony"],
            ),
        ),
        BuyerAgent(
            name="Young Professional",
            budget_eur=130_000,
            strategy="aggressive",
            preferences=BuyerPreferences(
                preferred_cities=["Sofia"],
                min_size_sqm=50,
                max_price_eur=130_000,
                min_rooms=2,
                property_types=["Apartment", "Studio"],
                desired_features=["close to metro", "large terrace"],
            ),
        ),
        BuyerAgent(
            name="Remote Worker Varna",
            budget_eur=150_000,
            strategy="analytical",
            preferences=BuyerPreferences(
                preferred_cities=["Varna"],
                min_size_sqm=60,
                max_price_eur=150_000,
                min_rooms=2,
                property_types=["Apartment", "House"],
                desired_features=["near park", "quiet street", "balcony"],
            ),
        ),
    ]
