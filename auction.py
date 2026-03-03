from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents import BidDecision, BuyerAgent, BuyerPreferences, example_agents
from config import BASE_DIR
from rag_pipeline import load_property_docs, parse_header_and_body


@dataclass
class BidRecord:
    round_index: int
    agent_name: str
    bid_eur: int
    score: float


@dataclass
class AuctionResult:
    property_id: str
    winner: Optional[str]
    final_price_eur: Optional[int]
    bids: List[BidRecord]


def select_properties_for_auction(
    max_properties: int = 5,
) -> List[Dict[str, Any]]:
    docs = load_property_docs()
    selected: List[Dict[str, Any]] = []
    for property_id, text in docs[:max_properties]:
        metadata, _ = parse_header_and_body(text)
        metadata["property_id"] = property_id
        selected.append(metadata)
    return selected


def load_agents_from_config(config_path: Path) -> List[BuyerAgent]:
    if not config_path.exists():
        return example_agents()

    data = json.loads(config_path.read_text(encoding="utf-8"))
    agents_cfg = data.get("agents", [])
    agents: List[BuyerAgent] = []
    for cfg in agents_cfg:
        pref_cfg = cfg.get("preferences", {})
        preferences = BuyerPreferences(
            preferred_cities=pref_cfg.get("preferred_cities", []),
            min_size_sqm=pref_cfg.get("min_size_sqm", 0),
            max_price_eur=pref_cfg.get("max_price_eur", 0),
            min_rooms=pref_cfg.get("min_rooms", 0),
            property_types=pref_cfg.get("property_types", []),
            desired_features=pref_cfg.get("desired_features", []),
        )
        agents.append(
            BuyerAgent(
                name=cfg.get("name", "Unknown"),
                budget_eur=cfg.get("budget_eur", 0),
                strategy=cfg.get("strategy", "analytical"),
                preferences=preferences,
            )
        )
    return agents or example_agents()


def run_auction_for_property(
    property_meta: Dict[str, Any],
    agents: List[BuyerAgent],
) -> AuctionResult:
    current_price: Optional[int] = None
    bids: List[BidRecord] = []
    round_index = 0

    while True:
        round_index += 1
        round_bids: List[BidRecord] = []

        for agent in agents:
            decision: BidDecision = agent.decide_bid(
                current_price=current_price,
                metadata=property_meta,
            )
            if decision.will_bid and decision.bid_eur is not None:
                round_bids.append(
                    BidRecord(
                        round_index=round_index,
                        agent_name=decision.agent_name,
                        bid_eur=decision.bid_eur,
                        score=decision.score,
                    )
                )

        if not round_bids:
            break

        best_bid = max(round_bids, key=lambda b: b.bid_eur)
        current_price = best_bid.bid_eur
        bids.extend(round_bids)

    winner = None
    final_price = current_price
    if current_price is not None:
        highest = [b for b in bids if b.bid_eur == current_price]
        if highest:
            winner = highest[-1].agent_name

    return AuctionResult(
        property_id=str(property_meta.get("property_id")),
        winner=winner,
        final_price_eur=final_price,
        bids=bids,
    )


def log_auction_results(results: List[AuctionResult]) -> Path:
    logs_dir = BASE_DIR / "data" / "auction_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    payload = []
    for res in results:
        payload.append(
            {
                "property_id": res.property_id,
                "winner": res.winner,
                "final_price_eur": res.final_price_eur,
                "bids": [asdict(b) for b in res.bids],
            }
        )

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = logs_dir / f"auction_{ts}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def run_auction_cli(config_path: Optional[Path] = None) -> None:
    if config_path is None:
        config_path = BASE_DIR / "auction_config.json"

    config_data: Dict[str, Any] = {}
    if config_path.exists():
        config_data = json.loads(config_path.read_text(encoding="utf-8"))

    max_properties = int(config_data.get("max_properties", 3))
    agents = load_agents_from_config(config_path)
    properties = select_properties_for_auction(max_properties=max_properties)

    print("=== Real Estate Auction Simulation ===\n")
    print("Agents:")
    for a in agents:
        print(
            f"- {a.name} | budget {a.budget_eur} EUR | strategy {a.strategy}"
        )
    print()

    all_results: List[AuctionResult] = []

    for prop_meta in properties:
        print("=" * 60)
        print(
            f"Auction for Property {prop_meta.get('property_id')} | "
            f"{prop_meta.get('location')} | "
            f"Price: {prop_meta.get('price_raw', prop_meta.get('price_eur'))}"
        )
        print(
            f"Size: {prop_meta.get('size_raw', prop_meta.get('size_sqm'))}, "
            f"Rooms: {prop_meta.get('rooms')}, "
            f"Type: {prop_meta.get('property_type')}"
        )
        print()

        result = run_auction_for_property(prop_meta, agents)
        all_results.append(result)

        if result.winner is None:
            print("No valid bids. Property remains unsold.\n")
        else:
            print("Bidding history:")
            for bid in result.bids:
                print(
                    f"  Round {bid.round_index}: {bid.agent_name} bids "
                    f"{bid.bid_eur} EUR (score={bid.score:.2f})"
                )
            print()
            print(
                f"Winner: {result.winner} with final price "
                f"{result.final_price_eur} EUR\n"
            )

    log_path = log_auction_results(all_results)
    print(f"Auction log written to: {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a configurable auction simulation between buyer agents."
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to auction configuration JSON file (default: auction_config.json).",
    )
    args = parser.parse_args()
    cfg_path = Path(args.config) if args.config else None
    run_auction_cli(config_path=cfg_path)


if __name__ == "__main__":
    main()

