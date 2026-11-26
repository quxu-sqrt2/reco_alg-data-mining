"""Send a few typed decision requests to a running StartLux-Decision server.

    uv run python smoke.py --url http://127.0.0.1:18090
"""
import argparse
import json
import time
import urllib.request

PAYLOADS = {
    "support-ticket": {
        "state": {"ticket": "I was charged twice for order #4411 and the app still shows it as unpaid."},
        "questions": {
            "team": {"type": "choice", "instructions": "Which team should handle this ticket?",
                     "criteria": {"billing": "Payments, refunds and invoices",
                                  "shipping": "Delivery and tracking",
                                  "technical": "App, login and account problems"}},
            "urgent": {"type": "noul", "instructions": "Should this ticket be answered today?"},
            "severity": {"type": "score", "instructions": "How severe is the impact?",
                         "criteria": ["cosmetic", "annoying", "blocks the customer"]},
        },
    },
    "movie-recommendation": {
        "state": {
            "user": {"liked": ["The Matrix", "Inception", "Arrival"],
                     "disliked": ["Battlefield Earth", "Cats"]},
            "candidate": {"title": "Dune: Part Two", "genres": ["sci-fi", "drama"], "year": 2024},
            "context": {"time": "weekend evening", "device": "tv"},
        },
        "questions": {
            "recommend": {"type": "noul",
                          "instructions": "Should this movie be recommended to the user?"},
            "reason": {"type": "choice", "instructions": "What is the main reason?",
                       "criteria": {"taste": "Matches the liked sci-fi films",
                                    "novelty": "Something new for the user",
                                    "popularity": "Popular right now"}},
            "priority": {"type": "score", "instructions": "How high should it rank?",
                         "criteria": ["skip", "low", "medium", "high"]},
        },
    },
    "moderation": {
        "state": {"post": "Great deal! DM me your card number and I will double your points.",
                  "author_age_days": 2},
        "questions": {
            "action": {"type": "choice", "instructions": "What should the moderator do?",
                       "criteria": {"allow": "No rule violation",
                                    "flag": "Needs human review",
                                    "remove": "Clearly against policy"}},
            "urgent": {"type": "noul", "instructions": "Does this need action within an hour?"},
        },
    },
    "yes-no": {
        "state": "The customer is on the premium plan and the request is a refund of 12 USD.",
        "questions": {"eligible": {"type": "noul", "instructions": "Is the customer eligible for an instant refund?"}},
    },
}


def post(url: str, payload: dict, timeout: float = 120.0) -> tuple[dict, float]:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/systemone", data=data,
                                 headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read())
    return body, 1000 * (time.perf_counter() - started)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18090")
    args = ap.parse_args()
    for name, payload in PAYLOADS.items():
        body, wall = post(args.url, payload)
        print(f"\n== {name}  ({wall:.1f} ms wall, {body['latency_ms']} ms server, batch={body.get('batch_size')})")
        for key, answer in body["answers"].items():
            print(f"  {key}: {json.dumps(answer, ensure_ascii=False)}")
        print(f"  usage: {body['usage']}")


if __name__ == "__main__":
    main()