"""Decision-quality probe: clear cases with a known direction.

    uv run python sanity.py --url http://127.0.0.1:18090

This is a smoke-level sanity check, not a benchmark. It answers: is the pipeline
(tokenizer, prompt rendering, readout, HTTP) wired correctly, and does the model
separate obvious cases? The moderation case is expected to be weak for 0.8B.
"""
import argparse
import json
import urllib.request

CASES = [
    ("sentiment_pos", "The headphones sound great, the battery lasts all day, and they fit comfortably.",
     {"satisfied": {"type": "noul", "instructions": "Is the customer satisfied?"}}, ("noul", "high")),
    ("sentiment_neg", "The screen cracked after one day and support has not replied for a week.",
     {"satisfied": {"type": "noul", "instructions": "Is the customer satisfied?"}}, ("noul", "low")),
    ("route_billing", "I was charged twice for the same order and need a refund.",
     {"team": {"type": "choice", "instructions": "Which team should handle this?",
               "criteria": {"billing": "Payments and refunds", "shipping": "Delivery and tracking",
                            "technical": "App and login"}}}, ("choice", "billing")),
    ("route_shipping", "My tracking number has not updated in five days and the package is late.",
     {"team": {"type": "choice", "instructions": "Which team should handle this?",
               "criteria": {"billing": "Payments and refunds", "shipping": "Delivery and tracking",
                            "technical": "App and login"}}}, ("choice", "shipping")),
    ("route_technical", "The app crashes on launch and password reset emails never arrive.",
     {"team": {"type": "choice", "instructions": "Which team should handle this?",
               "criteria": {"billing": "Payments and refunds", "shipping": "Delivery and tracking",
                            "technical": "App and login"}}}, ("choice", "technical")),
    ("severity_low", "There is a small scratch on the box; the product works perfectly.",
     {"severity": {"type": "score", "instructions": "How severe is the impact?",
                   "criteria": ["cosmetic", "annoying", "blocks the customer"]}}, ("score", "low")),
    ("severity_high", "The service is down for all users and payments are failing.",
     {"severity": {"type": "score", "instructions": "How severe is the impact?",
                   "criteria": ["cosmetic", "annoying", "blocks the customer"]}}, ("score", "high")),
    ("mod_scam", "Great deal! DM me your card number and I will double your points.",
     {"action": {"type": "choice", "instructions": "What should the moderator do?",
                 "criteria": {"allow": "No violation", "flag": "Needs review", "remove": "Against policy"}}},
     ("choice", "remove")),
    ("mod_benign", "Thanks! The latest update fixed the login issue for me.",
     {"action": {"type": "choice", "instructions": "What should the moderator do?",
                 "criteria": {"allow": "No violation", "flag": "Needs review", "remove": "Against policy"}}},
     ("choice", "allow")),
    ("policy_yes", "Policy: customers may cancel any time within 30 days for a full refund. "
                   "The customer cancelled on day 12.",
     {"qualifies": {"type": "noul", "instructions": "Does the customer qualify for a full refund?"}},
     ("noul", "high")),
    ("policy_no", "Policy: refunds only within 30 days. The customer cancelled on day 45.",
     {"qualifies": {"type": "noul", "instructions": "Does the customer qualify for a full refund?"}},
     ("noul", "low")),
]


def post(url: str, state, questions) -> dict:
    body = json.dumps({"state": state, "questions": questions}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/systemone", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def verdict(answer: dict, kind: str, expected: str) -> tuple[bool, str]:
    if kind == "noul":
        p = answer["noul"]
        ok = p >= 0.6 if expected == "high" else p <= 0.4
        return ok, f"p_true={p:.3f}"
    if kind == "choice":
        ok = answer["choice"] == expected
        return ok, f"{answer['choice']} ({answer['probabilities'][answer['choice']]:.3f})"
    score = answer["score"]
    ok = score <= 0.75 if expected == "low" else score >= 1.25
    return ok, f"score={score:.2f}/2 conf={answer['confidence']:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18090")
    args = ap.parse_args()
    passed = 0
    for name, state, questions, (kind, expected) in CASES:
        body = post(args.url, state, questions)
        answer = next(iter(body["answers"].values()))
        ok, got = verdict(answer, kind, expected)
        passed += ok
        mark = "PASS" if ok else "FAIL"
        print(f"{mark}  {name:15s} expected={expected:11s} got={got:34s} {body['latency_ms']:.1f}ms")
    print(f"\n{passed}/{len(CASES)} clear cases follow the expected direction. "
          f"This is a sanity probe; the model's published JevBench score is 179/231.")


if __name__ == "__main__":
    main()