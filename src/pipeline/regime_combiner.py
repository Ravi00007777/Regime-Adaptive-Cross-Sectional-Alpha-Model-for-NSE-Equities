"""
Combine technical HMM regime with sentiment regime.
Produces confidence scores and position sizing recommendations.
"""

def combine_regimes(tech_regime, sentiment_regime, sentiment_confidence=0.5):
    """
    Combine technical and sentiment signals into decision.

    Args:
        tech_regime: "bull" | "sideways" | "bear"
        sentiment_regime: "bull" | "sideways" | "bear"
        sentiment_confidence: 0.0 to 1.0 (how confident is sentiment)

    Returns:
        {
            "confidence": 0-100,
            "action": "trade" | "reduce" | "skip",
            "capital_deployed": 0.25 | 0.40 | 0.50,
            "tech_regime": str,
            "sentiment_regime": str,
            "reasoning": str
        }
    """

    # Both agree: HIGH CONFIDENCE
    if tech_regime == sentiment_regime:
        confidence = 85
        capital = 0.50
        action = "trade"
        reasoning = f"Both signals agree on {tech_regime.upper()} regime"

    # Both positive/neutral: MODERATE CONFIDENCE
    elif (tech_regime in ["bull", "sideways"] and
          sentiment_regime in ["bull", "sideways"]):
        confidence = 65
        capital = 0.40
        action = "trade"
        reasoning = f"Mixed positive: tech={tech_regime.upper()}, sentiment={sentiment_regime.upper()}"

    # Either says bear: LOW CONFIDENCE (but don't skip)
    elif tech_regime == "bear" or sentiment_regime == "bear":
        confidence = 40
        capital = 0.25
        action = "reduce"
        reasoning = f"Bearish signal detected: tech={tech_regime.upper()}, sentiment={sentiment_regime.upper()}"

    # Default
    else:
        confidence = 50
        capital = 0.30
        action = "trade"
        reasoning = f"Mixed signals: tech={tech_regime.upper()}, sentiment={sentiment_regime.upper()}"

    # Adjust confidence based on sentiment strength
    if sentiment_confidence < 0.3:
        confidence = max(confidence - 15, 40)  # Lower confidence if sentiment is weak

    return {
        "confidence": int(confidence),
        "action": action,
        "capital_deployed": capital,
        "tech_regime": tech_regime,
        "sentiment_regime": sentiment_regime,
        "sentiment_confidence": float(sentiment_confidence),
        "reasoning": reasoning,
    }

def get_position_size_multiplier(confidence):
    """
    Map confidence score to position size multiplier.

    Args:
        confidence: 0-100

    Returns:
        multiplier: 0.0 to 1.0
    """
    if confidence >= 80:
        return 1.0  # Full size
    elif confidence >= 65:
        return 0.8  # 80% size
    elif confidence >= 50:
        return 0.6  # 60% size
    elif confidence >= 40:
        return 0.4  # 40% size
    else:
        return 0.2  # 20% size (minimal)

if __name__ == "__main__":
    # Test examples
    examples = [
        ("bull", "bull", 0.8),
        ("bull", "sideways", 0.6),
        ("bull", "bear", 0.9),
        ("sideways", "sideways", 0.5),
        ("bear", "bear", 0.8),
        ("bear", "bull", 0.7),
    ]

    print("=" * 100)
    print("Regime Combination Examples")
    print("=" * 100)

    for tech, sent, sent_conf in examples:
        result = combine_regimes(tech, sent, sent_conf)
        multiplier = get_position_size_multiplier(result["confidence"])

        print(f"\nTech: {tech.upper():8s} | Sentiment: {sent.upper():8s} | Sent Conf: {sent_conf:.1f}")
        print(f"  Confidence: {result['confidence']:3d}% | Capital: {result['capital_deployed']:.0%} | Multiplier: {multiplier:.0%}")
        print(f"  Action: {result['action'].upper():6s} | Reasoning: {result['reasoning']}")
