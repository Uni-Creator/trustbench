"""Framework-independent recommendation engine for TrustBench."""

from trustbench.recommendations.engine import RecommendationEngine
from trustbench.recommendations.recommendation import (
    AutomationSupportLevel,
    ImplementationComplexity,
    Recommendation,
    RecommendationContext,
    RecommendationPriority,
    RecommendationReport,
)
from trustbench.recommendations.registry import (
    RECOMMENDATION_REGISTRY,
    RecommendationRegistry,
    RecommendationStrategy,
    StrategyMetadata,
    StrategyRegistrationError,
    get_registered_strategy,
    list_registered_strategies,
    register_strategy,
    unregister_strategy,
)
from trustbench.recommendations.strategies import (
    CalibrationRecommendationStrategy,
    DecisionThresholdRecommendationStrategy,
    ImbalanceRecommendationStrategy,
    OverfittingRecommendationStrategy,
    RobustnessRecommendationStrategy,
    register_builtin_strategies,
)

__all__ = [
    "RECOMMENDATION_REGISTRY",
    "AutomationSupportLevel",
    "CalibrationRecommendationStrategy",
    "DecisionThresholdRecommendationStrategy",
    "ImbalanceRecommendationStrategy",
    "ImplementationComplexity",
    "OverfittingRecommendationStrategy",
    "Recommendation",
    "RecommendationContext",
    "RecommendationEngine",
    "RecommendationPriority",
    "RecommendationRegistry",
    "RecommendationReport",
    "RecommendationStrategy",
    "RobustnessRecommendationStrategy",
    "StrategyMetadata",
    "StrategyRegistrationError",
    "get_registered_strategy",
    "list_registered_strategies",
    "register_builtin_strategies",
    "register_strategy",
    "unregister_strategy",
]
