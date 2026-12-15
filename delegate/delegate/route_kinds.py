"""Route implementations indexed by their configuration kind."""

ROUTE_KINDS = {
    "direct": ("delegate.routes.native", "DirectRoute"),
    "gemini-translator": ("delegate.routes.gemini_translator", "GeminiTranslatorRoute"),
}
