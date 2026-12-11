"""
AI Size Recommendation Assistant
================================

A Streamlit app that recommends a clothing size by comparing a customer's
body measurements with a product's size chart.

Architecture (one rule that never changes):
    Python recommendation engine = the DECISION MAKER (picks the size)
    Groq LLM                      = the EXPLANATION WRITER (explains it)

Build status: PHASE 1 (project setup)
    Done in this phase:
        - Application configuration
        - Secure loading of Groq settings from Streamlit secrets
        - Product size charts (illustrative sample data)
        - Size-chart integrity checks
        - Welcome screen
    Coming next:
        - Phase 2: input validation, unit conversion, size matching engine
        - Phase 3: Groq explanations
        - Phase 4: customer form and results screen
"""

# =============================================================================
# 1. IMPORTS
# =============================================================================
from __future__ import annotations

from typing import Optional

import streamlit as st
from pydantic import BaseModel, Field, SecretStr, ValidationError


# =============================================================================
# 2. APPLICATION CONFIGURATION
# =============================================================================
APP_NAME = "AI Size Recommendation Assistant"
APP_ICON = "📏"

# The units a customer may choose. All size charts are stored in centimeters,
# and every customer measurement will be converted to cm before matching.
LENGTH_UNITS = ("cm", "in")
WEIGHT_UNITS = ("kg", "lb")
CHART_UNIT = "cm"

FIT_PREFERENCES = ("Slim", "Regular", "Loose")

# Human-friendly names for each measurement the app understands.
MEASUREMENT_LABELS = {
    "chest": "Chest",
    "waist": "Waist",
    "hips": "Hips",
    "shoulder": "Shoulder width",
    "inseam": "Inseam",
}

# Plausible adult body-measurement limits in cm. Values outside these limits
# are almost certainly typing mistakes (e.g. 900 instead of 90). Phase 2 uses
# them for input validation; Phase 1 uses them to sanity-check the charts.
PLAUSIBLE_RANGES_CM = {
    "chest": (50.0, 200.0),
    "waist": (40.0, 200.0),
    "hips": (50.0, 200.0),
    "shoulder": (25.0, 70.0),
    "inseam": (40.0, 110.0),
}

# Safe defaults for the Groq connection. Any value in secrets.toml overrides
# these, but only if it passes validation (see GroqSettings below).
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_GROQ_TEMPERATURE = 0.2
DEFAULT_GROQ_MAX_TOKENS = 400
DEFAULT_GROQ_TIMEOUT = 30.0

# Placeholder text from the secrets template. If the key still equals one of
# these, we treat the key as "not configured" rather than sending it to Groq.
PLACEHOLDER_KEYS = {"", "your_groq_api_key", "paste_your_key_here"}


# =============================================================================
# 3. SECRETS AND SECURITY
# =============================================================================
class GroqSettings(BaseModel):
    """Validated Groq configuration.

    The API key is stored as a SecretStr, so printing this object or logging
    it shows '**********' instead of the real key.
    """

    api_key: Optional[SecretStr] = None
    model: str = Field(default=DEFAULT_GROQ_MODEL, min_length=1, max_length=100)
    temperature: float = Field(default=DEFAULT_GROQ_TEMPERATURE, ge=0.0, le=1.0)
    max_tokens: int = Field(default=DEFAULT_GROQ_MAX_TOKENS, ge=50, le=1000)
    timeout: float = Field(default=DEFAULT_GROQ_TIMEOUT, ge=5.0, le=60.0)

    @property
    def has_api_key(self) -> bool:
        """True only when a real (non-placeholder) key is present."""
        if self.api_key is None:
            return False
        return self.api_key.get_secret_value().strip() not in PLACEHOLDER_KEYS


def _read_secret(name: str) -> Optional[str]:
    """Read one value from Streamlit secrets without ever raising.

    st.secrets raises an error when no secrets file exists. We catch that and
    return None, so a missing file never crashes the app or leaks details.
    """
    try:
        value = st.secrets.get(name)
    except Exception:  # No secrets file, unreadable file, etc.
        return None
    if value is None:
        return None
    return str(value).strip()


def load_groq_settings() -> tuple[GroqSettings, list[str]]:
    """Load Groq settings from secrets.

    Returns the settings plus a list of customer-safe warnings. Invalid
    optional values fall back to defaults instead of stopping the app,
    because the sizing engine must work even when Groq is misconfigured.
    Warnings never include secret values.
    """
    warnings: list[str] = []

    raw_values = {
        "model": _read_secret("GROQ_MODEL"),
        "temperature": _read_secret("GROQ_TEMPERATURE"),
        "max_tokens": _read_secret("GROQ_MAX_TOKENS"),
        "timeout": _read_secret("GROQ_TIMEOUT"),
    }

    settings_kwargs: dict = {}
    api_key = _read_secret("GROQ_API_KEY")
    if api_key:
        settings_kwargs["api_key"] = SecretStr(api_key)

    # Validate each optional setting on its own, so one bad value
    # doesn't throw away the others.
    for field_name, raw in raw_values.items():
        if raw in (None, ""):
            continue
        try:
            GroqSettings(**{field_name: raw})
            settings_kwargs[field_name] = raw
        except ValidationError:
            warnings.append(
                f"The setting GROQ_{field_name.upper()} is invalid, so the "
                "default value is being used."
            )

    return GroqSettings(**settings_kwargs), warnings


# =============================================================================
# 4. PYDANTIC VALIDATION MODELS FOR CUSTOMER INPUT
# =============================================================================
# Added in Phase 2 (CustomerProfile, measurement models, unit validation).


# =============================================================================
# 5. PRODUCT SIZE CHARTS (ILLUSTRATIVE SAMPLE DATA)
# =============================================================================
# ⚠️  IMPORTANT: These numbers are ILLUSTRATIVE ONLY. They are not taken from
#     any real brand. Replace them with your store's actual size charts
#     before using this app with real customers.
#
# How the data is organized:
#   PRODUCTS[product_name] = {
#       "required":  measurements a customer MUST give for this product,
#       "optional":  measurements that improve accuracy if given,
#       "charts": {
#           chart_category ("Men" / "Women"): {
#               size: {measurement: (min_cm, max_cm), ...}
#           }
#       }
#   }
#
# Each (min, max) pair is the BODY measurement range that size is designed
# for, in centimeters. Sizes are listed from smallest to largest.
# Every size must include every required and optional measurement.

IS_SAMPLE_DATA = True

PRODUCTS: dict[str, dict] = {
    "T-Shirts": {
        "required": ["chest"],
        "optional": ["waist", "shoulder"],
        "charts": {
            "Men": {
                "S":   {"chest": (88, 96),   "waist": (74, 82),   "shoulder": (42, 44)},
                "M":   {"chest": (96, 104),  "waist": (82, 90),   "shoulder": (44, 46)},
                "L":   {"chest": (104, 112), "waist": (90, 98),   "shoulder": (46, 48)},
                "XL":  {"chest": (112, 120), "waist": (98, 106),  "shoulder": (48, 50)},
                "XXL": {"chest": (120, 128), "waist": (106, 114), "shoulder": (50, 52)},
            },
            "Women": {
                "S":   {"chest": (82, 88),   "waist": (64, 70),   "shoulder": (37, 39)},
                "M":   {"chest": (88, 94),   "waist": (70, 76),   "shoulder": (39, 41)},
                "L":   {"chest": (94, 100),  "waist": (76, 82),   "shoulder": (41, 43)},
                "XL":  {"chest": (100, 108), "waist": (82, 90),   "shoulder": (43, 45)},
                "XXL": {"chest": (108, 116), "waist": (90, 98),   "shoulder": (45, 47)},
            },
        },
    },
    "Shirts": {
        # Woven shirts don't stretch, so shoulder width matters more here.
        "required": ["chest"],
        "optional": ["waist", "shoulder"],
        "charts": {
            "Men": {
                "S":   {"chest": (90, 97),   "waist": (76, 83),   "shoulder": (43, 45)},
                "M":   {"chest": (97, 104),  "waist": (83, 90),   "shoulder": (45, 47)},
                "L":   {"chest": (104, 111), "waist": (90, 97),   "shoulder": (47, 49)},
                "XL":  {"chest": (111, 118), "waist": (97, 104),  "shoulder": (49, 51)},
                "XXL": {"chest": (118, 125), "waist": (104, 111), "shoulder": (51, 53)},
            },
            "Women": {
                "S":   {"chest": (83, 88),   "waist": (65, 70),   "shoulder": (37, 39)},
                "M":   {"chest": (88, 93),   "waist": (70, 75),   "shoulder": (39, 41)},
                "L":   {"chest": (93, 99),   "waist": (75, 81),   "shoulder": (41, 43)},
                "XL":  {"chest": (99, 106),  "waist": (81, 88),   "shoulder": (43, 45)},
                "XXL": {"chest": (106, 114), "waist": (88, 96),   "shoulder": (45, 47)},
            },
        },
    },
    "Hoodies": {
        "required": ["chest"],
        "optional": ["shoulder"],
        "charts": {
            "Men": {
                "S":   {"chest": (86, 94),   "shoulder": (41, 44)},
                "M":   {"chest": (94, 102),  "shoulder": (44, 47)},
                "L":   {"chest": (102, 110), "shoulder": (47, 50)},
                "XL":  {"chest": (110, 118), "shoulder": (50, 53)},
                "XXL": {"chest": (118, 126), "shoulder": (53, 56)},
            },
            "Women": {
                "S":   {"chest": (80, 87),   "shoulder": (36, 39)},
                "M":   {"chest": (87, 94),   "shoulder": (39, 42)},
                "L":   {"chest": (94, 101),  "shoulder": (42, 45)},
                "XL":  {"chest": (101, 109), "shoulder": (45, 48)},
                "XXL": {"chest": (109, 117), "shoulder": (48, 51)},
            },
        },
    },
    "Pants": {
        # Pants are sized by waist and hips; inseam decides leg length.
        "required": ["waist"],
        "optional": ["hips", "inseam"],
        "charts": {
            "Men": {
                "S":   {"waist": (72, 80),   "hips": (90, 98),   "inseam": (76, 81)},
                "M":   {"waist": (80, 88),   "hips": (98, 106),  "inseam": (78, 83)},
                "L":   {"waist": (88, 96),   "hips": (106, 114), "inseam": (80, 85)},
                "XL":  {"waist": (96, 104),  "hips": (114, 122), "inseam": (80, 85)},
                "XXL": {"waist": (104, 112), "hips": (122, 130), "inseam": (80, 85)},
            },
            "Women": {
                "S":   {"waist": (64, 70),   "hips": (88, 94),   "inseam": (74, 79)},
                "M":   {"waist": (70, 76),   "hips": (94, 100),  "inseam": (75, 80)},
                "L":   {"waist": (76, 82),   "hips": (100, 106), "inseam": (76, 81)},
                "XL":  {"waist": (82, 90),   "hips": (106, 114), "inseam": (76, 81)},
                "XXL": {"waist": (90, 98),   "hips": (114, 122), "inseam": (76, 81)},
            },
        },
    },
}


def validate_size_charts(products: dict) -> list[str]:
    """Check the size-chart data for mistakes before the app uses it.

    Returns a list of problems. An empty list means the data is usable.
    This protects the engine from typos when real brand charts are pasted in.
    """
    problems: list[str] = []

    if not isinstance(products, dict) or not products:
        return ["No products are defined."]

    for product, config in products.items():
        if not isinstance(config, dict):
            problems.append(f"{product}: product settings must be a dictionary.")
            continue

        required = config.get("required", [])
        optional = config.get("optional", [])
        charts = config.get("charts", {})
        expected = set(required) | set(optional)

        if not required:
            problems.append(f"{product}: no required measurements are listed.")
        unknown = expected - set(MEASUREMENT_LABELS)
        if unknown:
            problems.append(f"{product}: unknown measurement(s) {sorted(unknown)}.")
        if not isinstance(charts, dict) or not charts:
            problems.append(f"{product}: no size charts are defined.")
            continue

        for category, sizes in charts.items():
            label = f"{product} / {category}"
            if not isinstance(sizes, dict) or not sizes:
                problems.append(f"{label}: chart has no sizes.")
                continue

            for size, ranges in sizes.items():
                if not isinstance(ranges, dict):
                    problems.append(f"{label} / {size}: ranges must be a dictionary.")
                    continue
                missing = expected - set(ranges)
                if missing:
                    problems.append(f"{label} / {size}: missing {sorted(missing)}.")

                for measurement, bounds in ranges.items():
                    where = f"{label} / {size} / {measurement}"
                    if (
                        not isinstance(bounds, (tuple, list))
                        or len(bounds) != 2
                        or not all(isinstance(v, (int, float)) for v in bounds)
                    ):
                        problems.append(f"{where}: must be a (min, max) pair of numbers.")
                        continue
                    low, high = bounds
                    if low <= 0 or high <= 0:
                        problems.append(f"{where}: values must be positive.")
                    if low >= high:
                        problems.append(f"{where}: min must be smaller than max.")
                    limits = PLAUSIBLE_RANGES_CM.get(measurement)
                    if limits and (low < limits[0] or high > limits[1]):
                        problems.append(f"{where}: {bounds} is outside plausible limits.")

            # Sizes should grow from small to large on the required measurements.
            for measurement in required:
                lows = [
                    r[measurement][0]
                    for r in sizes.values()
                    if isinstance(r, dict) and measurement in r
                    and isinstance(r[measurement], (tuple, list))
                    and len(r[measurement]) == 2
                ]
                if lows != sorted(lows):
                    problems.append(
                        f"{label}: sizes are not in increasing order of {measurement}."
                    )

    return problems


def get_size_chart(product: str, category: str) -> Optional[dict]:
    """Return one product's chart for one category, or None if it doesn't exist.

    The engine (Phase 2) will only ever read sizes through this function,
    so it can never recommend a size from a chart that isn't there.
    """
    return PRODUCTS.get(product, {}).get("charts", {}).get(category)


# =============================================================================
# 6. MEASUREMENT CONVERSION FUNCTIONS
# =============================================================================
# Added in Phase 2 (cm/in and kg/lb conversion).


# =============================================================================
# 7. SIZE RECOMMENDATION ENGINE
# =============================================================================
# Added in Phase 2 (deterministic matching, fit preference, fit indicator).


# =============================================================================
# 8. GROQ API CLIENT
# 9. AI SYSTEM PROMPT
# 10. AI EXPLANATION PROCESSING
# =============================================================================
# Added in Phase 3. The app must keep working when Groq is unavailable.


# =============================================================================
# 11. STREAMLIT USER INTERFACE
# =============================================================================
CUSTOM_CSS = """
<style>
    .block-container { max-width: 860px; padding-top: 2.5rem; }
    .hero h1 { font-size: 2.1rem; margin-bottom: 0.25rem; }
    .hero p  { font-size: 1.05rem; opacity: 0.8; margin-top: 0; }
    .product-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
    }
    .product-card h4 { margin: 0 0 0.35rem 0; font-size: 1.05rem; }
    .product-card p  { margin: 0.1rem 0; font-size: 0.92rem; }
</style>
"""


def format_measurements(names: list[str]) -> str:
    """Turn ['chest', 'waist'] into 'Chest, Waist'."""
    return ", ".join(MEASUREMENT_LABELS[name] for name in names) or "None"


def render_header() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="hero">
            <h1>{APP_ICON} {APP_NAME}</h1>
            <p>Find your size from your measurements and the product's own size chart.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_instructions() -> None:
    st.subheader("How it works")
    st.markdown(
        """
1. Pick the product you want to buy.
2. Enter your height, weight and body measurements, in cm/kg or inches/pounds.
3. Choose how you like clothes to fit: slim, regular or loose.
4. Get a recommended size with a plain-language explanation.
        """
    )
    st.caption(
        "Tip: a soft tape measure gives the best results. Measure over light "
        "clothing, keep the tape level and snug, and don't pull it tight."
    )


def render_products() -> None:
    st.subheader("Supported products")
    if IS_SAMPLE_DATA:
        st.info(
            "The size charts below are sample data for demonstration. "
            "Each store should replace them with its real brand measurements.",
            icon="ℹ️",
        )

    columns = st.columns(2)
    for index, (product, config) in enumerate(PRODUCTS.items()):
        with columns[index % 2]:
            st.markdown(
                f"""
                <div class="product-card">
                    <h4>{product}</h4>
                    <p><strong>Needed:</strong> {format_measurements(config["required"])}</p>
                    <p><strong>Improves accuracy:</strong> {format_measurements(config["optional"])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("View the size charts (body measurements in cm)"):
        product = st.selectbox("Product", list(PRODUCTS), key="chart_product")
        category = st.radio(
            "Size chart", list(PRODUCTS[product]["charts"]),
            horizontal=True, key="chart_category",
        )
        chart = get_size_chart(product, category) or {}
        rows = [
            {"Size": size, **{
                MEASUREMENT_LABELS[m]: f"{low}–{high}" for m, (low, high) in ranges.items()
            }}
            for size, ranges in chart.items()
        ]
        st.dataframe(rows, hide_index=True, width="stretch")


def render_status(settings: GroqSettings, config_warnings: list[str]) -> None:
    """Show whether AI explanations are available. Never shows the key."""
    with st.sidebar:
        st.markdown("### App status")
        st.success("Size engine: ready", icon="✅")
        if settings.has_api_key:
            st.success("AI explanations: key found", icon="✅")
        else:
            st.warning(
                "AI explanations: not set up. Size recommendations will "
                "still work without them.",
                icon="⚠️",
            )
        for message in config_warnings:
            st.warning(message, icon="⚠️")
        st.caption("Build: Phase 1 of 6")


# =============================================================================
# 12. MAIN APPLICATION EXECUTION
# =============================================================================
def main() -> None:
    st.set_page_config(page_title=APP_NAME, page_icon=APP_ICON, layout="centered")

    # Refuse to run on broken size-chart data: a wrong chart means wrong sizes.
    chart_problems = validate_size_charts(PRODUCTS)
    if chart_problems:
        st.error("The size-chart data has problems, so recommendations are switched off.")
        for problem in chart_problems:
            st.write(f"- {problem}")
        st.stop()

    settings, config_warnings = load_groq_settings()

    render_header()
    render_status(settings, config_warnings)
    render_instructions()
    st.divider()
    render_products()
    st.divider()
    st.info("The measurement form arrives in the next build phases.", icon="🧵")
    st.caption(
        "Recommendations are estimates based on the product's size chart, "
        "not a guarantee of fit."
    )


if __name__ == "__main__":
    main()
