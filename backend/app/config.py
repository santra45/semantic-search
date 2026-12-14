import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY")
ANALYTICS_ANTHROPIC_API_KEY = os.getenv("ANALYTICS_ANTHROPIC_API_KEY", "").strip()
ANALYTICS_MODEL = os.getenv("ANALYTICS_MODEL", "").strip() or "claude-opus-5-5"
QDRANT_HOST     = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT     = int(os.getenv("QDRANT_PORT", 6333))
# QDRANT_COLL removed — each client now has its own collection: products_{client_id}
EMBED_MODEL     = "gemini-embedding-001"
EMBED_DIM       = 3072

# WordPress fallback configuration
WORDPRESS_API_URL = os.getenv("WC_LOCAL_URL")
FALLBACK_SCORE_THRESHOLD = float(os.getenv("FALLBACK_SCORE_THRESHOLD", 0.58))

# Break-glass admin access. ONE READER LEFT: admin/deps.py:_check_break_glass,
# which grants OWNER on the admin console to anyone presenting this in an
# X-Operator-Key header, logging their actions as "break-glass" with no named
# actor.
#
# It used to gate the /operator dashboard as well; that was retired on
# 2026-09-07 (ADMIN_CONSOLE_PLAN §11), so bootstrapping the first owner account
# is the ONLY thing this key is still for — and a real owner account exists.
# Empty is the correct production value: _check_break_glass denies on an unset
# key rather than matching an empty header against it.
OPERATOR_KEY = os.getenv("AICHATBOT_OPERATOR_KEY", "")

# ─── Boolean env flags ─────────────────────────────────────────────────────────

_TRUTHY = ("1", "true", "on", "yes")


def env_flag(name: str, default: str = "") -> bool:
    """Parse a boolean env var the SAME WAY everywhere.

    Read at call time, not import time, so a caller always sees the running
    process's environment. Note that editing `.env` under a live process does
    not change `os.environ`, so this is honest about the server rather than
    about the file — which is the distinction the console's System screen is
    built on.

    Anything not in _TRUTHY is false, `false` and `off` included. A typo like
    `ture` therefore reads as OFF, which is the safe direction for every flag
    here: the failure is a feature staying disabled, not one silently arming.
    """
    return os.getenv(name, default).strip().lower() in _TRUTHY


# Interactive API docs — /docs (Swagger UI), /redoc, /openapi.json.
#
# OFF by default, which means FastAPI never REGISTERS the routes: they 404 the
# same way a typo does, rather than 403-ing and confirming there is something
# there. That matters more than it sounds — the schema is a complete map of
# every licensing, sync and admin endpoint, their payload shapes and their
# auth headers, handed to anyone who asks. It is a reconnaissance document.
#
# Set AICHATBOT_ENABLE_DOCS=1 for local development. Leaving it set in
# production is reported as a finding on the console's System screen.
#
# Read at IMPORT time deliberately: main.py decides whether to register the
# routes at all, which happens once, at startup.
ENABLE_API_DOCS = env_flag("AICHATBOT_ENABLE_DOCS")

# Request-quota enforcement — the 429 in request_auth._enforce_search_quota().
#
# THIS FUNCTION IS THE ONLY READER OF THIS VARIABLE. It used to be parsed in
# four places with two different rules: the chokepoint required exactly "1",
# while the admin routers accepted 1/true/on/yes. Setting it to `true` armed
# the console and not the enforcement — every screen would report "enforced"
# while a tenant at 300% of plan kept working. A console whose purpose is
# refusing to overstate what is known cannot afford to disagree with the
# chokepoint about whether a ceiling exists, so there is now one answer.
#
# Still OFF in production, and that is not an oversight — see
# request_auth._enforce_search_quota()'s docstring for why arming it today
# would meter against a counter that is barely populated.
def quota_enforcement_armed() -> bool:
    """True when over-quota requests are actually refused with a 429."""
    return env_flag("AICHATBOT_QUOTA_ENFORCEMENT")
