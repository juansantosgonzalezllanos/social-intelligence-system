"""
SIS configuration: the only file you edit before running `python main.py`.

HOW TO RUN: set RUN_MODE (section 1)
-----------------------------------------------------------------------------
  "sample"   Run the whole pipeline on the bundled sample data
             (data/sample/sample_engage_export.csv; see scripts/make_sample_data.py).
  "refresh"  Normal run after new Brandwatch data.
             API pull -> incremental preprocessing -> KPI export -> period reports.
  "kpis"     Rebuild the KPI export from the cached processed.pkl (no API, no
             models), then the period reports. Use after changing KPI logic.
  "report"   Period reports only, from the last saved KPI export (about a minute).
  "custom"   Set the individual run switches yourself (section 5).
  All modes also update the wordclouds (data/wordclouds) at the end.

OTHER COMMON CHANGES
-----------------------------------------------------------------------------
  Full reprocess (e.g. after a model upgrade, takes hours):
      RUN_MODE = "refresh" and FORCE_FULL_PREPROCESSING = True for ONE run,
      then set it back to False.
  Rebuild every period report (e.g. after a full reprocess):
      REPORTING_REBUILD = "all" for one run, then back to "new".
  Use a manual Brandwatch CSV instead of the API:
      RUN_MODE = "custom" with RUN_BRANDWATCH_API_INGESTION = False,
      RUN_PREPROCESSING = True, RUN_GLOBAL = True and RAW_DATA_FILE set.
  Add a market:
      add its channel to ALLOWED_CHANNELS; its full history is backfilled
      automatically on the next "refresh".
  Learn the wordcloud concepts again (e.g. a big new topic appeared):
      FORCE_REFIT_CONCEPTS = True for ONE run, then back to False; review the
      new concepts with the LLM review step (src/wordclouds/llm_instructions.md).

Sections: 0 Brand and data | 1 Run mode | 2 One-run switches | 3 Market scope | 4 Reporting |
          4b Wordclouds | 5 Advanced (custom switches, models, API, input file, folders)
"""

# =============================================================================
# 0. BRAND AND DATA
# =============================================================================
BRAND_NAME          = "JSG Inc"              # fictional brand used with the sample data; channels are named "<BRAND_NAME> <Market>"
BRAND_ALIASES       = ["jsg inc", "jsg"]     # how customers and the brand's own accounts write the name
BRAND_HANDLE_PREFIX = "jsg"                  # social handles such as @jsgincuk
DATA_ROOT           = None                   # None = ./data in this repository (git-ignored)


# =============================================================================
# 1. RUN MODE
# =============================================================================
RUN_MODE = "sample"   # "sample" | "refresh" | "kpis" | "report" | "custom"


# =============================================================================
# 2. ONE-RUN SWITCHES (set back to the default after the run)
# =============================================================================
FORCE_FULL_PREPROCESSING = False   # True = ignore the watermark, reprocess all history
REPORTING_REBUILD        = "new"   # "new" = only periods without a workbook yet
                                   # "all" = rebuild every period (notes.md is always kept)
FORCE_REFIT_CONCEPTS     = False   # True = learn the wordcloud concepts again (review archived,
                                   # matching concepts keep their reviewed names)


# =============================================================================
# 3. MARKET SCOPE
# =============================================================================
ALLOWED_CHANNELS = [
    f"{BRAND_NAME} UK&IE",
    f"{BRAND_NAME} Italy",
    f"{BRAND_NAME} Spain",
    f"{BRAND_NAME} France",
    # f"{BRAND_NAME} Germany",  # in the sample data, left out to show the market filter
]
ALLOWED_NETWORKS      = ["instagram", "tiktok", "facebook"]
ALLOWED_CONTENT_TYPES = ["comment", "post", "dm", "reply"]   # API export scope only


# =============================================================================
# 4. REPORTING (data/reporting, built from the GLOBAL brand_health KPI export)
# =============================================================================
# Only completed periods and completed ISO weeks are reported.
REPORTING_GRANULARITIES = ["monthly", "bimonthly", "quarterly", "tertial", "halfyearly", "yearly"]
REPORTING_START_YEAR    = 2023     # tertial: P1 Jan-Apr, P2 May-Aug, P3 Sep-Dec; halfyearly: H1 Jan-Jun, H2 Jul-Dec

# Week flags: weekly net sentiment vs the previous N weeks of the same cut.
# |z| >= REPORTING_FLAG_Z flags a very negative or very positive week.
REPORTING_FLAG_Z                 = 1.5
REPORTING_FLAG_WINDOW_WEEKS      = 26
REPORTING_FLAG_MIN_HISTORY_WEEKS = 8
REPORTING_FLAG_DIMENSIONS        = ["global", "country", "country_network"]

# Low-volume flag (numbers are never hidden). Periods scale it by days / 7.
REPORTING_LOW_VOLUME_WEEKLY = 50

REPORTING_KEEP_SNAPSHOTS = 3       # cached export versions kept in data/reporting/_snapshots

# Period decks (one SIS_<period>_report.pptx per period folder, drawn by src/reporting/theme.py).
# A deck is rebuilt when missing, when REPORTING_REBUILD = "all", or after you edit notes.md.
REPORTING_BUILD_PPT   = True
REPORTING_PPT_CONTACT = f"{BRAND_NAME} · Insights team"      # closing slide


# =============================================================================
# 4b. WORDCLOUDS (data/wordclouds: concepts in what customers say, per period)
# =============================================================================
# Same periods as reporting (REPORTING_GRANULARITIES, REPORTING_START_YEAR).
# Concepts are learned once on the full history (external comments) and named in
# the LLM review step; new comments join the nearest concept. Changing a concept setting below
# learns the concepts again (like FORCE_REFIT_CONCEPTS).
WORDCLOUDS_SCOPES             = ["GLOBAL"]   # add "UK&IE", "SPAIN", "ITALY", "FRANCE" for country clouds
WORDCLOUDS_INCLUDE_POSTS      = True         # external posts (creator content, ...) included
WORDCLOUDS_MAX_CONCEPTS       = 100          # concepts over the WHOLE history (similar ones merged down to this)
WORDCLOUDS_MIN_CONCEPT_SIZE   = 50           # smallest group of comments that counts as a concept
                                             # (50 for the sample's 11k varied tweets; 100 in production on brand comments)
WORDCLOUDS_MAX_PER_CLOUD      = 40           # each period's cloud shows at most its 40 biggest concepts
WORDCLOUDS_MIN_PERIOD_COMMENTS = 5           # a concept needs this many comments in a period to show
WORDCLOUDS_CATEGORY_SET       = "sample"     # "retail" = production categories for brand comments (products, stock,
                                             # orders, stores...); "sample" = topic categories for the bundled public tweets
WORDCLOUDS_BUILD_PPT          = True         # one slide per period (cloud + story), once story.md exists
WORDCLOUDS_REBUILD            = "new"        # "new" = periods without outputs or after a review edit
                                             # "all" = every period (story.md is never touched)


# =============================================================================
# 5. ADVANCED (rarely changed)
# =============================================================================

# --- 5a. Run switches: only used when RUN_MODE = "custom" ---------------------
RUN_BRANDWATCH_API_INGESTION = False   # pull new data from the Falcon Engage API
RUN_PREPROCESSING            = False   # process new rows (False = reuse processed.pkl)
RUN_GLOBAL                   = False   # run ACTIVE_SEGMENTS -> KPI export
RUN_REPORTING                = True    # build period reports in data/reporting
RUN_WORDCLOUDS               = True    # build period wordclouds in data/wordclouds

# --- 5b. Analysis ------------------------------------------------------------
ACTIVE_SEGMENTS   = ["brand_health"]
RUN_TIME_ANALYSIS = True        # keep True: writes brand_health_time_kpis.xlsx
ANALYSIS_MODE     = "external"  # "external" (non-brand) | "brand" (brand-authored only) | "full"
USE_OUR_SENTIMENT = True        # False = Brandwatch sentiment baseline
USE_OUR_LANGUAGE  = True        # False = Brandwatch language field

# --- 5c. Brandwatch / Falcon Engage API --------------------------------------
# API key: FALCON_API_KEY environment variable, or key.txt in data/api (git-ignored).
# After the first successful pull a watermark is saved and later pulls are incremental.
BRANDWATCH_HISTORICAL_START_DATE    = None   # "YYYY-MM-DD", first pull only
BRANDWATCH_CHANNEL_UUIDS            = None   # None = all channels
BRANDWATCH_INCREMENTAL_BUFFER_HOURS = 2      # overlap to catch late-arriving records
BRANDWATCH_POLL_INTERVAL_SECONDS    = 60     # export status check interval
BRANDWATCH_MAX_POLL_ATTEMPTS        = 480    # 480 x 60 s = 8 h max wait
BRANDWATCH_API_BASE_FOLDER          = None   # None = data/api
BRANDWATCH_ALLOWED_NETWORKS = ALLOWED_NETWORKS        # shared on purpose: API and
BRANDWATCH_CONTENT_TYPES    = ALLOWED_CONTENT_TYPES   # preprocessing cannot drift

# --- 5d. Manual input file (only when the API pull is off and preprocessing on)
RAW_DATA_FILE = "sample_engage_export.csv"   # file in data/raw (falls back to the bundled data/sample)

# --- 5e. Folders (None = default subfolder of DATA_ROOT) ----------------------
SIS_PROCESSED_FOLDER = None   # data/processed
SIS_OUTPUTS_FOLDER   = None   # data/outputs
SIS_REPORTING_FOLDER = None   # data/reporting
SIS_WORDCLOUDS_FOLDER = None  # data/wordclouds


# =============================================================================
# Run mode presets (no need to edit below this line)
# =============================================================================
#            API pull  preprocess  KPI export  reports  wordclouds
_RUN_MODES = {
    "sample":  (False,    True,       True,       True,    True),
    "refresh": (True,     True,       True,       True,    True),
    "kpis":    (False,    False,      True,       True,    True),
    "report":  (False,    False,      False,      True,    True),
}
if RUN_MODE in _RUN_MODES:
    (RUN_BRANDWATCH_API_INGESTION, RUN_PREPROCESSING,
     RUN_GLOBAL, RUN_REPORTING, RUN_WORDCLOUDS) = _RUN_MODES[RUN_MODE]
elif RUN_MODE != "custom":
    raise ValueError(
        f"RUN_MODE = {RUN_MODE!r} is not valid. "
        f"Use one of: {', '.join(_RUN_MODES)}, custom"
    )
