# Data loading
BATCH_SIZE = 10_000

# Data paths
DATA_DIR = "data"
PROCESSED_DIR = f"{DATA_DIR}/processed"
SOURCE_PATH = f"{DATA_DIR}/timeline.json"
ROAD_NETWORK_DIR = f"{DATA_DIR}/road_network"

# Geographic constants
EARTH_RADIUS = 6_371_000  # meters

# Road network margins
ROAD_NETWORK_CACHE_MARGIN = 5_000  # meters
ROAD_NETWORK_VIEW_MARGIN = 1_000  # meters

# Map matching
MAX_CANDIDATES = 5

# Timing logs
TIMING_LOG_DIR = "logs/timing"
