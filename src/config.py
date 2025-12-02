
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "synthetic_eeg_signals.csv")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

RANDOM_SEED = 42
TEST_SIZE = 0.2

N_CHANNELS = 8
SAMPLING_RATE = 256  # Hz
WINDOW_SECONDS = 4
WINDOW_SAMPLES = SAMPLING_RATE * WINDOW_SECONDS

N_EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
