TAG = "gemma4-it:e4b"
FLM_NAME = "Gemma4-E4B-IT-NPU2"
MIN_DRIVER = "32.0.203.304"

CTX_LEN = 4096
HOST = "127.0.0.1"
PORT = 52625
PMODE = "performance"
Q_LEN = 2

WEIGHT_FILES = (
    "config.json",
    "model.q4nx",
    "tokenizer.json",
    "tokenizer_config.json",
    "vision_weight.q4nx",
    "audio_weight.q4nx",
    "chat_template.jinja",
)
