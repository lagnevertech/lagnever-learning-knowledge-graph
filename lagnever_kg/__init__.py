
# Load settings from a .env file in the working directory, if present.
try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv()
except ImportError:  # python-dotenv is optional
    pass
