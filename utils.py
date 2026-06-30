import os
import logging
import streamlit as st
from groq import Groq

def get_logger(name: str) -> logging.Logger:
    """
    Get a pre-configured logger with standard formatting.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

logger = get_logger("MockMate.utils")

def get_groq_api_key() -> str:
    """
    Safely retrieve the GROQ_API_KEY from Streamlit secrets or environment variables.
    """
    try:
        if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"].strip():
            return st.secrets["GROQ_API_KEY"].strip()
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "").strip()

def get_groq_client() -> Groq:
    """
    Safely initialize and return the Groq client. Returns None if key is missing.
    """
    api_key = get_groq_api_key()
    if api_key:
        try:
            return Groq(api_key=api_key)
        except Exception as e:
            logger.error(f"Error creating Groq client: {e}")
            return None
    logger.warning("GROQ_API_KEY is not configured. Groq client initialized to None.")
    return None
