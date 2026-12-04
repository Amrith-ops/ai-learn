from crewai import LLM
from udemy_learn.config.config import load_config_env

settings = load_config_env()

llm = LLM(
    model=settings.model
)