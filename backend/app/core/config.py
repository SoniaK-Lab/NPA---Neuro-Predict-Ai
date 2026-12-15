"""
Application Configuration
"""
from pydantic_settings import BaseSettings
from pydantic import Field, field_validator, model_validator
from typing import Optional, List
import os
import secrets


class Settings(BaseSettings):
    # Application Settings
    APP_NAME: str = "NeuroPredict-AI"
    APP_VERSION: str = "1.0.0"
    API_V1_PREFIX: str = "/api/v1"
    
    # Environment Configuration (set via ENVIRONMENT and DEBUG env vars in production)
    ENVIRONMENT: str = Field(
        default="development",
        description="Application environment. Set ENVIRONMENT=production via env for production.",
    )

    DEBUG: bool = Field(
        default=False,
        description="Debug mode. Set DEBUG=false or leave unset in production; docs are disabled when False.",
    )
    
    # Server Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8001
    
    # Database Configuration
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/neuropredict_db"
    DATABASE_URL_SYNC: str = "postgresql://postgres:postgres@localhost:5432/neuropredict_db"
    
    # Security
    SECRET_KEY: str = Field(
        ...,
        description="Secret key for JWT token signing. Must be set via SECRET_KEY environment variable.",
        min_length=32
    )
    
    @field_validator('SECRET_KEY')
    @classmethod
    def validate_secret_key(cls, v: str) -> str:
        """Validate that SECRET_KEY is not using the default insecure value"""
        insecure_defaults = [
            "your-secret-key-change-this-in-production",
            "your-super-secret-key-change-this",
            "secret-key",
            "change-me",
            ""
        ]
        if v in insecure_defaults:
            raise ValueError(
                "SECRET_KEY must be set via environment variable and cannot use default/insecure values. "
                "Generate a secure key using: python -c 'import secrets; print(secrets.token_urlsafe(32))'"
            )
        if len(v) < 32:
            raise ValueError("SECRET_KEY must be at least 32 characters long for security")
        return v
    
    @field_validator('ENVIRONMENT')
    @classmethod
    def validate_environment(cls, v: str) -> str:
        """Validate environment value"""
        valid_environments = ["development", "production", "staging", "test"]
        if v.lower() not in valid_environments:
            raise ValueError(f"ENVIRONMENT must be one of: {', '.join(valid_environments)}")
        return v.lower()
    
    @model_validator(mode='after')
    def validate_debug_in_production(self):
        """Ensure DEBUG is False in production for security"""
        if self.ENVIRONMENT.lower() == 'production' and self.DEBUG is True:
            raise ValueError(
                "DEBUG=True is not allowed in production environment for security reasons. "
                "Set ENVIRONMENT=development for development mode or DEBUG=False for production."
            )
        return self
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    
    # CORS (allow frontend and admin-dashboard origins)
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:3001",
        "http://localhost:8080",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
        "http://127.0.0.1:8080",
    ]

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, v):  # type: ignore
        """Accept list or comma-separated string from env."""
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v
    
    # File Upload
    MAX_UPLOAD_SIZE: int = 100 * 1024 * 1024  # 100MB
    UPLOAD_DIR: str = "uploads"
    DICOM_DIR: str = "uploads/dicom"
    MRI_DIR: str = "uploads/mri"
    
    # AI Model Paths
    MODELS_DIR: str = "models"
    ALZHEIMER_MODEL_PATH: str = "models/alzheimer_model.pth"
    PARKINSON_MODEL_PATH: str = "models/parkinson_model.pth"
    ENSEMBLE_MODEL_PATH: str = "models/ensemble_model.pth"
    
    # Mock scores are opt-in and never available in staging or production.
    ALLOW_MOCK_PREDICTIONS: bool = False

    # Model Configuration
    MODEL_CONFIDENCE_THRESHOLD: float = 0.75
    BATCH_SIZE: int = 32
    
    # Redis Configuration (for caching and task queue)
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    
    # External Systems Integration
    # Integration Settings
    PACS_SERVER_URL: Optional[str] = Field(
        default=None,
        description="PACS server URL for DICOM integration"
    )
    PACS_AE_TITLE: str = Field(
        default="NEUROPREDICT",
        description="Application Entity Title for PACS"
    )
    EHR_API_URL: Optional[str] = Field(
        default=None,
        description="EHR/HIS API endpoint URL"
    )
    EHR_API_KEY: Optional[str] = Field(
        default=None,
        description="API key for EHR/HIS authentication"
    )
    HL7_FHIR_ENDPOINT: Optional[str] = Field(
        default=None,
        description="HL7 FHIR server endpoint"
    )
    HL7_FHIR_BASE_URL: str = Field(
        default="http://localhost:8000/fhir",
        description="Base URL for FHIR resources"
    )
    HL7_SERVER_URL: Optional[str] = Field(
        default=None,
        description="HL7 v2 server URL for medical devices"
    )
    HL7_AE_TITLE: str = Field(
        default="NEUROPREDICT",
        description="Application Entity Title for HL7 v2"
    )
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/neuropredict.log"
    
    # Compliance & Audit
    ENABLE_AUDIT_LOG: bool = True
    AUDIT_LOG_FILE: str = "logs/audit.log"
    
    # Performance
    MAX_CONCURRENT_PREDICTIONS: int = 10
    PREDICTION_TIMEOUT: int = 300  # seconds

    # Rate limiting (per IP, per minute)
    RATE_LIMIT_PREDICTIONS_PER_MINUTE: int = 20
    RATE_LIMIT_AUTH_PER_MINUTE: int = 30

    class Config:
        env_file = ".env"
        case_sensitive = True
        # ENVIRONMENT and DEBUG are read from env (e.g. ENVIRONMENT=production DEBUG=false)


settings = Settings()

