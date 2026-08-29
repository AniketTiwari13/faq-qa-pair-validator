"""Offline model pre-caching script.

Downloads all required open-source Hugging Face models into local cache
to enable isolated, air-gapped, or fast cold-start production runs.
"""

import sys
from faq_validator.core.config import settings
from faq_validator.core.logger import logger


def download_models():
    """Downloads sentence transformer, cross-encoder, and NLI models."""
    logger.info("Starting model pre-caching...")

    try:
        from sentence_transformers import SentenceTransformer, CrossEncoder

        # 1. Download Bi-Encoder
        bi_name = settings.models.bi_encoder.model_name
        logger.info(f"Downloading Bi-Encoder: {bi_name}")
        SentenceTransformer(bi_name)

        # 2. Download Cross-Encoder
        ce_name = settings.models.cross_encoder.model_name
        logger.info(f"Downloading Cross-Encoder: {ce_name}")
        CrossEncoder(ce_name)

        # 3. Download NLI Model (if enabled)
        if settings.models.nli.enabled:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            nli_name = settings.models.nli.model_name
            logger.info(f"Downloading NLI model: {nli_name}")
            AutoTokenizer.from_pretrained(nli_name)
            AutoModelForSequenceClassification.from_pretrained(nli_name)

        logger.info("All open-source model weights successfully downloaded and cached.")
    except Exception as e:
        logger.error(f"Error downloading models: {e}")
        sys.exit(1)


if __name__ == "__main__":
    download_models()
