import os
import logging

from pathlib import Path
from typing import Optional

def setup_logger(experiment: Optional[str] = None, filename: Optional[str] = None):
    """Configure logging after experiment name is known"""
    handler_list: list = [
        logging.StreamHandler(),
    ]
    
    if int(os.getenv('LOG_FILE', 0)) == 1:
        # type check
        assert filename is not None and experiment is not None
        
        log_dir = Path(f"experiments/{experiment}/logs")
        
        log_file = log_dir / filename
        
        # Reset log file if it exists
        if int(os.getenv('RESET_LOG_FILE', 0)) == 1:
            if log_file.exists():
                log_file.unlink()
            
        handler_list.append(
            logging.FileHandler(
                log_file, 
                encoding='utf-8', errors='replace'
            )
        )
        
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s.%(funcName)s - %(levelname)s - %(message)s",
        handlers=handler_list
    )
    if int(os.getenv('DEBUG', 0)) == 1:
        logging.getLogger("ncc").setLevel(logging.DEBUG)
    
    for unused_logger in ["choreographer", "kaleido"]:
        logging.getLogger(unused_logger).setLevel(logging.ERROR)