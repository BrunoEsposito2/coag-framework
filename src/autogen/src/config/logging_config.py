import logging
import os
from typing import List, Optional

def setup_hoovers_logging(debug_modules: Optional[List[str]] = None, log_level=logging.INFO):
    """
    Configure logging to show only essential output for hoovers project
    
    Args:
        debug_modules: List of module namespaces to enable debug for.
                      Defaults to ['agents', 'contexts', 'tools']

    NOTE:
        - DEBUG shows all logs: DEBUG + INFO + WARNING + ERROR + CRITICAL
        - INFO shows INFO + WARNING + ERROR + CRITICAL logs
        - WARNING shows WARNING + ERROR + CRITICAL logs
    """
    # Enable debug for specific modules
    if debug_modules is None:
        debug_modules = [
            'autogen_agents.agents',
            'autogen_agents.contexts',   
            'autogen_agents.tools',
        ]
    
    # Quiet all (autogen) loggers
    logging.getLogger().setLevel(logging.CRITICAL)

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(levelname)s - %(name)s - %(message)s'))
    
    for module_name in debug_modules:
        # Enabling debug only for a specific namespace 
        logger = logging.getLogger(module_name)
        logger.setLevel(log_level)
        logger.addHandler(handler)
        logger.propagate = False # Do not propagate to parent loggers

def setup_hoovers_logging(
    debug_modules: Optional[List[str]] = None, 
    log_level=logging.INFO,
    log_file: Optional[str] = None, 
):
    """
    Configure logging by saving to file and printing to console.
    
    Args:
        debug_modules: List of module namespaces for which debugging should be enabled.
        log_level: The logging level (e.g. logging.INFO, logging.DEBUG).
        log_file: The path of the file where the logs are to be saved.
    """
    
    # Enable debugging for specific modules
    if debug_modules is None:
        debug_modules = [
            'autogen_agents.agents',
            'autogen_agents.contexts',   
            'autogen_agents.tools',
        ]
    
    # Silence all other loggers (e.g. autogen, chromadb, etc.)
    logging.getLogger().setLevel(logging.CRITICAL)

    # Creating directories for logs
    if log_file is None:
        log_file = "hoovers_agent.log"
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        try:
            os.makedirs(log_dir)
        except OSError as e:
            print(f"Error while creating directory {log_dir}: {e}")
            return

    # Log format (with time) 
    log_format = '%(asctime)s - %(levelname)s - %(name)s - %(message)s'
    formatter = logging.Formatter(log_format)

    # Creating Handlers for the Console 
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    # File Handler
    try:
        file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8') # 'a' is 'append' (adds to the file without overwriting it)
        file_handler.setFormatter(formatter)
    except IOError as e:
        print(f"Error opening log file {log_file}: {e}")
        return

    # Apply handlers to specific loggers 
    for module_name in debug_modules:
        logger = logging.getLogger(module_name)
        logger.setLevel(log_level)
        
        if not logger.hasHandlers():
            logger.addHandler(console_handler) # Add console
            logger.addHandler(file_handler)    # Add file
            
        logger.propagate = False 

def setup_verbose_logging(log_file: str):
    """
    Configure verbose logging (DEBUG) by saving to file and console.
    """
    
    # Directory creation
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        try:
            os.makedirs(log_dir)
        except OSError:
            pass # Ignore errors if the directory already exists

    # Log format (with time) 
    log_format = '%(asctime)s - %(levelname)-8s - %(name)s - %(funcName)s:%(lineno)d - %(message)s'

    console_handler = logging.StreamHandler()
    
    try:
        file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    except IOError as e:
        print(f"Error opening log file {log_file}: {e}")
        # If it is not possible to write to the file, only the console is configured
        logging.basicConfig(level=logging.DEBUG, format=log_format, handlers=[console_handler])
        return

    # BasicConfig configuration for the root logger
    logging.basicConfig(
        level=logging.DEBUG,
        format=log_format,
        handlers=[
            console_handler,
            file_handler
        ]
    )

def setup_verbose_logging():
    """Configure verbose logging for debugging everything"""
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(levelname)-8s - %(name)s - %(funcName)s:%(lineno)d - %(message)s'
    )