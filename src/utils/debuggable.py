from abc import ABC

import logging

class Debuggable(ABC):
    def _setup_debug(
            self, 
            module_name: str, 
            class_name: str, 
            instance_name: str, 
            debug: bool,
        ):
        self._debug = debug
        if debug:
            self._logger = logging.getLogger(f"{module_name}.{class_name}.{instance_name}")
        else:
            self._logger = None

    def _debug_log(self, message: str, level: str = "DEBUG"):
        if self._debug and self._logger:
            if level == "INFO":
                self._logger.info(message)
            elif level == "WARNING":
                self._logger.warning(message)
            else:
                self._logger.debug(message)