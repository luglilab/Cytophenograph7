import logging
import sys

class PrintLogo:
    def __init__(self):
        """
        Initialize the logger and immediately emit the Cytophenograph ASCII logo.

        Returns:
        - None
        """
        self.log = logging.getLogger(__name__)
        self.log.setLevel(logging.INFO)

        # Ensure that the logging handler is set up only once
        if not self.log.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(logging.Formatter('%(message)s'))
            self.log.addHandler(handler)

        self.log.info(self.get_logo())

    @staticmethod
    def get_logo():
        """
        Provide the Cytophenograph ASCII logo.

        Returns:
        - str: The ASCII art logo used in CLI output.
        """
        return """
                _____      _              _                                            _      __      ________ 
               / ____|    | |            | |                                          | |     \ \    / /____  |
              | |    _   _| |_ ___  _ __ | |__   ___ _ __   ___   __ _ _ __ __ _ _ __ | |__    \ \  / /    / / 
              | |   | | | | __/ _ \| '_ \| '_ \ / _ \ '_ \ / _ \ / _` | '__/ _` | '_ \| '_ \    \ \/ /    / /  
              | |___| |_| | || (_) | |_) | | | |  __/ | | | (_) | (_| | | | (_| | |_) | | | |    \  /    / /   
               \_____\__, |\__\___/| .__/|_| |_|\___|_| |_|\___/ \__, |_|  \__,_| .__/|_| |_|     \(_)  /_/    
                      __/ |        | |                            __/ |         | |                            
                     |___/         |_|                           |___/          |_|                            
        """
