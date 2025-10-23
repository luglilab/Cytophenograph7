import logging
import sys


class CustomFormatter(logging.Formatter):
    """
    Custom formatter to display log messages with different prefixes
    based on their severity level.
    """
    FORMATS = {
        logging.INFO: "###%(msg)s",
        logging.WARNING: "$$$%(msg)s",
        logging.ERROR: "@@@%(msg)s",
        "DEFAULT": "%(msg)s",
    }

    def format(self, record):
        """
        Format a log record by applying the severity-specific prefix.

        Parameters:
        - record: logging.LogRecord, the log record instance to format.

        Returns:
        - str: The formatted log message.
        """
        log_fmt = self.FORMATS.get(record.levelno, self.FORMATS['DEFAULT'])
        formatter = logging.Formatter(log_fmt)
        return formatter.format(record)


class LoggerSetup:
    """
    A class to set up logging configuration using a custom formatter.
    """

    @staticmethod
    def setup_logging(level=logging.INFO):
        """
        Configure the project-wide logger using the custom formatter.

        Parameters:
        - level: int, the logging level to apply to the logger.

        Returns:
        - logging.Logger: The configured logger instance.
        """
        # Create a logger with the specified level
        logger = logging.getLogger(__name__)
        logger.setLevel(level)

        # Set up the stream handler to output logs to stdout
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(CustomFormatter())

        # Add the handler to the logger if it's not already added
        if not logger.handlers:
            logger.addHandler(handler)

        return logger
