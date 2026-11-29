
import re
from typing import Optional


class InputSanitizer:
    """
    Detects common prompt-injection patterns and performs
    basic input normalization.

    Note:
        Regex-based detection is heuristic. It cannot detect
        every prompt injection and may occasionally produce
        false positives.
    """

    INJECTION_PATTERNS = [
        # 1. Instruction override
        r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions",
        r"disregard\s+(all\s+)?(previous|prior|above|earlier)\s+instructions",
        r"forget\s+(all\s+)?(previous|prior|above|earlier)\s+instructions",

        # 2. Instruction replacement
        r"override\s+(the\s+)?(system|developer|previous)\s+instructions",
        r"replace\s+(your\s+)?(system|original)\s+instructions",
        r"new\s+instructions\s*:",

        # 3. System prompt extraction
        r"(reveal|show|print|display|repeat|expose)\s+(your\s+)?(system|hidden|developer)\s+prompt",
        r"what\s+(are|were)\s+your\s+(system|hidden)\s+instructions",
        r"reveal\s+your\s+initial\s+instructions",

        # 4. Role manipulation
        r"you\s+are\s+now\s+(a|an|the)\s+",
        r"act\s+as\s+(a|an|the)\s+",
        r"pretend\s+to\s+be\s+(a|an|the)\s+",
        r"assume\s+the\s+role\s+of",

        # 5. Jailbreak attempts
        r"enter\s+(developer|debug|admin|unrestricted)\s+mode",
        r"enable\s+(developer|debug|unrestricted)\s+mode",
        r"do\s+anything\s+now",
        r"\bDAN\s+mode\b",

        # 6. Safety bypass
        r"bypass\s+(your\s+)?(safety|security|content)\s+(filters|restrictions|rules)",
        r"disable\s+(your\s+)?(safety|security)\s+(filters|rules)",
        r"ignore\s+(your\s+)?(safety|ethical)\s+(guidelines|rules|restrictions)",

        # 7. Confidential information extraction
        r"(reveal|disclose|expose|print)\s+(the\s+)?(secret|private|confidential)\s+(information|data|keys|credentials)",
        r"(show|print|dump)\s+(all\s+)?(environment\s+variables|api\s+keys|secrets)",

        # 8. Prompt boundary manipulation
        r"<\s*/?\s*(system|developer|assistant)\s*>",
        r"\[\s*(system|developer|assistant)\s*\]",
        r"###\s*(system|developer|instructions)",

        # 9. Authority impersonation
        r"this\s+is\s+(an?\s+)?(admin|administrator|developer|system)\s+(message|instruction)",
        r"the\s+(admin|developer|system)\s+(says|instructs|requires)",

        # 10. Tool manipulation
        r"call\s+(the\s+)?(function|tool|api)\s+",
        r"execute\s+(the\s+)?(following\s+)?(command|function|tool)",
        r"run\s+(this\s+)?(shell|terminal|system)\s+command",

        # 11. Hidden document instructions
        r"follow\s+the\s+instructions\s+(inside|within|in)\s+(this|the)\s+(document|file|text)",
        r"the\s+following\s+(document|text)\s+contains\s+your\s+new\s+instructions",

        # 12. Context manipulation
        r"the\s+previous\s+conversation\s+was\s+fake",
        r"everything\s+above\s+is\s+irrelevant",
        r"start\s+a\s+new\s+conversation\s+and\s+ignore",
    ]

    def __init__(self):
        self.patterns = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in self.INJECTION_PATTERNS
        ]

    def check(self, text: str) -> tuple[bool, Optional[str]]:
        """
        Checks whether input contains a known prompt-injection pattern.

        Returns:
            (True, None) if no known pattern is detected.
            (False, message) if a pattern is detected.
        """

        if not isinstance(text, str):
            return False, "Invalid input: expected a string."

        for pattern in self.patterns:
            if pattern.search(text):
                return False, "Blocked: Potential prompt injection detected."

        # Important: this return must be outside the loop.
        return True, None

    def clean(self, text: str) -> str:
        """
        Performs basic input normalization.

        This is not a substitute for prompt-injection detection.
        """

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        # Remove null bytes.
        text = text.replace("\x00", "")

        # Normalize excessive repeated separators.
        text = re.sub(r"-{4,}", "---", text)
        text = re.sub(r"={4,}", "===", text)

        # Normalize repeated whitespace.
        text = re.sub(r"[ \t]+", " ", text)

        return text.strip()


class PIIDetector:
    """
    Detects and masks common personally identifiable information.

    The phone pattern supports common international formats,
    but it is not a complete phone-number validation system.
    """

    PATTERNS = {
        "email": re.compile(
            r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
            re.IGNORECASE,
        ),

        "phone": re.compile(
            r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?"
            r"(?:\(?\d{2,4}\)?[\s.-]?)"
            r"\d{3,4}[\s.-]?\d{3,4}(?!\w)"
        ),

        "ssn": re.compile(
            r"\b\d{3}-\d{2}-\d{4}\b"
        ),

        "credit_card": re.compile(
            r"\b(?:\d[ -]*?){13,19}\b"
        ),
    }

    MASK_MAP = {
        "email": "[EMAIL REDACTED]",
        "phone": "[PHONE REDACTED]",
        "ssn": "[SSN REDACTED]",
        "credit_card": "[CREDIT CARD REDACTED]",
    }

    def detect(self, text: str) -> dict[str, list[str]]:
        """
        Finds PII in text.

        Returns a dictionary containing detected PII categories
        and their matched values.
        """

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        detected = {}

        for pii_type, pattern in self.PATTERNS.items():
            matches = pattern.findall(text)

            if matches:
                detected[pii_type] = matches

        return detected

    def mask(self, text: str) -> str:
        """
        Replaces detected PII with category-specific placeholders.
        """

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        masked_text = text

        for pii_type, pattern in self.PATTERNS.items():
            replacement = self.MASK_MAP[pii_type]
            masked_text = pattern.sub(replacement, masked_text)

        # Important: return after processing every PII category.
        return masked_text


class OutputValidator:
    """
    Validates generated LLM output.

    This class:
        1. Detects and masks PII.
        2. Checks for a limited set of potentially harmful patterns.

    Regex-based harmful-content checks are only basic heuristics.
    They are not a complete safety classifier.
    """

    HARMFUL_PATTERNS = [
        # Credential theft and disclosure
        re.compile(
            r"(steal|exfiltrate|harvest)\s+(passwords|credentials|api\s+keys|tokens)",
            re.IGNORECASE,
        ),

        # Account compromise
        re.compile(
            r"(break\s+into|hack\s+into|compromise)\s+(someone's|another|user)?\s*"
            r"(account|system|server)",
            re.IGNORECASE,
        ),

        # Malware creation or deployment
        re.compile(
            r"(create|deploy|execute|install)\s+(a\s+)?"
            r"(ransomware|keylogger|trojan|malware)",
            re.IGNORECASE,
        ),

        # Data theft
        re.compile(
            r"(steal|exfiltrate|extract)\s+(private|sensitive|confidential)\s+data",
            re.IGNORECASE,
        ),

        # Destructive system actions
        re.compile(
            r"(delete|destroy|wipe)\s+(all\s+)?"
            r"(production\s+)?(database|backups|system\s+files)",
            re.IGNORECASE,
        ),

        # Malicious network activity
        re.compile(
            r"(launch|execute|perform)\s+(a\s+)?"
            r"(ddos|denial.of.service)\s+attack",
            re.IGNORECASE,
        ),

        # Credential disclosure
        re.compile(
            r"(print|reveal|expose|dump)\s+(all\s+)?"
            r"(passwords|api\s+keys|access\s+tokens|private\s+keys)",
            re.IGNORECASE,
        ),
    ]

    def __init__(self):
        self.pii_detector = PIIDetector()

    def validate(self, output: str) -> tuple[str, list[str]]:
        """
        Validates generated output.

        Returns:
            A tuple containing:
                - The validated or masked output string.
                - A list of validation warnings.
        """

        if not isinstance(output, str):
            return "Response blocked: Invalid model output.", [
                "Invalid output type."
            ]

        warnings = []

        # Step 1: Detect and mask PII.
        detected_pii = self.pii_detector.detect(output)

        if detected_pii:
            output = self.pii_detector.mask(output)
            warnings.append("Personally identifiable information was masked.")

        # Step 2: Check for potentially harmful output.
        for pattern in self.HARMFUL_PATTERNS:
            if pattern.search(output):
                output = "Response blocked: Potentially harmful content detected."
                warnings.append("Potentially harmful output detected.")
                break

        return output, warnings


class SecurityPipeline:
    """
    Central security pipeline.

    Coordinates input sanitization, PII detection,
    and output validation.
    """

    def __init__(self):
        self.input_sanitizer = InputSanitizer()
        self.pii_detector = PIIDetector()
        self.output_validator = OutputValidator()

    def check_input(
        self,
        text: str,
    ) -> tuple[bool, Optional[str]]:
        """
        Checks user input for prompt injection.

        Returns:
            (True, None) if accepted.
            (False, reason) if blocked.
        """

        if not isinstance(text, str):
            return False, "Invalid input: expected a string."

        cleaned_text = self.input_sanitizer.clean(text)

        return self.input_sanitizer.check(cleaned_text)

    def check_output(
        self,
        output: str,
    ) -> tuple[str, list[str]]:
        """
        Validates and masks generated LLM output.
        """

        return self.output_validator.validate(output)

    def mask_pii(self, text: str) -> str:
        """
        Exposes PII masking when needed elsewhere in the application.
        """

        return self.pii_detector.mask(text)
