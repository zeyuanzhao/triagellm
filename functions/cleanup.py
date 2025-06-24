# Function to remove leading newline
import re

def remove_leading_newline(text):
    if isinstance(text, str):  # Check if the input is a string
        # Remove leading '\n' (newline) and leading '\\n' (literal backslash followed by 'n')
        if text.startswith("\\n"):  # Handle literal "\\n"
            return text[2:]  # Remove the first two characters (i.e., "\\n")
        else:
            return text.lstrip('\n')  # Remove actual newline characters
    else:
        return text  # Return the input unchanged if it's not a string

# Function to remove the numeration in some of the predictions
def remove_numeration(entry):
    # Use regular expression to remove leading numeration only for '1.', '2.', or '3.'
    return re.sub(r'^[1-3]\.\s*', '', entry)
