import os
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from a .env file
load_dotenv()

# Get the API key from the environment variable
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    print("Error: GROQ_API_KEY not found in .env file.")
else:
    try:
        # Initialize the Groq client with your API key
        client = Groq(api_key=GROQ_API_KEY)

        # Make a simple API call to a currently supported model
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": "Say hello!"
                }
            ],
            model="llama-3.1-8b-instant",  # Updated model to a current production version
        )
        
        # Print the response from the model
        print(chat_completion.choices[0].message.content)

    except Exception as e:
        print(f"An error occurred: {e}")
        print("Your API key might be invalid, or there's an issue with the request.")