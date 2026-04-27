import google.generativeai as genai
print('version:', getattr(genai, '__version__', 'unknown'))
print('has list_models:', hasattr(genai, 'list_models'))
print('has GenerativeModel:', hasattr(genai, 'GenerativeModel'))
print('generate_content attr on GenerativeModel:', hasattr(genai.GenerativeModel, 'generate_content'))
print('generate_text attr on GenerativeModel:', hasattr(genai.GenerativeModel, 'generate_text'))
