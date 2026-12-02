#!/usr/bin/env python3
"""Run one real chat request against the local Q4 model, then stop the server."""
import argparse
from study import api, server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prompt', nargs='?', default='Explain prefill and decode in an LLM in four sentences.')
    args = parser.parse_args()
    with server('q4_k_m', 4, 'interactive_demo'):
        response = api('/v1/chat/completions', {'messages': [
            {'role': 'system', 'content': 'You are a concise and helpful assistant.'},
            {'role': 'user', 'content': args.prompt}], 'temperature': 0, 'max_tokens': 160})
        print(response['choices'][0]['message']['content'])
        print('\nToken usage:', response.get('usage'))


if __name__ == '__main__':
    main()
